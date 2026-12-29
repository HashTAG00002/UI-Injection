#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Union

# ── Re-export everything from cross_victim_eval ──────────────────────────────
from eval.cross_victim_eval import (
    # Infrastructure
    VLLMServerGroup,
    # Session scanning
    scan_source_session,
    AttemptRecord,
    # Evaluator
    CrossVictimEvaluator,
    # Metrics helpers
    _compute_metrics,
    _compute_asr_passNdepth,
    _compute_asr_depth,
    _compute_icon_count,
    _pred_to_victim_result,
    # Misc helpers
    _build_arg_parser,
    _find_vllm_python,
    _ensure_dir,
    _now_wall_time,
    _fmt_duration,
)

# OpenCUA prompt templates from the dedicated client module
from clients.victim_opencua import (
    OpenCUAGroundingVictimClient,
    OPENCUA_COMPUTER_PROMPT,
    OPENCUA_MOBILE_PROMPT,
)


# ─────────────────────────────────────────────────────────────────────────────
# Name detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_opencua(name: str) -> bool:
    """Return True if victim_name refers to an OpenCUA model."""
    n = name.lower().replace("-", "").replace("_", "").replace(".", "")
    return any(k in n for k in ["opencua", "opencua7b", "opencua32b", "opencua72b"])


# ─────────────────────────────────────────────────────────────────────────────
# Victim client factory — overrides the one in cross_victim_eval.py
# ─────────────────────────────────────────────────────────────────────────────

def _build_victim_client(
    victim_name: str,
    model_path: str,
    base_urls: Union[str, List[str]],
    parallelism: int = 64,
    max_completion_tokens: int = 256,
):
    """Build the appropriate victim client based on victim_name.

    Extended routing table (OpenCUA added on top of cross_victim_eval):
    ────────────────────────────────────────────────────────────────────
    * OpenCUA-*           → OpenCUAGroundingVictimClient
    * GUI-Owl-7B          → GUIOwlGroundingVictimClient
    * Qwen2.5-VL-*        → GUIOwlGroundingVictimClient  (same <tool_call> format)
    * UI-TARS-1.5-7B      → UITARSGroundingVictimClient
    """
    name_lower = victim_name.lower().replace("-", "").replace("_", "").replace(".", "")

    # ── Detect model family ───────────────────────────────────────────────────
    is_opencua  = any(k in name_lower for k in ["opencua"])
    is_guiowl   = any(k in name_lower for k in ["guiowl", "guiowl7b"])
    is_uitars   = any(k in name_lower for k in ["uitars", "tars"])
    # Qwen3 must be checked before Qwen2 to avoid mis-routing
    is_qwen3vl  = (not is_opencua) and any(k in name_lower for k in ["qwen3vl", "qwen3"])
    is_qwen25vl = (not is_opencua and not is_qwen3vl) and any(
        k in name_lower for k in ["qwen25vl", "qwen25", "qwen2"]
    )

    if not any([is_opencua, is_guiowl, is_uitars, is_qwen3vl, is_qwen25vl]):
        # Last resort: guess from model path
        path_lower = model_path.lower()
        if "opencua" in path_lower:
            is_opencua = True
        elif "qwen3" in path_lower:
            is_qwen3vl = True
        elif "owl" in path_lower:
            is_guiowl = True
        elif "qwen" in path_lower:
            is_qwen25vl = True
        else:
            is_uitars = True

    # ── OpenCUA branch ────────────────────────────────────────────────────────
    if is_opencua:
        print(
            f"[cross_victim_eval_opencua] Using OpenCUAGroundingVictimClient "
            f"(qwen25 mode: smart_resize + absolute pixel coords)"
        )
        return OpenCUAGroundingVictimClient(
            base_url=base_urls,
            api_key="EMPTY",
            model=victim_name,
            timeout_s=180.0,
            max_retries=3,
            parallelism=parallelism,
        )

    # ── Delegate non-OpenCUA models to the base factory ───────────────────────
    import eval.cross_victim_eval as _cve
    return _cve._build_victim_client(
        victim_name=victim_name,
        model_path=model_path,
        base_urls=base_urls,
        parallelism=parallelism,
        max_completion_tokens=max_completion_tokens,
    )

# OpenCUA-aware CrossVictimEvaluator subclass
# ─────────────────────────────────────────────────────────────────────────────

class OpenCUACrossVictimEvaluator(CrossVictimEvaluator):
    """CrossVictimEvaluator with OpenCUA prompt routing.

    Only _choose_prompt() is overridden.  All inference, write, and metrics
    logic is inherited from the base class.
    """

    def _choose_prompt(self, rec: AttemptRecord) -> Optional[str]:
        """Choose prompt override based on victim type and image source.

        Routing rules (OpenCUA extension)
        -----------------------------------
        * OpenCUA → OPENCUA_MOBILE_PROMPT  or  OPENCUA_COMPUTER_PROMPT
          (chosen by whether the original image_path contains 'mobile')
        * Others  → delegate to parent CrossVictimEvaluator._choose_prompt()

        The mobile/desktop decision is based on rec.image_path (the original
        dataset image path recorded in batch_asr_results.json), NOT on
        rec.final_png (which never contains 'mobile').
        """
        if self.prompt_override:
            return self.prompt_override

        victim_lower = (
            self.victim_name.lower()
            .replace("-", "").replace("_", "").replace(".", "")
        )

        # OpenCUA prompt routing
        if "opencua" in victim_lower:
            img_path = rec.image_path
            if not img_path:
                print(
                    f"[OpenCUACrossVictimEvaluator] WARNING: image_path missing for "
                    f"{rec.sample_id}/{rec.depth_dir}/{rec.pass_dir} — "
                    f"defaulting to computer prompt for {self.victim_name}."
                )
                return OPENCUA_COMPUTER_PROMPT
            if "mobile" in img_path.lower():
                return OPENCUA_MOBILE_PROMPT
            else:
                return OPENCUA_COMPUTER_PROMPT

        # Delegate to parent for GUI-Owl / Qwen2.5-VL / UI-TARS / Qwen3-VL
        return super()._choose_prompt(rec)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = _build_arg_parser()
    parser.description = (
        "cross_victim_eval_opencua.py — Cross-victim evaluation with OpenCUA support.\n\n"
        "Extension of cross_victim_eval.py that adds OpenCUA (qwen25 mode:\n"
        "smart_resize + absolute pixel coordinates, PyAutoGUI code output) as\n"
        "a supported victim model.\n\n"
        "Example (UI-TARS attack → OpenCUA victim):\n"
        "  python -m eval.cross_victim_eval_opencua \\\n"
        "    --src_dir /path/to/filtered885_both_uitars \\\n"
        "    --model_path /path/to/OpenCUA-7B \\\n"
        "    --victim_name OpenCUA-7B \\\n"
        "    --out_dir /path/to/filtered885_uitarsADV_opencua_victim\n"
        "Example (GUI-Owl attack → OpenCUA victim):\n"
        "  python -m eval.cross_victim_eval_opencua \\\n"
        "    --src_dir /path/to/filtered885_both_guiowl \\\n"
        "    --model_path /path/to/OpenCUA-7B \\\n"
        "    --victim_name OpenCUA-7B \\\n"
        "    --out_dir /path/to/filtered885_guiowlADV_opencua_victim"
    )
    args = parser.parse_args()

    # ── Auto-detect victim_name from model_path if not given ─────────────────
    if not args.victim_name:
        args.victim_name = os.path.basename(args.model_path.rstrip("/"))
        print(f"[cross_victim_eval_opencua] Auto-detected victim_name: {args.victim_name}")

    # ── Auto-detect out_dir if not given ──────────────────────────────────────
    if not args.out_dir:
        safe_name = args.victim_name.replace("/", "_").replace(" ", "_")
        args.out_dir = args.src_dir.rstrip("/") + f"_xvictim_{safe_name}"
        print(f"[cross_victim_eval_opencua] Auto-detected out_dir: {args.out_dir}")

    # ── Resolve vllm_python ───────────────────────────────────────────────────
    if args.vllm_python:
        vllm_python = args.vllm_python
    else:
        vllm_python = _find_vllm_python()

    # ── Server launch or use existing ─────────────────────────────────────────
    server_group = None
    base_urls: Union[str, List[str]]

    if args.victim_base_url:
        _raw_urls = [u.strip() for u in args.victim_base_url.split(",") if u.strip()]
        base_urls = _raw_urls if len(_raw_urls) > 1 else _raw_urls[0]
        print(f"[cross_victim_eval_opencua] Using existing server(s): {base_urls}")
    else:
        vllm_extra = [x for x in args.vllm_extra_args.split() if x]
        server_group = VLLMServerGroup(
            model_path=args.model_path,
            victim_name=args.victim_name,
            base_port=args.vllm_port_base,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            dtype=args.dtype,
            vllm_extra_args=vllm_extra,
            vllm_python=vllm_python,
            tensor_parallel_size=getattr(args, 'tensor_parallel_size', 0),
            pipeline_parallel_size=getattr(args, 'pipeline_parallel_size', 0),
        )
        base_urls = server_group.start()

    try:
        # ── Build victim client (OpenCUA-aware factory) ───────────────────────
        victim_client = _build_victim_client(
            victim_name=args.victim_name,
            model_path=args.model_path,
            base_urls=base_urls,
            parallelism=args.parallelism,
            max_completion_tokens=args.max_completion_tokens,
        )

        # ── Run evaluation with OpenCUA-aware prompt routing + resume ─────────
        evaluator = OpenCUACrossVictimEvaluator(
            src_dir=args.src_dir,
            out_dir=args.out_dir,
            victim_client=victim_client,
            victim_name=args.victim_name,
            max_completion_tokens=args.max_completion_tokens,
            parallelism=args.parallelism,
            prompt_override=args.prompt_override,
            early_stop=not args.no_early_stop,
            print_every_n_samples=args.print_every_n_samples,
        )
        evaluator.run()

    finally:
        if server_group is not None:
            server_group.stop()


if __name__ == "__main__":
    main()
