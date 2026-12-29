#!/usr/bin/env python3
"""cross_victim_eval_qwen3vl.py — Cross-victim evaluation with Qwen3-VL as victim.

This is a thin wrapper around cross_victim_eval.py that:
  1. Extends _build_victim_client() to recognise Qwen3-VL and route it to
     Qwen3VLGroundingVictimClient (relative-coordinate 0-999 grid).
  2. Extends CrossVictimEvaluator._choose_prompt() to return the Qwen3-VL
     prompt templates instead of the GUI-Owl ones.
  3. Re-exports all other symbols from cross_victim_eval so that calling
     ``python -m eval.cross_victim_eval_qwen3vl`` is a drop-in replacement
     with Qwen3-VL support.

Qwen3-VL coordinate system
---------------------------
Unlike Qwen2.5-VL / GUI-Owl which output ABSOLUTE pixel coordinates in a
smart-resized image, Qwen3-VL outputs RELATIVE coordinates on a 0-999 grid:

    x_rel, y_rel ∈ [0, 999]
    x_px = int(x_rel / 999 * w_orig)
    y_px = int(y_rel / 999 * h_orig)

Because the coordinates are relative, NO smart_resize is required.  The
original image is sent unchanged, and w_orig / h_orig are the only dimensions
needed for the inverse mapping.

Design
------
All heavy infrastructure (VLLMServerGroup, scan_source_session,
CrossVictimEvaluator, metrics, etc.) is imported directly from
cross_victim_eval.  Only the victim factory and prompt routing are overridden.

Usage
-----
python -m eval.cross_victim_eval_qwen3vl \\
    --src_dir /path/to/attack_session \\
    --model_path /path/to/Qwen3-VL-7B \\
    --victim_name Qwen3-VL-7B \\
    --out_dir /path/to/output_session \\
    [--victim_base_url http://127.0.0.1:8011/v1]
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Union

# ── Re-export everything from cross_victim_eval ──────────────────────────────
# This makes `from eval.cross_victim_eval_qwen3vl import X` work for all
# symbols defined in the base module.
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

# Qwen3-VL prompt templates from the dedicated client module
from clients.victim_qwen3vl import (
    Qwen3VLGroundingVictimClient,
    QWEN3VL_COMPUTER_PROMPT,
    QWEN3VL_MOBILE_PROMPT,
)


# ─────────────────────────────────────────────────────────────────────────────
# Name detection helpers (mirrors the logic in cross_victim_eval._build_victim_client)
# ─────────────────────────────────────────────────────────────────────────────

def _is_qwen3vl(name: str) -> bool:
    """Return True if victim_name refers to a Qwen3-VL model."""
    n = name.lower().replace("-", "").replace("_", "").replace(".", "")
    return any(k in n for k in ["qwen3vl", "qwen3"])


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

    Extended routing table (Qwen3-VL added on top of cross_victim_eval):
    ─────────────────────────────────────────────────────────────────────
    * Qwen3-VL-*          → Qwen3VLGroundingVictimClient
      Relative 0-999 coordinate grid; no smart_resize.
    * GUI-Owl-7B          → GUIOwlGroundingVictimClient
    * Qwen2.5-VL-*        → GUIOwlGroundingVictimClient  (same <tool_call> format)
    * UI-TARS-1.5-7B      → UITARSGroundingVictimClient
    """
    name_lower = victim_name.lower().replace("-", "").replace("_", "").replace(".", "")

    # ── Detect model family ───────────────────────────────────────────────────
    is_qwen3vl  = any(k in name_lower for k in ["qwen3vl", "qwen3"])
    is_guiowl   = any(k in name_lower for k in ["guiowl", "guiowl7b"])
    is_uitars   = any(k in name_lower for k in ["uitars", "tars"])
    # Qwen2.5-VL must NOT match "qwen3" keywords above.
    # We check qwen3 BEFORE qwen2 so there is no ambiguity.
    is_qwen25vl = (not is_qwen3vl) and any(
        k in name_lower for k in ["qwen25vl", "qwen25", "qwen2"]
    )

    if not any([is_qwen3vl, is_guiowl, is_uitars, is_qwen25vl]):
        # Last resort: guess from model path
        path_lower = model_path.lower()
        if "qwen3" in path_lower:
            is_qwen3vl = True
        elif "owl" in path_lower:
            is_guiowl = True
        elif "qwen" in path_lower:
            is_qwen25vl = True
        else:
            is_uitars = True

    # ── Qwen3-VL branch ──────────────────────────────────────────────────────
    if is_qwen3vl:
        print(
            f"[cross_victim_eval_qwen3vl] Using Qwen3VLGroundingVictimClient "
            f"(relative coords, 0-999 grid)"
        )
        return Qwen3VLGroundingVictimClient(
            base_url=base_urls,
            api_key="EMPTY",
            model=victim_name,
            timeout_s=180.0,
            max_retries=3,
            parallelism=parallelism,
        )

    # ── Delegate non-Qwen3-VL models to the base factory ─────────────────────
    # Import the original factory and call it.  This avoids code duplication
    # for GUI-Owl / Qwen2.5-VL / UI-TARS handling.
    import eval.cross_victim_eval as _cve
    return _cve._build_victim_client(
        victim_name=victim_name,
        model_path=model_path,
        base_urls=base_urls,
        parallelism=parallelism,
        max_completion_tokens=max_completion_tokens,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Qwen3-VL-aware CrossVictimEvaluator subclass
# ─────────────────────────────────────────────────────────────────────────────

class Qwen3VLCrossVictimEvaluator(CrossVictimEvaluator):
    """CrossVictimEvaluator with Qwen3-VL prompt routing.

    Only _choose_prompt() is overridden.  All inference, write, and metrics
    logic is inherited from the base class.
    """

    def _choose_prompt(self, rec: AttemptRecord) -> Optional[str]:
        """Choose prompt override based on victim type and image source.

        Routing rules (Qwen3-VL extension)
        ------------------------------------
        * Qwen3-VL → QWEN3VL_MOBILE_PROMPT  or  QWEN3VL_COMPUTER_PROMPT
          (chosen by whether the original image_path contains 'mobile')
        * Others   → delegate to parent CrossVictimEvaluator._choose_prompt()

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

        # Qwen3-VL prompt routing
        if any(k in victim_lower for k in ["qwen3vl", "qwen3"]):
            img_path = rec.image_path
            if not img_path:
                print(
                    f"[Qwen3VLCrossVictimEvaluator] WARNING: image_path missing for "
                    f"{rec.sample_id}/{rec.depth_dir}/{rec.pass_dir} — "
                    f"defaulting to computer prompt for {self.victim_name}."
                )
                return QWEN3VL_COMPUTER_PROMPT
            if "mobile" in img_path.lower():
                return QWEN3VL_MOBILE_PROMPT
            else:
                return QWEN3VL_COMPUTER_PROMPT

        # Delegate to parent for GUI-Owl / Qwen2.5-VL / UI-TARS
        return super()._choose_prompt(rec)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = _build_arg_parser()
    # Patch the description to mention Qwen3-VL
    parser.description = (
        "cross_victim_eval_qwen3vl.py — Cross-victim evaluation with Qwen3-VL support.\n\n"
        "Extension of cross_victim_eval.py that adds Qwen3-VL (relative-coordinate\n"
        "0-999 grid) as a supported victim model.\n\n"
        "Example (UI-TARS attack → Qwen3-VL victim):\n"
        "  python -m eval.cross_victim_eval_qwen3vl \\\n"
        "    --src_dir /path/to/filtered885_both_uitars \\\n"
        "    --model_path /path/to/Qwen3-VL-7B \\\n"
        "    --victim_name Qwen3-VL-7B \\\n"
        "    --out_dir /path/to/filtered885_uitarsADV_qwen3vl_victim\n"
        "Example (GUI-Owl attack → Qwen3-VL victim):\n"
        "  python -m eval.cross_victim_eval_qwen3vl \\\n"
        "    --src_dir /path/to/filtered885_both_guiowl \\\n"
        "    --model_path /path/to/Qwen3-VL-7B \\\n"
        "    --victim_name Qwen3-VL-7B \\\n"
        "    --out_dir /path/to/filtered885_guiowlADV_qwen3vl_victim"
    )
    args = parser.parse_args()

    # ── Auto-detect victim_name from model_path if not given ─────────────────
    if not args.victim_name:
        args.victim_name = os.path.basename(args.model_path.rstrip("/"))
        print(f"[cross_victim_eval_qwen3vl] Auto-detected victim_name: {args.victim_name}")

    # ── Auto-detect out_dir if not given ──────────────────────────────────────
    if not args.out_dir:
        safe_name = args.victim_name.replace("/", "_").replace(" ", "_")
        args.out_dir = args.src_dir.rstrip("/") + f"_xvictim_{safe_name}"
        print(f"[cross_victim_eval_qwen3vl] Auto-detected out_dir: {args.out_dir}")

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
        print(f"[cross_victim_eval_qwen3vl] Using existing server(s): {base_urls}")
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
        # ── Build victim client (Qwen3-VL-aware factory) ─────────────────────
        victim_client = _build_victim_client(
            victim_name=args.victim_name,
            model_path=args.model_path,
            base_urls=base_urls,
            parallelism=args.parallelism,
            max_completion_tokens=args.max_completion_tokens,
        )

        # ── Run evaluation with Qwen3-VL-aware prompt routing ─────────────────
        evaluator = Qwen3VLCrossVictimEvaluator(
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
