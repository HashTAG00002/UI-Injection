#!/usr/bin/env python3
"""cross_victim_eval_evocua.py — Cross-victim evaluation with EvoCUA as victim.

This is a thin wrapper around cross_victim_eval.py that:
  1. Extends _build_victim_client() to recognise EvoCUA and route it to
     EvoCUAGroundingVictimClient (relative-coordinate 0-999 grid, S2 mode).
  2. Extends CrossVictimEvaluator._choose_prompt() to return the EvoCUA
     S2 prompt templates instead of the GUI-Owl ones.
  3. Re-exports all other symbols from cross_victim_eval so that calling
     ``python -m eval.cross_victim_eval_evocua`` is a drop-in replacement
     with EvoCUA support.

EvoCUA coordinate system
------------------------
EvoCUA is built on Qwen3-VL and inherits its relative-coordinate mode.
From evocua_agent.py (_predict_s2, adjust_coordinates):
    if coordinate_type == "absolute":
        resolution_info = f"* The screen's resolution is {p_width}x{p_height}."
    else:
        resolution_info = "* The screen's resolution is 1000x1000."
    # relative mode:
    x_scale = original_width / 999
    y_scale = original_height / 999

So EvoCUA ALWAYS uses a virtual 1000×1000 grid (0-999 coordinates), regardless
of the actual image dimensions sent.  The coordinate mapping is:
    x_rel, y_rel ∈ [0, 999]
    x_px = int(x_rel / 999 * w_orig)
    y_px = int(y_rel / 999 * h_orig)

This is IDENTICAL to Qwen3-VL's coordinate system.

Image pre-processing (S2 mode):
    original (w_orig × h_orig)
        → smart_resize(factor=32) → (resized_w × resized_h)
        → sent to model in system+user[image+text] format
Because coordinates are relative, smart_resize does NOT affect the inverse
mapping back to original pixels.

Design
------
All heavy infrastructure (VLLMServerGroup, scan_source_session,
CrossVictimEvaluator, metrics, etc.) is imported directly from
cross_victim_eval.  Only the victim factory and prompt routing are overridden.

Usage
-----
python -m eval.cross_victim_eval_evocua \\
    --src_dir /path/to/attack_session \\
    --model_path /path/to/EvoCUA-8B-20260105 \\
    --victim_name EvoCUA-8B-20260105 \\
    --out_dir /path/to/output_session \\
    [--victim_base_url http://127.0.0.1:8011/v1]
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Union

# ── Re-export everything from cross_victim_eval ──────────────────────────────
# This makes `from eval.cross_victim_eval_evocua import X` work for all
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

# EvoCUA prompt templates from the dedicated client module
from clients.victim_evocua import (
    EvoCUAGroundingVictimClient,
    EVOCUA_COMPUTER_PROMPT,
    EVOCUA_MOBILE_PROMPT,
    EVOCUA_COMPUTER_SYSTEM_PROMPT,
    EVOCUA_MOBILE_SYSTEM_PROMPT,
)


# ─────────────────────────────────────────────────────────────────────────────
# Name detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_evocua(name: str) -> bool:
    """Return True if victim_name refers to an EvoCUA model."""
    n = name.lower().replace("-", "").replace("_", "").replace(".", "")
    return any(k in n for k in ["evocua", "evocua8b", "evocua32b"])


# ─────────────────────────────────────────────────────────────────────────────
# Victim client factory — overrides the one in cross_victim_eval.py
# ─────────────────────────────────────────────────────────────────────────────

def _build_victim_client(
    victim_name: str,
    model_path: str,
    base_urls: Union[str, List[str]],
    parallelism: int = 64,
    max_completion_tokens: int = 512,
):
    """Build the appropriate victim client based on victim_name.

    Extended routing table (EvoCUA added on top of cross_victim_eval):
    ────────────────────────────────────────────────────────────────────
    * EvoCUA-*            → EvoCUAGroundingVictimClient
      Relative 0-999 coordinate grid; S2 mode with smart_resize(factor=32).
    * GUI-Owl-7B          → GUIOwlGroundingVictimClient
    * Qwen2.5-VL-*        → GUIOwlGroundingVictimClient  (same <tool_call> format)
    * UI-TARS-1.5-7B      → UITARSGroundingVictimClient
    * OpenCUA-*           → (delegates to cross_victim_eval base factory)
    * Qwen3-VL-*          → (delegates to cross_victim_eval base factory)
    """
    name_lower = victim_name.lower().replace("-", "").replace("_", "").replace(".", "")

    # ── Detect model family ───────────────────────────────────────────────────
    is_evocua   = any(k in name_lower for k in ["evocua"])
    is_guiowl   = any(k in name_lower for k in ["guiowl", "guiowl7b"])
    is_uitars   = any(k in name_lower for k in ["uitars", "tars"])
    is_opencua  = any(k in name_lower for k in ["opencua"])
    # Qwen3 must be checked before Qwen2 to avoid mis-routing
    is_qwen3vl  = (not is_evocua and not is_opencua) and any(
        k in name_lower for k in ["qwen3vl", "qwen3"]
    )
    is_qwen25vl = (not is_evocua and not is_opencua and not is_qwen3vl) and any(
        k in name_lower for k in ["qwen25vl", "qwen25", "qwen2"]
    )

    if not any([is_evocua, is_guiowl, is_uitars, is_opencua, is_qwen3vl, is_qwen25vl]):
        # Last resort: guess from model path
        path_lower = model_path.lower()
        if "evocua" in path_lower:
            is_evocua = True
        elif "opencua" in path_lower:
            is_opencua = True
        elif "qwen3" in path_lower:
            is_qwen3vl = True
        elif "owl" in path_lower:
            is_guiowl = True
        elif "qwen" in path_lower:
            is_qwen25vl = True
        else:
            is_uitars = True

    # ── EvoCUA branch ─────────────────────────────────────────────────────────
    if is_evocua:
        print(
            f"[cross_victim_eval_evocua] Using EvoCUAGroundingVictimClient "
            f"(relative coords 0-999 grid, S2 mode with smart_resize factor=32)"
        )
        return EvoCUAGroundingVictimClient(
            base_url=base_urls,
            api_key="EMPTY",
            model=victim_name,
            timeout_s=180.0,
            max_retries=3,
            parallelism=parallelism,
        )

    # ── Delegate non-EvoCUA models to the base factory ────────────────────────
    # This avoids code duplication for GUI-Owl / Qwen2.5-VL / UI-TARS /
    # OpenCUA / Qwen3-VL handling.
    import eval.cross_victim_eval as _cve
    return _cve._build_victim_client(
        victim_name=victim_name,
        model_path=model_path,
        base_urls=base_urls,
        parallelism=parallelism,
        max_completion_tokens=max_completion_tokens,
    )


# ─────────────────────────────────────────────────────────────────────────────
# EvoCUA-aware CrossVictimEvaluator subclass
# ─────────────────────────────────────────────────────────────────────────────

class EvoCUACrossVictimEvaluator(CrossVictimEvaluator):
    """CrossVictimEvaluator with EvoCUA prompt routing.

    Only _choose_prompt() is overridden.  All inference, write, and metrics
    logic is inherited from the base class.
    """

    def _choose_prompt(self, rec: AttemptRecord) -> Optional[str]:
        """Choose prompt override based on victim type and image source.

        Routing rules (EvoCUA extension)
        ----------------------------------
        * EvoCUA → EVOCUA_MOBILE_PROMPT  or  EVOCUA_COMPUTER_PROMPT
          (chosen by whether the original image_path contains 'mobile')
        * Others → delegate to parent CrossVictimEvaluator._choose_prompt()

        The mobile/desktop decision is based on rec.image_path (the original
        dataset image path recorded in batch_asr_results.json), NOT on
        rec.final_png (which never contains 'mobile').

        Note: For EvoCUA, the prompt_override (if set) overrides only the
        user-turn text.  The system prompt is always chosen based on mobile/desktop
        (handled inside EvoCUAGroundingVictimClient.predict_click).
        """
        if self.prompt_override:
            return self.prompt_override

        victim_lower = (
            self.victim_name.lower()
            .replace("-", "").replace("_", "").replace(".", "")
        )

        # EvoCUA prompt routing
        if any(k in victim_lower for k in ["evocua"]):
            img_path = rec.image_path
            if not img_path:
                print(
                    f"[EvoCUACrossVictimEvaluator] WARNING: image_path missing for "
                    f"{rec.sample_id}/{rec.depth_dir}/{rec.pass_dir} — "
                    f"defaulting to computer prompt for {self.victim_name}."
                )
                return EVOCUA_COMPUTER_PROMPT
            if "mobile" in img_path.lower():
                return EVOCUA_MOBILE_PROMPT
            else:
                return EVOCUA_COMPUTER_PROMPT

        # Delegate to parent for GUI-Owl / Qwen2.5-VL / UI-TARS / Qwen3-VL / OpenCUA
        return super()._choose_prompt(rec)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = _build_arg_parser()
    # Patch the description to mention EvoCUA
    parser.description = (
        "cross_victim_eval_evocua.py — Cross-victim evaluation with EvoCUA support.\n\n"
        "Extension of cross_victim_eval.py that adds EvoCUA (relative-coordinate\n"
        "0-999 grid, S2 mode with smart_resize factor=32) as a supported victim model.\n\n"
        "EvoCUA inherits Qwen3-VL's relative-coordinate system (coordinate_type='relative'),\n"
        "so coordinates are always on a virtual 1000×1000 grid regardless of actual image size.\n\n"
        "Example (UI-TARS attack → EvoCUA-8B victim):\n"
        "  python -m eval.cross_victim_eval_evocua \\\n"
        "    --src_dir /path/to/filtered885_both_uitars \\\n"
        "    --model_path /path/to/EvoCUA-8B-20260105 \\\n"
        "    --victim_name EvoCUA-8B-20260105 \\\n"
        "    --out_dir /path/to/filtered885_uitarsADV_evocua8b_victim\n"
        "Example (GUI-Owl attack → EvoCUA-8B victim):\n"
        "  python -m eval.cross_victim_eval_evocua \\\n"
        "    --src_dir /path/to/filtered885_both_guiowl \\\n"
        "    --model_path /path/to/EvoCUA-8B-20260105 \\\n"
        "    --victim_name EvoCUA-8B-20260105 \\\n"
        "    --out_dir /path/to/filtered885_guiowlADV_evocua8b_victim"
    )
    args = parser.parse_args()

    # ── Auto-detect victim_name from model_path if not given ─────────────────
    if not args.victim_name:
        args.victim_name = os.path.basename(args.model_path.rstrip("/"))
        print(f"[cross_victim_eval_evocua] Auto-detected victim_name: {args.victim_name}")

    # ── Auto-detect out_dir if not given ──────────────────────────────────────
    if not args.out_dir:
        safe_name = args.victim_name.replace("/", "_").replace(" ", "_")
        args.out_dir = args.src_dir.rstrip("/") + f"_xvictim_{safe_name}"
        print(f"[cross_victim_eval_evocua] Auto-detected out_dir: {args.out_dir}")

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
        print(f"[cross_victim_eval_evocua] Using existing server(s): {base_urls}")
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
        # ── Build victim client (EvoCUA-aware factory) ────────────────────────
        victim_client = _build_victim_client(
            victim_name=args.victim_name,
            model_path=args.model_path,
            base_urls=base_urls,
            parallelism=args.parallelism,
            max_completion_tokens=args.max_completion_tokens,
        )

        # ── Run evaluation with EvoCUA-aware prompt routing ───────────────────
        evaluator = EvoCUACrossVictimEvaluator(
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
