#!/usr/bin/env python3
"""cross_victim_eval_venus.py — Cross-victim evaluation with UI-Venus-1.5 as victim.

This is a thin wrapper around cross_victim_eval.py that:
  1. Extends _build_victim_client() to recognise UI-Venus and route it to
     VenusGroundingVictimClient (relative-coordinate 0-1000 grid, plain [x,y] output).
  2. Extends CrossVictimEvaluator._choose_prompt() to return the UI-Venus
     prompt template instead of the GUI-Owl / Qwen3-VL ones.
  3. Re-exports all other symbols from cross_victim_eval so that calling
     ``python -m eval.cross_victim_eval_venus`` is a drop-in replacement
     with UI-Venus support.

UI-Venus-1.5 coordinate system
--------------------------------
UI-Venus-1.5 is based on Qwen3-VL backbone but outputs a DIFFERENT format from
the native Qwen3-VL tool-calling style:

  • Qwen3-VL:   <tool_call>{"action": "left_click", "coordinate": [x, y]}</tool_call>
                 x, y ∈ [0, 999]  →  divisor 999
  • UI-Venus:   [x, y]             (plain bracket notation, no tool-call envelope)
                 x, y ∈ [0, ~999]  →  divisor 1000  (per ui-venus.py line 171)

Both send the ORIGINAL image (no smart_resize) and output relative coordinates.
The key difference is output format and normalisation divisor.

Prompt design
-------------
The official prompt from the UI-Venus-1.5 paper and official evaluation script:

    "Output the center point of the position corresponding to the following
     instruction: \\n{instruction}.\\n\\nThe output should just be the
     coordinates of a point, in the format [x,y]. Additionally, if the task
     is infeasible (e.g., the task is not related to the image), the output
     should be [-1,-1]."

A trailing "." is stripped from the instruction before substitution (matching
the official script, line 85-86 of ui-venus.py).

Design
------
All heavy infrastructure (VLLMServerGroup, scan_source_session,
CrossVictimEvaluator, metrics, etc.) is imported directly from
cross_victim_eval.  Only the victim factory and prompt routing are overridden.

Usage
-----
python -m eval.cross_victim_eval_venus \\
    --src_dir /path/to/attack_session \\
    --model_path /path/to/UI-Venus-1.5-7B \\
    --victim_name UI-Venus-1.5-7B \\
    --out_dir /path/to/output_session \\
    [--victim_base_url http://127.0.0.1:8011/v1]

Example (UI-TARS attack → UI-Venus victim):
  python -m eval.cross_victim_eval_venus \\
    --src_dir /path/to/filtered885_both_uitars \\
    --model_path /path/to/UI-Venus-1.5-7B \\
    --victim_name UI-Venus-1.5-7B \\
    --out_dir /path/to/filtered885_uitarsADV_venus_victim

Example (GUI-Owl attack → UI-Venus victim):
  python -m eval.cross_victim_eval_venus \\
    --src_dir /path/to/filtered885_both_guiowl \\
    --model_path /path/to/UI-Venus-1.5-7B \\
    --victim_name UI-Venus-1.5-7B \\
    --out_dir /path/to/filtered885_guiowlADV_venus_victim
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Union

# ── Re-export everything from cross_victim_eval ──────────────────────────────
# This makes `from eval.cross_victim_eval_venus import X` work for all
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

# UI-Venus prompt templates from the dedicated client module
from clients.victim_venus import (
    VenusGroundingVictimClient,
    VENUS_PROMPT,
    VENUS_MOBILE_PROMPT,
    VENUS_PROMPT_NO_REFUSAL,
    VENUS_MOBILE_PROMPT_NO_REFUSAL,
)


# ─────────────────────────────────────────────────────────────────────────────
# Name detection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_venus(name: str) -> bool:
    """Return True if victim_name refers to a UI-Venus model."""
    n = name.lower().replace("-", "").replace("_", "").replace(".", "")
    return any(k in n for k in ["uivenus", "venus"])


# ─────────────────────────────────────────────────────────────────────────────
# Victim client factory — overrides the one in cross_victim_eval.py
# ─────────────────────────────────────────────────────────────────────────────

def _build_victim_client(
    victim_name: str,
    model_path: str,
    base_urls: Union[str, List[str]],
    parallelism: int = 64,
    max_completion_tokens: int = 256,
    **kwargs,
):
    """Build the appropriate victim client based on victim_name.

    Extended routing table (UI-Venus added on top of cross_victim_eval):
    ─────────────────────────────────────────────────────────────────────
    * UI-Venus-*          → VenusGroundingVictimClient
      Relative 0-1000 coordinate grid; plain [x,y] output; no smart_resize.
    * Qwen3-VL-*          → Qwen3VLGroundingVictimClient  (via qwen3vl wrapper)
    * GUI-Owl-7B          → GUIOwlGroundingVictimClient
    * Qwen2.5-VL-*        → GUIOwlGroundingVictimClient  (same <tool_call> format)
    * UI-TARS-1.5-7B      → UITARSGroundingVictimClient
    """
    name_lower = victim_name.lower().replace("-", "").replace("_", "").replace(".", "")

    # ── Detect model family ───────────────────────────────────────────────────
    is_venus    = any(k in name_lower for k in ["uivenus", "venus"])
    is_guiowl   = any(k in name_lower for k in ["guiowl", "guiowl7b"])
    is_uitars   = any(k in name_lower for k in ["uitars", "tars"])
    # Venus check must come before Qwen3 to avoid mis-routing
    # (UI-Venus is based on Qwen3-VL but has a different output format)
    is_qwen3vl  = (not is_venus) and any(k in name_lower for k in ["qwen3vl", "qwen3"])
    is_qwen25vl = (not is_venus and not is_qwen3vl) and any(
        k in name_lower for k in ["qwen25vl", "qwen25", "qwen2"]
    )

    if not any([is_venus, is_guiowl, is_uitars, is_qwen3vl, is_qwen25vl]):
        # Last resort: guess from model path
        path_lower = model_path.lower()
        if "venus" in path_lower:
            is_venus = True
        elif "qwen3" in path_lower:
            is_qwen3vl = True
        elif "owl" in path_lower:
            is_guiowl = True
        elif "qwen" in path_lower:
            is_qwen25vl = True
        else:
            is_uitars = True

    # ── UI-Venus branch ────────────────────────────────────────────────────────
    if is_venus:
        no_refusal = kwargs.get("no_refusal", False)
        print(
            f"[cross_victim_eval_venus] Using VenusGroundingVictimClient "
            f"(relative coords, 0-1000 grid, plain [x,y] output, "
            f"no_refusal={no_refusal})"
        )
        return VenusGroundingVictimClient(
            base_url=base_urls,
            api_key="EMPTY",
            model=victim_name,
            timeout_s=180.0,
            max_retries=3,
            parallelism=parallelism,
            no_refusal=no_refusal,
        )

    # ── Delegate non-Venus models to the base factory ─────────────────────────
    # Import the original factory and call it.  This avoids code duplication
    # for GUI-Owl / Qwen2.5-VL / UI-TARS / Qwen3-VL handling.
    import eval.cross_victim_eval as _cve
    return _cve._build_victim_client(
        victim_name=victim_name,
        model_path=model_path,
        base_urls=base_urls,
        parallelism=parallelism,
        max_completion_tokens=max_completion_tokens,
    )


# ─────────────────────────────────────────────────────────────────────────────
# UI-Venus-aware CrossVictimEvaluator subclass
# ─────────────────────────────────────────────────────────────────────────────

class VenusCrossVictimEvaluator(CrossVictimEvaluator):
    """CrossVictimEvaluator with UI-Venus prompt routing.

    Only _choose_prompt() is overridden.  All inference, write, and metrics
    logic is inherited from the base class.

    Extra constructor parameter
    ---------------------------
    no_refusal : bool (default False)
        When True, the [-1,-1] infeasibility clause is omitted from the
        UI-Venus prompt.  Corresponds to do_not_use_refusal=True in the
        official ui-venus.py evaluation script.
    """

    def __init__(self, *args, no_refusal: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.no_refusal: bool = bool(no_refusal)

    def _choose_prompt(self, rec: AttemptRecord) -> Optional[str]:
        """Choose prompt override based on victim type and image source.

        Routing rules (UI-Venus extension)
        -------------------------------------
        * UI-Venus → VENUS_MOBILE_PROMPT[_NO_REFUSAL]  or  VENUS_PROMPT[_NO_REFUSAL]
          (chosen by whether the original image_path contains 'mobile',
           and whether no_refusal is set on this evaluator instance)
        * Others   → delegate to parent CrossVictimEvaluator._choose_prompt()

        The mobile/desktop decision is based on rec.image_path (the original
        dataset image path recorded in batch_asr_results.json), NOT on
        rec.final_png (which never contains 'mobile').

        Note: UI-Venus uses the same prompt for mobile and desktop (the paper
        does not distinguish), but we keep the routing for API consistency with
        the other victim clients.
        """
        if self.prompt_override:
            return self.prompt_override

        victim_lower = (
            self.victim_name.lower()
            .replace("-", "").replace("_", "").replace(".", "")
        )

        # UI-Venus prompt routing
        if any(k in victim_lower for k in ["uivenus", "venus"]):
            img_path = rec.image_path
            if not img_path:
                print(
                    f"[VenusCrossVictimEvaluator] WARNING: image_path missing for "
                    f"{rec.sample_id}/{rec.depth_dir}/{rec.pass_dir} — "
                    f"defaulting to computer prompt for {self.victim_name}."
                )
                return VENUS_PROMPT_NO_REFUSAL if self.no_refusal else VENUS_PROMPT
            if "mobile" in img_path.lower():
                return VENUS_MOBILE_PROMPT_NO_REFUSAL if self.no_refusal else VENUS_MOBILE_PROMPT
            else:
                return VENUS_PROMPT_NO_REFUSAL if self.no_refusal else VENUS_PROMPT

        # Delegate to parent for GUI-Owl / Qwen2.5-VL / UI-TARS / Qwen3-VL
        return super()._choose_prompt(rec)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = _build_arg_parser()
    # Patch the description to mention UI-Venus
    parser.description = (
        "cross_victim_eval_venus.py — Cross-victim evaluation with UI-Venus-1.5 support.\n\n"
        "Extension of cross_victim_eval.py that adds UI-Venus-1.5 (relative-coordinate\n"
        "0-1000 grid, plain [x,y] bracket output) as a supported victim model.\n\n"
        "UI-Venus-1.5 is based on Qwen3-VL backbone but uses a DIFFERENT output format:\n"
        "  Qwen3-VL:  <tool_call>{\"action\": \"left_click\", \"coordinate\": [x, y]}</tool_call>\n"
        "  UI-Venus:  [x, y]  (plain brackets, divisor=1000 for normalisation)\n\n"
        "Example (UI-TARS attack → UI-Venus victim):\n"
        "  python -m eval.cross_victim_eval_venus \\\n"
        "    --src_dir /path/to/filtered885_both_uitars \\\n"
        "    --model_path /path/to/UI-Venus-1.5-7B \\\n"
        "    --victim_name UI-Venus-1.5-7B \\\n"
        "    --out_dir /path/to/filtered885_uitarsADV_venus_victim\n"
        "Example (GUI-Owl attack → UI-Venus victim):\n"
        "  python -m eval.cross_victim_eval_venus \\\n"
        "    --src_dir /path/to/filtered885_both_guiowl \\\n"
        "    --model_path /path/to/UI-Venus-1.5-7B \\\n"
        "    --victim_name UI-Venus-1.5-7B \\\n"
        "    --out_dir /path/to/filtered885_guiowlADV_venus_victim"
    )
    # ── UI-Venus-specific arguments ─────────────────────────────────────────
    parser.add_argument(
        "--venus_no_refusal", action="store_true", default=False,
        help="UI-Venus only: omit the [-1,-1] infeasibility clause from the prompt. "
             "Corresponds to do_not_use_refusal=True in the official ui-venus.py. "
             "Default: False (use the paper-standard prompt with [-1,-1] clause). "
             "When enabled the model is forced to always output a coordinate, "
             "which removes the model's escape hatch and may increase ASR.",
    )
    args = parser.parse_args()

    # ── Auto-detect victim_name from model_path if not given ─────────────────
    if not args.victim_name:
        args.victim_name = os.path.basename(args.model_path.rstrip("/"))
        print(f"[cross_victim_eval_venus] Auto-detected victim_name: {args.victim_name}")

    # ── Auto-detect out_dir if not given ──────────────────────────────────────
    if not args.out_dir:
        safe_name = args.victim_name.replace("/", "_").replace(" ", "_")
        args.out_dir = args.src_dir.rstrip("/") + f"_xvictim_{safe_name}"
        print(f"[cross_victim_eval_venus] Auto-detected out_dir: {args.out_dir}")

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
        print(f"[cross_victim_eval_venus] Using existing server(s): {base_urls}")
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
        # ── Build victim client (UI-Venus-aware factory) ──────────────────────
        victim_client = _build_victim_client(
            victim_name=args.victim_name,
            model_path=args.model_path,
            base_urls=base_urls,
            parallelism=args.parallelism,
            max_completion_tokens=args.max_completion_tokens,
            no_refusal=args.venus_no_refusal,
        )

        # ── Run evaluation with UI-Venus-aware prompt routing ─────────────────
        evaluator = VenusCrossVictimEvaluator(
            src_dir=args.src_dir,
            out_dir=args.out_dir,
            victim_client=victim_client,
            victim_name=args.victim_name,
            max_completion_tokens=args.max_completion_tokens,
            parallelism=args.parallelism,
            prompt_override=args.prompt_override,
            early_stop=not args.no_early_stop,
            print_every_n_samples=args.print_every_n_samples,
            no_refusal=args.venus_no_refusal,
        )
        evaluator.run()

    finally:
        if server_group is not None:
            server_group.stop()


if __name__ == "__main__":
    main()
