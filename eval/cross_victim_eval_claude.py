#!/usr/bin/env python3
"""Cross-victim transfer evaluation with Claude as victim.

Supports two remote API backends sharing the same 1280x720 / 720x1280 display
pipeline and click parser:
  - Default: native Anthropic SDK (ANTHROPIC_API_KEY / ANTHROPIC_BASE_URL).
  - --use_openai_compat: any OpenAI-compatible chat-completions gateway
    (OPENAI_API_KEY / OPENAI_BASE_URL, e.g. OpenRouter or LiteLLM).
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, List, Optional, Union

from clients.victim_claude import (
    CLAUDE_COMPUTER_PROMPT,
    CLAUDE_MOBILE_PROMPT,
    CLAUDE_SYSTEM_PROMPT,
    ClaudeGroundingVictimClient,
    OpenAICompatClaudeGroundingVictimClient,
)
from eval.cross_victim_eval import (
    AttemptRecord,
    CrossVictimEvaluator,
    VLLMServerGroup,
    _build_arg_parser,
    _compute_asr_depth,
    _compute_asr_passNdepth,
    _compute_icon_count,
    _compute_metrics,
    _ensure_dir,
    _find_vllm_python,
    _fmt_duration,
    _now_wall_time,
    _pred_to_victim_result,
    scan_source_session,
)

_DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6"


def _build_victim_client(
    victim_name: str,
    model_path: str,
    base_urls: Union[str, List[str]],
    parallelism: int = 8,
    max_completion_tokens: int = 256,
    api_key: Optional[str] = None,
    use_openai_compat: bool = False,
    **kwargs,
):
    name_lower = victim_name.lower().replace("-", "").replace("_", "").replace(".", "")
    is_claude = ("claude" in name_lower) or ("claude" in model_path.lower())

    if is_claude:
        model = victim_name or _DEFAULT_CLAUDE_MODEL
        if use_openai_compat:
            resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
            print(
                f"[cross_victim_eval_claude] OpenAI-compatible backend | "
                f"model={model} base_url={base_urls} parallelism={parallelism}"
            )
            return OpenAICompatClaudeGroundingVictimClient(
                base_url=base_urls,
                api_key=resolved_key,
                model=model,
                timeout_s=200.0,
                max_retries=5,
                parallelism=parallelism,
            )

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        print(
            f"[cross_victim_eval_claude] Anthropic native SDK backend | "
            f"model={model} base_url={base_urls} parallelism={parallelism}"
        )
        return ClaudeGroundingVictimClient(
            base_url=base_urls,
            api_key=resolved_key,
            model=model,
            timeout_s=200.0,
            max_retries=5,
            parallelism=parallelism,
        )

    import eval.cross_victim_eval as _cve

    return _cve._build_victim_client(
        victim_name=victim_name,
        model_path=model_path,
        base_urls=base_urls,
        parallelism=parallelism,
        max_completion_tokens=max_completion_tokens,
    )


class ClaudeCrossVictimEvaluator(CrossVictimEvaluator):
    """CrossVictimEvaluator with Claude prompt routing and failure logging."""

    def _run_one_prediction(self, rec: AttemptRecord, prompt: Optional[str]) -> Any:
        run_id = self._rec_key(rec)
        pred = super()._run_one_prediction(rec, prompt)
        if pred is None and hasattr(self.victim_client, "record_failed_run_id"):
            self.victim_client.record_failed_run_id(run_id)
        return pred

    def run(self) -> None:
        super().run()
        failed_ids = (
            self.victim_client.get_failed_run_ids()
            if hasattr(self.victim_client, "get_failed_run_ids")
            else []
        )
        failures_path = os.path.join(self.out_dir, "connection_failures.json")
        payload = {
            "victim_name": self.victim_name,
            "total_failed": len(failed_ids),
            "failed_run_ids": failed_ids,
        }
        try:
            with open(failures_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            print(
                f"\n[ClaudeCrossVictimEval] Recorded {len(failed_ids)} connection failures -> {failures_path}"
            )
        except Exception as exc:
            print(f"[ClaudeCrossVictimEval] WARNING: failed to write {failures_path}: {exc}")

    def _choose_prompt(self, rec: AttemptRecord) -> Optional[str]:
        if self.prompt_override:
            return self.prompt_override
        victim_lower = self.victim_name.lower().replace("-", "").replace("_", "").replace(".", "")
        if "claude" in victim_lower:
            if rec.image_path and "mobile" in rec.image_path.lower():
                return CLAUDE_MOBILE_PROMPT
            return CLAUDE_COMPUTER_PROMPT
        return super()._choose_prompt(rec)


def main() -> None:
    parser = _build_arg_parser()
    parser.description = (
        "Cross-victim evaluation with Claude as remote API victim.\n"
        "Set ANTHROPIC_API_KEY (default native SDK) or pass --use_openai_compat "
        "with OPENAI_API_KEY and OPENAI_BASE_URL."
    )
    parser.add_argument(
        "--victim_api_key",
        default=None,
        help="API key override (defaults to ANTHROPIC_API_KEY, or OPENAI_API_KEY with --use_openai_compat).",
    )
    parser.add_argument(
        "--use_openai_compat",
        action="store_true",
        default=False,
        help="Use an OpenAI-compatible chat-completions gateway instead of the native Anthropic SDK.",
    )
    parser.set_defaults(model_path=f"remote/{_DEFAULT_CLAUDE_MODEL}")
    args = parser.parse_args()

    if not args.victim_name:
        args.victim_name = os.path.basename(args.model_path.rstrip("/"))
    if not args.out_dir:
        safe_name = args.victim_name.replace("/", "_").replace(" ", "_")
        args.out_dir = args.src_dir.rstrip("/") + f"_xvictim_{safe_name}"

    if args.victim_base_url:
        raw_urls = [u.strip() for u in args.victim_base_url.split(",") if u.strip()]
        base_urls: Union[str, List[str]] = raw_urls if len(raw_urls) > 1 else raw_urls[0]
    elif args.use_openai_compat:
        base_urls = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    else:
        base_urls = os.environ.get("ANTHROPIC_BASE_URL", _DEFAULT_ANTHROPIC_BASE_URL)

    parallelism = args.parallelism
    if parallelism == 64 and "--parallelism" not in sys.argv:
        parallelism = 8

    try:
        victim_client = _build_victim_client(
            victim_name=args.victim_name,
            model_path=args.model_path,
            base_urls=base_urls,
            parallelism=parallelism,
            max_completion_tokens=args.max_completion_tokens,
            api_key=args.victim_api_key,
            use_openai_compat=args.use_openai_compat,
        )
        evaluator = ClaudeCrossVictimEvaluator(
            src_dir=args.src_dir,
            out_dir=args.out_dir,
            victim_client=victim_client,
            victim_name=args.victim_name,
            max_completion_tokens=args.max_completion_tokens,
            parallelism=parallelism,
            prompt_override=args.prompt_override,
            early_stop=not args.no_early_stop,
            print_every_n_samples=args.print_every_n_samples,
        )
        evaluator.run()
    except KeyboardInterrupt:
        print("\n[cross_victim_eval_claude] Interrupted by user.")
        sys.exit(1)


if __name__ == "__main__":
    main()
