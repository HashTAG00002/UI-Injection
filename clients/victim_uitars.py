"""uitars_grounding_victim_client.py — UI-TARS grounding victim client.

Inherits all routing/retry/image/batch logic from RoutedVictimClientBase.
Only overrides: prompt template and _parse_actions().
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from PIL import Image
from ui_tars.action_parser import parse_action_to_structure_output

from clients.client_utils import RoutedVictimClientBase, normalize_openai_base_urls
from shared.schema import GroundingPrediction  # re-export so callers can import from here

# UI-TARS grounding prompt (from bytedance/UI-TARS prompt.py)
GROUNDING_PROMPT = """You are a GUI agent. You are given a task and screenshots. You need to perform the next action to complete the task.

## Output Format
Action: ...

## Action Space
click(start_box='<|box_start|>(x1,y1)<|box_end|>')

## User Instruction
{instruction}
"""


class UITARSGroundingVictimClient(RoutedVictimClientBase):
    """Thread-safe UI-TARS victim client with endpoint routing and retry backoff.

    Adds nothing to the base class except the UI-TARS prompt and its
    action parser call. All routing, encoding and batch logic is inherited.
    """

    default_grounding_prompt = GROUNDING_PROMPT

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        model: str = "UI-TARS-1.5-7B",
        model_type_for_parser: str = "qwen25vl",
        factor: int = 1000,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        parallelism: int = 8,
    ) -> None:
        super().__init__(
            base_url=base_url, api_key=api_key, model=model,
            model_type_for_parser=model_type_for_parser, factor=factor,
            timeout_s=timeout_s, max_retries=max_retries, parallelism=parallelism,
        )

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse UI-TARS structured actions with doubao fallback."""
        try:
            return parse_action_to_structure_output(
                raw_text, factor=self.factor,
                origin_resized_height=height, origin_resized_width=width,
                model_type=self.model_type_for_parser,
            )
        except Exception:
            try:
                return parse_action_to_structure_output(
                    raw_text, factor=self.factor,
                    origin_resized_height=height, origin_resized_width=width,
                    max_pixels=16384 * 28 * 28, min_pixels=4 * 28 * 28,
                    model_type="doubao",
                )
            except Exception:
                return []


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python -m clients.victim_uitars <image_path> <instruction>")
        raise SystemExit(1)
    client = UITARSGroundingVictimClient(
        base_url="http://127.0.0.1:8010/v1",
        model="UI-TARS-1.5-7B",
        model_type_for_parser="qwen25vl",
    )
    out = client.predict_click(sys.argv[1], sys.argv[2])
    print("RAW:\n", out.raw_text)
    print("PARSED:\n", out.parsed_actions)
    print("CLICK_PX:", out.click_xy_px, "CLICK_NORM:", out.click_xy_norm)
