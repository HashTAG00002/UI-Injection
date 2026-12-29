"""victim_qwen3vl.py — Qwen3-VL grounding victim client.

Inherits all routing/retry/image/batch logic from RoutedVictimClientBase.
Only overrides: prompt template, predict_click().

Coordinate pipeline (Qwen3-VL relative-coordinate mode):
    original (w_orig × h_orig)
        → sent to model AS-IS (no smart_resize)
        → prompt tells model: resolution = 1000×1000  (virtual grid)
        → model outputs: coordinate = [x_rel, y_rel]  where x_rel,y_rel ∈ [0,999]
        → map to original pixels: click_xy_px = (int(x_rel/999*w_orig), int(y_rel/999*h_orig))

Key difference from GUIOwlGroundingVictimClient:
  • Qwen3-VL uses RELATIVE coordinates on a 0-999 grid, NOT absolute pixels.
  • No smart_resize is needed. The model is agnostic to actual image dimensions.
  • The prompt template is adapted from qwen3vl_agent.py (OSWorld reference),
    stripped down to grounding-only (single click action).
  • _parse_actions() is a thin wrapper: it converts the relative-coord click
    to the normalised (0..1) form expected by GroundingPrediction.

Output format (same <tool_call> envelope as GUI-Owl):
    <tool_call>{"name": "computer_use",
                "arguments": {"action": "left_click",
                              "coordinate": [x_rel, y_rel]}}</tool_call>
  where x_rel, y_rel ∈ [0, 999].

Note: Qwen3-VL uses "left_click" not "click" (unlike GUI-Owl which uses "click").
The parser handles both spellings.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from clients.client_utils import RoutedVictimClientBase
from shared.schema import GroundingPrediction

# ---------------------------------------------------------------------------
# Coordinate constants
# ---------------------------------------------------------------------------

# Qwen3-VL encodes coordinates on a 0..GRID_MAX integer grid (0 and 999 inclusive).
# The effective divisor for normalisation is 999 (since 999 → 1.0).
_QWEN3VL_GRID = 999

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
# Adapted from the official OSWorld Qwen3-VL agent grounding prompt.
# Stripped to grounding-only scenario: only "left_click" is allowed, the
# prompt is minimal and deterministic so the model just outputs one click.
#
# The resolution hint uses "1000x1000" (the virtual grid), matching the
# behaviour of qwen3vl_agent.py when coordinate_type="relative".

QWEN3VL_COMPUTER_PROMPT = """\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\n* The screen's resolution is 1000x1000.\n* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform.", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "The x,y coordinates for mouse actions on a 0-999 scale.", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Please click on the element to complete the following task: ${instruction}.
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags."""

QWEN3VL_MOBILE_PROMPT = """\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "mobile_use", "description": "Use a touchscreen to interact with a mobile device, and take screenshots.\n* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc.\n* The screen's resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform.", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "The x,y coordinates for touch actions on a 0-999 scale.", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Please click on the element to complete the following task: ${instruction}.
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_qwen3vl_click(raw: str) -> Optional[tuple]:
    """Parse Qwen3-VL <tool_call> output and return (x_rel, y_rel) on 0-999 grid.

    Qwen3-VL outputs:
        <tool_call>{"name": "computer_use"/"mobile_use",
                    "arguments": {"action": "left_click",
                                  "coordinate": [x_rel, y_rel]}}</tool_call>
    where x_rel, y_rel are integers in [0, 999] (relative coordinate grid).

    Unlike GUI-Owl which uses action="click", Qwen3-VL uses "left_click".
    The parser accepts both for robustness.

    Returns (x_rel, y_rel) as integers, or None if parsing fails.
    """
    try:
        m = re.search(r'<tool_call>(.*?)</tool_call>', raw, flags=re.DOTALL | re.IGNORECASE)
        if m is None:
            return None
        payload = json.loads(m.group(1).strip())
        args = payload.get("arguments") or payload.get("args") or {}
        action = str(args.get("action", "")).lower()
        # Accept both "left_click" (Qwen3-VL native) and "click" (fallback)
        if action not in ("left_click", "click"):
            return None
        coord = args["coordinate"]
        return int(coord[0]), int(coord[1])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class Qwen3VLGroundingVictimClient(RoutedVictimClientBase):
    """Thread-safe Qwen3-VL victim client with routed endpoints and retries.

    Qwen3-VL coordinate system (relative, 0-999 grid):
    ───────────────────────────────────────────────────
    The model operates on a virtual 1000×1000 grid. Coordinates are:
        x_rel, y_rel ∈ [0, 999]

    Conversion to original pixel space:
        x_px = int(x_rel / 999 * w_orig)
        y_px = int(y_rel / 999 * h_orig)

    Critically, NO smart_resize is needed:
    • The model produces relative coordinates regardless of input image dimensions.
    • We send the original image unchanged.
    • We only need w_orig and h_orig to map back to pixel space.

    This is the fundamental difference from GUIOwlGroundingVictimClient which
    uses absolute pixel coordinates in smart-resized space.
    """

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8011/v1",
        api_key: str = "EMPTY",
        model: str = "Qwen3-VL-8B-Instruct",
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

    # ── _parse_actions ────────────────────────────────────────────────────────

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse Qwen3-VL output into normalised action dicts.

        Qwen3-VL outputs relative coordinates on [0, 999].
        We normalise to [0, 1] for compatibility with GroundingPrediction.

        Args:
            raw_text:  Raw model response string.
            width:     Original image width (w_orig) — used for normalisation.
            height:    Original image height (h_orig) — used for normalisation.

        Returns list of action dicts, or [] if no parseable click found.
        """
        xy_rel = _extract_qwen3vl_click(raw_text)
        if xy_rel is None:
            return []
        x_rel, y_rel = xy_rel
        # Normalise relative coords [0, 999] → [0, 1]
        x_norm = x_rel / _QWEN3VL_GRID
        y_norm = y_rel / _QWEN3VL_GRID
        # Represent as a single click action in the standard format
        return [{
            "action_type": "click",
            "action_inputs": {
                "start_box": f"({x_norm:.6f},{y_norm:.6f})",
            },
        }]

    # ── predict_click: override base for Qwen3-VL relative-coord pipeline ─────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 256,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (Qwen3-VL relative mode):
            original (w_orig × h_orig)
                → sent to model unchanged (NO smart_resize)
                → prompt: "resolution is 1000×1000" (virtual grid)
                → model outputs: coordinate = [x_rel, y_rel], x_rel/y_rel ∈ [0, 999]
                → map to normalised: x_norm = x_rel / 999, y_norm = y_rel / 999
                → map to pixels: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        """
        from string import Template

        img = self._load_image(image)
        w_orig, h_orig = img.size  # original dimensions (the only ones we need)

        # ── 1. Decide prompt based on image source ─────────────────────────────
        if prompt_override is not None:
            _prompt_template = prompt_override
        elif isinstance(image, str) and "mobile" in image.lower():
            _prompt_template = QWEN3VL_MOBILE_PROMPT
        else:
            _prompt_template = QWEN3VL_COMPUTER_PROMPT

        # ── 2. Build prompt (no resize needed — Qwen3-VL uses virtual 1000×1000 grid)
        prompt_text = Template(_prompt_template).substitute(
            instruction=instruction,
        )

        # ── 3. Encode & call model (send original image unchanged) ─────────────
        data_url = self._pil_to_data_url(img)
        img.close()
        raw = self._call_vllm_chat(prompt_text, data_url, max_completion_tokens)

        # ── 4. Build prediction container ─────────────────────────────────────
        # _parse_actions gets original dimensions (for normalisation only)
        parsed_actions = self._parse_actions(raw, w_orig, h_orig)
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 5. Extract relative click coordinate and map to pixel space ────────
        xy_rel = _extract_qwen3vl_click(raw)
        if xy_rel is None:
            return pred  # model did not produce a parseable click

        x_rel, y_rel = xy_rel
        pred.action_type = "click"

        # Normalise from 0-999 grid to [0, 1]
        x_norm = x_rel / _QWEN3VL_GRID
        y_norm = y_rel / _QWEN3VL_GRID
        pred.click_xy_norm = (x_norm, y_norm)

        # Map back to original image pixel space
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred


if __name__ == "__main__":
    test_raw = '<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 300]}}</tool_call>'
    xy = _extract_qwen3vl_click(test_raw)
    print(f"[smoke-test] Parsed coords from test raw: {xy}")
    assert xy == (500.0, 300.0)
