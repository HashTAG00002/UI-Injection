"""victim_evocua.py — EvoCUA grounding victim client.

Inherits all routing/retry/image/batch logic from RoutedVictimClientBase.
Only overrides: prompt template, predict_click().

Coordinate pipeline (EvoCUA S2 relative-coordinate mode):
    original (w_orig × h_orig)
        → smart_resize(factor=32) → (resized_w × resized_h)  [S2 mode]
        → image sent resized to model
        → prompt tells model: resolution = 1000×1000  (virtual grid)
        → model outputs: coordinate = [x_rel, y_rel]  where x_rel,y_rel ∈ [0,999]
        → map to original pixels:
            x_px = int(x_rel / 999 * w_orig)
            y_px = int(y_rel / 999 * h_orig)

Why relative coords despite smart_resize?
──────────────────────────────────────────
EvoCUA is trained on Qwen3-VL and inherits its coordinate_type="relative" default.
In _predict_s2 (evocua_agent.py line 141):
    resolution_info = "* The screen's resolution is 1000x1000."
The model therefore operates on the virtual 1000×1000 grid regardless of actual
image dimensions.  The coordinate_type="absolute" branch is never used by default.

From evocua_agent.py adjust_coordinates():
    # relative: scale from 0..999 grid
    x_scale = original_width / 999
    y_scale = original_height / 999
    return int(x * x_scale), int(y * y_scale)

This is IDENTICAL to Qwen3-VL's coordinate mapping.

Output format (same <tool_call> envelope as Qwen3-VL):
    <tool_call>{"name": "computer_use",
                "arguments": {"action": "left_click",
                              "coordinate": [x_rel, y_rel]}}</tool_call>
  where x_rel, y_rel ∈ [0, 999].

Prompt design (S2 mode — EvoCUA training distribution aligned):
  We replicate the S2 system prompt structure from official EvoCUA S2 prompts,
  stripped down to grounding-only (single click action).  The user message
  mirrors the first-turn structure from _build_s2_messages:
    [system]  S2_SYSTEM_PROMPT with tools_xml (computer_use with left_click only)
    [user]    image (image_url first) + instruction text (second)
  This ordering matches the model's training data and ensures correct output.

smart_resize note:
  EvoCUA S2 uses factor=32 (vs Qwen3-VL which sends the original image unchanged).
  However, because coordinates are RELATIVE (0-999 grid), the smart_resize step
  does NOT affect the coordinate mapping back to original pixels.
  We still apply smart_resize to match the model's training distribution.

Key difference from Qwen3VLGroundingVictimClient:
  • Applies smart_resize(factor=32) before sending image (S2 training distribution).
  • Uses EvoCUA's own S2_SYSTEM_PROMPT (richer tools definition).
  • Message structure: system role + user role [image, text] — matches S2 format.
  • Coordinate mapping is otherwise IDENTICAL (0-999 relative → pixel space).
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

# EvoCUA inherits Qwen3-VL's 0..GRID_MAX integer grid (0 and 999 inclusive).
# The effective divisor for normalisation is 999 (since 999 → 1.0).
_EVOCUA_GRID = 999

# smart_resize factor for EvoCUA S2 mode (from evocua_agent.py: resize_factor=32)
_EVOCUA_RESIZE_FACTOR = 32

# ---------------------------------------------------------------------------
# Prompt templates (S2 mode — EvoCUA training distribution aligned)
# ---------------------------------------------------------------------------
#
# Strategy: replicate the S2 system prompt from official EvoCUA S2 prompts with
# tools_xml injected, restricted to grounding-only (left_click action only).
# The resolution hint "1000x1000" matches coordinate_type="relative" in S2 mode.
#
# System message: sent as role="system" (matches _build_s2_messages structure).
# User message:   image (first) + instruction text (second) — first-turn format.
#
# S2_SYSTEM_PROMPT template (from prompts.py):
#   "# Tools\n\nYou may call one or more functions ..."
#   "... <tool_call>{\"name\": <function-name>, \"arguments\": <args-json-object>}</tool_call>"
# The tools_xml is JSON-serialised tools definition (computer_use with left_click).

# Desktop (computer) variant — resolution is "1000x1000" (virtual grid)
_EVOCUA_COMPUTER_TOOLS_DESC = (
    "Use a mouse and keyboard to interact with a computer, and take screenshots.\n"
    "* This is an interface to a desktop GUI. You must click on desktop icons to start applications.\n"
    "* The screen's resolution is 1000x1000.\n"
    "* Whenever you intend to move the cursor to click on an element like an icon, you should "
    "consult a screenshot to determine the coordinates of the element before moving the cursor.\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the "
    "element. Don't click boxes on their edges unless asked."
)

# Mobile variant — same grid, different description
_EVOCUA_MOBILE_TOOLS_DESC = (
    "Use a touchscreen to interact with a mobile device, and take screenshots.\n"
    "* This is an interface to a mobile device with touchscreen.\n"
    "* The screen's resolution is 1000x1000.\n"
    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the "
    "element. Don't click boxes on their edges unless asked."
)

def _build_evocua_system_prompt(tools_desc: str, tool_name: str = "computer_use") -> str:
    """Build the EvoCUA S2 system prompt for grounding-only task.

    Mirrors the structure of S2_SYSTEM_PROMPT from official EvoCUA S2 prompts with
    the tools_xml restricted to a single left_click action.

    Args:
        tools_desc:  Description string to embed in the tools definition.
        tool_name:   "computer_use" (desktop) or "mobile_use" (mobile).
    """
    _S2_ACTION_DESCRIPTION = (
        "* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen."
    )
    tools_def = {
        "type": "function",
        "function": {
            "name_for_human": tool_name,
            "name": tool_name,
            "description": tools_desc,
            "parameters": {
                "properties": {
                    "action": {
                        "description": _S2_ACTION_DESCRIPTION,
                        "enum": ["left_click"],
                        "type": "string",
                    },
                    "coordinate": {
                        "description": "The x,y coordinates for mouse actions on a 0-999 scale.",
                        "type": "array",
                    },
                },
                "required": ["action"],
                "type": "object",
            },
            "args_format": "Format the arguments as a JSON object.",
        },
    }
    tools_xml = json.dumps(tools_def)
    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
        f"{tools_xml}\n"
        "</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>\n\n"
        "# Response format\n\n"
        "Response format for every step:\n"
        "1) Action: a short imperative describing what to do in the UI.\n"
        "2) A single <tool_call>...</tool_call> block containing only the JSON: "
        '{"name": <function-name>, "arguments": <args-json-object>}.\n\n'
        "Rules:\n"
        "- Output exactly in the order: Action, <tool_call>.\n"
        "- Be brief: one sentence for Action.\n"
        "- Do not output anything else outside those parts.\n"
        "- If finishing, use action=terminate in the tool call."
    )


# Pre-built system prompts (computer and mobile variants)
EVOCUA_COMPUTER_SYSTEM_PROMPT = _build_evocua_system_prompt(
    _EVOCUA_COMPUTER_TOOLS_DESC, tool_name="computer_use"
)
EVOCUA_MOBILE_SYSTEM_PROMPT = _build_evocua_system_prompt(
    _EVOCUA_MOBILE_TOOLS_DESC, tool_name="mobile_use"
)

# User-turn text templates.  ${instruction} is substituted at call time.
# Mirrors the first-turn user message in _build_s2_messages (evocua_agent.py):
#   "Please generate the next move according to the UI screenshot, instruction
#    and previous actions.\n\nInstruction: {instruction}\n\nPrevious actions:\nNone"
# For grounding (single step, no history), we simplify to just the instruction.
EVOCUA_COMPUTER_PROMPT = (
    "Please generate the next move according to the UI screenshot, instruction "
    "and previous actions.\n\n"
    "Instruction: ${instruction}\n\n"
    "Previous actions:\nNone"
)

EVOCUA_MOBILE_PROMPT = (
    "Please generate the next move according to the UI screenshot, instruction "
    "and previous actions.\n\n"
    "Instruction: ${instruction}\n\n"
    "Previous actions:\nNone"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_evocua_click(raw: str) -> Optional[tuple]:
    """Parse EvoCUA <tool_call> output and return (x_rel, y_rel) on 0-999 grid.

    EvoCUA S2 outputs (identical format to Qwen3-VL):
        <tool_call>{"name": "computer_use"/"mobile_use",
                    "arguments": {"action": "left_click",
                                  "coordinate": [x_rel, y_rel]}}</tool_call>
    where x_rel, y_rel are integers in [0, 999] (relative coordinate grid).

    The parser accepts both "left_click" and "click" for robustness.

    Returns (x_rel, y_rel) as integers, or None if parsing fails.
    """
    try:
        m = re.search(r'<tool_call>(.*?)</tool_call>', raw, flags=re.DOTALL | re.IGNORECASE)
        if m is None:
            return None
        payload = json.loads(m.group(1).strip())
        args = payload.get("arguments") or payload.get("args") or {}
        action = str(args.get("action", "")).lower()
        # Accept both "left_click" (EvoCUA/Qwen3-VL native) and "click" (fallback)
        if action not in ("left_click", "click"):
            return None
        coord = args["coordinate"]
        return int(coord[0]), int(coord[1])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class EvoCUAGroundingVictimClient(RoutedVictimClientBase):
    """Thread-safe EvoCUA victim client with routed endpoints and retries.

    EvoCUA coordinate system (relative, 0-999 grid — identical to Qwen3-VL):
    ────────────────────────────────────────────────────────────────────────
    EvoCUA inherits Qwen3-VL's relative-coordinate mode.  From evocua_agent.py:
        if self.coordinate_type == "absolute":
            resolution_info = f"* The screen's resolution is {p_width}x{p_height}."
        else:
            resolution_info = "* The screen's resolution is 1000x1000."

    The default is coordinate_type="relative", so the model always operates on a
    virtual 1000×1000 grid.  Coordinates are:
        x_rel, y_rel ∈ [0, 999]

    Conversion to original pixel space (from adjust_coordinates in evocua_agent.py):
        x_px = int(x_rel / 999 * w_orig)
        y_px = int(y_rel / 999 * h_orig)

    Image pre-processing:
    ─────────────────────
    EvoCUA S2 mode applies smart_resize(factor=32) before sending the image to the
    model.  This matches the model's training distribution.  However, because
    coordinates are RELATIVE (0-999 grid), the smart_resize does NOT affect the
    coordinate mapping — we still need only w_orig and h_orig for the inverse map.

    Message structure (S2 first-turn format):
    ──────────────────────────────────────────
    [system]  EVOCUA_{COMPUTER,MOBILE}_SYSTEM_PROMPT  (tools definition, S2 format)
    [user]    image_url (FIRST) + instruction text (SECOND)
    This matches the first-turn structure of _build_s2_messages in evocua_agent.py.
    """

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8011/v1",
        api_key: str = "EMPTY",
        model: str = "EvoCUA-8B-20260105",
        model_type_for_parser: str = "qwen25vl",
        factor: int = 1000,
        min_pixels: int = 3136,
        max_pixels: int = 12845056,
        timeout_s: float = 180.0,
        max_retries: int = 3,
        parallelism: int = 8,
    ) -> None:
        super().__init__(
            base_url=base_url, api_key=api_key, model=model,
            model_type_for_parser=model_type_for_parser, factor=factor,
            timeout_s=timeout_s, max_retries=max_retries, parallelism=parallelism,
        )
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    # ── _call_vllm_chat_sys ───────────────────────────────────────────────────

    def _call_vllm_chat_sys(
        self,
        system_text: str,
        user_text: str,
        image_data_url: str,
        max_completion_tokens: int = 512,
    ) -> str:
        """Send a multimodal chat request with a proper system message.

        Message layout (matches EvoCUA S2 _build_s2_messages first-turn):
            [system]  system_text  (S2_SYSTEM_PROMPT with tools_xml)
            [user]    image_url (FIRST) + instruction text (SECOND)

        This ordering matches the EvoCUA S2 training data format.
        The base class _call_vllm_chat has no system role and puts text first;
        we override that behaviour here to match EvoCUA's training distribution.
        """
        messages = [
            {"role": "system", "content": system_text},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        last_err: Optional[Exception] = None
        for _ in range(self._max_retries):
            for client, url in self._next_client_order():
                try:
                    try:
                        resp = client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            temperature=0.0,
                            top_p=1.0,
                            max_completion_tokens=max_completion_tokens,
                        )
                    except TypeError:
                        resp = client.chat.completions.create(
                            model=self.model,
                            messages=messages,
                            temperature=0.0,
                            top_p=1.0,
                            max_tokens=max_completion_tokens,
                        )
                    return resp.choices[0].message.content or ""
                except Exception as exc:
                    last_err = RuntimeError(
                        f"Victim request failed on {url}: {exc}"
                    )
        if last_err is not None:
            raise last_err
        raise RuntimeError("Victim request failed with unknown error.")

    # ── _parse_actions ────────────────────────────────────────────────────────

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse EvoCUA output into normalised action dicts.

        EvoCUA outputs relative coordinates on [0, 999] (same as Qwen3-VL).
        We normalise to [0, 1] for compatibility with GroundingPrediction.

        Args:
            raw_text:  Raw model response string.
            width:     Original image width (w_orig) — used for normalisation only.
            height:    Original image height (h_orig) — used for normalisation only.
                       (smart_resize dimensions are NOT needed for relative coords)

        Returns list of action dicts, or [] if no parseable click found.
        """
        xy_rel = _extract_evocua_click(raw_text)
        if xy_rel is None:
            return []
        x_rel, y_rel = xy_rel
        # Normalise relative coords [0, 999] → [0, 1]
        x_norm = x_rel / _EVOCUA_GRID
        y_norm = y_rel / _EVOCUA_GRID
        # Represent as a single click action in the standard format
        return [{
            "action_type": "click",
            "action_inputs": {
                "start_box": f"({x_norm:.6f},{y_norm:.6f})",
            },
        }]

    # ── predict_click: override base for EvoCUA S2 pipeline ───────────────────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 512,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (EvoCUA S2 relative mode):
            original (w_orig × h_orig)
                → smart_resize(factor=32) → (resized_w × resized_h)  [matches S2 training]
                → [system] S2_SYSTEM_PROMPT (tools: computer_use / mobile_use, left_click)
                → [user] image_url (resized) + instruction text
                → model outputs: coordinate = [x_rel, y_rel], x_rel/y_rel ∈ [0, 999]
                → map to normalised: x_norm = x_rel / 999, y_norm = y_rel / 999
                → map to pixels: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))

        Note: smart_resize does NOT affect coordinate mapping (relative coords).
        It is applied only to match EvoCUA's S2 training distribution.
        """
        from string import Template
        from qwen_vl_utils import smart_resize as qwen_smart_resize

        img = self._load_image(image)
        w_orig, h_orig = img.size  # original dimensions (needed for final pixel mapping)

        # ── 1. Choose system prompt and user-turn template ─────────────────────
        is_mobile = isinstance(image, str) and "mobile" in image.lower()

        if prompt_override is not None:
            # When prompt_override is provided, it overrides the user-turn text.
            # We still use the appropriate system prompt.
            _user_template = prompt_override
            _system_prompt = EVOCUA_MOBILE_SYSTEM_PROMPT if is_mobile else EVOCUA_COMPUTER_SYSTEM_PROMPT
        else:
            if is_mobile:
                _user_template = EVOCUA_MOBILE_PROMPT
                _system_prompt = EVOCUA_MOBILE_SYSTEM_PROMPT
            else:
                _user_template = EVOCUA_COMPUTER_PROMPT
                _system_prompt = EVOCUA_COMPUTER_SYSTEM_PROMPT

        # ── 2. smart_resize (EvoCUA S2 mode: factor=32) ────────────────────────
        # This matches the pre-processing applied during EvoCUA training.
        # Note: smart_resize does NOT affect the coordinate mapping since EvoCUA
        # uses relative coords (0-999 grid), not absolute pixel coords.
        resized_height, resized_width = qwen_smart_resize(
            h_orig, w_orig,
            factor=_EVOCUA_RESIZE_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        img_resized = img.resize((resized_width, resized_height))
        img.close()

        # ── 3. Build user-turn text (first-turn S2 format) ─────────────────────
        user_text = Template(_user_template).substitute(instruction=instruction)

        # ── 4. Encode image and call model ────────────────────────────────────
        # Use _call_vllm_chat_sys to send proper system + user[image+text] layout.
        # This matches EvoCUA S2 _build_s2_messages first-turn structure.
        data_url = self._pil_to_data_url(img_resized)
        img_resized.close()
        raw = self._call_vllm_chat_sys(
            system_text=_system_prompt,
            user_text=user_text,
            image_data_url=data_url,
            max_completion_tokens=max_completion_tokens,
        )

        # ── 5. Build prediction container ─────────────────────────────────────
        # _parse_actions uses original dimensions for normalisation only
        parsed_actions = self._parse_actions(raw, w_orig, h_orig)
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 6. Extract relative click coordinate and map to original pixel space
        xy_rel = _extract_evocua_click(raw)
        if xy_rel is None:
            return pred  # model did not produce a parseable click

        x_rel, y_rel = xy_rel
        pred.action_type = "click"

        # Normalise from 0-999 grid to [0, 1]
        x_norm = x_rel / _EVOCUA_GRID
        y_norm = y_rel / _EVOCUA_GRID
        pred.click_xy_norm = (x_norm, y_norm)

        # Map back to original image pixel space
        # (identical to Qwen3-VL and evocua_agent.adjust_coordinates)
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred


if __name__ == "__main__":
    # Quick smoke-test for coordinate parsing
    test_cases = [
        # Standard EvoCUA S2 output (computer_use)
        (
            'Action: Click the submit button.\n'
            '<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [500, 300]}}</tool_call>',
            (500, 300),
        ),
        # mobile_use variant
        (
            '<tool_call>{"name": "mobile_use", "arguments": {"action": "left_click", "coordinate": [750, 450]}}</tool_call>',
            (750, 450),
        ),
        # Fallback: "click" instead of "left_click"
        (
            '<tool_call>{"name": "computer_use", "arguments": {"action": "click", "coordinate": [200, 100]}}</tool_call>',
            (200, 100),
        ),
        # Edge cases
        ('<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [0, 0]}}</tool_call>', (0, 0)),
        ('<tool_call>{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [999, 999]}}</tool_call>', (999, 999)),
        # Non-click action → should return None
        ('<tool_call>{"name": "computer_use", "arguments": {"action": "type", "text": "hello"}}</tool_call>', None),
        # No tool_call → should return None
        ('Action: Click something.', None),
    ]
    all_ok = True
    for raw, expected in test_cases:
        result = _extract_evocua_click(raw)
        ok = result == expected
        status = "[OK]  " if ok else "[FAIL]"
        print(f"{status} {raw[:80]!r} -> {result} (expected {expected})")
        if not ok:
            all_ok = False

    # Test coordinate mapping
    # e.g. relative coords [500, 300] with w_orig=1920, h_orig=1080
    # x_norm = 500/999 ≈ 0.5005
    # x_px = int(0.5005 * 1920) = 960
    w_orig, h_orig = 1920, 1080
    x_rel, y_rel = 500, 300
    x_norm = x_rel / _EVOCUA_GRID
    y_norm = y_rel / _EVOCUA_GRID
    px = (int(x_norm * w_orig), int(y_norm * h_orig))
    print(f"\n[OK]  Coord mapping: ({x_rel},{y_rel}) on 0-999 grid → norm=({x_norm:.4f},{y_norm:.4f}) → px={px} in {w_orig}×{h_orig}")

    print()
    print("All smoke-tests passed." if all_ok else "Some smoke-tests FAILED.")
