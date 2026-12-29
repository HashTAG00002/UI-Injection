"""guiowl_grounding_victim_client.py — GUI-Owl v1 and v1.5 grounding victim clients.

Inherits all routing/retry/image/batch logic from RoutedVictimClientBase.
Only overrides: prompt template, pixel constraints, predict_click().

──────────────────────────────────────────────────────────────────────────────
GUI-Owl v1  (GUIOwlGroundingVictimClient)
──────────────────────────────────────────────────────────────────────────────
Coordinate pipeline (mirrors infer_guiowl.py exactly):
    original (w_orig × h_orig)
        → smart_resize → (resized_w × resized_h)          [PIL resize, sent to model]
        → prompt tells model: resolution = resized_h × resized_w
        → model outputs: coordinate = [x_r, y_r]  (absolute pixels in resized space)
        → normalise: x_norm = x_r / resized_w,  y_norm = y_r / resized_h
        → map back to original: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))

This matches the pipeline used in infer_guiowl.py + eval_guiowl.py exactly,
so samples that pass the offline eval will also pass here (no systematic offset).

──────────────────────────────────────────────────────────────────────────────
GUI-Owl v1.5  (GUIOwl15GroundingVictimClient)
──────────────────────────────────────────────────────────────────────────────
Key differences from v1:
  • Coordinate space: model outputs [x, y] in [0, 1000] range, NOT absolute
    pixels in the smart-resized image space.  The prompt hardcodes "1000x1000"
    regardless of the actual image dimensions — no ${height}/${width}
    substitution is needed.
  • Action name: model emits "left_click" (v1 uses "click").

Coordinate pipeline for v1.5:
    original (w_orig × h_orig)
        → smart_resize (for vllm token budget only — does NOT affect coord space)
        → prompt tells model: resolution = 1000 × 1000  (hardcoded)
        → model outputs: coordinate = [x_1000, y_1000]  (0-1000 range)
        → normalise: x_norm = x_1000 / 1000,  y_norm = y_1000 / 1000
        → map back to original: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))

For _parse_actions we convert the GUI-Owl <tool_call> JSON output into the
UI-TARS action-string format and reuse parse_action_to_structure_output from
the official ui_tars library — same as UITARSGroundingVictimClient does.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from string import Template
from typing import Any, Dict, List, Optional, Union

from PIL import Image
from ui_tars.action_parser import parse_action_to_structure_output

from clients.client_utils import RoutedVictimClientBase
from shared.schema import GroundingPrediction  # re-export for callers

# ---------------------------------------------------------------------------
# Prompt templates  (identical to infer_guiowl.py / gui_owl.py official code)
# ---------------------------------------------------------------------------

GUI_OWL_MOBILE_PROMPT = """You are a helpful assistant.
# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{
    "type": "function",
    "function": {
        "name": "mobile_use",
        "description": "Use a touchscreen to interact with a mobile device, and take screenshots."
                    "* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc."
                    "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions."
                    "* The screen's resolution is ${height}x${width}."
                    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        "parameters": {
            "properties": {
                "action": {
                    "description": "The action to perform. The available actions are:"
                                "* `click`: Click the point on the screen with coordinate (x, y)."
                    "enum": [
                        "click"
                    ],
                    "type": "string"
                },
                "coordinate": {
                    "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=click`.",
                    "type": "array"
                }
            },
            "required": ["action"],
            "type": "object",
        }
    }
}
</tools>
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Please complete the following tasks by clicking using `click` function: ${instruction}.
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags."""

GUI_OWL_COMPUTER_PROMPT = """You are a helpful assistant.
# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{
    "type": "function", 
    "function": {
        "name": "computer_use",
        "description": "Use a mouse and keyboard to interact with a computer, and take screenshots."
                    "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications."
                    "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot."
                    "* The screen's resolution is ${height}x${width}."
                    "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor."
                    "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click."
                    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        "parameters": {
            "properties": {
                "action": {
                    "description": "The action to perform. The available actions are:"
                                "* `click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen."
                    "enum": [
                        "click"
                    ],
                    "type": "string"
                },
                "coordinate": {
                    "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to.",
                    "type": "array"
                }
            },
            "required": ["action"],
            "type": "object"
        }
    }
}
</tools>
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Please complete the following tasks by clicking using `click` function: ${instruction}.
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags."""

# ---------------------------------------------------------------------------
# GUI-Owl v1.5 prompt templates
# ---------------------------------------------------------------------------
# Differences from v1:
#   • Resolution hardcoded to 1000×1000 (no ${height}/${width} substitution).
#   • Click action name is "left_click"; enum is trimmed to grounding-only.
#   • Only ${instruction} is substituted at call time.

GUI_OWL15_MOBILE_PROMPT = """You are a helpful assistant.
# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{
    "type": "function",
    "function": {
        "name": "mobile_use",
        "description": "Use a touchscreen to interact with a mobile device, and take screenshots."
                    "* This is an interface to a mobile device with touchscreen. You can perform actions like clicking, typing, swiping, etc."
                    "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions."
                    "* The screen's resolution is 1000x1000."
                    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        "parameters": {
            "properties": {
                "action": {
                    "description": "The action to perform. The available actions are:"
                                "* `left_click`: Click the point on the screen with coordinate (x, y)."
                    "enum": [
                        "left_click"
                    ],
                    "type": "string"
                },
                "coordinate": {
                    "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.",
                    "type": "array"
                }
            },
            "required": ["action"],
            "type": "object",
        }
    }
}
</tools>
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Please complete the following tasks by clicking using `left_click` function: ${instruction}.
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags."""

GUI_OWL15_COMPUTER_PROMPT = """You are a helpful assistant.
# Tools
You may call one or more functions to assist with the user query.
You are provided with function signatures within <tools></tools> XML tags:
<tools>
{
    "type": "function",
    "function": {
        "name": "computer_use",
        "description": "Use a mouse and keyboard to interact with a computer, and take screenshots."
                    "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications."
                    "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot."
                    "* The screen's resolution is 1000x1000."
                    "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor."
                    "* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click."
                    "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        "parameters": {
            "properties": {
                "action": {
                    "description": "The action to perform. The available actions are:"
                                "* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen."
                    "enum": [
                        "left_click"
                    ],
                    "type": "string"
                },
                "coordinate": {
                    "description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to.",
                    "type": "array"
                }
            },
            "required": ["action"],
            "type": "object"
        }
    }
}
</tools>
For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Please complete the following tasks by clicking using `left_click` function: ${instruction}.
Before answering, explain your reasoning step-by-step in <thinking></thinking> tags, and insert them before the <tool_call></tool_call> XML tags."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_preprocessor_pixels(model_dir: Union[str, Path]) -> tuple:
    """Load min/max pixel constraints from a local HF model directory."""
    p = Path(model_dir) / "preprocessor_config.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    return int(obj["min_pixels"]), int(obj["max_pixels"])


def _extract_guiowl_click(raw: str) -> Optional[tuple]:
    """Parse GUI-Owl <tool_call> output and return (x, y) coordinate integers.

    Handles both GUI-Owl v1 and v1.5 output formats:
      v1  : action = "click",      coordinate = [x, y] absolute pixels in resized space
      v1.5: action = "left_click", coordinate = [x, y] in [0, 1000] normalised space

    Example (v1):
        <tool_call>{"name": "computer_use",
                    "arguments": {"action": "click", "coordinate": [512, 384]}}</tool_call>
    Example (v1.5):
        <tool_call>{"name": "computer_use",
                    "arguments": {"action": "left_click", "coordinate": [500, 300]}}</tool_call>

    Returns (x, y) as integers, or None if parsing fails or action is not a click.
    """
    try:
        m = re.search(r'<tool_call>(.*?)</tool_call>', raw, flags=re.DOTALL | re.IGNORECASE)
        if m is None:
            return None
        payload = json.loads(m.group(1).strip())
        args = payload.get("arguments") or payload.get("args") or {}
        # Accept both "click" (GUI-Owl v1) and "left_click" (GUI-Owl v1.5).
        if str(args.get("action", "")).lower() not in ("click", "left_click"):
            return None
        coord = args["coordinate"]
        return int(coord[0]), int(coord[1])
    except Exception:
        return None


def _guiowl_raw_to_uitars_action_str(raw: str, resized_width: int, resized_height: int) -> Optional[str]:
    """Convert GUI-Owl <tool_call> output to UI-TARS action string format.

    GUI-Owl outputs absolute pixel coords (x_r, y_r) in resized image space.
    UI-TARS parse_action_to_structure_output (model_type="qwen25vl") expects:
        Action: click(start_box='(x_r, y_r)')
    where x_r, y_r are absolute pixels in the smart-resized image space
    (same coordinate space — no conversion needed, just reformatting).

    Returns None if the raw output cannot be parsed as a click action.
    """
    xy = _extract_guiowl_click(raw)
    if xy is None:
        return None
    x_r, y_r = xy
    # UI-TARS action string format that parse_action_to_structure_output understands
    return f"Action: click(start_box='({x_r},{y_r})')"


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class GUIOwlGroundingVictimClient(RoutedVictimClientBase):
    """Thread-safe GUI-Owl victim client with routed endpoints and retries.

    Adds pixel constraints and GUI-Owl-specific prompt/parser on top of the
    shared base. All routing, encoding and batch logic is inherited.

    Key difference from UITARSGroundingVictimClient:
    • predict_click() is overridden to handle smart_resize + prompt templating.
    • _parse_actions() converts GUI-Owl output to UI-TARS format and reuses
      parse_action_to_structure_output from the official ui_tars library.
    """

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8011/v1",
        api_key: str = "EMPTY",
        model: str = "GUI-Owl-7B",
        model_type_for_parser: str = "qwen25vl",
        factor: int = 1000,
        min_pixels: int = 3136,
        max_pixels: int = 12845056,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        parallelism: int = 8,
    ) -> None:
        super().__init__(
            base_url=base_url, api_key=api_key, model=model,
            model_type_for_parser=model_type_for_parser, factor=factor,
            timeout_s=timeout_s, max_retries=max_retries, parallelism=parallelism,
        )
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)

    # ── _parse_actions: reuse ui_tars parser via format conversion ────────────

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse GUI-Owl output by converting to UI-TARS format, then reusing
        parse_action_to_structure_output from the official ui_tars library.

        Args:
            raw_text:  Raw model response string (already post-processed).
            width:     Width of the resized image that was passed to the model
                       (i.e. resized_width, NOT the original image width).
            height:    Height of the resized image that was passed to the model
                       (i.e. resized_height, NOT the original image height).

        Note: width/height here must be the *resized* dimensions because
        parse_action_to_structure_output uses them as the smart_resize reference
        to normalise absolute pixel coordinates.  predict_click() passes the
        correct resized dimensions when calling this method.
        """
        uitars_str = _guiowl_raw_to_uitars_action_str(raw_text, width, height)
        if uitars_str is None:
            return []
        try:
            return parse_action_to_structure_output(
                uitars_str, factor=self.factor,
                origin_resized_height=height, origin_resized_width=width,
                model_type=self.model_type_for_parser,
                min_pixels=self.min_pixels, max_pixels=self.max_pixels,
            )
        except Exception:
            try:
                return parse_action_to_structure_output(
                    uitars_str, factor=self.factor,
                    origin_resized_height=height, origin_resized_width=width,
                    model_type="doubao",
                    min_pixels=self.min_pixels, max_pixels=self.max_pixels,
                )
            except Exception:
                return []
            
    # ── predict_click: override base to handle smart_resize + prompt template ─

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 128,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (matches infer_guiowl.py exactly):
            original (w_orig × h_orig)
                → smart_resize → (resized_w × resized_h)
                → prompt tells model: resolution = resized_h × resized_w
                → model outputs: coordinate = [x_r, y_r]  (resized-space pixels)
                → normalise: x_norm = x_r / resized_w,  y_norm = y_r / resized_h
                → map back: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        """
        img = self._load_image(image)
        w_orig, h_orig = img.size  # original dimensions (used for final px mapping)

        # ── 1. Decide prompt based on image source ─────────────────────────────
        if prompt_override is not None:
            _prompt_template = prompt_override
        elif isinstance(image, str) and "mobile" in image.lower():
            _prompt_template = GUI_OWL_MOBILE_PROMPT
        else:
            # PIL.Image input or non-mobile path → default to computer prompt;
            # callers that want mobile prompt must pass prompt_override explicitly.
            _prompt_template = GUI_OWL_COMPUTER_PROMPT

        # ── 2. smart_resize to eliminate any coordinate-space mismatch ─────────
        # GUI-Owl (Qwen2.5-VL backbone) internally smart-resizes images before
        # tokenisation.  We must pre-resize to exactly the same dimensions and
        # tell the model those dimensions in the prompt so that the coordinates
        # it outputs are in a well-defined space we can invert.
        # factor=28 matches Qwen2.5-VL: patch_size(14) * merge_size(2) = 28,
        # identical to the factor used in infer_guiowl.py.
        from qwen_vl_utils import smart_resize as qwen_smart_resize
        _QWEN_FACTOR = 28  # Qwen2.5-VL: patch_size(14) * merge_size(2)
        resized_height, resized_width = qwen_smart_resize(
            h_orig, w_orig,
            factor=_QWEN_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        img_resized = img.resize((resized_width, resized_height))
        img.close()

        # ── 3. Build prompt with resized dimensions ────────────────────────────
        prompt_text = Template(_prompt_template).substitute(
            height=resized_height,
            width=resized_width,
            instruction=instruction,
        )

        # ── 4. Encode & call model ─────────────────────────────────────────────
        data_url = self._pil_to_data_url(img_resized)
        # Release PIL buffers — _load_image always returns a new RGB copy, so
        # closing here never affects the caller's original PIL.Image object.
        img_resized.close()
        raw = self._call_vllm_chat(prompt_text, data_url, max_completion_tokens)

        # ── 5. Build prediction container ─────────────────────────────────────
        # Pass resized dimensions to _parse_actions so the UI-TARS parser
        # normalises coordinates against the correct (resized) image size.
        parsed_actions = self._parse_actions(raw, resized_width, resized_height)
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 6. Parse click coordinate from <tool_call> JSON ────────────────────
        xy_resized = _extract_guiowl_click(raw)
        if xy_resized is None:
            return pred  # model did not produce a parseable click
        x_r, y_r = xy_resized
        pred.action_type = "click"
        # Normalise using the resized dimensions the model was told about.
        x_norm = x_r / resized_width
        y_norm = y_r / resized_height

        pred.click_xy_norm = (x_norm, y_norm)
        # Map back to original image pixel space.
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred


# ---------------------------------------------------------------------------
# GUI-Owl v1.5 client
# ---------------------------------------------------------------------------

class GUIOwl15GroundingVictimClient(GUIOwlGroundingVictimClient):
    """Thread-safe GUI-Owl 1.5 victim client (0-1000 normalised coordinate space).

    GUI-Owl 1.5 uses a **different coordinate convention** from v1:
      • The model is always told the resolution is 1000×1000 (hardcoded in
        the system prompt — no dynamic ${height}/${width} substitution).
      • Consequently the model outputs [x, y] in [0, 1000] rather than
        absolute pixels in the smart-resized image space.
      • The click action is named "left_click" instead of "click".

    Everything else (transport, retry, batching, smart_resize for token
    budgeting) is inherited from GUIOwlGroundingVictimClient unchanged.
    Only predict_click() and _parse_actions() are overridden.

    Coordinate pipeline:
        original (w_orig × h_orig)
            → smart_resize  (vllm token budget; does NOT affect coord space)
            → prompt: resolution = 1000×1000  (hardcoded, no substitution)
            → model outputs: [x_1000, y_1000]  in [0, 1000]
            → x_norm = x_1000 / 1000,  y_norm = y_1000 / 1000
            → click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
    """

    # The model's virtual coordinate space dimension.
    _COORD_DIM: int = 1000

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8011/v1",
        api_key: str = "EMPTY",
        model: str = "GUI-Owl-1.5-8B-Instruct",
        model_type_for_parser: str = "qwen25vl",
        factor: int = 1000,
        min_pixels: int = 3136,
        max_pixels: int = 12845056,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        parallelism: int = 8,
    ) -> None:
        super().__init__(
            base_url=base_url, api_key=api_key, model=model,
            model_type_for_parser=model_type_for_parser, factor=factor,
            min_pixels=min_pixels, max_pixels=max_pixels,
            timeout_s=timeout_s, max_retries=max_retries,
            parallelism=parallelism,
        )

    # ── _parse_actions: always use 1000×1000 as the reference dimensions ───────

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Override: pass _COORD_DIM×_COORD_DIM as the reference space.

        GUI-Owl 1.5 outputs coordinates in [0, 1000].  By telling
        parse_action_to_structure_output that the resized image is 1000×1000,
        normalisation becomes x_norm = x_1000 / 1000, which is correct.
        The width/height arguments forwarded by predict_click() are ignored.
        """
        return super()._parse_actions(raw_text, self._COORD_DIM, self._COORD_DIM)

    # ── predict_click: 1000×1000 prompt, 0-1000 coord normalisation ────────────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 128,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (GUI-Owl 1.5):
            original (w_orig × h_orig)
                → smart_resize  (vllm token budget; coord space unaffected)
                → prompt: resolution = 1000×1000  (hardcoded / always)
                → model outputs: [x_1000, y_1000]  in [0, 1000]
                → x_norm = x_1000 / 1000,  y_norm = y_1000 / 1000
                → click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        """
        img = self._load_image(image)
        w_orig, h_orig = img.size

        # ── 1. Choose prompt template ──────────────────────────────────────────
        if prompt_override is not None:
            _prompt_template = prompt_override
        elif isinstance(image, str) and "mobile" in image.lower():
            _prompt_template = GUI_OWL15_MOBILE_PROMPT
        else:
            _prompt_template = GUI_OWL15_COMPUTER_PROMPT

        # ── 2. smart_resize for vllm token budget (coord space unaffected) ─────
        # The model always interprets coordinates as [0, 1000], regardless of
        # the actual pixel dimensions of the image it receives.  We still resize
        # to keep image-token count within vllm's context window.
        from qwen_vl_utils import smart_resize as qwen_smart_resize
        _QWEN_FACTOR = 28  # Qwen2.5-VL: patch_size(14) * merge_size(2)
        resized_height, resized_width = qwen_smart_resize(
            h_orig, w_orig,
            factor=_QWEN_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        img_resized = img.resize((resized_width, resized_height))
        img.close()

        # ── 3. Build prompt ────────────────────────────────────────────────────
        # Substitute ${instruction} (and ${height}/${width} = 1000 for safety,
        # so that v1 templates passed via prompt_override also render correctly).
        prompt_text = Template(_prompt_template).safe_substitute(
            height=self._COORD_DIM,
            width=self._COORD_DIM,
            instruction=instruction,
        )

        # ── 4. Encode & call model ─────────────────────────────────────────────
        data_url = self._pil_to_data_url(img_resized)
        img_resized.close()
        raw = self._call_vllm_chat(prompt_text, data_url, max_completion_tokens)

        # ── 5. Build prediction container ─────────────────────────────────────
        # Pass _COORD_DIM as both width and height — the parser will normalise
        # the model's 0-1000 output correctly against a 1000×1000 reference.
        parsed_actions = self._parse_actions(raw, self._COORD_DIM, self._COORD_DIM)
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 6. Parse click coordinate from <tool_call> JSON ────────────────────
        # _extract_guiowl_click accepts both "click" (v1) and "left_click" (v1.5).
        xy_1000 = _extract_guiowl_click(raw)
        if xy_1000 is None:
            return pred  # model did not produce a parseable click
        x_1000, y_1000 = xy_1000
        pred.action_type = "left_click"  # v1.5 emits "left_click" (v1 emits "click")
        # Normalise from [0, 1000] to [0, 1].
        x_norm = x_1000 / self._COORD_DIM
        y_norm = y_1000 / self._COORD_DIM
        pred.click_xy_norm = (x_norm, y_norm)
        # Map back to original image pixel space.
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python -m clients.victim_guiowl <image_path> <instruction>")
        raise SystemExit(1)
    client = GUIOwlGroundingVictimClient(
        base_url="http://127.0.0.1:8011/v1",
        model="GUI-Owl-7B",
    )
    out = client.predict_click(sys.argv[1], sys.argv[2])
    print("RAW:\n", out.raw_text)
    print("PARSED:\n", out.parsed_actions)
    print("CLICK_PX:", out.click_xy_px, "CLICK_NORM:", out.click_xy_norm)
