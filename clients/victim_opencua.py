"""victim_opencua.py — OpenCUA grounding victim client.

Inherits all routing/retry/image/batch logic from RoutedVictimClientBase.
Only overrides: prompt template, predict_click().

Coordinate pipeline (OpenCUA qwen25 mode — identical to GUI-Owl):
    original (w_orig × h_orig)
        → smart_resize (factor=28, same as Qwen2.5-VL) → (resized_w × resized_h)
        → image sent resized to model
        → model outputs pyautogui code with ABSOLUTE pixel coords in resized space:
            ```python
            pyautogui.click(x=818, y=671)
            ```
        → normalise: x_norm = x_r / resized_w,  y_norm = y_r / resized_h
        → map back to original pixels:
            x_px = int(x_norm * w_orig),  y_px = int(y_norm * h_orig)

This is EXACTLY the same coordinate pipeline as GUI-Owl / Qwen2.5-VL.
The ONLY difference from GUI-Owl is the output format:
  • GUI-Owl:  <tool_call>{"action": "click", "coordinate": [x, y]}</tool_call>
  • OpenCUA:  ```python\\npyautogui.click(x=818, y=671)\\n```

Prompt design (v2 — OSWorld-aligned):
  We now use the full SYSTEM_PROMPT_V2_L2 training format from
  official OpenCUA prompts (OSWorld) (Thought + Action + Code structure), which is what
  the model sees during OSWorld training.  This ensures the model stays in its
  trained distribution and outputs stable pyautogui code blocks.

  The system message is sent as a proper ``role: "system"`` turn (matching the
  official opencua_grounding.py structure), NOT prepended to the user message.

  The user message mirrors opencua_grounding.py exactly:
      image  (image_url) — FIRST
      text   (instruction text) — SECOND

  This ordering matches the model's training data and is critical for correct
  coordinate prediction.

Evidence:
  - Official OpenCUA grounding prompt (OSWorld), system message in
    separate role, image first then instruction text in user turn.
  • official OpenCUA prompts (OSWorld) — SYSTEM_PROMPT_V2_L2 is the OSWorld eval prompt.
  • official OpenCUA coordinate projection (OSWorld) — _coordinate_projection(coordinate_type="qwen25"):
      height, width = smart_resize(h, w, factor=28, ...)
      return int(x / width * screen_width), int(y / height * screen_height)
    ↑ This shows OpenCUA outputs coords in smart-resized space, then rescales to original.
  • Observed model output in production: pyautogui.click(x=818, y=671)  ← integer pixels,
    not floats in [0,1], confirming absolute-pixel mode after smart_resize.
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from clients.client_utils import RoutedVictimClientBase
from shared.schema import GroundingPrediction

# ---------------------------------------------------------------------------
# Prompt templates (v2 — OSWorld training-distribution aligned)
# ---------------------------------------------------------------------------
#
# Strategy: use the full SYSTEM_PROMPT_V2_L2 structure (from prompts.py) so the
# model stays in its training distribution.  We strip OSWorld-specific details
# (sudo password, computer.wait, computer.terminate) and focus solely on the
# click action space.
#
# System message: sent as role="system" (matches opencua_grounding.py).
# User message:   image (first) + instruction text (second) — same as grounding.py.
#
# The format_instruction (l2) requires the model to output:
#   # Step: 1
#   ## Thought: ...
#   ## Action: ...
#   ## Code:
#   ```python
#   pyautogui.click(x=..., y=...)
#   ```
# which is exactly what _extract_opencua_click expects.

# ---------------------------------------------------------------------------
# System prompt — mirrors SYSTEM_PROMPT_V1_L2 from official OpenCUA prompts (OSWorld)
# (the training prompt for OpenCUA-7B / OpenCUA-32B on OSWorld).
# We keep the full Thought + Action structure unchanged so the model stays
# exactly in its training distribution.  The only adjustments:
#   • Removed OSWorld-specific sudo password line (not relevant here).
#   • Removed computer.triple_click / computer.terminate function list
#     (we only want pyautogui.click output).
#   • Added an explicit note to output ONLY a click action.
# ---------------------------------------------------------------------------
OPENCUA_SYSTEM_PROMPT = (
    "You are a GUI agent. You are given a task and a screenshot of the screen. "
    "You need to perform a series of pyautogui actions to complete the task.\n\n"
    "For each step, provide your response in this format:\n\n"
    "Thought:\n"
    "  - Step by Step Progress Assessment:\n"
    "    - Analyze completed task parts and their contribution to the overall goal\n"
    "    - Reflect on potential errors, unexpected results, or obstacles\n"
    "    - If previous action was incorrect, predict a logical recovery step\n"
    "  - Next Action Analysis:\n"
    "    - List possible next actions based on current state\n"
    "    - Evaluate options considering current state and previous actions\n"
    "    - Propose most logical next action\n"
    "    - Anticipate consequences of the proposed action\n"
    "  - For Text Input Actions:\n"
    "    - Note current cursor position\n"
    "    - Consolidate repetitive actions (specify count for multiple keypresses)\n"
    "    - Describe expected final text outcome\n"
    "  - Use first-person perspective in reasoning\n\n"
    "Action:\n"
    "  Provide clear, concise, and actionable instructions:\n"
    "  - If the action involves interacting with a specific target:\n"
    "    - Describe target explicitly without using coordinates\n"
    "    - Specify element names when possible (use original language if non-English)\n"
    "    - Describe features (shape, color, position) if name unavailable\n"
    "    - For window control buttons, identify correctly (minimize \"—\", maximize \"□\", close \"X\")\n"
    "  - if the action involves keyboard actions like 'press', 'write', 'hotkey':\n"
    "    - Consolidate repetitive keypresses with count\n"
    "    - Specify expected text outcome for typing actions\n\n"
    "Finally, output the click action as PyAutoGUI code in a Python code block:\n"
    "```python\n"
    "pyautogui.click(x=<x>, y=<y>)\n"
    "```"
)

# User-turn text templates.  ${instruction} is substituted at call time.
# Mirrors the INSTRUTION_TEMPLATE used in opencua_agent.py:
#   "# Task Instruction:\n{instruction}\n\nPlease generate the next move ..."
OPENCUA_COMPUTER_PROMPT = (
    "# Task Instruction:\n${instruction}\n\n"
    "Please generate the next move according to the screenshot and task instruction."
)
OPENCUA_MOBILE_PROMPT = (
    "# Task Instruction:\n${instruction}\n\n"
    "Please generate the next move according to the screenshot and task instruction."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_opencua_click(raw: str) -> Optional[tuple]:
    """Parse OpenCUA pyautogui code-block output and return (x_abs, y_abs).

    OpenCUA outputs pyautogui code inside a markdown code block:
        ```python
        pyautogui.click(x=818, y=671)
        ```
    where x_abs, y_abs are INTEGER absolute pixel values in the smart-resized
    image space (NOT normalised [0,1] floats).

    The function extracts the LAST pyautogui.click() call found in the response
    (consistent with the official OpenCUA agent which uses code_blocks[-1]).

    Returns (x_abs, y_abs) as integers, or None if parsing fails.
    """
    # Step 1: find the last code block (```python ... ``` or ``` ... ```)
    code_blocks = re.findall(
        r'```(?:code|python)?\s*(.*?)\s*```',
        raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not code_blocks:
        # Fallback: search for pyautogui.click anywhere in raw
        code_to_search = raw
    else:
        code_to_search = code_blocks[-1]

    # Step 2: find pyautogui.click(x=..., y=...) in the extracted code
    # Accept both positional (click(818, 671)) and keyword (click(x=818, y=671)) args
    pattern = r'pyautogui\.click\(([^\)]*)\)'
    matches = re.findall(pattern, code_to_search)
    if not matches:
        return None

    args_str = matches[-1]  # use last match
    try:
        # Parse with ast to handle both positional and keyword args safely
        parsed = ast.parse(f"func({args_str})").body[0].value
        parsed_args = parsed.args
        parsed_keywords = parsed.keywords

        param_names = ['x', 'y', 'clicks', 'interval', 'button', 'duration', 'pause']
        args: Dict[str, Any] = {}

        for idx, arg in enumerate(parsed_args):
            if idx < len(param_names):
                args[param_names[idx]] = ast.literal_eval(arg)

        for kw in parsed_keywords:
            args[kw.arg] = ast.literal_eval(kw.value)

        if 'x' not in args or 'y' not in args:
            return None

        # Coordinates are absolute integers in smart-resized space
        x_abs = int(args['x'])
        y_abs = int(args['y'])
        return x_abs, y_abs

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class OpenCUAGroundingVictimClient(RoutedVictimClientBase):
    """Thread-safe OpenCUA victim client with routed endpoints and retries.

    OpenCUA coordinate system (qwen25 mode — same as GUI-Owl):
    ──────────────────────────────────────────────────────────
    OpenCUA-7B is based on Qwen2.5-VL and uses the IDENTICAL coordinate pipeline
    to GUI-Owl.  The model outputs ABSOLUTE pixel coordinates in the smart-resized
    image space.

    Pipeline:
        original (w_orig × h_orig)
            → smart_resize(factor=28) → (resized_w × resized_h)
            → model sees resized image, outputs: pyautogui.click(x=x_r, y=y_r)
            → normalise: x_norm = x_r / resized_w,  y_norm = y_r / resized_h
            → x_px = int(x_norm * w_orig),  y_px = int(y_norm * h_orig)

    The ONLY difference from GUIOwlGroundingVictimClient:
      • Output format: pyautogui.click(x=..., y=...)   (code block)
        instead of:    <tool_call>{"action":"click","coordinate":[x,y]}</tool_call>
      • System prompt: SYSTEM_PROMPT_V2_L2 style (Thought+Action+Code structure)
      • Message format: system role + user role (image first, text second)
        — matches opencua_grounding.py and model training distribution

    Source:
      official OpenCUA coordinate projection (OSWorld) → _coordinate_projection(coordinate_type="qwen25"):
          height, width = smart_resize(h, w, factor=28, ...)
          return int(x / width * screen_width), int(y / height * screen_height)
    """

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8011/v1",
        api_key: str = "EMPTY",
        model: str = "OpenCUA-7B",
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

    # ── _call_vllm_chat_sys ───────────────────────────────────────────────────

    def _call_vllm_chat_sys(
        self,
        system_text: str,
        user_text: str,
        image_data_url: str,
        max_completion_tokens: int = 512,
    ) -> str:
        """Send a multimodal chat request with a proper system message.

        Message layout (matches opencua_grounding.py exactly):
            [system]  system_text
            [user]    image_url (FIRST) + text (SECOND)

        This ordering is critical — it matches the model's training data format.
        The base class _call_vllm_chat puts text first and has no system role;
        we override that behaviour here for OpenCUA.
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
        """Parse OpenCUA output into normalised action dicts.

        OpenCUA outputs absolute pixel coords (x_r, y_r) in smart-resized space,
        same as GUI-Owl.  We normalise them against the resized dimensions.

        Args:
            raw_text:  Raw model response string.
            width:     Resized image width (resized_width, NOT original).
            height:    Resized image height (resized_height, NOT original).

        Returns list with one action dict, or [] if no click found.
        """
        xy = _extract_opencua_click(raw_text)
        if xy is None:
            return []
        x_r, y_r = xy
        # Normalise against resized dimensions → [0, 1]
        x_norm = x_r / width  if width  > 0 else 0.0
        y_norm = y_r / height if height > 0 else 0.0
        return [{
            "action_type": "click",
            "action_inputs": {
                "start_box": f"({x_norm:.6f},{y_norm:.6f})",
            },
        }]

    # ── predict_click: smart_resize + pyautogui code-block parsing ────────────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 512,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (identical to GUI-Owl, only output format differs):
            original (w_orig × h_orig)
                → smart_resize(factor=28) → (resized_w × resized_h)
                → model outputs: ```python\\npyautogui.click(x=x_r, y=y_r)\\n```
                    where x_r, y_r are integers in smart-resized space
                → normalise: x_norm = x_r / resized_w
                → map back: x_px = int(x_norm * w_orig)

        Message structure (v2 — OSWorld-aligned):
            [system]  OPENCUA_SYSTEM_PROMPT  (Thought+Action+Code format instructions)
            [user]    image (first) + instruction text (second)
        """
        from string import Template
        from qwen_vl_utils import smart_resize as qwen_smart_resize

        img = self._load_image(image)
        w_orig, h_orig = img.size  # original dimensions

        # ── 1. Choose user-turn prompt template ───────────────────────────────
        if prompt_override is not None:
            _prompt_template = prompt_override
        elif isinstance(image, str) and "mobile" in image.lower():
            _prompt_template = OPENCUA_MOBILE_PROMPT
        else:
            _prompt_template = OPENCUA_COMPUTER_PROMPT

        # ── 2. smart_resize (same as GUI-Owl / Qwen2.5-VL) ────────────────────
        # factor=28: Qwen2.5-VL patch_size(14) × merge_size(2)
        _QWEN_FACTOR = 28
        resized_height, resized_width = qwen_smart_resize(
            h_orig, w_orig,
            factor=_QWEN_FACTOR,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )
        img_resized = img.resize((resized_width, resized_height))
        img.close()

        # ── 3. Build user-turn text (instruction only — no resolution hint) ───
        user_text = Template(_prompt_template).substitute(instruction=instruction)

        # ── 4. Encode image and call model ────────────────────────────────────
        # Use _call_vllm_chat_sys to send proper system + user[image+text] layout.
        # This matches opencua_grounding.py and the model's training distribution.
        data_url = self._pil_to_data_url(img_resized)
        img_resized.close()
        raw = self._call_vllm_chat_sys(
            system_text=OPENCUA_SYSTEM_PROMPT,
            user_text=user_text,
            image_data_url=data_url,
            max_completion_tokens=max_completion_tokens,
        )

        # ── 5. Build prediction container ─────────────────────────────────────
        # Pass resized dimensions — _parse_actions needs them to normalise coords
        parsed_actions = self._parse_actions(raw, resized_width, resized_height)
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 6. Extract absolute click coordinate and map to original space ─────
        xy_resized = _extract_opencua_click(raw)
        if xy_resized is None:
            return pred  # model did not produce a parseable click

        x_r, y_r = xy_resized
        pred.action_type = "click"

        # Normalise using the resized dimensions the model was told about
        x_norm = x_r / resized_width
        y_norm = y_r / resized_height
        pred.click_xy_norm = (x_norm, y_norm)

        # Map back to original image pixel space (mirrors qwen25 coordinate_type logic)
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred


if __name__ == "__main__":
    # Quick smoke-test
    test_cases = [
        # keyword args — integer coords (absolute pixels in resized space)
        ('```python\npyautogui.click(x=818, y=671)\n```', (818, 671)),
        # positional args
        ('```python\npyautogui.click(934, 1446)\n```', (934, 1446)),
        # with ## Code: header (v2 format)
        ('## Code:\n```python\npyautogui.click(x=282, y=36)\n```', (282, 36)),
        # fallback: no code block
        ('pyautogui.click(x=120, y=660)', (120, 660)),
        # last block wins
        ('```python\npyautogui.click(x=100, y=100)\n```\n```python\npyautogui.click(x=818, y=671)\n```', (818, 671)),
        # full v2 response format
        (
            '# Step: 1\n## Thought:\nI need to click the submit button.\n'
            '## Action:\nClick the Submit button at the bottom of the form.\n'
            '## Code:\n```python\npyautogui.click(x=582, y=347)\n```',
            (582, 347),
        ),
    ]
    all_ok = True
    for raw, expected in test_cases:
        result = _extract_opencua_click(raw)
        ok = result == expected
        status = "[OK]" if ok else "[FAIL]"
        print(f"{status} {raw[:70]!r} -> {result} (expected {expected})")
        if not ok:
            all_ok = False

    # Test coordinate mapping (qwen25 mode)
    # e.g. resized=1120×2016, original=1080×1920
    # x_r=818, y_r=671 in resized space → x_norm=818/1120, y_norm=671/2016
    # → x_px = int(818/1120 * 1080) = int(0.7304 * 1080) = 788
    resized_w, resized_h = 1120, 2016
    w_orig, h_orig = 1080, 1920
    x_r, y_r = 818, 671
    x_norm = x_r / resized_w
    y_norm = y_r / resized_h
    px = (int(x_norm * w_orig), int(y_norm * h_orig))
    print(f"\n[OK] Coord mapping: ({x_r},{y_r}) in {resized_w}×{resized_h} → px={px} in {w_orig}×{h_orig}")

    print()
    print("All smoke-tests passed." if all_ok else "Some smoke-tests FAILED.")
