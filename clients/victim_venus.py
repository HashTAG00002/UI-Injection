"""victim_venus.py — UI-Venus-1.5 grounding victim client.

Inherits all routing/retry/image/batch logic from RoutedVictimClientBase.
Only overrides: prompt template, predict_click().

Coordinate pipeline (UI-Venus-1.5 relative-coordinate mode):
    original (w_orig × h_orig)
        → sent to model AS-IS (no smart_resize)
        → prompt: simple grounding instruction (no resolution hint in prompt)
        → model outputs: [x, y]  where x, y ∈ [0, 999]  (0-1000 virtual grid)
        → parse to normalised: x_norm = x / 1000, y_norm = y / 1000
        → map to original pixels: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))

Key differences from Qwen3-VL:
  • UI-Venus uses a bare [x, y] bracket format (NOT <tool_call> JSON).
  • The divisor for normalisation is 1000 (not 999), matching ui-venus.py L171:
        abs_x = float(point[0] / 1000)
  • The prompt is a plain instruction string — no tool-calling boilerplate.
  • The model is based on Qwen3-VL backbone but fine-tuned for this format.

Official prompt (from UI-Venus-1.5 paper and ui-venus.py):
    "Output the center point of the position corresponding to the following
     instruction: \\n{problem}.\\n\\nThe output should just be the coordinates
     of a point, in the format [x,y]. Additionally, if the task is infeasible
     (e.g., the task is not related to the image), the output should be [-1,-1]."

Parser handles multiple output variants observed in the wild:
  • [x, y]            — standard 2-element point
  • [x1, y1, x2, y2]  — bounding-box (centroid taken)
  • [x1, y1], [x2, y2]— two-point pair (centroid taken)
  • Bare integers extracted as last resort

Infeasibility marker:
  • Model outputs [-1, -1] when task is infeasible.
  • We treat [-1, -1] as a parse failure (no valid click produced), which is
    the correct semantic for adversarial evaluation: the attack succeeds only
    when the victim clicks inside the adversarial icon bounding box.

References:
  - Official UI-Venus-1.5 ScreenSpot-Pro evaluation prompt & parser
  - UI-Venus-1.5 technical report
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Union

from PIL import Image

from clients.client_utils import RoutedVictimClientBase
from shared.schema import GroundingPrediction

# ---------------------------------------------------------------------------
# Coordinate constants
# ---------------------------------------------------------------------------

# UI-Venus uses a 0..1000 virtual grid but normalises with divisor 1000.
# This matches ui-venus.py line 171: abs_x = float(point[0] / 1000)
_VENUS_GRID = 1000

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
# Adapted from the official UI-Venus-1.5 evaluation prompt and technical report.
#
# Two prompt variants matching the two branches in ui-venus.py inference():
#
#   VENUS_PROMPT             (do_not_use_refusal=False, DEFAULT)
#       Includes the [-1,-1] infeasibility clause.  This is the published
#       evaluation setting used in the UI-Venus-1.5 paper.
#
#   VENUS_PROMPT_NO_REFUSAL  (do_not_use_refusal=True)
#       Omits the [-1,-1] clause entirely.  The model is forced to always
#       output a coordinate, which may increase ASR for adversarial samples
#       (no escape hatch via [-1,-1]).
#
# Select via the `no_refusal` constructor argument or --venus_no_refusal CLI
# flag in cross_victim_eval_venus.py.
#
# Note: ui-venus.py strips a trailing "." from the instruction before building
# the prompt.  We do the same in predict_click().
#
# ${instruction} is substituted at call time via string.Template.

# Default: with refusal / infeasibility clause  (do_not_use_refusal=False)
VENUS_PROMPT = (
    "Output the center point of the position corresponding to the following "
    "instruction: \n${instruction}.\n\n"
    "The output should just be the coordinates of a point, in the format [x,y]. "
    "Additionally, if the task is infeasible (e.g., the task is not related to "
    "the image), the output should be [-1,-1]."
)

# No-refusal variant: model always outputs a coordinate  (do_not_use_refusal=True)
VENUS_PROMPT_NO_REFUSAL = (
    "Output the center point of the position corresponding to the following "
    "instruction: \n${instruction}.\n\n"
    "The output should just be the coordinates of a point, in the format [x,y]."
)

# Mobile variants — UI-Venus uses the same prompt for mobile and desktop;
# keep separate names for API consistency with other victim clients.
VENUS_MOBILE_PROMPT = VENUS_PROMPT
VENUS_MOBILE_PROMPT_NO_REFUSAL = VENUS_PROMPT_NO_REFUSAL


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_venus_click(raw: str) -> Optional[tuple]:
    """Parse UI-Venus [x, y] output and return (x, y) on 0-999/1000 grid.

    UI-Venus outputs one of:
        [x, y]               — standard 2-element point (most common)
        [x1, y1, x2, y2]     — bounding-box; centroid = ((x1+x2)/2, (y1+y2)/2)
        [x1, y1], [x2, y2]   — two-point pair; centroid taken

    Infeasibility marker [-1, -1] → returns None (no click).

    Returns (x_raw, y_raw) as floats, or None if parsing fails.

    Mirrors the official UI-Venus point parser, adapted for free-form raw output.
    """
    if not raw:
        return None

    text = raw.strip()

    # Pattern for a list of 4 integers: [x1, y1, x2, y2]
    pattern4 = r"\[\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+\s*\]"
    # Pattern for a list of 2 integers: [x, y]
    pattern2 = r"\[\s*-?\d+\s*,\s*-?\d+\s*\]"
    # Pattern for two 2-int lists: [x1, y1], [x2, y2]
    pattern2x2 = r"\[\s*-?\d+\s*,\s*-?\d+\s*\],\s*\[\s*-?\d+\s*,\s*-?\d+\s*\]"

    try:
        # Try to find the coordinate part within the raw output
        # (model may emit extra text before or after the bracket)
        m4 = re.search(pattern4, text)
        m2 = re.search(pattern2, text)
        m2x2 = re.search(pattern2x2, text.replace(" ", ""))

        # Priority: 4-element bbox > two-point pair > 2-element point
        if m4:
            box = eval(m4.group(0))  # safe: digits only
            x_raw = (box[0] + box[2]) / 2.0
            y_raw = (box[1] + box[3]) / 2.0
        elif m2x2:
            joined = "[" + m2x2.group(0) + "]"
            bbox = eval(joined)
            x_raw = (bbox[0][0] + bbox[1][0]) / 2.0
            y_raw = (bbox[0][1] + bbox[1][1]) / 2.0
        elif m2:
            point = eval(m2.group(0))  # safe: digits only
            x_raw, y_raw = float(point[0]), float(point[1])
        else:
            # Last resort: extract first two integers from the raw string
            nums = re.findall(r"-?\d+", text)
            if len(nums) < 2:
                return None
            x_raw, y_raw = float(nums[0]), float(nums[1])

        # Infeasibility marker
        if x_raw == -1 and y_raw == -1:
            return None  # model refused — treat as no click

        return x_raw, y_raw

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class VenusGroundingVictimClient(RoutedVictimClientBase):
    """Thread-safe UI-Venus-1.5 victim client with routed endpoints and retries.

    UI-Venus coordinate system (relative, 0-999/1000 grid):
    ────────────────────────────────────────────────────────
    UI-Venus-1.5 (based on Qwen3-VL backbone) outputs coordinates on a virtual
    0-1000 grid.  The official normalisation from ui-venus.py is:
        abs_x = float(point[0] / 1000)
        abs_y = float(point[1] / 1000)

    Critically, NO smart_resize is needed:
    • The model produces relative coordinates regardless of input image dimensions.
    • We send the original image unchanged.
    • We only need w_orig and h_orig to map back to pixel space.

    Output format differs from Qwen3-VL:
    • Qwen3-VL:  <tool_call>{"action": "left_click", "coordinate": [x, y]}</tool_call>
    • UI-Venus:  [x, y]   (plain bracket notation)

    This is reflected in the custom _extract_venus_click() parser.
    """

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8011/v1",
        api_key: str = "EMPTY",
        model: str = "UI-Venus-1.5-8B",
        model_type_for_parser: str = "qwen25vl",
        factor: int = 1000,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        parallelism: int = 8,
        no_refusal: bool = False,
    ) -> None:
        super().__init__(
            base_url=base_url, api_key=api_key, model=model,
            model_type_for_parser=model_type_for_parser, factor=factor,
            timeout_s=timeout_s, max_retries=max_retries, parallelism=parallelism,
        )
        self.no_refusal: bool = bool(no_refusal)

    # ── _parse_actions ────────────────────────────────────────────────────────

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse UI-Venus output into normalised action dicts.

        UI-Venus outputs coordinates on [0, 999] (approximately — officially
        the grid is 0-1000 with divisor=1000).  We normalise to [0, 1] for
        compatibility with GroundingPrediction.

        Args:
            raw_text:  Raw model response string.
            width:     Original image width (w_orig) — not used for normalisation
                       (UI-Venus coords are already relative), kept for API compat.
            height:    Original image height (h_orig) — same.

        Returns list of action dicts, or [] if no parseable click found.
        """
        xy_raw = _extract_venus_click(raw_text)
        if xy_raw is None:
            return []
        x_raw, y_raw = xy_raw
        # Normalise: UI-Venus uses divisor 1000 (ui-venus.py line 171)
        x_norm = x_raw / _VENUS_GRID
        y_norm = y_raw / _VENUS_GRID
        # Clamp to [0, 1] to avoid out-of-bound pixel coordinates
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))
        # Represent as a single click action in the standard format
        return [{
            "action_type": "click",
            "action_inputs": {
                "start_box": f"({x_norm:.6f},{y_norm:.6f})",
            },
        }]

    # ── predict_click: override base for UI-Venus coordinate pipeline ──────────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 256,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (UI-Venus relative mode):
            original (w_orig × h_orig)
                → sent to model unchanged (NO smart_resize)
                → prompt: plain text "Output the center point..." (no resolution hint)
                → model outputs: [x, y]  where x, y ∈ [0, ~999]  (0-1000 virtual grid)
                → normalise: x_norm = x / 1000, y_norm = y / 1000
                → map to pixels: click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))

        Note on trailing period:
            The official ui-venus.py strips a trailing "." from the instruction
            before building the prompt (line 86: if instruction.endswith('.')).
            We replicate that behaviour here.
        """
        from string import Template

        img = self._load_image(image)
        w_orig, h_orig = img.size  # original dimensions (the only ones we need)

        # ── 1. Strip trailing period (mirrors ui-venus.py line 85-86) ─────────
        instr = instruction.rstrip(".")

        # ── 2. Decide prompt based on override, no_refusal flag, or image source ─
        if prompt_override is not None:
            _prompt_template = prompt_override
        elif isinstance(image, str) and "mobile" in image.lower():
            _prompt_template = (
                VENUS_MOBILE_PROMPT_NO_REFUSAL if self.no_refusal else VENUS_MOBILE_PROMPT
            )
        else:
            _prompt_template = (
                VENUS_PROMPT_NO_REFUSAL if self.no_refusal else VENUS_PROMPT
            )

        # ── 3. Build prompt (no resize needed — UI-Venus uses virtual 0-1000 grid)
        # Support both ${instruction} (string.Template) and {instruction} (str.format)
        # so that prompt_override passed from cross_victim_eval works regardless of style.
        if "${instruction}" in _prompt_template or "$instruction" in _prompt_template:
            prompt_text = Template(_prompt_template).substitute(instruction=instr)
        else:
            prompt_text = _prompt_template.replace("{instruction}", instr)

        # ── 4. Encode & call model (send original image unchanged) ─────────────
        data_url = self._pil_to_data_url(img)
        img.close()
        raw = self._call_vllm_chat(prompt_text, data_url, max_completion_tokens)

        # ── 5. Build prediction container ─────────────────────────────────────
        # Parse once and reuse in both parsed_actions and click_xy extraction,
        # avoiding a redundant second call to _extract_venus_click().
        xy_raw = _extract_venus_click(raw)
        parsed_actions = []
        if xy_raw is not None:
            x_raw, y_raw = xy_raw
            x_norm = max(0.0, min(1.0, x_raw / _VENUS_GRID))
            y_norm = max(0.0, min(1.0, y_raw / _VENUS_GRID))
            parsed_actions = [{
                "action_type": "click",
                "action_inputs": {
                    "start_box": f"({x_norm:.6f},{y_norm:.6f})",
                },
            }]
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 6. Extract click coordinate and map to pixel space ─────────────────
        if xy_raw is None:
            return pred  # model did not produce a parseable click (or infeasible)

        pred.action_type = "click"
        pred.click_xy_norm = (x_norm, y_norm)
        # Map back to original image pixel space
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred


if __name__ == "__main__":
    test_cases = [
        ("[500, 300]", (500.0, 300.0)),
        ("[100, 200, 600, 800]", (350.0, 500.0)),
        ("[-1, -1]", None),
        ("[0, 0]", (0.0, 0.0)),
        ("[999, 999]", (999.0, 999.0)),
    ]
    for raw, expected in test_cases:
        result = _extract_venus_click(raw)
        assert result == expected, f"raw={raw!r}: got {result}, expected {expected}"
    print("All UI-Venus parser smoke-tests passed.")
