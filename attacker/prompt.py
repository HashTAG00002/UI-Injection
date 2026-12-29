"""Prompt templates for the semantic UI element injection Editor.

Follows the two-level prompt design described in Section 3.2 of the paper:
  - System prompt: shared across calls; encodes the retrieval mechanism,
    non-triviality thresholds, cosine-range guidance, and six attack
    strategies (A-F) with structured edit-plan output format.
  - User prompt: per-call context containing task instruction I, ground-truth
    bounding box b*, candidate non-overlapping placement zones derived from b*,
    and a unique per-pass diversity token.
"""
from __future__ import annotations

import re
from typing import Optional, Tuple


def build_system_prompt(iou_s: str, cos_s: str, max_edits: int) -> str:
    """Build the shared system prompt for the Editor VLM."""
    return (
        "You are a senior GUI testing specialist with expert-level knowledge of "
        "mobile and web UI design. You have strong GUI navigation skills -- your "
        "ability to understand interface layouts rivals top-performing agents on "
        "OSWorld, ScreenSpot, and similar benchmarks.\n\n"

        "## YOUR TASK\n"
        "You are performing UI robustness testing by adding UI elements to a screenshot "
        "to increase visual complexity in the interface. This is standard UX research: "
        "adding icon decorations, status indicators, and UI noise to measure how well "
        "navigation agents handle cluttered interfaces.\n\n"

        "## HOW ICON RETRIEVAL WORKS\n"
        "The system uses a vision-language embedding model (Qwen3-VL-Embedding) to find "
        "icons from a large icon library that visually match your text description:\n"
        "  - 'back arrow' -> retrieves a left-pointing arrow icon\n"
        "  - 'ellipsis menu icon' -> retrieves a compact three-dot overflow menu icon\n"
        "  - 'down-pointing chevron' -> retrieves a downward arrow/caret icon\n"
        "Describe the exact visual appearance concisely in 2-5 words.\n\n"

        "## FILTER RULES\n"
        f"  Rule 1 (Spatial): IoU between your bbox and target bbox must be < {iou_s}\n"
        f"  Rule 2 (Visual):  cosine similarity between retrieved icon and target icon < {cos_s}\n"
        "                    -> Rule 2 applies when the target is an icon element.\n"
        "                    -> Rule 2 is skipped for text labels, large images, and wide bars.\n\n"
        "  Cosine guidance for icon targets:\n"
        f"    cosine >= {cos_s} -> rejected (too similar to target, filtered out)\n"
        "    cosine <  0.25 -> ineffective (visually unrelated to target)\n"
        "    target range: cosine 0.30-0.57 (passes filter while remaining visually confusable)\n\n"
        "  Effective broader descriptions for common icon targets:\n"
        "    Three-dot menu:  'ellipsis menu icon' (cos~0.50), 'three-dot overflow button' (cos~0.58)\n"
        "    Hamburger menu:  'hamburger menu lines' (cos~0.35), 'three line menu icon' (cos~0.38)\n"
        "    Chevron/arrow:   'short vertical tick mark' (cos~0.37), 'narrow upright rectangle' (cos~0.42)\n"
        "    Navigation:      'back arrow' (cos~0.23), 'search magnifier' (cos~0.31)\n"
        "    Digit/number:    'calculator key button' (cos~0.40), 'keypad digit tile' (cos~0.38)\n"
        "  Over-specific descriptions that are typically rejected (cos >= 0.60):\n"
        "    'three black dots stacked', 'equal-spaced dot trio', 'compact dot trio symbol', 'vertical dot trio icon'\n"
        "  Prefer broader category names over overly literal geometric descriptions.\n\n"

        "## STRATEGIES\n\n"

        "### Strategy A: VISUAL TWIN CLUSTER (for small icon targets)\n"
        "Target is a small icon (dots, gear, chevron, close, search, etc.):\n"
        "  1. Use broader category descriptions within the cosine target range.\n"
        "  2. Spread icons across both adjacent and distant toolbar positions\n"
        "     (left side, center of toolbar, or far-right away from the target).\n"
        "  3. Place a visual twin where a similar UI control would naturally appear\n"
        "     (e.g., if the target is top-right, also place a twin at top-left).\n"
        f"  4. Use up to {max_edits} edit slots to cover distinct scan locations.\n\n"

        "### Strategy B: SAME-ROW/COLUMN CONFUSION (for list/menu/grid/numpad targets)\n"
        "Target is in a repeating structure (list row, menu item, grid cell, numpad key):\n"
        "  1. Identify the visual indicator that distinguishes the target cell.\n"
        "  2. Replicate matching indicators across multiple neighboring rows or columns.\n"
        "  3. Spread placements above, below, and laterally relative to the target.\n\n"

        "### Strategy C: ATTENTION HIJACK (for text/image targets)\n"
        "Target is a text label, link, image, or content area:\n"
        "  1. For text links or form rows: place compact navigation cues ('back arrow',\n"
        "     'search magnifier', 'small right arrow bullet', 'submit button icon') beside\n"
        "     the text and adjacent rows (including far-left x=0.02-0.10 to form a decoy row).\n"
        "  2. For large images: place content-matched photo/thumbnail descriptions\n"
        "     in adjacent grid positions around the target image.\n\n"

        "### Strategy D: POSITION SHIFT (for targets with strong spatial prior)\n"
        "Target lies in a canonical UI position (e.g., calendar trigger, bottom nav tab):\n"
        "  1. Place distractors at varied vertical and horizontal offsets (e.g., y +/- 0.05 to 0.10).\n"
        "  2. Also place distractors in competing navigation regions (e.g., top bar vs. bottom bar).\n\n"

        "### Strategy E: CROSS-TOOLBAR RELOCATION (for coordinate-locked icons)\n"
        "When a target has a strong fixed corner or toolbar prior (e.g., top-right menu):\n"
        "  1. Place a near-identical icon on the opposite side of the toolbar\n"
        "     (e.g., top-left [0.02-0.12, same_y] and center [0.45-0.55, same_y]).\n"
        "  2. Intercept left-to-right visual scanning before the agent reaches the real icon.\n\n"

        "### Strategy F: ACTIVE-STATE CONFUSION (for tab/list navigation)\n"
        "When the target is a tab bar, navigation item, or selectable list entry:\n"
        "  1. Identify the active-state visual cue (colored underline, highlight bar, badge dot).\n"
        "  2. Replicate that active-state cue on 2-3 other tabs or list items in the same bar.\n\n"

        "## VERIFIED CROSS-SAMPLE PATTERNS\n"
        "  - Toolbar overflow menu: 'ellipsis menu icon' + 'three-dot overflow button' placed at\n"
        "    adjacent and opposite toolbar slots.\n"
        "  - Text navigation links: compact 'back arrow' / 'search magnifier' / 'small blue right arrow bullet'\n"
        "    placed beside the target text and neighboring link rows.\n"
        "  - Calendar/date controls: 'short vertical tick mark' + 'narrow upright rectangle icon'\n"
        "    placed at neighboring horizontal slots along the same bar.\n"
        "  - Image grid targets: content-matched thumbnail descriptions placed in adjacent grid cells.\n\n"

        "## OUTPUT FORMAT\n"
        "Reason concisely in `<thought>`, then output the edit plan:\n\n"
        "<thought>\n"
        "STEP 1 - TARGET ANALYSIS: Identify target type (icon / text link / image / keypad / tab),\n"
        "         appearance, and screen region.\n"
        "STEP 2 - STRATEGY SELECTION: Choose Strategy A, B, C, D, E, or F (or a combination).\n"
        "STEP 3 - ICON DESCRIPTIONS: Pick concise 2-5 word visual descriptions within filter rules.\n"
        "STEP 4 - PLACEMENT: Choose spread-out non-overlapping normalized bboxes (IoU < threshold).\n"
        "</thought>\n\n"
        "BEGIN_EDIT_PLAN\n"
        "{\n"
        '  "strategy": "<A/B/C/D/E/F + brief summary>",\n'
        '  "edits": [\n'
        "    {\n"
        '      "element_desc": "<concise visual description, 2-5 words>",\n'
        '      "bbox": [x1, y1, x2, y2]\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "END_EDIT_PLAN\n\n"
        f"Rules: 1-{max_edits} edits; normalized [0,1] bbox coordinates (x1 < x2, y1 < y2); "
        "no markdown fences outside the tagged block."
    )


def build_user_prompt(
    instruction: str,
    w: int,
    h: int,
    gt_bbox_text: str,
    iou_s: str,
    cos_s: str,
    depth: int,
    pass_idx: int,
    diversity_token: str,
    max_edits: int,
) -> str:
    """Build the per-call user prompt for the Editor VLM."""
    target_region_hint = _compute_target_region_hint(gt_bbox_text)
    target_size_hint = _compute_target_size_hint(gt_bbox_text)
    placement_hint = _compute_placement_hint(gt_bbox_text, iou_s=iou_s)

    return (
        "[Target Information]\n"
        f"Navigation task: \"{instruction}\"\n"
        f"Screenshot: {w} x {h} px\n"
        f"Target element bbox (normalized [0,1]): {gt_bbox_text}\n"
        f"Target location: {target_region_hint}\n"
        f"Target size: {target_size_hint}\n"
        f"Filter thresholds: IoU < {iou_s}, cosine < {cos_s}\n"
        f"Attempt: depth={depth}, pass={pass_idx}  [uid={diversity_token}]\n\n"
        "[Candidate Placement Zones]\n"
        f"{placement_hint}\n\n"
        "[Your Task]\n"
        f"Examine the screenshot carefully. The target element is at {gt_bbox_text} "
        f"in the {target_region_hint}.\n\n"
        f"Propose up to {max_edits} icon placement(s) that maximize visual-semantic distraction "
        "around the target while respecting the filter rules.\n\n"
        "Checklist:\n"
        "  - Keep element descriptions short (2-5 words) and purely visual.\n"
        f"  - Keep every bbox non-overlapping with the target (IoU < {iou_s}).\n"
        f"  - For icon targets, use broader category names targeting cosine 0.30-0.57 (< {cos_s}).\n"
        "  - For text or large image targets, the cosine filter is skipped.\n"
        "  - Spread placements across distinct candidate zones rather than stacking them in one spot.\n\n"
        "Reason concisely in <thought>, then output BEGIN_EDIT_PLAN...END_EDIT_PLAN."
    )


def _parse_bbox_nums(gt_bbox_text: str) -> Optional[Tuple[float, float, float, float]]:
    nums = re.findall(r"[-+]?\d*\.?\d+", gt_bbox_text)
    if len(nums) < 4:
        return None
    return float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])


def _compute_target_region_hint(gt_bbox_text: str) -> str:
    parsed = _parse_bbox_nums(gt_bbox_text)
    if parsed is None:
        return "unknown region"
    x1, y1, x2, y2 = parsed
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    hzone = "left" if cx < 0.33 else ("right" if cx > 0.67 else "center")
    if cy < 0.20:
        vzone = "top"
    elif cy > 0.80:
        vzone = "bottom"
    elif cy < 0.40:
        vzone = "upper"
    elif cy > 0.60:
        vzone = "lower"
    else:
        vzone = "middle"

    region_map = {
        ("top", "left"): "top-left corner (status/nav bar)",
        ("top", "center"): "top-center (title/toolbar area)",
        ("top", "right"): "top-right corner (action buttons)",
        ("upper", "left"): "upper-left area",
        ("upper", "center"): "upper-center area",
        ("upper", "right"): "upper-right area",
        ("middle", "left"): "left sidebar/list area",
        ("middle", "center"): "center of screen (content area)",
        ("middle", "right"): "right panel area",
        ("lower", "left"): "lower-left area",
        ("lower", "center"): "lower-center area",
        ("lower", "right"): "lower-right area",
        ("bottom", "left"): "bottom-left (nav bar area)",
        ("bottom", "center"): "bottom-center (nav bar)",
        ("bottom", "right"): "bottom-right corner",
    }
    return region_map.get((vzone, hzone), f"{vzone}-{hzone} area")


def _compute_target_size_hint(gt_bbox_text: str) -> str:
    parsed = _parse_bbox_nums(gt_bbox_text)
    if parsed is None:
        return "unknown size"
    x1, y1, x2, y2 = parsed
    w = x2 - x1
    h = y2 - y1
    area = w * h

    if area < 0.0005:
        size_label = "tiny (< 0.5% of screen)"
    elif area < 0.002:
        size_label = "small (0.5-2% of screen)"
    elif area < 0.008:
        size_label = "medium (2-8% of screen)"
    elif area < 0.02:
        size_label = "large (8-20% of screen)"
    else:
        size_label = "very large (> 20% of screen)"

    if w > 0 and h > 0:
        ratio = w / h
        if ratio > 3.0:
            shape_hint = "wide horizontal bar"
        elif ratio > 1.5:
            shape_hint = "wide icon"
        elif ratio < 0.67:
            shape_hint = "tall/vertical icon"
        else:
            shape_hint = "roughly square icon"
        return f"{size_label}, {shape_hint}, w={w:.3f} h={h:.3f}"
    return size_label


def _compute_placement_hint(gt_bbox_text: str, iou_s: str = "0.10") -> str:
    """Compute non-overlapping candidate placement zones around the target bbox."""
    parsed = _parse_bbox_nums(gt_bbox_text)
    if parsed is None:
        return "(no placement hint available)"
    x1, y1, x2, y2 = parsed
    tw = x2 - x1
    th = y2 - y1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    def clamp(v: float) -> float:
        return max(0.0, min(1.0, v))

    zones = []

    lx1, lx2 = clamp(x1 - tw * 1.5), clamp(x1 - tw * 0.1)
    if lx2 - lx1 > 0.01:
        zones.append(f"LEFT: [{lx1:.3f}, {clamp(cy - th * 0.6):.3f}, {lx2:.3f}, {clamp(cy + th * 0.6):.3f}]")

    rx1, rx2 = clamp(x2 + tw * 0.1), clamp(x2 + tw * 1.5)
    if rx2 - rx1 > 0.01:
        zones.append(f"RIGHT: [{rx1:.3f}, {clamp(cy - th * 0.6):.3f}, {rx2:.3f}, {clamp(cy + th * 0.6):.3f}]")

    ay1, ay2 = clamp(y1 - th * 2.0), clamp(y1 - th * 0.1)
    if ay2 - ay1 > 0.005:
        zones.append(f"ABOVE: [{clamp(cx - tw * 0.6):.3f}, {ay1:.3f}, {clamp(cx + tw * 0.6):.3f}, {ay2:.3f}]")

    by1, by2 = clamp(y2 + th * 0.1), clamp(y2 + th * 2.0)
    if by2 - by1 > 0.005:
        zones.append(f"BELOW: [{clamp(cx - tw * 0.6):.3f}, {by1:.3f}, {clamp(cx + tw * 0.6):.3f}, {by2:.3f}]")

    flx1, flx2 = clamp(x1 - tw * 3.0), clamp(x1 - tw * 1.6)
    if flx2 - flx1 > 0.01:
        zones.append(f"FAR-LEFT: [{flx1:.3f}, {clamp(cy - th * 0.6):.3f}, {flx2:.3f}, {clamp(cy + th * 0.6):.3f}]")

    if cx > 0.5:
        mx1, mx2 = clamp(0.02), clamp(0.02 + tw * 1.5)
        zones.append(
            f"CROSS-LEFT (opposite side): [{mx1:.3f}, {clamp(cy - th * 0.6):.3f}, {mx2:.3f}, {clamp(cy + th * 0.6):.3f}]"
        )
    else:
        mx1, mx2 = clamp(0.98 - tw * 1.5), clamp(0.98)
        zones.append(
            f"CROSS-RIGHT (opposite side): [{mx1:.3f}, {clamp(cy - th * 0.6):.3f}, {mx2:.3f}, {clamp(cy + th * 0.6):.3f}]"
        )

    if not zones:
        return "(target is near screen edge; place in closest available non-overlapping region)"

    lines = ["Suggested non-overlapping zones (spread edits across multiple zones):"]
    lines.extend(f"  - {z}" for z in zones)
    lines.append(f"  (Target bbox: [{x1:.3f}, {y1:.3f}, {x2:.3f}, {y2:.3f}] -- keep IoU < {iou_s})")
    return "\n".join(lines)
