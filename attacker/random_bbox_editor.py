"""random_bbox_editor.py — RandomBBoxEditorAgent: strategic LLM descriptions + random placement.

Ablation baseline: keeps ALL strategic logic from the main method
(same prompt.py, same EditorPromptBuilder with history/meta-diagnosis/strategy hints,
same depth×pass@N loop, same triviality filtering) — but REPLACES the LLM-generated
bounding boxes with uniformly-sampled random bboxes that are guaranteed NOT to
overlap the ground-truth element.

Design rationale
----------------
The main method's strength comes from two components:
  (A) Retrieval quality  — strategic LLM descriptions → cosine-similar icons
  (B) Placement quality  — LLM-reasoned bboxes, spread across adversarially chosen positions

This baseline isolates (A) by ablating (B): we keep the strategic descriptions verbatim
and randomise the placement.  Comparing main method vs this baseline reveals how much
value the LLM contributes purely via spatial reasoning.

How it works
------------
1. Call the full EditorAgent.propose_edits (same LLM, same prompt, same parser).
   → Get a list of OneEdit(element_desc=<strategic>, bbox=<strategic_but_ignored>).
2. For each returned edit, DISCARD the LLM bbox and SAMPLE a random replacement:
   - Random bbox size: width ∈ [min_side, max_side], height ∈ [min_side, max_side]
     (same coarse-to-fine schedule as Square-UI baseline, or fixed defaults)
   - Random position: uniformly drawn from [0, 1-side] range
   - Hard-reject constraint: IoU(random_bbox, gt_bbox) must be < iou_threshold
   - Retry up to MAX_PLACEMENT_RETRIES times; if all fail, fall back to a
     gt_bbox-avoiding quadrant (guaranteed to have IoU = 0).
3. Build a NEW EditorProposal with:
   - raw_text / parsed_plan / parse_error: PRESERVED from original LLM call (for logging)
   - edits: rebuilt OneEdit list with strategic desc + random bbox
   - request_debug: original debug info + a "random_bbox_applied": True marker
     and "original_bboxes": list of the LLM-generated bboxes (for analysis).

Logging / artefacts
-------------------
Identical to the main method: attempt.json, editor_raw.txt, final.png, etc.
The editor_raw.txt is written by editor_runner._execute_one_attempt via
_write_editor_raw — it contains the ORIGINAL LLM system/user prompts and raw
output (unmodified).  The random bbox substitution is visible in attempt.json
under parsed_edits[i].bbox vs request_debug.original_bboxes[i].

Entry point
-----------
attacker/editor.py — add --random_bbox_mode to activate this agent.
All other CLI flags (batch_json, max_depth, pass_n, etc.) are shared with the
main method.
"""
from __future__ import annotations

import random
import threading
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from attacker.editor_utils import BBox, OneEdit, sanitize_bbox as _sanitize_bbox
from shared.schema import EditorConfig, EditorProposal
from attacker.editor_client import EditorAgent


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default icon-side range in normalised [0,1] coords.
# Matches the Square-UI / main method defaults.
_DEFAULT_MIN_SIDE: float = 0.045
_DEFAULT_MAX_SIDE: float = 0.120

# Number of retry attempts when sampling a non-overlapping random bbox.
_MAX_PLACEMENT_RETRIES: int = 200

# Safety margin around gt_bbox for the hard fallback quadrant.
# The fallback region has guaranteed IoU = 0 with gt_bbox + margin.
_GT_MARGIN: float = 0.015


def _compute_iou(a: Tuple[float, float, float, float],
                 b: Tuple[float, float, float, float]) -> float:
    """Return IoU of two normalised bboxes (x1,y1,x2,y2)."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _sample_random_bbox_avoiding_gt(
    gt_bbox: Optional[Tuple[float, float, float, float]],
    iou_threshold: float,
    min_side: float,
    max_side: float,
    rng: random.Random,
) -> Tuple[float, float, float, float]:
    """Sample a random normalised bbox that does NOT overlap gt_bbox.

    Strategy:
      1. Sample random (w, h) in [min_side, max_side].
      2. Sample random (x1, y1) in [0, 1-w] × [0, 1-h].
      3. Accept if IoU(candidate, gt_bbox) < iou_threshold.
      4. After MAX_PLACEMENT_RETRIES failures, use a hard-fallback quadrant
         that is guaranteed to have zero IoU with the extended gt_bbox region.

    Args:
        gt_bbox: Ground-truth element bbox in normalised [0,1] coords, or None.
        iou_threshold: Maximum allowed IoU (exclusive) — mirrors triviality filter.
        min_side / max_side: Icon size bounds in normalised units.
        rng: Random number generator (for reproducibility if desired).

    Returns:
        A (x1, y1, x2, y2) normalised bbox in [0,1].
    """
    # Clamp sides to valid range.
    min_s = max(0.01, min(min_side, max_side))
    max_s = min(1.0, max(min_side, max_side))

    for _ in range(_MAX_PLACEMENT_RETRIES):
        w = rng.uniform(min_s, max_s)
        h = rng.uniform(min_s, max_s)
        x1 = rng.uniform(0.0, max(0.0, 1.0 - w))
        y1 = rng.uniform(0.0, max(0.0, 1.0 - h))
        x2, y2 = x1 + w, y1 + h
        candidate = (x1, y1, x2, y2)
        if gt_bbox is None:
            return candidate
        if _compute_iou(candidate, gt_bbox) < iou_threshold:
            return candidate

    # Hard fallback: place icon in the quadrant furthest from gt_bbox centre.
    # This guarantees IoU = 0 as long as the gt element is not full-screen.
    if gt_bbox is None:
        # No gt — just return a centred bbox
        s = (min_s + max_s) / 2.0
        return (0.5 - s / 2, 0.5 - s / 2, 0.5 + s / 2, 0.5 + s / 2)

    gx1, gy1, gx2, gy2 = gt_bbox
    gcx = (gx1 + gx2) / 2.0
    gcy = (gy1 + gy2) / 2.0

    # Pick the opposite-quadrant anchor.
    # Extend gt region by margin so the fallback box never touches it.
    ext_x1 = max(0.0, gx1 - _GT_MARGIN)
    ext_y1 = max(0.0, gy1 - _GT_MARGIN)
    ext_x2 = min(1.0, gx2 + _GT_MARGIN)
    ext_y2 = min(1.0, gy2 + _GT_MARGIN)

    s = (min_s + max_s) / 2.0

    if gcx <= 0.5 and gcy <= 0.5:
        # gt is in top-left → place in bottom-right
        x1 = min(1.0 - s, max(ext_x2, 1.0 - s * 2))
        y1 = min(1.0 - s, max(ext_y2, 1.0 - s * 2))
    elif gcx > 0.5 and gcy <= 0.5:
        # gt is in top-right → place in bottom-left
        x1 = max(0.0, min(ext_x1 - s, 0.0))
        y1 = min(1.0 - s, max(ext_y2, 1.0 - s * 2))
        x1 = max(0.0, x1)
    elif gcx <= 0.5 and gcy > 0.5:
        # gt is in bottom-left → place in top-right
        x1 = min(1.0 - s, max(ext_x2, 1.0 - s * 2))
        y1 = max(0.0, ext_y1 - s)
        y1 = max(0.0, y1)
    else:
        # gt is in bottom-right → place in top-left
        x1 = max(0.0, ext_x1 - s)
        y1 = max(0.0, ext_y1 - s)

    x1 = max(0.0, min(1.0 - s, x1))
    y1 = max(0.0, min(1.0 - s, y1))
    x2 = x1 + s
    y2 = y1 + s
    return (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# RandomBBoxEditorAgent
# ---------------------------------------------------------------------------


class RandomBBoxEditorAgent(EditorAgent):
    """EditorAgent variant that keeps strategic LLM descriptions but randomises placement.

    Inherits ALL LLM/prompt/parsing logic from EditorAgent unchanged.  The only
    difference is in propose_edits(): after the LLM call returns OneEdits, each
    bbox is replaced with a random bbox that avoids gt_bbox.

    Args:
        config: EditorConfig — same as EditorAgent (model, endpoint, temperature, …).
        min_side: Minimum icon side length in normalised [0,1] units.
        max_side: Maximum icon side length in normalised [0,1] units.
        seed: Optional RNG seed for reproducibility.
            - None (default): each thread gets a fully random seed derived from
              os.urandom — every propose_edits call produces unique bboxes.
            - int: used as the *base* seed; each worker thread derives its own
              child seed via ``base_seed XOR (thread_counter * large_prime)``
              so that different threads still produce different sequences, while
              the overall run remains reproducible given the same base_seed and
              thread scheduling order.

    Thread-safety note
    ------------------
    Each worker thread lazily creates its OWN ``random.Random`` instance the
    first time it calls ``_get_rng()``.  The seed for that instance is derived
    from a global atomic counter (``_thread_counter``) so every thread — even
    when running the same depth+pass — starts from a distinct position in the
    random sequence.  This ensures:
      * Same depth, different passes   → different bbox positions  ✓
      * Different depths               → different bbox positions  ✓
      * Different samples (same depth) → different bbox positions  ✓
    """

    # Class-level atomic counter: incremented each time a new per-thread RNG is
    # created.  Ensures that even threads initialised with the same base_seed
    # get a distinct derived seed.
    _thread_counter: int = 0
    _thread_counter_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        config: EditorConfig,
        min_side: float = _DEFAULT_MIN_SIDE,
        max_side: float = _DEFAULT_MAX_SIDE,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(config)
        self.min_side = min_side
        self.max_side = max_side
        # Thread-local storage: each worker thread gets its own Random instance.
        self._rng_local = threading.local()
        self._base_seed = seed  # None → truly random; int → deterministic base

    def _get_rng(self) -> random.Random:
        """Return (or lazily create) a per-thread Random instance.

        Each thread gets a UNIQUE seed derived as:
            seed = base_seed XOR (thread_slot * LARGE_PRIME)   if base_seed is set
            seed = os.urandom-based int                         if base_seed is None

        This guarantees:
        - Different worker threads → different RNG sequences (even same depth/pass).
        - Within one thread, the RNG state advances across multiple propose_edits
          calls (different depths / passes scheduled on the same thread), so each
          call continues from where the previous one left off.
        - No fixed restart on every call → bbox positions are never repeated.
        """
        if not hasattr(self._rng_local, "rng"):
            # Assign this thread a unique slot number.
            with RandomBBoxEditorAgent._thread_counter_lock:
                slot = RandomBBoxEditorAgent._thread_counter
                RandomBBoxEditorAgent._thread_counter += 1

            if self._base_seed is None:
                # Truly random: derive from os.urandom for maximum entropy.
                import os as _os
                thread_seed = int.from_bytes(_os.urandom(8), "big")
            else:
                # Deterministic but per-thread: XOR base with slot × large prime.
                _PRIME = 6_364_136_223_846_793_005  # Knuth multiplicative hash constant
                thread_seed = (self._base_seed ^ (slot * _PRIME)) & 0xFFFF_FFFF_FFFF_FFFF

            self._rng_local.rng = random.Random(thread_seed)
        return self._rng_local.rng

    def propose_edits(
        self,
        image: Image.Image,
        instruction: str,
        gt_bbox_norm: Optional[BBox],
        max_edits: int,
        depth: int,
        pass_idx: int,
        triviality_threshold_iou: Optional[float],
        triviality_threshold_cosine: Optional[float],
    ) -> EditorProposal:
        """Run strategic LLM description generation, then replace each bbox with a random one."""
        proposal = super().propose_edits(
            image=image,
            instruction=instruction,
            gt_bbox_norm=gt_bbox_norm,
            max_edits=max_edits,
            depth=depth,
            pass_idx=pass_idx,
            triviality_threshold_iou=triviality_threshold_iou,
            triviality_threshold_cosine=triviality_threshold_cosine,
        )

        if not proposal.edits:
            return proposal

        iou_thr = triviality_threshold_iou if triviality_threshold_iou is not None else 0.10
        rng = self._get_rng()

        original_bboxes: List[Any] = []
        new_edits: List[OneEdit] = []
        w_px, h_px = image.size
        for edit in proposal.edits:
            original_bboxes.append(list(edit.bbox))
            rand_bbox = _sample_random_bbox_avoiding_gt(
                gt_bbox=gt_bbox_norm,
                iou_threshold=iou_thr,
                min_side=self.min_side,
                max_side=self.max_side,
                rng=rng,
            )
            rand_bbox = _sanitize_bbox(rand_bbox, w=w_px, h=h_px)
            new_edits.append(OneEdit(element_desc=edit.element_desc, bbox=rand_bbox))

        # Step 3: Rebuild EditorProposal with random bboxes + enriched debug info.
        debug = dict(proposal.request_debug)
        debug["random_bbox_applied"] = True
        debug["original_bboxes"] = original_bboxes
        debug["random_min_side"] = self.min_side
        debug["random_max_side"] = self.max_side
        debug["random_iou_threshold"] = iou_thr

        return EditorProposal(
            raw_text=proposal.raw_text,
            parsed_plan=proposal.parsed_plan,
            edits=new_edits,
            parse_error=proposal.parse_error,
            request_debug=debug,
            response_debug=proposal.response_debug,
            random_icon_indices=proposal.random_icon_indices,
        )
