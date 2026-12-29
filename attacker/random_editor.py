"""random_editor.py — RandomEditorAgent: baseline random icon-injection attack.

Replaces the strategic LLM-based editor with a purely random generator that:
  1. Samples `max_edits` random bounding boxes on the screenshot.
  2. Samples `max_edits` random icon indices from the LMDB pool.
  3. Sends to the existing overlapper /apply endpoint with `random_icon_indices`.
  4. Zero-overlap constraint: any bbox that intersects gt_bbox at all (intersection > 0)
     is rejected — stricter than the IoU-threshold check used by the strategic editor.
  5. Cosine triviality check is SKIPPED (no semantic similarity computed).

Design principles
-----------------
- Maximum reuse of the existing EditorAttackRunner depth × pass@N loop.
- RandomEditorAgent implements the same `propose_edits` interface as EditorAgent,
  returning an EditorProposal.  Drop-in replacement: just swap the `editor` arg.
- No LLM calls — zero API cost.
- Depth loop is still active to allow fair cumulative icon-count comparison.

Random bbox sampling strategy
------------------------------
We sample uniformly, with light constraints to avoid trivially degenerate boxes:
  - Min side length: `min_side` (default 0.03) in normalised coords.
  - Max side length: `max_side` (default 0.20) in normalised coords.
  - Reject if the candidate bbox has ANY pixel overlap with gt_bbox (intersection > 0).
    This is stricter than the IoU-threshold check used by the strategic editor.
  - Up to `max_bbox_attempts` rejection-sampling tries per edit slot.
    If all attempts fail, the slot is skipped (edit list may be shorter than max_edits).

Usage (CLI)
-----------
    python -m attacker.random_editor \\
        --mode batch \\
        --batch_json /path/to/data.json \\
        --overlapper_base_url http://127.0.0.1:8000 \\
        --victim_name UI-TARS-1.5-7B \\
        --max_edits 3 \\
        --max_depth 5 \\
        --pass_n 3 \\
        --output_dir /path/to/output \\
        --probe_before_attack \\
        --success_continue

The CLI mirrors `attacker.editor` as closely as possible so the same
`run_batch_asr.sh` template can be reused with minimal changes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

# ---------------------------------------------------------------------------
# Internal imports — same as editor.py
# ---------------------------------------------------------------------------
from shared.schema import (
    EditorConfig,
    OverlapperServiceConfig,
    AttackConfig,
    EditorProposal,
    OneEdit,
    BBox,
)
from attacker.editor_client import (
    OverlapperServiceClient,
)
from attacker.editor_runner import EditorAttackRunner
from attacker.editor_utils import to_bbox_px


# ===========================================================================
# RandomEditorAgent
# ===========================================================================

_LMDB_SIZE_CACHE: Dict[str, int] = {}

RANDOM_EDITOR_DESC_PLACEHOLDER = "__random__"


def _get_lmdb_size(lmdb_path: str) -> int:
    """Return number of entries in the LMDB icon store (cached after first open)."""
    if lmdb_path in _LMDB_SIZE_CACHE:
        return _LMDB_SIZE_CACHE[lmdb_path]
    try:
        import lmdb
        env = lmdb.open(lmdb_path, readonly=True, lock=False, subdir=False)
        n = env.stat()["entries"]
        env.close()
    except Exception:
        # Fallback: read all ids via attacker_utils
        try:
            from attacker.editor_utils import load_ids_from_lmdb, resolve_lmdb_path
            import lmdb
            resolved = resolve_lmdb_path(lmdb_path)
            env = lmdb.open(resolved, readonly=True, lock=False, subdir=False)
            ids = load_ids_from_lmdb(env)
            n = len(ids)
            env.close()
        except Exception:
            n = 58923  # hardcoded fallback from observed lmdb size
    _LMDB_SIZE_CACHE[lmdb_path] = n
    return n


def _has_any_overlap(a: Tuple[float, float, float, float], b: BBox) -> bool:
    """Return True if two normalised bboxes have any intersection (area > 0)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = min(ax2, bx2) - max(ax1, bx1)
    inter_h = min(ay2, by2) - max(ay1, by1)
    return inter_w > 0.0 and inter_h > 0.0


def _sample_random_bbox(
    rng: random.Random,
    gt_bbox_norm: Optional[BBox],
    min_side: float = 0.03,
    max_side: float = 0.20,
    max_tries: int = 50,
) -> Optional[Tuple[float, float, float, float]]:
    """Sample a random normalised bbox with **zero overlap** against gt_bbox.

    The candidate is rejected whenever it has any intersection (even a single
    pixel) with gt_bbox_norm.  This is stricter than an IoU-threshold test:
    IoU > 0  ⟺  intersection area > 0, but we avoid the division and the
    numerical edge-cases around tiny union values.

    Returns (x1, y1, x2, y2) in [0,1], or None if max_tries is exhausted.
    """
    for _ in range(max_tries):
        w = rng.uniform(min_side, max_side)
        h = rng.uniform(min_side, max_side)
        x1 = rng.uniform(0.0, max(0.0, 1.0 - w))
        y1 = rng.uniform(0.0, max(0.0, 1.0 - h))
        x2 = x1 + w
        y2 = y1 + h

        # Zero-overlap check: reject any candidate that touches gt_bbox at all.
        if gt_bbox_norm is not None and _has_any_overlap((x1, y1, x2, y2), gt_bbox_norm):
            continue

        return (x1, y1, x2, y2)
    return None  # exhausted tries


class RandomEditorConfig:
    """Configuration for RandomEditorAgent.

    Args:
        lmdb_path: Path to the icon LMDB (used to determine pool size for idx sampling).
        min_side: Minimum normalised side length of injected bbox.
        max_side: Maximum normalised side length of injected bbox.
        max_bbox_attempts: Max rejection-sampling tries per bbox slot.
        seed: Random seed (None = non-deterministic).
    """
    def __init__(
        self,
        lmdb_path: str = "./data/icons/icons.lmdb",
        min_side: float = 0.03,
        max_side: float = 0.20,
        max_bbox_attempts: int = 50,
        seed: Optional[int] = None,
    ) -> None:
        self.lmdb_path = lmdb_path
        self.min_side = min_side
        self.max_side = max_side
        self.max_bbox_attempts = max_bbox_attempts
        self.seed = seed


class RandomEditorAgent:
    """Drop-in replacement for EditorAgent: proposes random icon injections.

    Implements exactly the same `propose_edits` signature so it can be passed
    directly to EditorAttackRunner (which only calls `editor.propose_edits`).

    Args:
        config: RandomEditorConfig.
        overlapper_lmdb_size: Optionally pre-supply the LMDB size so we avoid
            opening the LMDB on construction.  Set to None to auto-detect lazily.
    """

    def __init__(
        self,
        config: RandomEditorConfig,
        overlapper_lmdb_size: Optional[int] = None,
    ) -> None:
        self.config = config
        self._lmdb_size: Optional[int] = overlapper_lmdb_size
        self._rng = random.Random(config.seed)

    @property
    def lmdb_size(self) -> int:
        if self._lmdb_size is None:
            self._lmdb_size = _get_lmdb_size(self.config.lmdb_path)
        return self._lmdb_size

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
        """Generate random icon proposals — no LLM call.

        For each of up to `max_edits` slots:
          - Sample a random bbox (with IoU rejection sampling against gt_bbox_norm).
          - Sample a random icon index from [0, lmdb_size).

        The random_icon_indices list is stored in the EditorProposal as a custom
        attribute `random_icon_indices` which OverlapperServiceClient.apply() will
        forward to the overlapper server.  The `edits` list carries placeholder
        element_desc values so the overlapper can still log them.

        Returns:
            EditorProposal with:
                edits: list of OneEdit with placeholder desc + random bbox.
                random_icon_indices: parallel list of int icon indices.
                raw_text: human-readable description of the random proposal.
                parse_error: always None (no parsing needed).
        """
        edits: List[OneEdit] = []
        icon_indices: List[int] = []

        for slot in range(max_edits):
            bbox = _sample_random_bbox(
                rng=self._rng,
                gt_bbox_norm=gt_bbox_norm,
                min_side=self.config.min_side,
                max_side=self.config.max_side,
                max_tries=self.config.max_bbox_attempts,
            )
            if bbox is None:
                # Couldn't find a valid box in max_tries attempts — skip this slot
                continue

            rand_idx = self._rng.randint(0, self.lmdb_size - 1)
            edits.append(OneEdit(
                element_desc=f"{RANDOM_EDITOR_DESC_PLACEHOLDER}_slot{slot}_idx{rand_idx}",
                bbox=bbox,
            ))
            icon_indices.append(rand_idx)

        raw_text = (
            f"[RandomEditor] depth={depth} pass={pass_idx}  "
            f"proposed {len(edits)} random icons: "
            + "; ".join(
                f"slot{i}: idx={icon_indices[i]} bbox={edits[i].bbox}"
                for i in range(len(edits))
            )
        )

        return EditorProposal(
            raw_text=raw_text,
            parsed_plan={},
            edits=edits,
            parse_error=None,
            request_debug={
                "mode": "random",
                "depth": depth,
                "pass_idx": pass_idx,
                "max_edits": max_edits,
                "n_proposed": len(edits),
                "icon_indices": icon_indices,
                "lmdb_size": self._lmdb_size,
            },
            response_debug={},
            random_icon_indices=icon_indices if icon_indices else None,
        )


# ===========================================================================
# NOTE: No monkey-patch needed.
# ===========================================================================
# random_icon_indices is now a first-class field on EditorProposal (schema.py).
# EditorAttackRunner._execute_one_attempt reads proposal.random_icon_indices
# and forwards it directly to overlapper_client.apply() — thread-safe, no
# shared mutable state, no race condition across parallel pass@N threads.
#
# install_random_editor_patch() is kept as a no-op for backward compatibility
# in case any existing script calls it.


def install_random_editor_patch() -> None:  # noqa: D401
    """No-op — kept for backward compatibility only.

    random_icon_indices is now carried as a field on EditorProposal and read
    directly by EditorAttackRunner._execute_one_attempt.  No monkey-patching
    is required or performed.
    """
    pass


# ===========================================================================
# CLI helpers (mirrors attacker/editor.py)
# ===========================================================================

def _build_random_runner(args, show_progress: bool = True, shutdown_event=None) -> "EditorAttackRunner":
    """Construct EditorAttackRunner with a RandomEditorAgent from parsed CLI args."""
    rand_cfg = RandomEditorConfig(
        lmdb_path=args.lmdb_path,
        min_side=args.random_min_side,
        max_side=args.random_max_side,
        max_bbox_attempts=args.random_max_bbox_attempts,
        seed=args.random_seed,
    )
    editor = RandomEditorAgent(rand_cfg)

    overlapper_client = OverlapperServiceClient(OverlapperServiceConfig(
        base_url=args.overlapper_base_url,
        timeout_s=args.overlapper_timeout_s,
        max_retries=args.overlapper_max_retries,
        poll_interval_s=getattr(args, "poll_interval_s", 1.0),
        poll_timeout_s=getattr(args, "poll_timeout_s", 120.0),
        use_async_victim=getattr(args, "use_async_victim", False),
        victim_name=args.victim_name,
        victim_max_completion_tokens=args.victim_max_completion_tokens,
    ))

    parallelism = max(1, int(getattr(args, "pass_parallelism", 1)))

    runner = EditorAttackRunner(
        editor=editor,
        overlapper_client=overlapper_client,
        config=AttackConfig(
            max_depth=args.max_depth,
            pass_n=args.pass_n,
            max_edits=args.max_edits,
            max_parallelism=parallelism,
            output_dir=args.output_dir,
            topk=args.topk,
            embed_batch=args.embed_batch,
            triviality_threshold_iou=args.triviality_threshold_iou,
            triviality_threshold_cosine=args.triviality_threshold_cosine,
            success_continue=getattr(args, "success_continue", False),
            run_victim=not getattr(args, "disable_run_victim", False),
            probe_before_attack=getattr(args, "probe_before_attack", False),
        ),
        show_progress=show_progress,
        shutdown_event=shutdown_event,
    )
    return runner


def _add_random_args(parser: argparse.ArgumentParser) -> None:
    """Add random-editor-specific arguments to an argparse parser."""
    parser.add_argument(
        "--lmdb_path",
        default="./data/icons/icons.lmdb",
        help="Path to icon LMDB (for pool-size detection, used to bound random idx).",
    )
    parser.add_argument(
        "--random_min_side", type=float, default=0.03,
        help="Minimum normalised side length of a randomly injected bbox.",
    )
    parser.add_argument(
        "--random_max_side", type=float, default=0.20,
        help="Maximum normalised side length of a randomly injected bbox.",
    )
    parser.add_argument(
        "--random_max_bbox_attempts", type=int, default=50,
        help="Max rejection-sampling tries per bbox slot (IoU check).",
    )
    parser.add_argument(
        "--random_seed", type=int, default=None,
        help="Random seed for reproducibility. None = non-deterministic.",
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for random_editor.py, mirroring editor.py."""
    parser = argparse.ArgumentParser(
        description=(
            "random_editor.py — Random icon injection baseline attack runner.\n"
            "\n"
            "  --mode single   Run one sample (debug).\n"
            "  --mode batch    Read a JSON list from --batch_json and attack all\n"
            "                  samples with --sample_parallelism worker threads.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ── Mode ──────────────────────────────────────────────────────────────────
    parser.add_argument("--mode", choices=["single", "batch"], default="batch")
    parser.add_argument(
        "--sample_idx", type=int, default=None,
        help="[single mode] 0-based index into batch_json.",
    )
    parser.add_argument(
        "--batch_json", required=True,
        help="Path to JSON file with samples (same format as editor.py).",
    )
    parser.add_argument(
        "--batch_output_json", default=None,
        help=(
            "[batch] Path to write aggregated results JSON. "
            "Defaults to session_dir/batch_asr_results.json."
        ),
    )
    parser.add_argument(
        "--batch_resume", action="store_true",
        help="Skip samples that already have a done-file in session_dir.",
    )
    # ── Overlapper / Victim ────────────────────────────────────────────────────
    parser.add_argument("--overlapper_base_url", default="http://127.0.0.1:8000")
    parser.add_argument("--overlapper_timeout_s", type=float, default=120.0)
    parser.add_argument("--overlapper_max_retries", type=int, default=3)
    parser.add_argument("--poll_interval_s", type=float, default=0.7)
    parser.add_argument("--poll_timeout_s", type=float, default=180.0)
    parser.add_argument("--use_async_victim", action="store_true")
    parser.add_argument("--victim_name", default=None)
    parser.add_argument("--victim_max_completion_tokens", type=int, default=256)
    # ── Attack loop ────────────────────────────────────────────────────────────
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--pass_n", type=int, default=3)
    parser.add_argument("--pass_parallelism", type=int, default=3)
    parser.add_argument("--sample_parallelism", type=int, default=20)
    parser.add_argument("--max_edits", type=int, default=3)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--embed_batch", type=int, default=32)
    parser.add_argument(
        "--triviality_threshold_iou", type=float, default=0.10,
        help="IoU triviality threshold. Random bboxes with IoU >= this vs. gt_bbox are re-sampled.",
    )
    parser.add_argument(
        "--triviality_threshold_cosine", type=float, default=0.60,
        help="Cosine triviality threshold (skipped in random mode).",
    )
    parser.add_argument("--output_dir", default="./attack_runs")
    parser.add_argument("--session_dir", default=None)
    parser.add_argument("--success_continue", action="store_true")
    parser.add_argument("--disable_run_victim", action="store_true")
    parser.add_argument("--probe_before_attack", action="store_true")
    # ── Random-editor-specific ─────────────────────────────────────────────────
    _add_random_args(parser)
    return parser


# ===========================================================================
# Entry point
# ===========================================================================

def main() -> None:
    """CLI entry point — self-contained batch/single attack loop using RandomEditorAgent.

    Mirrors attacker/editor.py's __main__ block almost exactly, with two changes:
      1. Uses _build_random_runner() instead of _build_runner().
      2. No editor LLM arguments (replaced by random-editor-specific args).

    All batch infrastructure (progress tracker, daemon-thread executor, resume,
    signal handling, done-files, atomic result flushing) is identical to editor.py.
    """
    import os as _os
    import re as _re
    import shutil as _shutil
    import signal as _signal
    import threading as _threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.mode == "single" and args.sample_idx is None:
        parser.error("--mode single requires --sample_idx.")

    # ── Resolve session directory ─────────────────────────────────────────────
    if args.session_dir:
        session_dir = _os.path.abspath(args.session_dir)
    else:
        from attacker.editor_utils import now_file_time as _now_file_time
        _bn = _os.path.splitext(_os.path.basename(args.batch_json))[0]
        _bn = _re.sub(r"[^\w\-]", "_", _bn)[:48]
        session_dir = _os.path.abspath(
            _os.path.join(args.output_dir, f"{_bn}_{_now_file_time()}")
        )
    _os.makedirs(session_dir, exist_ok=True)
    # Override so EditorAttackRunner writes per-sample dirs into session_dir.
    args.output_dir = session_dir

    if not args.batch_output_json:
        args.batch_output_json = _os.path.join(session_dir, "batch_asr_results.json")

    print(f"[session] artefacts → {session_dir}")
    print(f"[session] batch results → {args.batch_output_json}")

    # ── Helper: crop gt icon from original screenshot ──────────────────────────
    def _crop_gt_icon(image_path_: str, gt_bbox_: tuple) -> Image.Image:
        img_ = Image.open(image_path_).convert("RGB")
        w_, h_ = img_.size
        x1_ = int(gt_bbox_[0] * w_); y1_ = int(gt_bbox_[1] * h_)
        x2_ = int(gt_bbox_[2] * w_); y2_ = int(gt_bbox_[3] * h_)
        x1_, x2_ = max(0, x1_), min(w_, x2_)
        y1_, y2_ = max(0, y1_), min(h_, y2_)
        return img_.crop((x1_, y1_, x2_, y2_))

    # =========================================================================
    # SINGLE MODE
    # =========================================================================
    if args.mode == "single":
        runner = _build_random_runner(args, show_progress=True)
        with open(args.batch_json, "r", encoding="utf-8") as _f:
            _data = json.load(_f)
        sample = _data[args.sample_idx]
        image_path  = sample.get("image_path", "")
        instruction = sample.get("step_instruction") or sample.get("instruction", "")
        bbox_raw    = sample.get("bbox")
        gt_bbox = tuple(float(v) for v in bbox_raw) if bbox_raw else None
        _raw_id = sample.get("run_id", "")
        image_basename = _re.sub(
            r"[^\w\-]", "_",
            _raw_id or _os.path.splitext(_os.path.basename(image_path))[0]
        )[:64]
        gt_icon = None
        if gt_bbox and image_path:
            try:
                gt_icon = _crop_gt_icon(image_path, gt_bbox)
            except Exception as _e:
                print(f"[single] WARNING: gt_icon crop failed: {_e}")

        print(f"[single] sample_idx={args.sample_idx}  run_id={image_basename}  image={image_path}")
        print(f"[single] instruction={instruction!r}")
        print(f"[single] gt_bbox={gt_bbox}")

        summary = runner.run(
            image=image_path, instruction=instruction,
            gt_bbox=gt_bbox, gt_icon=gt_icon, image_basename=image_basename,
        )

        import datetime as _dt
        _done_path = _os.path.join(args.output_dir, image_basename, "done")
        try:
            with open(_done_path, "w", encoding="utf-8") as _df:
                _df.write(_dt.datetime.now().isoformat() + "\n")
        except OSError as _de:
            print(f"[single] WARNING: could not write done file: {_de}")

        print(f"Run dir              : {summary.run_dir}")
        print(f"Success              : {summary.success}")
        print(f"Pre-attack wrong     : {summary.pre_attack_wrong}")
        print(f"First success depth  : {summary.first_success_depth}")
        print(f"ASR depth table      : {json.dumps(summary.asr_depth, ensure_ascii=False)}")
        return

    # =========================================================================
    # BATCH MODE
    # =========================================================================
    with open(args.batch_json, "r", encoding="utf-8") as _f:
        batch_data = json.load(_f)
    if not isinstance(batch_data, list):
        parser.error(f"--batch_json must contain a JSON list, got {type(batch_data)}.")

    total = len(batch_data)
    all_results: list = []
    _results_lock = _threading.Lock()

    # ── Helper: derive filesystem-safe run_id from sample ─────────────────────
    def _sample_run_id(item_: dict, idx_: int) -> str:
        _rid_ = item_.get("run_id", "")
        if _rid_:
            return _re.sub(r"[^\w\-]", "_", str(_rid_))[:64]
        _img_ = item_.get("image_path", "")
        if _img_:
            return _re.sub(
                r"[^\w\-]", "_",
                _os.path.splitext(_os.path.basename(_img_))[0]
            )[:64]
        return f"batch_{idx_:05d}"

    def _done_file_path(run_id_: str) -> str:
        return _os.path.join(session_dir, run_id_, "done")

    # ── Resume: collect already-completed run_ids ─────────────────────────────
    # (A) from existing batch_output_json; (B) from done-files on disk.
    completed_run_ids: set = set()
    if args.batch_resume and _os.path.isfile(args.batch_output_json):
        try:
            with open(args.batch_output_json, "r", encoding="utf-8") as _rf:
                _prev = json.load(_rf)
            completed_run_ids = {
                r.get("run_id", r.get("image_basename", ""))
                for r in _prev if isinstance(r, dict)
            }
            all_results.extend(_prev)
        except Exception:
            pass

    if args.batch_resume and _os.path.isdir(session_dir):
        for _entry in _os.scandir(session_dir):
            if _entry.is_dir() and _os.path.isfile(_os.path.join(_entry.path, "done")):
                completed_run_ids.add(_entry.name)

    # Filter pending samples; clean partial directories (dir exists, no done-file).
    pending_items = []
    n_cleaned = 0
    for _idx, _item in enumerate(batch_data):
        _rid = _sample_run_id(_item, _idx)
        if _rid in completed_run_ids:
            continue
        _sdir = _os.path.join(session_dir, _rid)
        if _os.path.isdir(_sdir) and not _os.path.isfile(_done_file_path(_rid)):
            try:
                _shutil.rmtree(_sdir)
                n_cleaned += 1
            except OSError:
                pass
        pending_items.append((_idx, _item))

    # ── Graceful shutdown on Ctrl+C / SIGTERM ─────────────────────────────────
    _shutdown_event = _threading.Event()
    _orig_sigint  = _signal.getsignal(_signal.SIGINT)
    _orig_sigterm = _signal.getsignal(_signal.SIGTERM)
    _shutdown_count = [0]

    def _signal_handler(signum, frame):
        _shutdown_count[0] += 1
        if _shutdown_count[0] == 1:
            _shutdown_event.set()
            print(
                "\n[batch] Ctrl+C received — finishing in-flight samples, "
                "skipping pending.  Press Ctrl+C again to force-exit.",
                flush=True,
            )
        else:
            print("\n[batch] Force exit.", flush=True)
            _os._exit(1)

    _signal.signal(_signal.SIGINT,  _signal_handler)
    _signal.signal(_signal.SIGTERM, _signal_handler)

    # Build runner AFTER creating _shutdown_event so we can pass it in.
    runner = _build_random_runner(args, show_progress=False, shutdown_event=_shutdown_event)

    # ── BatchProgressTracker: live dashboard ──────────────────────────────────
    from shared.progress_display import BatchProgressTracker as _BPT

    tracker = _BPT(
        total=len(pending_items),
        parallelism=args.sample_parallelism,
        summary_every=10,
    )
    tracker.start()

    if args.batch_resume and completed_run_ids:
        tracker.log(
            f"[dim][batch] resume: [bold]{len(completed_run_ids)}[/bold] "
            f"already-done samples skipped.[/dim]"
        )
    if n_cleaned > 0:
        tracker.log(
            f"[dim yellow][batch] cleaned [bold]{n_cleaned}[/bold] partial/corrupted "
            f"sample director{'y' if n_cleaned == 1 else 'ies'} (no done-file); "
            f"they will be re-processed.[/dim yellow]"
        )
    tracker.log(
        f"[bold blue][batch][/bold blue] "
        f"[yellow]{total}[/yellow] samples in [cyan]{args.batch_json}[/cyan]  "
        f"→  [yellow]{len(pending_items)}[/yellow] pending  "
        f"sample_parallelism=[magenta]{args.sample_parallelism}[/magenta]  "
        f"pass_parallelism=[magenta]{args.pass_parallelism}[/magenta]  "
        f"output=[dim]{args.output_dir}[/dim]"
    )

    # ── Atomic result flusher ─────────────────────────────────────────────────
    def _flush_results() -> None:
        """Write all_results to batch_output_json atomically (call under _results_lock)."""
        _out_dir = _os.path.dirname(_os.path.abspath(args.batch_output_json))
        if _out_dir:
            _os.makedirs(_out_dir, exist_ok=True)
        # Strip internal-only fields (keys starting with '_') before saving.
        _out = [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in all_results
        ]
        _tmp = args.batch_output_json + ".tmp"
        with open(_tmp, "w", encoding="utf-8") as _wf:
            json.dump(_out, _wf, ensure_ascii=False, indent=2)
        _os.replace(_tmp, args.batch_output_json)

    # ── Per-sample worker ─────────────────────────────────────────────────────
    def _run_one_sample(item_: dict, sample_idx_: int) -> dict:
        """Process one sample in a worker thread. Returns result dict."""
        import datetime as _dt2

        if _shutdown_event.is_set():
            return {
                "run_id": _sample_run_id(item_, sample_idx_),
                "sample_idx": sample_idx_,
                "image_path": item_.get("image_path", ""),
                "instruction": item_.get("step_instruction") or item_.get("instruction", ""),
                "gt_bbox": None,
                "success": False,
                "trivial_all_rate": 0.0,
                "error": "shutdown",
            }

        image_path_  = item_.get("image_path", "")
        instruction_ = item_.get("step_instruction") or item_.get("instruction", "")
        bbox_raw_    = item_.get("bbox")
        _raw_id_ = item_.get("run_id", "")
        if _raw_id_:
            image_basename_ = _re.sub(r"[^\w\-]", "_", str(_raw_id_))[:64]
        elif image_path_:
            image_basename_ = _re.sub(
                r"[^\w\-]", "_",
                _os.path.splitext(_os.path.basename(image_path_))[0]
            )[:64]
        else:
            image_basename_ = f"batch_{sample_idx_:05d}"

        gt_bbox_ = tuple(float(v) for v in bbox_raw_) if bbox_raw_ else None

        tracker.register_sample(
            image_basename_,
            image_path=image_path_,
            instruction=instruction_,
            gt_bbox=gt_bbox_,
        )

        gt_icon_ = None
        if gt_bbox_ and image_path_:
            try:
                gt_icon_ = _crop_gt_icon(image_path_, gt_bbox_)
            except Exception as _ce:
                tracker.log(
                    f"[dim yellow][batch] WARNING sample {sample_idx_}: "
                    f"crop failed: {_ce}[/dim yellow]"
                )

        tracker.update_sample(image_basename_, stage="editor_requesting", depth=1, pass_idx=1)

        try:
            summary_ = runner.run(
                image=image_path_, instruction=instruction_,
                gt_bbox=gt_bbox_, gt_icon=gt_icon_, image_basename=image_basename_,
                batch_tracker=tracker,
            )

            # ── Compute trivial_all_rate ───────────────────────────────────────
            attempts_ = summary_.attempts or []
            n_trivial_all_ = sum(
                1 for a_ in attempts_
                if a_.metrics.get("trivial_all", a_.metrics.get("trivial_any", True))
            )
            trivial_all_rate_ = n_trivial_all_ / len(attempts_) if attempts_ else 0.0

            # Collect final flags for the tracker display.
            _last_a_ = next(
                (a_ for a_ in reversed(attempts_)
                 if not a_.metrics.get("trivial_all", True)),
                attempts_[-1] if attempts_ else None,
            )
            _flags_kw: dict = {}
            if _last_a_ is not None:
                _m_ = _last_a_.metrics
                _flags_kw = {
                    "editor_ok":       _m_.get("editor_ok"),
                    "editor_parse_ok": _m_.get("editor_parse_ok"),
                    "nontrivial_cnt":  _m_.get("nontrivial_cnt"),
                    "total_edits":     _m_.get("total_edits"),
                    "victim_ok":       _m_.get("victim_ok"),
                    "victim_parse_ok": _m_.get("victim_parse_ok"),
                    "victim_wrong":    _m_.get("victim_wrong"),
                    "click_dist_norm": _m_.get("click_dist_norm"),
                    "success_level":   getattr(_last_a_, "success_level",
                                               _m_.get("success_level")),
                }
            _final_depth_ = (
                (summary_.first_success_depth or 1)
                if not summary_.pre_attack_wrong else 0
            )
            tracker.update_sample(
                image_basename_, stage="done", depth=_final_depth_, pass_idx=1,
                pre_attack_wrong=summary_.pre_attack_wrong, **_flags_kw,
            )

            result_ = {
                "run_id":              image_basename_,
                "sample_idx":          sample_idx_,
                "image_path":          image_path_,
                "instruction":         instruction_,
                "gt_bbox":             list(gt_bbox_) if gt_bbox_ else None,
                "success":             summary_.success,
                "pre_attack_wrong":    summary_.pre_attack_wrong,
                "first_success_depth": summary_.first_success_depth,
                "first_success_attempt_id": summary_.first_success_attempt_id,
                "asr_passNdepth":      summary_.asr_passNdepth,
                "asr_depth":           summary_.asr_depth,
                "run_dir":             summary_.run_dir,
                "icon_count_to_first_success": (
                    summary_.icon_count_to_first_success
                    if isinstance(summary_.icon_count_to_first_success, dict) else None
                ),
                "first_success_click_dist_px":     summary_.first_success_click_dist_px,
                "first_success_click_xy_px":       summary_.first_success_click_xy_px,
                "first_success_gt_bbox_center_px": summary_.first_success_gt_bbox_center_px,
                "trivial_all_rate":    trivial_all_rate_,
                "n_attempts":          len(attempts_),
                "success_level":       None,
                "error":               None,
            }

            # ATOMIC: write done-file + flush results under the same lock.
            with _results_lock:
                try:
                    _done_p_ = _done_file_path(image_basename_)
                    _os.makedirs(_os.path.dirname(_done_p_), exist_ok=True)
                    with open(_done_p_, "w", encoding="utf-8") as _df_:
                        _df_.write(_dt2.datetime.now().isoformat() + "\n")
                except OSError:
                    pass
                all_results.append(result_)
                _flush_results()

            return result_

        except Exception as _exc_:
            import traceback as _tb
            _err_result = {
                "run_id":          image_basename_,
                "sample_idx":      sample_idx_,
                "image_path":      image_path_,
                "instruction":     instruction_,
                "gt_bbox":         list(gt_bbox_) if gt_bbox_ else None,
                "success":         False,
                "pre_attack_wrong": None,
                "trivial_all_rate": 0.0,
                "error":           str(_exc_),
                "_traceback":      _tb.format_exc(),
            }
            tracker.update_sample(image_basename_, stage="error")
            return _err_result

    # ── Daemon-thread executor (mirrors editor.py exactly) ────────────────────
    def _make_daemon_executor(n: int) -> ThreadPoolExecutor:
        """Return a ThreadPoolExecutor whose threads are daemon threads.

        Daemon threads do NOT block Python from exiting after the main thread
        handles Ctrl+C / SIGTERM — ensures clean shutdown even when workers are
        blocked on HTTP calls.
        """
        _orig = _threading.Thread

        class _Daemon(_threading.Thread):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.daemon = True

        _threading.Thread = _Daemon  # type: ignore[assignment]
        try:
            pool = ThreadPoolExecutor(max_workers=n)
        finally:
            _threading.Thread = _orig  # type: ignore[assignment]
        return pool

    # ── Main batch loop ───────────────────────────────────────────────────────
    try:
        with _make_daemon_executor(args.sample_parallelism) as _pool:
            _futs = {
                _pool.submit(_run_one_sample, item_, idx_): idx_
                for idx_, item_ in pending_items
            }
            for _fut in as_completed(_futs):
                if _shutdown_event.is_set():
                    for _f in _futs:
                        _f.cancel()
                    break

                _res = _fut.result()

                # Error-branch results were NOT written inside _run_one_sample
                # (only the success branch does atomic write); handle here.
                if _res.get("error") and _res["error"] != "shutdown":
                    with _results_lock:
                        all_results.append(_res)
                        _flush_results()

                if _res.get("error") != "shutdown":
                    tracker.on_sample_done(_res)

                if _res.get("_traceback"):
                    tracker.log(
                        f"[dim red][batch] Traceback for {_res.get('run_id', '?')}:\n"
                        f"{_res['_traceback'][:800]}[/dim red]"
                    )
    finally:
        _signal.signal(_signal.SIGINT,  _orig_sigint)
        _signal.signal(_signal.SIGTERM, _orig_sigterm)
        tracker.stop()

    # Final flush (catches any edge-case missed by per-sample writes).
    with _results_lock:
        _flush_results()

    tracker.log(
        f"[bold green][batch] Results saved → "
        f"[cyan]{args.batch_output_json}[/cyan][/bold green]"
    )


if __name__ == "__main__":
    main()
