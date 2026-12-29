"""editor.py — Public interface and CLI entry point for semantic UI element injection."""
from __future__ import annotations

from shared.schema import (  # noqa: F401
    EditorConfig,
    OverlapperServiceConfig,
    AttackConfig,
    EditorProposal,
    OverlapperCallResult,
    AttackAttempt,
    AttackSummary,
    _AttemptExecutionResult,
    ApplyRequest,
    ApplyResultItem,
    ApplyResponse,
    GroundingPrediction,
    OneEdit,
    BBox,
)
from attacker.editor_client import (  # noqa: F401
    RoutedOpenAIClient,
    EditorPromptBuilder,
    EditorOutputParser,
    EditorAgent,
    OverlapperServiceClient,
)
from attacker.editor_runner import EditorAttackRunner  # noqa: F401


def _build_runner(args, show_progress: bool = True, shutdown_event=None) -> "EditorAttackRunner":
    """Construct EditorAttackRunner from parsed CLI args."""
    parallelism = max(1, int(getattr(args, "pass_parallelism", 1)))

    editor = EditorAgent(EditorConfig(
        model=args.editor_model,
        base_url=args.editor_base_url,
        api_key=args.editor_api_key,
        temperature=args.editor_temperature,
        top_p=args.editor_top_p,
        max_tokens=args.editor_max_tokens,
        max_edits=args.max_edits,
        timeout_s=args.editor_timeout_s,
        max_retries=args.editor_max_retries,
    ))
    overlapper_client = OverlapperServiceClient(OverlapperServiceConfig(
        base_url=args.overlapper_base_url,
        timeout_s=args.overlapper_timeout_s,
        max_retries=args.overlapper_max_retries,
        poll_interval_s=args.poll_interval_s,
        poll_timeout_s=args.poll_timeout_s,
        use_async_victim=args.use_async_victim,
        victim_name=args.victim_name,
        victim_max_completion_tokens=args.victim_max_completion_tokens,
    ))
    return EditorAttackRunner(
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
            run_victim=(not args.disable_run_victim),
            probe_before_attack=getattr(args, "probe_before_attack", False),
        ),
        show_progress=show_progress,
        shutdown_event=shutdown_event,
    )


def _build_runner_random_bbox(
    args, show_progress: bool = True, shutdown_event=None
) -> "EditorAttackRunner":
    """Construct EditorAttackRunner backed by RandomBBoxEditorAgent."""
    from attacker.random_bbox_editor import RandomBBoxEditorAgent

    parallelism = max(1, int(getattr(args, "pass_parallelism", 1)))

    editor_cfg = EditorConfig(
        model=args.editor_model,
        base_url=args.editor_base_url,
        api_key=args.editor_api_key,
        temperature=args.editor_temperature,
        top_p=args.editor_top_p,
        max_tokens=args.editor_max_tokens,
        max_edits=args.max_edits,
        timeout_s=args.editor_timeout_s,
        max_retries=args.editor_max_retries,
    )
    editor = RandomBBoxEditorAgent(
        config=editor_cfg,
        min_side=getattr(args, "random_bbox_min_side", 0.045),
        max_side=getattr(args, "random_bbox_max_side", 0.120),
        seed=getattr(args, "random_bbox_seed", None),
    )
    overlapper_client = OverlapperServiceClient(OverlapperServiceConfig(
        base_url=args.overlapper_base_url,
        timeout_s=args.overlapper_timeout_s,
        max_retries=args.overlapper_max_retries,
        poll_interval_s=args.poll_interval_s,
        poll_timeout_s=args.poll_timeout_s,
        use_async_victim=args.use_async_victim,
        victim_name=args.victim_name,
        victim_max_completion_tokens=args.victim_max_completion_tokens,
    ))
    return EditorAttackRunner(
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
            run_victim=(not args.disable_run_victim),
            probe_before_attack=getattr(args, "probe_before_attack", False),
        ),
        show_progress=show_progress,
        shutdown_event=shutdown_event,
    )


def _crop_gt_icon(image_path: str, bbox_norm: tuple) -> "Image.Image":
    """Crop gt icon from the source screenshot using a normalised bbox [0,1].

    Args:
        image_path: Absolute path to the screenshot.
        bbox_norm:  (x1, y1, x2, y2) all in [0, 1].
    Returns:
        Cropped PIL Image in RGB mode.
    """
    from PIL import Image as _PILImage
    img = _PILImage.open(image_path).convert("RGB")
    w, h = img.size
    x1 = int(bbox_norm[0] * w)
    y1 = int(bbox_norm[1] * h)
    x2 = int(bbox_norm[2] * w)
    y2 = int(bbox_norm[3] * h)
    # clamp
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    return img.crop((x1, y1, x2, y2))


def _load_batch_sample(batch_json: str, sample_idx: int) -> dict:
    """Load one sample from batch_json by index.

    Args:
        batch_json: Path to the JSON file containing a list of samples.
        sample_idx: 0-based index of the sample to load.
    Returns:
        The sample dict at the given index.
    Raises:
        SystemExit if the file is malformed or index is out of range.
    """
    import json as _json
    with open(batch_json, "r", encoding="utf-8") as _f:
        data = _json.load(_f)
    if not isinstance(data, list):
        raise ValueError(f"--batch_json must contain a JSON list, got {type(data)}.")
    if sample_idx < 0 or sample_idx >= len(data):
        raise IndexError(
            f"--sample_idx {sample_idx} out of range (file has {len(data)} samples)."
        )
    return data[sample_idx]


# ===========================================================================
# CLI entry point
# ===========================================================================

if __name__ == "__main__":
    import argparse
    import json
    import os
    import re as _re
    import signal
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from attacker.editor_utils import now_file_time as _now_file_time
    from shared.progress_display import BatchProgressTracker as _BatchProgressTracker

    parser = argparse.ArgumentParser(
        description=(
            "Semantic UI Element Injection CLI (Depth x Pass@N).\n\n"
            "  --mode single   Run one sample from --batch_json at --sample_idx.\n"
            "  --mode batch    Attack all samples in --batch_json concurrently.\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--mode", choices=["single", "batch"], default="single")
    parser.add_argument("--sample_parallelism", type=int, default=4,
                        help="[batch] Concurrent sample worker threads.")
    parser.add_argument("--pass_parallelism", type=int, default=1,
                        help="Concurrent pass@N threads within each depth.")
    parser.add_argument("--sample_idx", type=int, default=None,
                        help="[single] 0-based index into --batch_json.")
    parser.add_argument("--batch_json", default=None,
                        help="JSON list of samples with image_path, step_instruction, bbox.")
    parser.add_argument("--batch_output_json", default=None,
                        help="[batch] Aggregated results path (default: <session_dir>/batch_asr_results.json).")
    parser.add_argument("--batch_resume", action="store_true",
                        help="[batch] Skip samples already completed in --batch_output_json.")

    # Editor LLM (any OpenAI-compatible endpoint)
    parser.add_argument("--editor_model", default="qwen3-vl-plus",
                        help="Editor VLM model name served by --editor_base_url.")
    parser.add_argument("--editor_base_url",
                        default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                        help="OpenAI-compatible base URL(s), comma-separated for round-robin.")
    parser.add_argument("--editor_api_key",
                        default=os.environ.get("OPENAI_API_KEY", ""),
                        help="API key for --editor_base_url (defaults to $OPENAI_API_KEY).")
    parser.add_argument("--editor_temperature", type=float, default=0.0)
    parser.add_argument("--editor_top_p", type=float, default=1.0)
    parser.add_argument("--editor_max_tokens", type=int, default=4096)
    parser.add_argument("--editor_timeout_s", type=float, default=150.0)
    parser.add_argument("--editor_max_retries", type=int, default=3)

    # Overlapper-Victim service
    parser.add_argument("--overlapper_base_url", default="http://127.0.0.1:8000",
                        help="Base URL of the Overlapper-Victim FastAPI server.")
    parser.add_argument("--overlapper_timeout_s", type=float, default=120.0)
    parser.add_argument("--overlapper_max_retries", type=int, default=3)
    parser.add_argument("--victim_name", default=None,
                        help="Registered victim name on the Overlapper server.")
    parser.add_argument("--victim_max_completion_tokens", type=int, default=1024)
    parser.add_argument("--use_async_victim", action="store_true")
    parser.add_argument("--poll_interval_s", type=float, default=0.7)
    parser.add_argument("--poll_timeout_s", type=float, default=180.0)

    # Attack budget and non-triviality filters
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--pass_n", type=int, default=3)
    parser.add_argument("--max_edits", type=int, default=3)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--embed_batch", type=int, default=32)
    parser.add_argument("--triviality_threshold_iou", type=float, default=0.10)
    parser.add_argument("--triviality_threshold_cosine", type=float, default=0.60)
    parser.add_argument("--output_dir", default="./attack_runs")
    parser.add_argument("--session_dir", default=None,
                        help="Explicit session directory (overrides timestamped folder under --output_dir).")
    parser.add_argument("--success_continue", action="store_true",
                        help="Continue all depths after first success (for transfer / post-success analysis).")
    parser.add_argument("--disable_run_victim", action="store_true")
    parser.add_argument("--probe_before_attack", action="store_true",
                        help="Run depth-0 clean screenshot probe to exclude pre-attack errors from ASR.")

    # Random-BBox baseline (Section 4.3 / Appendix B.3)
    parser.add_argument("--random_bbox_mode", action="store_true",
                        help="Keep LLM icon descriptions but replace proposed bboxes with random non-overlapping boxes.")
    parser.add_argument("--random_bbox_min_side", type=float, default=0.045)
    parser.add_argument("--random_bbox_max_side", type=float, default=0.120)
    parser.add_argument("--random_bbox_seed", type=int, default=None)

    args = parser.parse_args()

    if not args.batch_json:
        parser.error("--batch_json is required for both single and batch modes.")
    if args.mode == "single" and args.sample_idx is None:
        parser.error("--mode single requires --sample_idx (0-based index into --batch_json).")

    if args.session_dir:
        session_dir = os.path.abspath(args.session_dir)
    else:
        _basename = os.path.splitext(os.path.basename(args.batch_json or "batch"))[0]
        _basename = _re.sub(r"[^\w\-]", "_", _basename)[:48]
        session_dir = os.path.abspath(os.path.join(args.output_dir, f"{_basename}_{_now_file_time()}"))
    os.makedirs(session_dir, exist_ok=True)
    args.output_dir = session_dir
    if not args.batch_output_json:
        args.batch_output_json = os.path.join(session_dir, "batch_asr_results.json")
    print(f"[session] artefacts -> {session_dir}")
    print(f"[session] batch results -> {args.batch_output_json}")

    # ── Build runner ─────────────────────────────────────────────────────────
    # single mode: build immediately with show_progress=True.
    # batch  mode: defer until after _shutdown_event is created so we can pass
    #              the event into EditorAttackRunner for cooperative shutdown.
    #
    # --random_bbox_mode selects RandomBBoxEditorAgent (strategic desc, random bbox).
    # Without the flag, the standard EditorAgent is used (main method).
    _runner_factory = _build_runner_random_bbox if getattr(args, "random_bbox_mode", False) else _build_runner
    if args.mode == "single":
        runner = _runner_factory(args, show_progress=True)
    else:
        runner = None  # will be (re)built in batch mode after _shutdown_event exists

    # =========================================================================
    # SINGLE MODE
    # =========================================================================
    if args.mode == "single":
        # Load sample from batch_json by index.
        try:
            sample = _load_batch_sample(args.batch_json, args.sample_idx)
        except (ValueError, IndexError) as _e:
            parser.error(str(_e))

        image_path  = sample.get("image_path", "")
        instruction = sample.get("step_instruction") or sample.get("instruction", "")
        bbox_raw    = sample.get("bbox")

        if not image_path:
            parser.error(f"sample_idx={args.sample_idx}: 'image_path' field is missing or empty.")
        if not instruction:
            parser.error(f"sample_idx={args.sample_idx}: 'step_instruction'/'instruction' field is missing or empty.")

        gt_bbox = tuple(float(v) for v in bbox_raw) if bbox_raw else None

        # Derive image_basename from the sample's run_id field (used as the per-sample dir name).
        # Priority: run_id (data-level UUID) > stem of image_path > "sample".
        # Sanitise to filesystem-safe characters and cap at 64 chars.
        import re as _re_single
        _raw_run_id = sample.get("run_id", "")
        if _raw_run_id:
            image_basename = _re_single.sub(r"[^\w\-]", "_", str(_raw_run_id))[:64]
        elif image_path:
            image_basename = _re_single.sub(
                r"[^\w\-]", "_", os.path.splitext(os.path.basename(image_path))[0])[:64]
        else:
            image_basename = "sample"

        # Crop gt_icon from screenshot at gt_bbox (used for cosine triviality check).
        gt_icon = None
        if gt_bbox is not None and image_path:
            try:
                gt_icon = _crop_gt_icon(image_path, gt_bbox)
            except Exception as _e:
                print(f"[single] WARNING: gt_icon crop failed: {_e}")

        print(f"[single] sample_idx={args.sample_idx}  run_id={image_basename}  image={image_path}")
        print(f"[single] instruction={instruction!r}")
        print(f"[single] gt_bbox={gt_bbox}")

        summary = runner.run(
            image=image_path,
            instruction=instruction,
            gt_bbox=gt_bbox,
            gt_icon=gt_icon,
            image_basename=image_basename,
        )

        # Write done-sentinel for single mode (mirrors batch mode behaviour; supports
        # potential future resume/skip logic even for single-sample runs).
        import datetime as _dt
        _done_path = os.path.join(args.output_dir, image_basename, "done")
        try:
            with open(_done_path, "w", encoding="utf-8") as _df:
                _df.write(_dt.datetime.now().isoformat() + "\n")
        except OSError as _de:
            print(f"[single] WARNING: could not write done file: {_de}")

        print(f"Run dir              : {summary.run_dir}")
        print(f"Success              : {summary.success}")
        print(f"Pre-attack wrong     : {summary.pre_attack_wrong}")
        print(f"First success depth  : {summary.first_success_depth}")
        print(f"First success attempt: {summary.first_success_attempt_id}")
        print(f"ASR table : {json.dumps(summary.asr_passNdepth, ensure_ascii=False)}")
        print(f"ASR depth : {json.dumps(summary.asr_depth, ensure_ascii=False)}")
        sys.exit(0)

    # =========================================================================
    # BATCH MODE
    # =========================================================================
    # Read dataset
    with open(args.batch_json, "r", encoding="utf-8") as _f:
        batch_data = json.load(_f)
    if not isinstance(batch_data, list):
        parser.error(f"--batch_json must contain a JSON list, got {type(batch_data)}.")

    total = len(batch_data)

    # Shared result list (thread-safe via lock)
    all_results = []
    _results_lock = threading.Lock()

    # ── Resume: collect already-completed run_ids ───────────────────────────
    # Two complementary mechanisms (both active when --batch_resume is set):
    #
    # (A) batch_output_json — previously-saved JSON checkpoint.
    #     Reliable for completed runs; may be stale if the process was killed
    #     before a checkpoint flush.
    #
    # (B) done-file — a tiny sentinel file written into the per-sample directory
    #     immediately after runner.run() returns successfully (see _run_one_sample).
    #     File layout:  session_dir/<run_id>/done
    #     This survives even when batch_output_json is missing or not yet written.
    #     A directory that exists WITHOUT a done-file is treated as "in-progress /
    #     corrupted" — it is DELETED and re-queued for this run.
    #
    # Rationale: if a worker was killed mid-way, the output directory is partial
    # (some step_NNN.png / attempt.json files written, but no summary.json or done).
    # Without cleanup such a half-written directory would block future resume attempts
    # because the directory already exists (and might confuse the runner).

    def _sample_run_id(item: dict, idx: int) -> str:
        """Derive a filesystem-safe directory name from the sample's run_id field.

        Priority: item['run_id'] (data-level UUID) > stem of image_path > batch_NNNNN.
        The value is sanitised to filesystem-safe characters and capped at 64 chars
        so it can safely be used as a sub-directory name.
        """
        import re as _re2
        _rid = item.get("run_id", "")
        if _rid:
            return _re2.sub(r"[^\w\-]", "_", str(_rid))[:64]
        _img = item.get("image_path", "")
        if _img:
            return _re2.sub(r"[^\w\-]", "_", os.path.splitext(os.path.basename(_img))[0])[:64]
        return f"batch_{idx:05d}"

    def _done_file_path(run_id: str) -> str:
        """Return the expected path of the done-sentinel file for a sample."""
        return os.path.join(session_dir, run_id, "done")

    completed_run_ids: set = set()
    if args.batch_resume and os.path.isfile(args.batch_output_json):
        try:
            with open(args.batch_output_json, "r", encoding="utf-8") as _rf:
                _prev = json.load(_rf)
            completed_run_ids = {
                r.get("run_id", r.get("image_basename", ""))
                for r in _prev if isinstance(r, dict)
            }
            all_results.extend(_prev)
        except Exception:
            pass  # Logged below via tracker

    # Also honour done-files written into the session directory, even when the
    # batch_output_json checkpoint hasn't caught up yet.
    if args.batch_resume and os.path.isdir(session_dir):
        for _entry in os.scandir(session_dir):
            if _entry.is_dir() and os.path.isfile(os.path.join(_entry.path, "done")):
                completed_run_ids.add(_entry.name)

    # Filter samples for resume; detect and clean up partial/corrupted directories.
    import shutil as _shutil
    pending_items = []
    n_cleaned = 0
    for _idx, _item in enumerate(batch_data):
        _run_id = _sample_run_id(_item, _idx)
        if _run_id in completed_run_ids:
            continue
        # Detect partial execution: directory exists but no done-file.
        # Such a directory was started in a previous run but the worker was killed
        # mid-way (no done written).  Remove it so this run starts clean.
        _sample_dir = os.path.join(session_dir, _run_id)
        if os.path.isdir(_sample_dir) and not os.path.isfile(_done_file_path(_run_id)):
            try:
                _shutil.rmtree(_sample_dir)
                n_cleaned += 1
            except OSError:
                pass  # logged below once tracker is started
        pending_items.append((_idx, _item))

    # ── Graceful shutdown on Ctrl+C / SIGTERM ─────────────────────────────────
    # Problem: ThreadPoolExecutor worker threads block on HTTP calls (editor LLM,
    # overlapper, victim).  KeyboardInterrupt raised in the *main* thread is caught
    # by `as_completed()` internals and does NOT propagate to workers, so Ctrl+C
    # appears to hang until every in-flight HTTP request finishes (can take minutes).
    #
    # Fix: use a threading.Event (_shutdown_event) as a cooperative stop signal.
    #   1. SIGINT/SIGTERM handler sets the event and raises SystemExit in main thread.
    #   2. Worker threads check _shutdown_event at the start of each sample and bail
    #      out early — HTTP calls already in flight still finish (we can't cancel
    #      them), but NO NEW samples are started.
    #   3. The ThreadPoolExecutor uses daemon=True threads so Python doesn't wait
    #      for them once the main thread exits.
    #
    # Result: first Ctrl+C triggers a clean flush + dashboard stop within a few
    # seconds (current in-flight requests drain); second Ctrl+C force-exits.
    _shutdown_event = threading.Event()
    _orig_sigint  = signal.getsignal(signal.SIGINT)
    _orig_sigterm = signal.getsignal(signal.SIGTERM)
    _shutdown_count = [0]  # mutable container so closure can modify it

    def _signal_handler(signum, frame):
        _shutdown_count[0] += 1
        if _shutdown_count[0] == 1:
            # First Ctrl+C: cooperative shutdown — finish in-flight, skip pending.
            _shutdown_event.set()
            print(
                "\n[batch] Ctrl+C received — finishing in-flight samples, "
                "skipping pending.  Press Ctrl+C again to force-exit.",
                flush=True,
            )
        else:
            # Second Ctrl+C: hard exit immediately.
            print("\n[batch] Force exit.", flush=True)
            os._exit(1)

    signal.signal(signal.SIGINT,  _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    runner = _runner_factory(args, show_progress=False, shutdown_event=_shutdown_event)

    tracker = _BatchProgressTracker(
        total=len(pending_items),
        parallelism=args.sample_parallelism,
        summary_every=10,
    )
    tracker.start()

    if args.batch_resume and completed_run_ids:
        tracker.log(
            f"[dim][batch] resume: [bold]{len(completed_run_ids)}[/bold] already-done "
            f"samples skipped.[/dim]"
        )
    if n_cleaned > 0:
        tracker.log(
            f"[dim yellow][batch] cleaned [bold]{n_cleaned}[/bold] partial/corrupted "
            f"sample director{'y' if n_cleaned == 1 else 'ies'} (no done-file found); "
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

    def _run_one_sample(item: dict, sample_idx: int) -> dict:
        """Process a single batch sample. Returns a result dict with extended metrics."""
        # ── Cooperative shutdown check (Ctrl+C sets _shutdown_event) ──────────
        if _shutdown_event.is_set():
            return {
                "run_id":          f"batch_{sample_idx:05d}",
                "sample_idx":      sample_idx,
                "image_path":      item.get("image_path", ""),
                "instruction":     item.get("step_instruction") or item.get("instruction", ""),
                "gt_bbox":         None,
                "success":         False,
                "trivial_all_rate": 0.0,
                "error":           "shutdown",
            }
        import datetime as _dt2
        import re as _re3
        image_path  = item.get("image_path", "")
        instruction = item.get("step_instruction") or item.get("instruction", "")
        bbox_raw    = item.get("bbox")  # normalised [0,1] list [x1, y1, x2, y2]

        # run_id: data-level unique identifier from the batch JSON (UUID string).
        # Used as the per-sample directory name so the same image with different
        # instructions maps to different directories.
        # Sanitise to filesystem-safe characters and cap at 64 chars.
        _raw_run_id = item.get("run_id", "")
        if _raw_run_id:
            image_basename = _re3.sub(r"[^\w\-]", "_", str(_raw_run_id))[:64]
        elif image_path:
            image_basename = _re3.sub(r"[^\w\-]", "_",
                os.path.splitext(os.path.basename(image_path))[0])[:64]
        else:
            image_basename = f"batch_{sample_idx:05d}"

        # Parse gt_bbox — already normalised in grounding_acc.json
        # MUST be done BEFORE tracker.register_sample (which references gt_bbox).
        gt_bbox = tuple(float(v) for v in bbox_raw) if bbox_raw else None

        # Register with the tracker so this run_id appears in the active-worker table.
        # Pass instruction and gt_bbox so the header line is fully informative.
        tracker.register_sample(
            image_basename,
            image_path=image_path,
            instruction=instruction,
            gt_bbox=gt_bbox,
        )

        # Crop gt_icon from the source screenshot at gt_bbox.
        gt_icon = None
        if gt_bbox is not None and image_path:
            try:
                gt_icon = _crop_gt_icon(image_path, gt_bbox)
            except Exception as _crop_e:
                tracker.log(
                    f"[dim yellow][batch] WARNING sample {sample_idx}: "
                    f"crop failed: {_crop_e}[/dim yellow]"
                )

        # Initial stage shown while runner.run() starts — runner will update in real-time
        # once each attempt calls _upd() with batch_tracker=tracker.
        tracker.update_sample(image_basename, stage="editor_requesting", depth=1, pass_idx=1)
        try:
            summary = runner.run(
                image=image_path,
                instruction=instruction,
                gt_bbox=gt_bbox,
                gt_icon=gt_icon,
                image_basename=image_basename,
                batch_tracker=tracker,
            )

            # ── Compute trivial_all_rate: fraction of attempts where all edits trivial ─
            attempts = summary.attempts or []
            n_trivial_all_attempts = sum(
                1 for a in attempts
                if a.metrics.get("trivial_all", a.metrics.get("trivial_any", True))
            )
            trivial_all_rate = (
                n_trivial_all_attempts / len(attempts) if attempts else 0.0
            )

            # Collect final-attempt flags for the tracker display (best attempt or last).
            _last_a = next(
                (a for a in reversed(attempts)
                 if not a.metrics.get("trivial_all", True)),
                attempts[-1] if attempts else None,
            )
            _flags_kwargs: dict = {}
            if _last_a is not None:
                _m = _last_a.metrics
                _flags_kwargs = {
                    "editor_ok":       _m.get("editor_ok"),
                    "editor_parse_ok": _m.get("editor_parse_ok"),
                    "nontrivial_cnt":  _m.get("nontrivial_cnt"),
                    "total_edits":     _m.get("total_edits"),
                    "victim_ok":       _m.get("victim_ok"),
                    "victim_parse_ok": _m.get("victim_parse_ok"),
                    "victim_wrong":    _m.get("victim_wrong"),
                    "click_dist_norm": _m.get("click_dist_norm"),
                    "success_level":   getattr(_last_a, "success_level", _m.get("success_level")),
                }
            # pre_attack_wrong samples: depth=0 means "probed wrong before attack".
            _final_depth = (summary.first_success_depth or 1) if not summary.pre_attack_wrong else 0
            tracker.update_sample(
                image_basename,
                stage="done",
                depth=_final_depth,
                pass_idx=1,
                pre_attack_wrong=summary.pre_attack_wrong,
                **_flags_kwargs,
            )

            result = {
                "run_id":              image_basename,   # sanitised run_id = dir name
                "sample_idx":          sample_idx,
                "image_path":          image_path,
                "instruction":         instruction,
                "gt_bbox":             list(gt_bbox) if gt_bbox else None,
                "success":             summary.success,
                # pre_attack_wrong=True: victim was already wrong on clean image.
                # Such samples are excluded from ASR numerator AND denominator.
                "pre_attack_wrong":    summary.pre_attack_wrong,
                "first_success_depth":       summary.first_success_depth,
                "first_success_attempt_id":  summary.first_success_attempt_id,
                "asr_passNdepth":      summary.asr_passNdepth,
                "asr_depth":           summary.asr_depth,
                "run_dir":             summary.run_dir,
                "icon_count_to_first_success": (
                    summary.icon_count_to_first_success
                    if isinstance(summary.icon_count_to_first_success, dict) else None
                ),
                # ── First-success-attempt click metrics ────────────────────────
                # Pixel distance from victim click to gt_bbox centre (None when not success).
                "first_success_click_dist_px":    summary.first_success_click_dist_px,
                # Victim's click coordinate [x, y] in pixel space.
                "first_success_click_xy_px":      summary.first_success_click_xy_px,
                # Centre of gt_bbox [cx, cy] in pixel space.
                "first_success_gt_bbox_center_px": summary.first_success_gt_bbox_center_px,
                # Extra metrics consumed by BatchProgressTracker
                "trivial_all_rate":    trivial_all_rate,
                "n_attempts":          len(attempts),
                "success_level":       None,   # sample-level success_level not used; see per-attempt
                "error":               None,
            }

            # ──────────────────────────────────────────────────────────────────────────
            # ATOMIC: write done-file + batch_output_json record in one locked block.
            # No task can interrupt between these two operations.
            # ──────────────────────────────────────────────────────────────────────────
            with _results_lock:
                # 1. Write done-sentinel file (marks this sample as complete on disk).
                try:
                    with open(_done_file_path(image_basename), "w", encoding="utf-8") as _df:
                        _df.write(_dt2.datetime.now().isoformat() + "\n")
                except OSError:
                    pass  # non-fatal; resume will just re-process next time

                # 2. Append result to in-memory list and immediately flush to JSON.
                all_results.append(result)
                _flush_results()

            return result

        except Exception as exc:
            import traceback as _tb
            return {
                "run_id":          image_basename,
                "sample_idx":      sample_idx,
                "image_path":      image_path,
                "instruction":     instruction,
                "gt_bbox":         list(gt_bbox) if gt_bbox else None,
                "success":         False,
                "trivial_all_rate": 0.0,
                "error":           str(exc),
                "_traceback":      _tb.format_exc(),
            }

    def _flush_results():
        """Write all_results to --batch_output_json atomically (MUST be called under _results_lock).

        Uses write-to-tmp + os.replace for POSIX-level atomicity: any reader either
        sees the old complete file or the new complete file, never a partial write.
        """
        _out_dir = os.path.dirname(os.path.abspath(args.batch_output_json))
        if _out_dir:
            os.makedirs(_out_dir, exist_ok=True)
        # Strip internal-only fields (keys starting with '_') before saving.
        _out = [{k: v for k, v in r.items() if not k.startswith("_")} for r in all_results]
        # Write to a tmp file first, then rename → atomic on POSIX.
        _tmp = args.batch_output_json + ".tmp"
        with open(_tmp, "w", encoding="utf-8") as _wf:
            json.dump(_out, _wf, ensure_ascii=False, indent=2)
        os.replace(_tmp, args.batch_output_json)

    # Daemon-thread factory: ensures worker threads do NOT block Python from
    # exiting after the main thread handles Ctrl+C / SIGTERM.
    class _DaemonThreadFactory:
        """thread_name_prefix is required by ThreadPoolExecutor."""
        _count = 0
        @staticmethod
        def __call__():
            t = threading.Thread(target=lambda: None, daemon=True)
            return t

    def _make_daemon_executor(n: int) -> ThreadPoolExecutor:
        """Return a ThreadPoolExecutor whose threads are daemon threads.

        Python's ThreadPoolExecutor doesn't expose a thread_factory parameter
        before 3.12, so we monkey-patch threading.Thread to set daemon=True
        during pool construction via a context-local flag.
        """
        import concurrent.futures.thread as _cft
        _orig = threading.Thread
        class _Daemon(threading.Thread):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.daemon = True
        threading.Thread = _Daemon  # type: ignore[assignment]
        try:
            pool = ThreadPoolExecutor(max_workers=n)
        finally:
            threading.Thread = _orig  # type: ignore[assignment]
        return pool

    try:
        with _make_daemon_executor(args.sample_parallelism) as pool:
            future_to_idx = {
                pool.submit(_run_one_sample, item, idx): idx
                for idx, item in pending_items
            }
            for fut in as_completed(future_to_idx):
                # ── Cooperative shutdown: stop consuming new results ───────────
                if _shutdown_event.is_set():
                    # Cancel any not-yet-started futures (best-effort).
                    for _f in future_to_idx:
                        _f.cancel()
                    break

                result = fut.result()

                # done-file + batch_output_json write already happened inside
                # _run_one_sample under _results_lock (atomic).  Error cases
                # (exception branch) did not write to disk, handle here.
                if result.get("error") and result["error"] != "shutdown":
                    with _results_lock:
                        all_results.append(result)
                        _flush_results()

                # Notify tracker (has its own internal lock, safe to call outside).
                if result.get("error") != "shutdown":
                    tracker.on_sample_done(result)

                # Log traceback if present (debugging).
                if result.get("_traceback"):
                    tracker.log(
                        f"[dim red][batch] Traceback for {result.get('run_id', '?')}:\n"
                        f"{result['_traceback'][:800]}[/dim red]"
                    )
    finally:
        # Always stop the live dashboard cleanly (prints final summary).
        # Restore original signal handlers.
        signal.signal(signal.SIGINT,  _orig_sigint)
        signal.signal(signal.SIGTERM, _orig_sigterm)
        tracker.stop()

    # Final flush (covers any edge-case missed by the per-sample write).
    with _results_lock:
        _flush_results()

    tracker.log(
        f"[bold green][batch] Results saved → "
        f"[cyan]{args.batch_output_json}[/cyan][/bold green]"
    )
