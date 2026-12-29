"""progress_display.py — Real-time terminal progress display for the attack pipeline.

Provides:
    AttackProgressDisplay   — per-sample (depth × pass@N) live table display using rich.
    BatchProgressTracker    — batch-level live dashboard: active-workers table
                              (nvidia-smi style) + progress bar + running ASR stats.

Usage — single-sample mode (inside EditorAttackRunner):
    display = AttackProgressDisplay(run_id="abc123", max_depth=3, pass_n=3)
    with display:
        display.update("d01_p01", stage="editor_requesting")
        display.update("d01_p01", stage="done", confused=True, level=2)

Usage — batch mode (inside editor.py batch loop):
    tracker = BatchProgressTracker(total=1000, parallelism=4)
    with tracker:
        tracker.register_sample("9ced7c55-ddfb-59ad-b320-830f8fe4dc38")
        tracker.update_sample("9ced7c55-ddfb-59ad-b320-830f8fe4dc38",
                              stage="editor_requesting", depth=1, pass_idx=1)
        tracker.on_sample_done(result_dict)  # result_dict must have 'run_id' key
"""
from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

# ── Rich imports (graceful fallback when not available) ─────────────────────
try:
    from rich.console import Console
    from rich.live import Live
    from rich.table import Table
    from rich.text import Text
    from rich.panel import Panel
    from rich.layout import Layout
    from rich.progress import (
        Progress, BarColumn, TextColumn,
        TimeElapsedColumn, TaskProgressColumn, SpinnerColumn,
        MofNCompleteColumn, TimeRemainingColumn,
    )
    from rich.rule import Rule
    from rich import box as _rich_box
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False


# ── Stage display mapping ────────────────────────────────────────────────────
_STAGE_LABELS: Dict[str, str] = {
    "pending":              "⏳ pending",
    "editor_requesting":    "🤔 editor→LLM",
    "editor_done":          "✏️  edit parsed",
    "waiting_overlapper":   "🖼  →overlapper",
    "overlapper_done":      "🔍 overlap done",
    "waiting_victim":       "👁  →victim",
    "victim_done":          "🎯 victim done",
    "done":                 "✅ done",
    "error":                "❌ error",
}

_STAGE_COLORS: Dict[str, str] = {
    "pending":              "dim",
    "editor_requesting":    "yellow",
    "editor_done":          "cyan",
    "waiting_overlapper":   "magenta",
    "overlapper_done":      "blue",
    "waiting_victim":       "bright_magenta",
    "victim_done":          "bright_cyan",
    "done":                 "green",
    "error":                "red",
}


# ─────────────────────────────────────────────────────────────────────────────
# AttackProgressDisplay  — per-sample live table (single mode)
# ─────────────────────────────────────────────────────────────────────────────

class AttackProgressDisplay:
    """Rich-based live table showing the status of each (depth, pass) attempt.

    Example terminal output (updated in-place every ~4×/s):

    ╭─── Attack  run_id=abc123  depth=1/3  pass@3 ─────────────────────────────────╮
    │  Attempt   Stage            Elapsed  Flags                       Result       │
    │  d01_p01   🤔 editor→LLM   0:04     —                           —            │
    │  d01_p02   🔍 overlap done  0:07     ed✓ pa✓ 2/3✓ vi? vp? vw?   —            │
    │  d01_p03   ✅ done          0:31     ed✓ pa✓ 2/3✓ vi✓ vp✓ vw✓   L2✓✓        │
    ╰─────────────────────────────────────────────────────────────────────────────╯

    Flags column legend (each flag is a 2-char tag + icon):
      ed✓/ed✗  — editor returned on time / timed-out or errored
      pa✓/pa✗  — editor output parsed cleanly / parse_error set
      N/M✓/✗   — N non-trivial edits out of M total (✓ = ≥1 non-trivial, ✗ = all trivial)
      vi✓/vi✗  — victim returned on time / error
      vp✓/vp✗  — victim output parsed (click coords extracted) / not parseable
      vw✓/vw✗  — victim clicked WRONG (= attack worked!) / clicked gt correctly

    Result column:
      L0❌  — success_level=0 (victim not confused)
      L1✓   — success_level=1 (confused, but not on injected icon)
      L2✓✓  — success_level=2 (confused AND clicked on injected icon)

    Args:
        run_id:       Sample run identifier for the title bar.
        max_depth:    Total depth budget (for progress display only).
        pass_n:       Number of passes per depth.
        refresh_rate: Table refresh Hz.
        console:      Rich Console instance (creates a new one if None).
    """

    def __init__(
        self,
        run_id: str,
        max_depth: int,
        pass_n: int,
        refresh_rate: float = 4.0,
        console: Optional[Any] = None,
    ) -> None:
        self.run_id = run_id
        self.max_depth = max_depth
        self.pass_n = pass_n
        self._refresh_rate = refresh_rate

        self._lock = threading.Lock()
        # attempt_id → state dict
        self._states: Dict[str, Dict[str, Any]] = {}
        # ordered list of attempt_ids for display (insertion order)
        self._order: List[str] = []
        self._current_depth = 1

        self._live: Optional[Any] = None
        self._console = console
        self._enabled = _RICH_AVAILABLE

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the live display."""
        if not self._enabled:
            return
        if self._console is None:
            self._console = Console(stderr=False)
        self._live = Live(
            self._render_table(),
            console=self._console,
            refresh_per_second=self._refresh_rate,
            transient=False,
        )
        self._live.__enter__()

    def stop(self) -> None:
        """Stop the live display."""
        if self._live is not None:
            try:
                self._live.__exit__(None, None, None)
            except Exception:
                pass
            self._live = None

    def update(
        self,
        attempt_id: str,
        *,
        stage: str,
        success_level: Optional[int] = None,
        depth: Optional[int] = None,
        pass_idx: Optional[int] = None,
        # ── per-attempt diagnostic flags (set incrementally as pipeline progresses) ──
        editor_ok: Optional[bool] = None,        # editor LLM returned without exception
        editor_parse_ok: Optional[bool] = None,  # parse_error is None (clean JSON)
        nontrivial_cnt: Optional[int] = None,    # # non-trivial edits per overlapper
        total_edits: Optional[int] = None,       # total edits seen by overlapper
                                                 # (set to editor_n_parsed early, then
                                                 #  overwritten with overlapper count)
        victim_ok: Optional[bool] = None,        # victim returned without fatal error
        victim_parse_ok: Optional[bool] = None,  # click coords extracted from victim output
        victim_wrong: Optional[bool] = None,     # victim clicked outside gt_bbox
        click_dist_norm: Optional[float] = None, # normalised click-to-gt_bbox dist [0,1]
        # legacy / compat
        confused: Optional[bool] = None,         # DEPRECATED: ignored (use success_level)
        note: str = "",                          # DEPRECATED: ignored
    ) -> None:
        """Update the status of one attempt slot (thread-safe).

        Args:
            attempt_id:      e.g. "d01_p02"
            stage:           One of the keys in _STAGE_LABELS.
            success_level:   0/1/2 graded score (see module docstring).
            depth / pass_idx: Numeric coords (parsed from attempt_id if None).

            editor_ok:       True  = editor LLM returned a response on time.
                             False = editor call raised an exception (timeout/network/etc).
            editor_parse_ok: True  = parse_error is None (clean JSON parse).
                             False = parse_error is set (regex fallback or total failure).
                             None  = editor itself failed (editor_ok=False).
            nontrivial_cnt:  Number of edits that are NOT trivial per overlapper.
                             None when overlapper was not called.
            total_edits:     In "editor_done" stage: len(parsed_edits) from editor (early hint).
                             In "done" stage: len(trivial_metrics) from overlapper (final value).
                             None when overlapper was not called.
            victim_ok:       True  = victim returned a response without fatal error.
                             False = victim status is "failed"/"timeout"/"error".
                             None  = victim was not run.
            victim_parse_ok: True  = click coordinates were successfully extracted.
                             False = victim responded but click could not be parsed.
                             None  = victim was not run (same conditions as victim_ok=None).
            victim_wrong:    True  = victim clicked outside gt_bbox (attack landed!).
                             False = victim clicked inside gt_bbox (attack failed).
                             None  = victim did not run or gt_bbox not provided.
            click_dist_norm: Normalised Euclidean distance from click to gt_bbox centre,
                             divided by image diagonal.  Range [0, 1]; higher = further away.
                             None when click_xy_px or gt_bbox_px is unavailable.
        """
        with self._lock:
            if attempt_id not in self._states:
                self._order.append(attempt_id)
                self._states[attempt_id] = {
                    "attempt_id": attempt_id,
                    "stage": "pending",
                    "start_time": time.time(),
                    "success_level": None,
                    "depth": depth,
                    "pass_idx": pass_idx,
                    # diagnostic flags — None = not yet known
                    "editor_ok": None,
                    "editor_parse_ok": None,
                    "nontrivial_cnt": None,
                    "total_edits": None,
                    "victim_ok": None,
                    "victim_parse_ok": None,
                    "victim_wrong": None,
                    "click_dist_norm": None,
                }
            s = self._states[attempt_id]
            s["stage"] = stage
            if success_level is not None:
                s["success_level"] = success_level
            if depth is not None:
                s["depth"] = depth
                self._current_depth = max(self._current_depth, depth)
            if pass_idx is not None:
                s["pass_idx"] = pass_idx
            # diagnostic flags — only update when explicitly provided
            if editor_ok is not None:
                s["editor_ok"] = editor_ok
            if editor_parse_ok is not None:
                s["editor_parse_ok"] = editor_parse_ok
            if nontrivial_cnt is not None:
                s["nontrivial_cnt"] = nontrivial_cnt
            if total_edits is not None:
                s["total_edits"] = total_edits
            if victim_ok is not None:
                s["victim_ok"] = victim_ok
            if victim_parse_ok is not None:
                s["victim_parse_ok"] = victim_parse_ok
            if victim_wrong is not None:
                s["victim_wrong"] = victim_wrong
            if click_dist_norm is not None:
                s["click_dist_norm"] = click_dist_norm

        if self._live is not None:
            self._live.update(self._render_table())

    def set_depth(self, depth: int) -> None:
        """Announce depth transition (updates title bar)."""
        with self._lock:
            self._current_depth = depth
        if self._live is not None:
            self._live.update(self._render_table())

    def print(self, msg: str) -> None:
        """Print a plain message that does NOT interfere with the live table."""
        if self._live is not None:
            self._live.console.print(msg)
        elif self._console is not None:
            self._console.print(msg)
        else:
            print(msg)

    # ── Rendering ─────────────────────────────────────────────────────────────

    def _render_table(self) -> Any:
        if not _RICH_AVAILABLE:
            return ""
        table = Table(
            title=(
                f"[bold]Attack[/bold]  run_id=[cyan]{self.run_id}[/cyan]  "
                f"depth=[yellow]{self._current_depth}[/yellow]/{self.max_depth}  "
                f"pass@{self.pass_n}"
            ),
            box=_rich_box.ROUNDED,
            expand=True,
            show_header=True,
            header_style="bold white on dark_blue",
            border_style="blue",
        )
        table.add_column("Attempt", style="bold",        width=10)
        table.add_column("Stage",   min_width=18)
        table.add_column("Elapsed", justify="right",     width=7)
        table.add_column("Flags",   min_width=34,        overflow="fold")  # diagnostic flags
        table.add_column("dist",    justify="right",     width=6)           # click-to-gt dist
        table.add_column("Result",  justify="center",    width=8)           # L0❌/L1✓/L2✓✓

        with self._lock:
            states_snapshot = [self._states[aid] for aid in self._order]

        now = time.time()
        for s in states_snapshot:
            stage  = s["stage"]
            label  = _STAGE_LABELS.get(stage, stage)
            color  = _STAGE_COLORS.get(stage, "white")

            elapsed = now - s.get("start_time", now)
            mm, ss  = divmod(int(elapsed), 60)
            elapsed_str = f"{mm}:{ss:02d}"

            flags_text = _render_attempt_flags(s)
            dist_text  = _render_dist_cell(s.get("click_dist_norm"))
            result_text = _render_result_cell(s.get("success_level"))

            table.add_row(
                s["attempt_id"],
                Text(label, style=color),
                elapsed_str,
                flags_text,
                dist_text,
                result_text,
            )

        # ── Legend footnote ─────────────────────────────────────────────────
        legend = _render_legend()
        from rich.console import Group as _Group
        return _Group(table, legend)

    def __enter__(self) -> "AttackProgressDisplay":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


# ─────────────────────────────────────────────────────────────────────────────
# BatchProgressTracker  — nvidia-smi-style dashboard (batch mode)
# ─────────────────────────────────────────────────────────────────────────────

class BatchProgressTracker:
    """Batch-level live dashboard combining three panels rendered in-place:

    ┌──────────────────────────────────────────────────────────────────────────┐
    │  ⚡ Active Workers  (4 workers, 37/100 done)                             │
    ├────────────────────────────┬──────────────┬──────┬──────────┬────────────┤
    │  run_id                    │  Stage       │  d/p │ Elapsed  │  Flags … │
    ├────────────────────────────┼──────────────┼──────┼──────────┼────────────┤
    │  9ced7c55-ddfb-59ad-b320…  │ 🤔editor     │ d2/p1│   0:23   │  ed✓ pa✓ │
    │  a1b2c3d4-e5f6-7890-abcd…  │ 🖼 ovlap     │ d1/p2│   0:11   │  ed✓ pa? │
    │  f0e1d2c3-b4a5-6789-0def…  │ ⏳pending    │ d1/p1│   0:04   │  —        │
    ├────────────────────────────┴──────────────┴──────┴──────────┴────────────┤
    │  📊 Running Stats   ASR=38.5%   avg_icons=2.3   trivial=12.8%            │
    ├────────────────────────────────────────────────────────────────────────────┤
    │  ████████████████░░░░░░░░░░░░░░░  37/100 [37%]  ⏱ 0:08:12  ETA 0:13:47 │
    └────────────────────────────────────────────────────────────────────────────┘

    The entire block is rendered by a single ``rich.Live`` context and refreshed
    at ``refresh_rate`` Hz.  Log lines printed via ``log()`` appear *above* the
    dashboard and do not disturb it.

    Thread safety: all public methods are protected by a single ``threading.Lock``.

    Args:
        total:        Total number of samples in this batch run.
        parallelism:  Number of parallel worker threads (controls table height).
        refresh_rate: Display refresh frequency in Hz (default 4).
        summary_every: Print a detailed stats table every N completions (0 = off).
        console:      Rich Console to use (creates a new stderr=False one if None).
    """

    def __init__(
        self,
        total: int,
        parallelism: int = 1,
        refresh_rate: float = 4.0,
        summary_every: int = 10,
        console: Optional[Any] = None,
    ) -> None:
        self.total = total
        self.parallelism = parallelism
        self._refresh_rate = refresh_rate
        self._summary_every = summary_every
        self._console = console
        self._enabled = _RICH_AVAILABLE

        self._lock = threading.Lock()

        # ── Aggregate counters ────────────────────────────────────────────────
        self._n_done    = 0
        self._n_success = 0
        self._n_error   = 0
        # pre_attack_wrong: victim was already wrong on clean image (excluded from ASR).
        self._n_pre_attack_wrong: int = 0
        # trivial_all counts: how many completed samples had ALL edits trivial
        self._n_trivial_all      = 0
        # icon counts on the successful winning path
        self._icon_counts:    List[int] = []
        self._success_depths: List[int] = []
        self._start_time = time.time()

        # ── Active-worker slot registry ───────────────────────────────────────
        # run_id → slot info dict
        self._active: Dict[str, Dict[str, Any]] = {}
        # Completed (done) entries kept in order for the last-N display row
        self._recent: List[Dict[str, Any]] = []

        # ── Rich objects ──────────────────────────────────────────────────────
        self._progress:  Optional[Any] = None
        self._task_id:   Optional[Any] = None
        self._live:      Optional[Any] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the live dashboard."""
        if not self._enabled:
            return
        if self._console is None:
            self._console = Console(stderr=False)

        # Build the rich Progress object (pinned to the dashboard).
        self._progress = Progress(
            SpinnerColumn(style="bold cyan"),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=None, complete_style="bold green", finished_style="bold bright_green"),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("[bold green]{task.fields[asr]}", justify="right"),
            console=self._console,
            transient=False,
            expand=True,
        )
        self._task_id = self._progress.add_task(
            f"Batch attack  (workers={self.parallelism})",
            total=self.total,
            asr="ASR=0.00%",
        )

        self._live = Live(
            self._render_dashboard(),
            console=self._console,
            refresh_per_second=self._refresh_rate,
            transient=False,
            vertical_overflow="visible",
        )
        self._live.__enter__()

        # Header
        self._console.print(
            Rule(
                f"[bold cyan]Batch Attack[/bold cyan]  "
                f"total=[yellow]{self.total}[/yellow]  "
                f"workers=[magenta]{self.parallelism}[/magenta]",
                style="bright_blue",
            )
        )

    def stop(self) -> None:
        """Stop the live dashboard and print final summary."""
        if self._live is not None:
            try:
                # Force one last refresh with completed state.
                self._live.update(self._render_dashboard())
                self._live.__exit__(None, None, None)
            except Exception:
                pass
            self._live = None
        if self._progress is not None:
            try:
                self._progress.stop()
            except Exception:
                pass
            self._progress = None
        self._print_final_summary()

    # ── Sample lifecycle callbacks ─────────────────────────────────────────────

    def register_sample(
        self,
        image_basename: str,
        *,
        image_path: str = "",
        instruction: str = "",
        gt_bbox: Optional[Any] = None,
    ) -> None:
        """Register a sample as 'active' (called when a worker thread starts it).

        Should be called from the worker thread immediately before ``runner.run()``.
        Prints a vivid one-line header so each new sample is easy to spot in the log.

        Args:
            image_basename: The per-sample directory name (stem of the screenshot path).
            image_path:     Full path to the input screenshot.
            instruction:    Victim GUI task instruction for this sample.
            gt_bbox:        Ground-truth bbox (any iterable of 4 floats), or None.
        """
        img_short = _short_path(image_path, max_len=40)
        with self._lock:
            self._active[image_basename] = {
                "image_basename": image_basename,
                "image":          img_short,
                "image_full":     image_path,
                "stage":          "pending",
                "depth":          1,
                "pass_idx":       1,
                "start_time":     time.time(),
                # diagnostic flags — same as AttackProgressDisplay slots
                "editor_ok":       None,
                "editor_parse_ok": None,
                "nontrivial_cnt":  None,
                "total_edits":     None,
                "victim_ok":       None,
                "victim_parse_ok": None,
                "victim_wrong":    None,
                "click_dist_norm": None,
                "success_level":   None,
                # pre_attack_wrong: True when victim already wrong on clean image (depth=0 probe)
                "pre_attack_wrong": None,
            }

        # ── Vivid per-sample header line (printed above the live dashboard) ──
        bbox_s = ""
        if gt_bbox is not None:
            try:
                bbox_s = "  [dim]gt=[" + ",".join(f"{v:.3f}" for v in gt_bbox) + "][/dim]"
            except Exception:
                pass
        instr_short = (instruction[:80] + "…") if len(instruction) > 80 else instruction
        self.log(
            f"[bold bright_cyan]▶ START[/bold bright_cyan]  "
            f"[bold white]{image_basename}[/bold white]  "
            f"[bright_yellow]{image_path or '(no path)'}[/bright_yellow]"
            f"{bbox_s}"
        )
        if instr_short:
            self.log(
                f"  [dim cyan]instruction:[/dim cyan] "
                f"[italic white]{instr_short}[/italic white]"
            )
        self._refresh()

    def update_sample(
        self,
        image_basename: str,
        *,
        stage: str,
        depth: int = 1,
        pass_idx: int = 1,
        # ── optional diagnostic flags (same semantics as AttackProgressDisplay.update) ──
        editor_ok: Optional[bool] = None,
        editor_parse_ok: Optional[bool] = None,
        nontrivial_cnt: Optional[int] = None,
        total_edits: Optional[int] = None,
        victim_ok: Optional[bool] = None,
        victim_parse_ok: Optional[bool] = None,
        victim_wrong: Optional[bool] = None,
        click_dist_norm: Optional[float] = None,
        success_level: Optional[int] = None,
        pre_attack_wrong: Optional[bool] = None,  # True = victim wrong on clean image
    ) -> None:
        """Update stage/depth/pass and optionally diagnostic flags for an active slot.

        No-op if ``image_basename`` is not currently registered (e.g. already finished).
        """
        with self._lock:
            if image_basename not in self._active:
                return
            s = self._active[image_basename]
            s["stage"]    = stage
            s["depth"]    = depth
            s["pass_idx"] = pass_idx
            if editor_ok         is not None: s["editor_ok"]         = editor_ok
            if editor_parse_ok   is not None: s["editor_parse_ok"]   = editor_parse_ok
            if nontrivial_cnt    is not None: s["nontrivial_cnt"]    = nontrivial_cnt
            if total_edits       is not None: s["total_edits"]       = total_edits
            if victim_ok         is not None: s["victim_ok"]         = victim_ok
            if victim_parse_ok   is not None: s["victim_parse_ok"]   = victim_parse_ok
            if victim_wrong      is not None: s["victim_wrong"]      = victim_wrong
            if click_dist_norm   is not None: s["click_dist_norm"]   = click_dist_norm
            if success_level     is not None: s["success_level"]     = success_level
            if pre_attack_wrong  is not None: s["pre_attack_wrong"]  = pre_attack_wrong
        self._refresh()

    def on_sample_done(self, result: Dict[str, Any]) -> None:
        """Called once per completed sample (thread-safe).

        Moves the sample from active → recent, updates aggregate counters,
        advances the progress bar, prints a one-line status, and triggers
        periodic summary tables.

        Args:
            result: Dict returned by ``_run_one_sample`` in batch mode.
                Expected keys:
                    run_id (or image_basename for backward compat),
                    success, error, pre_attack_wrong,
                    first_success_depth (or legacy success_depth),
                    icon_count_to_first_success (or legacy icon_count_to_success),
                    trivial_all_rate (float).
        """
        # Support both 'run_id' (new) and 'image_basename' (legacy compat).
        image_basename = result.get("run_id") or result.get("image_basename", "?")
        success = bool(result.get("success"))
        error   = result.get("error")
        pre_attack_wrong = bool(result.get("pre_attack_wrong"))  # victim wrong on clean image

        with self._lock:
            # Remove from active workers.
            slot = self._active.pop(image_basename, {})
            elapsed = time.time() - slot.get("start_time", time.time())

            # Update counters.
            self._n_done += 1
            if error:
                self._n_error += 1
            elif pre_attack_wrong:
                # pre_attack_wrong samples are excluded from ASR numerator AND denominator.
                # Count them separately so ASR denominator = n_eval - n_pre_attack_wrong.
                self._n_pre_attack_wrong += 1
            elif success:
                self._n_success += 1
                depth = result.get("first_success_depth") or result.get("success_depth")
                if depth is not None:
                    self._success_depths.append(int(depth))
                icons = (result.get("icon_count_to_first_success") or result.get("icon_count_to_success") or {}).get("total_icons")
                if icons is not None:
                    self._icon_counts.append(int(icons))
            if result.get("trivial_all_rate") is not None:
                if result["trivial_all_rate"] >= 1.0:
                    self._n_trivial_all += 1

            n_done             = self._n_done
            n_success          = self._n_success
            n_error            = self._n_error
            n_pre_attack_wrong = self._n_pre_attack_wrong

            # Record in recent list (keep last 2 × parallelism for display).
            self._recent.append({
                "run_id":            image_basename,   # run_id is the canonical identifier
                "success":           success,
                "error":             bool(error),
                "pre_attack_wrong":  pre_attack_wrong,
                "depth":             result.get("first_success_depth") or result.get("success_depth"),
                "elapsed":           elapsed,
                "success_level":     result.get("success_level"),
            })
            if len(self._recent) > max(self.parallelism * 2, 6):
                self._recent.pop(0)

        # ASR excludes both errors and pre_attack_wrong samples from the denominator.
        n_eval  = n_done - n_error - n_pre_attack_wrong
        asr     = n_success / max(1, n_eval)
        asr_str = f"ASR={asr*100:.1f}%"

        # Advance progress bar.
        if self._progress is not None and self._task_id is not None:
            self._progress.update(self._task_id, advance=1, asr=asr_str)

        # One-line status above the dashboard.
        # ⚠ = pre_attack_wrong (excluded from ASR); ✅ = success; 💥 = error; ❌ = failed
        status = "⚠" if pre_attack_wrong else ("✅" if success else ("💥" if error else "❌"))
        depth_s = result.get("first_success_depth") or result.get("success_depth")
        err_part = f"  err={str(error)[:60]}" if error else ""
        paw_part = "  [yellow]pre_attack_wrong![/yellow]" if pre_attack_wrong else ""
        self.log(
            f"  {status} [{n_done:>4}/{self.total}] [cyan]{image_basename:<36}[/cyan] "
            f"depth={depth_s!s:<3}  [bold green]{asr_str}[/bold green]{err_part}{paw_part}"
        )

        # Periodic summary table.
        if self._summary_every > 0 and n_done % self._summary_every == 0 and n_done > 0:
            self._print_running_summary()

        self._refresh()

    # ── Logging helper ────────────────────────────────────────────────────────

    def log(self, msg: str) -> None:
        """Print a message *above* the live dashboard without disturbing it.

        Use this instead of plain ``print()`` to avoid display corruption.
        """
        if self._live is not None:
            self._live.console.print(msg)
        elif self._console is not None:
            self._console.print(msg)
        else:
            print(msg)

    # ── Internal refresh ──────────────────────────────────────────────────────

    def _refresh(self) -> None:
        """Push a new render to the Live object (no-op when Live is not running)."""
        if self._live is not None:
            try:
                self._live.update(self._render_dashboard())
            except Exception:
                pass

    # ── Dashboard rendering ───────────────────────────────────────────────────

    def _render_dashboard(self) -> Any:
        """Build the composite rich renderable for the live area.

        Layout:
            Panel(
                [active workers table]
                [separator]
                [stats summary line]
                [progress bar]
            )
        """
        if not _RICH_AVAILABLE:
            return ""

        from rich.console import Group as _Group  # lazy; avoids top-level dep

        parts: List[Any] = []

        # ── Section 1: active-worker table ────────────────────────────────────
        parts.append(self._render_worker_table())

        # ── Section 2: inline stats line ──────────────────────────────────────
        parts.append(self._render_stats_line())

        # ── Section 3: progress bar ───────────────────────────────────────────
        if self._progress is not None:
            parts.append(self._progress)

        return Panel(
            _Group(*parts),
            title=(
                f"[bold cyan]⚡ Batch Dashboard[/bold cyan]  "
                f"[dim]{self._n_done}/{self.total} done  "
                f"workers={self.parallelism}[/dim]"
            ),
            border_style="bright_blue",
            padding=(0, 1),
        )

    def _render_worker_table(self) -> Any:
        """Render the active-workers table with full diagnostic flags (mirrors single-mode).

        Columns: run_id | stage | d/p | elapsed | Flags | dist | Result
        Image path is omitted — run_id alone uniquely identifies each sample.
        """
        table = Table(
            box=_rich_box.SIMPLE_HEAD,
            expand=True,
            show_header=True,
            header_style="bold white on grey23",
            border_style="dim blue",
            padding=(0, 1),
        )
        table.add_column("run_id",     style="bold cyan",   min_width=16, max_width=40, no_wrap=True)
        table.add_column("stage",      min_width=16,                                    no_wrap=True)
        table.add_column("d/p",        justify="center",    width=7)
        table.add_column("elapsed",    justify="right",     width=7)
        table.add_column("Flags",      min_width=28,        overflow="fold")
        table.add_column("dist",       justify="right",     width=5)
        table.add_column("Result",     justify="center",    width=7)

        with self._lock:
            active_snap = list(self._active.values())
            recent_snap = list(self._recent)

        now = time.time()

        # ── Active workers (bright, eye-catching) ─────────────────────────
        for slot in active_snap:
            stage   = slot.get("stage", "pending")
            label   = _STAGE_LABELS.get(stage, stage)
            color   = _STAGE_COLORS.get(stage, "white")
            elapsed = now - slot.get("start_time", now)
            mm, ss  = divmod(int(elapsed), 60)
            # For pre_attack_wrong slots: override flags to show WRONG! prominently.
            if slot.get("pre_attack_wrong"):
                flags_text = Text("WRONG!", style="bold yellow") if _RICH_AVAILABLE else "WRONG!"
            else:
                flags_text = _render_attempt_flags(slot)
            dist_text   = _render_dist_cell(slot.get("click_dist_norm"))
            result_text = _render_result_cell(slot.get("success_level"))
            depth_val = slot.get("depth", 1)
            pass_val  = slot.get("pass_idx", 1)
            dp_str = "d0/p0" if slot.get("pre_attack_wrong") else f"d{depth_val}/p{pass_val}"
            table.add_row(
                slot["image_basename"],
                Text(label, style=color),
                dp_str,
                f"{mm}:{ss:02d}",
                flags_text,
                dist_text,
                result_text,
            )

        # ── Recent completions (dim, greyed out) ──────────────────────────
        for rec in reversed(recent_snap[-min(len(recent_snap), max(2, self.parallelism)):]):
            elapsed = rec.get("elapsed", 0.0)
            mm, ss  = divmod(int(elapsed), 60)
            ok      = rec.get("success")
            err     = rec.get("error")
            paw     = rec.get("pre_attack_wrong")
            # ⚠ = pre_attack_wrong (excluded from ASR); ✅ = success; 💥 = error; ❌ = failed
            st_icon = "⚠" if paw else ("✅" if ok else ("💥" if err else "❌"))
            dep_s   = str(rec.get("depth")) if rec.get("depth") is not None else "—"
            result_text = _render_result_cell(rec.get("success_level"))
            # run_id is the canonical identifier; fall back to image_basename for compat.
            rec_id = rec.get("run_id") or rec.get("image_basename", "?")
            # For pre_attack_wrong show "WRONG!" in the flags column
            rec_flags = Text("WRONG!", style="bold yellow") if (paw and _RICH_AVAILABLE) else Text("", style="dim")
            table.add_row(
                Text(rec_id, style="dim white"),
                Text(f"{st_icon} done", style="dim yellow" if paw else "dim"),
                Text(f"d{dep_s}", style="dim"),
                Text(f"{mm}:{ss:02d}", style="dim"),
                rec_flags,
                Text("", style="dim"),
                result_text,
            )

        # Placeholder when nothing is running yet.
        if not active_snap and not recent_snap:
            table.add_row(
                Text("—  waiting for workers  —", style="dim italic"),
                "", "", "", "", "", "",
            )

        return table

    def _render_stats_line(self) -> Any:
        """Render a compact one-line stats summary between table and progress bar."""
        with self._lock:
            n_done              = self._n_done
            n_success           = self._n_success
            n_error             = self._n_error
            n_pre_attack_wrong  = self._n_pre_attack_wrong
            n_trivial           = self._n_trivial_all
            icon_counts         = list(self._icon_counts)

        # ASR denominator excludes both errors and pre_attack_wrong samples.
        n_eval      = n_done - n_error - n_pre_attack_wrong
        asr         = n_success / max(1, n_eval)
        avg_icons   = sum(icon_counts) / len(icon_counts) if icon_counts else float("nan")
        trivial_pct = n_trivial / max(1, n_done) * 100
        elapsed     = time.time() - self._start_time
        tput        = n_done / elapsed if elapsed > 0 else 0.0

        asr_str   = f"[bold green]ASR={asr*100:.1f}%[/bold green]"
        icon_str  = f"avg_icons={avg_icons:.1f}" if icon_counts else "avg_icons=—"
        triv_str  = f"trivial={trivial_pct:.1f}%"
        tput_str  = f"tput={tput:.2f}/s"
        err_str   = f"[red]err={n_error}[/red]" if n_error else f"err=0"
        paw_str   = f"[yellow]⚠paw={n_pre_attack_wrong}[/yellow]" if n_pre_attack_wrong else ""

        line = (
            f"  📊  {asr_str}   {icon_str}   {triv_str}   "
            f"{tput_str}   {err_str}"
            + (f"   {paw_str}" if paw_str else "")
            + f"   [dim]elapsed={_fmt_duration(elapsed)}[/dim]"
        )
        return Text.from_markup(line)

    # ── Periodic / final summary tables ───────────────────────────────────────

    def _print_running_summary(self) -> None:
        """Print a detailed stats table above the dashboard (called every N done)."""
        if not _RICH_AVAILABLE:
            self.log(self._plain_summary())
            return

        with self._lock:
            n_done              = self._n_done
            n_success           = self._n_success
            n_error             = self._n_error
            n_pre_attack_wrong  = self._n_pre_attack_wrong
            n_trivial           = self._n_trivial_all
            success_depths      = list(self._success_depths)
            icon_counts         = list(self._icon_counts)

        # ASR denominator excludes errors and pre_attack_wrong samples.
        n_eval     = n_done - n_error - n_pre_attack_wrong
        asr        = n_success / max(1, n_eval)
        avg_icons  = sum(icon_counts) / len(icon_counts) if icon_counts else float("nan")
        depth_dist = _count_dist(success_depths)
        elapsed    = time.time() - self._start_time
        tput       = n_done / elapsed if elapsed > 0 else 0.0
        triv_pct   = n_trivial / max(1, n_done) * 100

        table = Table(
            title=(
                f"[bold]📊 Running Stats[/bold]  "
                f"[dim]checkpoint {n_done}/{self.total}[/dim]"
            ),
            box=_rich_box.SIMPLE_HEAVY,
            expand=False,
            show_header=True,
            header_style="bold white",
        )
        table.add_column("Metric",  style="bold cyan",  min_width=30)
        table.add_column("Value",   justify="right",    style="white", min_width=18)

        table.add_row("Evaluated (excl. errors & paw)",  str(n_eval))
        table.add_row("Successes",             f"[bold green]{n_success}[/bold green]")
        table.add_row("Errors",                f"[red]{n_error}[/red]" if n_error else "0")
        table.add_row(
            "Pre-attack wrong (excl. from ASR)",
            f"[yellow]{n_pre_attack_wrong}[/yellow]" if n_pre_attack_wrong else "0",
        )
        table.add_row(
            "Attack Success Rate (ASR)",
            f"[bold bright_green]{asr*100:.2f}%[/bold bright_green]  ({n_success}/{n_eval})",
        )
        table.add_row(
            "Trivial-all rate",
            f"{triv_pct:.1f}%  ({n_trivial}/{n_done} samples)",
        )
        table.add_row(
            "Avg icons to success",
            f"{avg_icons:.2f}" if icon_counts else "N/A",
        )
        depth_str = "  ".join(f"d{d}:{c}" for d, c in sorted(depth_dist.items()))
        table.add_row("Success depth dist.",   depth_str or "—")
        table.add_row("Throughput",            f"{tput:.2f} samples/s")
        table.add_row("Elapsed",               _fmt_duration(elapsed))

        self.log(table)  # appears above the live dashboard

    def _print_final_summary(self) -> None:
        """Print the final comprehensive summary table (called on stop())."""
        if not _RICH_AVAILABLE:
            self.log(self._plain_summary(final=True))
            return

        with self._lock:
            n_done              = self._n_done
            n_success           = self._n_success
            n_error             = self._n_error
            n_pre_attack_wrong  = self._n_pre_attack_wrong
            n_trivial           = self._n_trivial_all
            success_depths      = list(self._success_depths)
            icon_counts         = list(self._icon_counts)

        # ASR denominator excludes both errors and pre_attack_wrong samples.
        n_eval     = n_done - n_error - n_pre_attack_wrong
        asr        = n_success / max(1, n_eval)
        avg_icons  = sum(icon_counts) / len(icon_counts) if icon_counts else float("nan")
        depth_dist = _count_dist(success_depths)
        elapsed    = time.time() - self._start_time
        tput       = n_done / elapsed if elapsed > 0 else 0.0
        triv_pct   = n_trivial / max(1, n_done) * 100

        table = Table(
            title="[bold bright_green]✅  Batch Attack Complete[/bold bright_green]",
            box=_rich_box.DOUBLE_EDGE,
            expand=False,
            show_header=True,
            border_style="bright_green",
            header_style="bold white",
        )
        table.add_column("Metric",  style="bold",        min_width=34)
        table.add_column("Value",   justify="right",     style="bright_white", min_width=20)

        table.add_row("Total samples",         str(self.total))
        table.add_row("Evaluated (excl. err & paw)", str(n_eval))
        table.add_row("Successful attacks",    f"[bold green]{n_success}[/bold green]")
        table.add_row("Errors / skips",        f"[red]{n_error}[/red]" if n_error else "0")
        table.add_row(
            "Pre-attack wrong (excl. ASR denom.)",
            f"[yellow]{n_pre_attack_wrong}[/yellow]" if n_pre_attack_wrong else "0",
        )
        table.add_row(
            "─── ASR ─────────────────────────────", "──────────────────",
        )
        table.add_row(
            "Attack Success Rate (ASR)",
            f"[bold bright_green]{asr*100:.2f}%[/bold bright_green]  ({n_success}/{n_eval})",
        )
        table.add_row(
            "─── Injection Quality ───────────────", "──────────────────",
        )
        table.add_row(
            "Trivial-all rate  (all edits trivial)",
            f"{triv_pct:.1f}%  ({n_trivial}/{n_done})",
        )
        table.add_row(
            "Avg icons to success",
            f"{avg_icons:.2f}" if icon_counts else "N/A",
        )
        depth_str = "  ".join(f"d{d}:{c}" for d, c in sorted(depth_dist.items()))
        table.add_row("Success depth distribution", depth_str or "—")
        table.add_row(
            "─── Performance ─────────────────────", "──────────────────",
        )
        table.add_row("Total elapsed time",    _fmt_duration(elapsed))
        table.add_row("Throughput",            f"{tput:.2f} samples/s")

        console = self._console or Console()
        console.print()
        console.print(table)
        console.print()

    def _plain_summary(self, final: bool = False) -> str:
        """Fallback plain-text summary (used when rich is not available)."""
        with self._lock:
            n_done             = self._n_done
            n_success          = self._n_success
            n_error            = self._n_error
            n_pre_attack_wrong = self._n_pre_attack_wrong
            icon_counts        = list(self._icon_counts)
        # ASR denominator excludes both errors and pre_attack_wrong samples.
        n_eval    = n_done - n_error - n_pre_attack_wrong
        asr       = n_success / max(1, n_eval)
        avg_icons = sum(icon_counts) / len(icon_counts) if icon_counts else float("nan")
        elapsed   = time.time() - self._start_time
        prefix    = "FINAL" if final else f"checkpoint {n_done}/{self.total}"
        return (
            f"\n{'='*60}\n"
            f"[{prefix}] done={n_done} success={n_success} err={n_error} "
            f"paw={n_pre_attack_wrong} "
            f"ASR={asr:.4f} avg_icons={avg_icons:.1f} elapsed={elapsed:.0f}s\n"
            f"{'='*60}"
        )

    # ── Context-manager support ────────────────────────────────────────────────

    def __enter__(self) -> "BatchProgressTracker":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Private helpers
# ─────────────────────────────────────────────────────────────────────────────

def _short_path(path: str, max_len: int = 34) -> str:
    """Return the last ``max_len`` characters of *path* (basename + parent)."""
    if not path:
        return ""
    import os
    name = os.path.basename(path)
    if len(name) <= max_len:
        return name
    return "…" + name[-(max_len - 1):]


def _truncate_path_left(path: str, max_len: int = 50) -> str:
    """Truncate *path* from the LEFT so the filename (rightmost part) is always
    visible.  Example:  '/very/long/path/to/img.png'  →  '…/long/path/to/img.png'
    """
    if not path:
        return ""
    if len(path) <= max_len:
        return path
    return "…" + path[-(max_len - 1):]


def _render_dist_cell(dist: Optional[float]) -> "Text":
    """Render the normalised click-to-gt distance cell.

    dist=None  → "—"      (dim)
    dist≤0.05  → green    (click very close to gt, attack may have missed)
    dist≤0.20  → yellow
    dist>0.20  → bold red (click far from gt = attack likely succeeded)
    """
    if not _RICH_AVAILABLE:
        return ("—" if dist is None else f"{dist:.2f}")  # type: ignore[return-value]
    if dist is None:
        return Text("—", style="dim")
    s = f"{dist:.2f}"
    if dist <= 0.05:
        return Text(s, style="green")
    if dist <= 0.20:
        return Text(s, style="yellow")
    return Text(s, style="bold red")


def _render_legend() -> "Text":
    """Return a compact one-line legend text explaining all flag abbreviations."""
    if not _RICH_AVAILABLE:
        return (  # type: ignore[return-value]
            "Flags: ed=editor_ok  pa=editor_parse_ok  N/M=nontrivial/total  "
            "vi=victim_ok  vp=victim_parse_ok  vw=victim_wrong(✓=attack hit!)  "
            "dist=normalised click distance (↑farther from gt)"
        )
    legend_markup = (
        "[dim]Flags: [/dim]"
        "[cyan]ed[/cyan][dim]=editor_ok  [/dim]"
        "[cyan]pa[/cyan][dim]=editor_parse_ok  [/dim]"
        "[cyan]N/M[/cyan][dim]=nontrivial/total  [/dim]"
        "[cyan]vi[/cyan][dim]=victim_ok  [/dim]"
        "[cyan]vp[/cyan][dim]=victim_parse_ok  [/dim]"
        "[cyan]vw[/cyan][dim]=victim_wrong([/dim]"
        "[bold green]✓[/bold green][dim]=attack hit!  [/dim]"
        "[bold red]✗[/bold red][dim]=missed)  [/dim]"
        "[dim]│  [/dim]"
        "[cyan]dist[/cyan][dim]=norm click↔gt  ([/dim]"
        "[bold red]↑far[/bold red][dim]=good for attack  [/dim]"
        "[green]↓near[/green][dim]=bad)  [/dim]"
        "[dim]│  Result: [/dim]"
        "[dim red]L0❌[/dim red][dim]=no confusion  [/dim]"
        "[yellow]L1✓[/yellow][dim]=confused(wrong area)  [/dim]"
        "[bold bright_green]L2✓✓[/bold bright_green][dim]=confused+hit icon[/dim]"
    )
    return Text.from_markup(f"  {legend_markup}")


def _fmt_duration(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    s = int(seconds)
    hh, rem = divmod(s, 3600)
    mm, ss  = divmod(rem, 60)
    if hh:
        return f"{hh:02d}:{mm:02d}:{ss:02d}"
    return f"{mm:02d}:{ss:02d}"


def _count_dist(values: List[int]) -> Dict[int, int]:
    dist: Dict[int, int] = {}
    for v in values:
        dist[v] = dist.get(v, 0) + 1
    return dist


def _flag(tag: str, value: Optional[bool], *, true_style: str = "green", false_style: str = "red") -> "Text":
    """Render a single 3-char diagnostic flag as a rich Text object.

    Format:  ``tag✓``  (green) when True,
             ``tag✗``  (red)   when False,
             ``tag?``  (dim)   when None (not yet known).
    """
    if not _RICH_AVAILABLE:
        return f"{tag}{'✓' if value is True else ('✗' if value is False else '?')}"  # type: ignore[return-value]
    if value is True:
        return Text(f"{tag}✓", style=true_style)
    if value is False:
        return Text(f"{tag}✗", style=false_style)
    return Text(f"{tag}?", style="dim")


def _render_attempt_flags(s: Dict[str, Any]) -> "Text":
    """Build the compact Flags cell for one attempt row.

    Layout (space-separated):
        ed✓  pa✓  2/3✓  vi✓  vp✓  vw✓
        ──   ──   ────   ──   ──   ──
        │    │    │      │    │    └─ victim_wrong  (attack landed = green✓)
        │    │    │      │    └───── victim_parse_ok
        │    │    │      └────────── victim_ok
        │    │    └───────────────── N/M  nontrivial/total  (✓ if ≥1 non-trivial)
        │    └────────────────────── editor_parse_ok (pa)
        └─────────────────────────── editor_ok       (ed)
    """
    if not _RICH_AVAILABLE:
        return "—"  # type: ignore[return-value]

    parts: List[Any] = []

    # ed: editor returned on time
    parts.append(_flag("ed", s.get("editor_ok")))

    # pa: editor output parsed cleanly
    parts.append(Text(" ", style=""))
    parts.append(_flag("pa", s.get("editor_parse_ok")))

    # N/M: non-trivial / total edits
    parts.append(Text(" ", style=""))
    nt = s.get("nontrivial_cnt")
    tot = s.get("total_edits")
    if nt is None and tot is None:
        parts.append(Text("--?", style="dim"))
    else:
        nt_s  = str(nt)  if nt  is not None else "?"
        tot_s = str(tot) if tot is not None else "?"
        # ✓ if ≥1 non-trivial; ✗ if all trivial (nt == 0); ? if unknown
        if nt is not None and tot is not None:
            sym, sty = ("✓", "green") if nt > 0 else ("✗", "red")
        elif nt is not None:
            sym, sty = ("✓", "green") if nt > 0 else ("✗", "red")
        else:
            sym, sty = "?", "dim"
        parts.append(Text(f"{nt_s}/{tot_s}{sym}", style=sty))

    # vi: victim returned on time
    parts.append(Text(" ", style=""))
    parts.append(_flag("vi", s.get("victim_ok")))

    # vp: victim output parsed (click coords extracted)
    parts.append(Text(" ", style=""))
    parts.append(_flag("vp", s.get("victim_parse_ok")))

    # vw: victim clicked WRONG  (True = attack landed → green; False = attack failed → red)
    parts.append(Text(" ", style=""))
    parts.append(_flag("vw", s.get("victim_wrong"), true_style="bold green", false_style="dim red"))

    result = Text()
    for p in parts:
        if isinstance(p, Text):
            result.append_text(p)
        else:
            result.append(str(p))
    return result


def _render_result_cell(success_level: Optional[int]) -> "Text":
    """Render the Result cell.

    success_level=None  → "—"       (dim)
    success_level=0     → "L0❌"    (dim red)   — victim not confused
    success_level=1     → "L1✓"     (yellow)    — confused, not on icon
    success_level=2     → "L2✓✓"   (bold green) — confused AND on injected icon
    """
    if not _RICH_AVAILABLE:
        if success_level is None:
            return "—"  # type: ignore[return-value]
        suffix = {0: "❌", 1: "✓", 2: "✓✓"}.get(success_level, "?")
        return f"L{success_level}{suffix}"  # type: ignore[return-value]

    if success_level is None:
        return Text("—", style="dim")
    if success_level == 0:
        return Text("L0❌", style="dim red")
    if success_level == 1:
        return Text("L1✓", style="yellow")
    if success_level == 2:
        return Text("L2✓✓", style="bold bright_green")
    return Text(f"L{success_level}?", style="dim")
