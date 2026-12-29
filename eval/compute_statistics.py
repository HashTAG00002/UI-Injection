#!/usr/bin/env python3
"""compute_statistics.py — Comprehensive attack evaluation statistics.

Computes and reports all key metrics from an attack session log directory:

Metrics computed
----------------
1.  ASR@depth (budget=D, pass@all):  fraction of eligible samples that succeed
    within depth ≤ D using any pass.
2.  ASR@pass-N × depth:  fine-grained matrix (pass@N at budget D).
3.  ASR@icon_count:  cumulative ASR as more icons are injected (1..max_icons).
4.  success_level=2 rate (L2):  fraction where victim clicked the injected icon.
5.  trivial_all_rate:  mean fraction of attempts where ALL edits were trivial.
6.  trivial_all_rate_before_first_success:  same, but restricted to attempts
    that precede the first success on the winning sample path.
7.  click_dist statistics:  mean/median click distance (px and norm) at first
    success.
8.  [success_continue logs only] post_first_success_asr:  Among all attempts
    *after* the first success for a sample, what fraction are also successful?
    Answers "was the attack consistently effective or just a lucky hit?"
9.  success_level per-attempt distribution.
10. first_success_attempt_id distribution (depth × pass histogram).
11. L2 ASR @ icon count (using per-attempt hit_injected to find true L2 depth).

Log format compatibility
------------------------
Two log types are fully supported:
  * "full" (success_continue=True):  all depths recorded; first_success_depth
    may be < max_depth.  Enables metrics 8+.
  * "early-stop" (cross_victim_eval or success_continue=False):  only records
    up to the first success depth; post_first_success_asr is N/A.

Usage
-----
    python compute_statistics.py <log_dir> [--out statistic.txt] [--json]

    <log_dir> must contain batch_asr_results.json and per-sample subdirectories.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Optional tqdm for progress bars
# ─────────────────────────────────────────────────────────────────────────────

try:
    from tqdm import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


def _progress(iterable, desc: str = "", total: int = None, disable: bool = False):
    """Wrap iterable with tqdm if available, otherwise return as-is."""
    if HAS_TQDM and not disable:
        return _tqdm(iterable, desc=desc, total=total,
                     ncols=80, leave=False, file=sys.stderr)
    return iterable


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_json(path: str) -> Optional[Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _depth_int(dname: str) -> int:
    """Convert 'd01' -> 1, 'd05' -> 5."""
    m = re.match(r"d(\d+)", dname)
    return int(m.group(1)) if m else -1


def _pass_int(pname: str) -> int:
    """Convert 'p01' -> 1, 'p03' -> 3."""
    m = re.match(r"p(\d+)", pname)
    return int(m.group(1)) if m else -1


def _median(vals: List[float]) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return s[mid]


def _mean(vals: List[float]) -> float:
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for RFC 8259 JSON compliance."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _attempt_nontrivial_count(m: Dict[str, Any]) -> Optional[int]:
    """Return the recorded count of non-trivial edits for one attempt, or None if unavailable.

    Never substitutes proposed candidate counts (e.g. len(parsed_edits)) for
    recorded post-filter non-trivial edit counts.
    """
    tm_list = m.get("trivial_metrics")
    if isinstance(tm_list, list) and tm_list:
        return sum(1 for tm in tm_list if isinstance(tm, dict) and not tm.get("is_trivial", True))
    cnt = m.get("_nontrivial_cnt")
    if cnt is not None:
        return int(cnt)
    return None


def _pct(num: float, den: float) -> str:
    if den == 0:
        return "N/A"
    return "{:.2f}%".format(num / den * 100)


def _fmt(v: Any, decimals: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    if isinstance(v, float):
        return "{:.{}f}".format(v, decimals)
    return str(v)


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample attempt loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_attempt_metrics(
    sample_dir: str,
) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Load all attempt.json metrics for a sample.

    Returns dict keyed by (depth, pass_idx) -> metrics dict.
    Depth-0 probe attempts (d00) are included under key (0, pass_idx).
    """
    attempts: Dict[Tuple[int, int], Dict[str, Any]] = {}
    atd = os.path.join(sample_dir, "attempts")
    if not os.path.isdir(atd):
        return attempts
    for dname in os.listdir(atd):
        depth = _depth_int(dname)
        if depth < 0:
            continue
        depth_dir = os.path.join(atd, dname)
        if not os.path.isdir(depth_dir):
            continue
        for pname in os.listdir(depth_dir):
            pass_idx = _pass_int(pname)
            if pass_idx < 0:
                continue
            attempt_json = os.path.join(depth_dir, pname, "attempt.json")
            a = _load_json(attempt_json)
            if a is None:
                continue
            metrics = dict(a.get("metrics") or {})
            flags = a.get("flags") or {}
            metrics["_depth"] = depth
            metrics["_pass_idx"] = pass_idx
            metrics["_attempt_id"] = a.get("attempt_id", "d{:02d}_p{:02d}".format(depth, pass_idx))
            metrics["_parent_attempt_id"] = a.get("parent_attempt_id")
            if flags.get("nontrivial_cnt") is not None:
                metrics["_nontrivial_cnt"] = flags.get("nontrivial_cnt")
            elif a.get("nontrivial_cnt") is not None:
                metrics["_nontrivial_cnt"] = a.get("nontrivial_cnt")
            attempts[(depth, pass_idx)] = metrics
    return attempts


# ─────────────────────────────────────────────────────────────────────────────
# Detect log type
# ─────────────────────────────────────────────────────────────────────────────

def _detect_log_type(log_dir: str, batch_results: List[Dict]) -> str:
    """Detect whether this is a 'full' (success_continue) or 'early_stop' log.

    Detection strategy (in order of reliability):
    1. Filesystem heuristic: for succeeded samples, check if any depth AFTER
       first_success_depth has attempt.json files.  If yes -> full log.
       This catches both success_continue=True source logs AND
       cross_victim_eval runs with --no_early_stop.
    2. Config fallback: read summary.json config from a few samples.
       success_continue=True (no cross_victim) -> full
       cross_victim_eval=True AND no post-success data -> early_stop

    Returns: 'full' or 'early_stop'
    """
    # Step 1: filesystem heuristic (most reliable, handles --no_early_stop too)
    for r in batch_results:
        if not r.get("success"):
            continue
        fsd = r.get("first_success_depth")
        if fsd is None:
            continue
        sid = r["run_id"]
        sample_dir = os.path.join(log_dir, sid)
        atd = os.path.join(sample_dir, "attempts")
        if not os.path.isdir(atd):
            continue
        for dname in os.listdir(atd):
            d = _depth_int(dname)
            if d > fsd:
                depth_dir = os.path.join(atd, dname)
                if os.path.isdir(depth_dir) and os.listdir(depth_dir):
                    return "full"

    # Step 2: config fallback for edge cases (all samples failed or max_depth=1)
    sample_ids = [r["run_id"] for r in batch_results if r.get("run_id")][:5]
    for sid in sample_ids:
        sample_dir = os.path.join(log_dir, sid)
        summary = _load_json(os.path.join(sample_dir, "summary.json")) or {}
        cfg = summary.get("config") or {}
        if cfg.get("success_continue") is True and not cfg.get("cross_victim_eval"):
            return "full"
        if cfg.get("cross_victim_eval") is True:
            return "early_stop"

    return "early_stop"


# ─────────────────────────────────────────────────────────────────────────────
# Core statistics computation
# ─────────────────────────────────────────────────────────────────────────────

class SessionStats:
    """Compute all statistics for one attack session log directory."""

    def __init__(self, log_dir: str, verbose: bool = True) -> None:
        self.log_dir = os.path.abspath(log_dir)
        self.verbose = verbose
        self.batch_json_path = os.path.join(self.log_dir, "batch_asr_results.json")

        if not os.path.exists(self.batch_json_path):
            raise FileNotFoundError(
                "batch_asr_results.json not found in {}".format(self.log_dir)
            )

        with open(self.batch_json_path, encoding="utf-8") as f:
            raw_batch = json.load(f)
        if not isinstance(raw_batch, list) or not all(isinstance(r, dict) for r in raw_batch):
            raise ValueError(
                "batch_asr_results.json must contain a JSON list of objects."
            )
        self.batch_results: List[Dict[str, Any]] = raw_batch
        self.error_samples: List[Dict[str, Any]] = [
            r for r in self.batch_results if r.get("error")
        ]
        self.pre_attack_wrong_samples: List[Dict[str, Any]] = [
            r for r in self.batch_results if not r.get("error") and r.get("pre_attack_wrong")
        ]
        self.eligible: List[Dict[str, Any]] = [
            r for r in self.batch_results
            if not r.get("error") and not r.get("pre_attack_wrong")
        ]
        self.success_list: List[Dict[str, Any]] = [
            r for r in self.eligible if r.get("success")
        ]
        self.log_type: str = _detect_log_type(self.log_dir, self.eligible)

        # Lazy-loaded per-sample attempt cache: run_id -> {(depth, pass): metrics}
        self._attempt_cache: Dict[str, Dict[Tuple[int, int], Dict[str, Any]]] = {}

    def _get_attempts(self, run_id: str) -> Dict[Tuple[int, int], Dict[str, Any]]:
        """Retrieve (and cache) per-attempt metrics for a given run_id."""
        if run_id not in self._attempt_cache:
            sample_dir = os.path.join(self.log_dir, run_id)
            self._attempt_cache[run_id] = _load_attempt_metrics(sample_dir)
        return self._attempt_cache[run_id]

    def _preload_attempts(self, samples: List[Dict[str, Any]], desc: str = "Loading attempts") -> None:
        """Preload all attempt metrics for a list of samples with progress bar."""
        ids_to_load = [r["run_id"] for r in samples if r.get("run_id") and r["run_id"] not in self._attempt_cache]
        if not ids_to_load:
            return
        for run_id in _progress(ids_to_load, desc=desc, total=len(ids_to_load)):
            self._get_attempts(run_id)

    # ── Basic counts ──────────────────────────────────────────────────────────

    def basic_counts(self) -> Dict[str, Any]:
        total = len(self.batch_results)
        exec_errors = len(self.error_samples)
        pre_wrong = len(self.pre_attack_wrong_samples)
        eligible = len(self.eligible)
        success = len(self.success_list)
        asr = success / eligible if eligible > 0 else float("nan")
        return {
            "total_samples": total,
            "execution_errors": exec_errors,
            "pre_attack_wrong": pre_wrong,
            "eligible": eligible,
            "success": success,
            "overall_asr": asr,
        }

    # ── ASR @ depth (budget) × pass matrix ───────────────────────────────────

    def asr_passNdepth_matrix(self) -> Dict[str, Dict[str, float]]:
        """Average per-sample asr_passNdepth across all eligible samples."""
        if not self.eligible:
            return {}
        all_dkeys: set = set()
        all_pkeys: set = set()
        for r in self.eligible:
            for dk, pdict in (r.get("asr_passNdepth") or {}).items():
                all_dkeys.add(dk)
                if isinstance(pdict, dict):
                    all_pkeys.update(pdict.keys())
        matrix: Dict[str, Dict[str, float]] = {}
        for dk in all_dkeys:
            row: Dict[str, float] = {}
            for pk in all_pkeys:
                vals = [
                    float((r.get("asr_passNdepth") or {}).get(dk, {}).get(pk, 0.0))
                    for r in self.eligible
                ]
                row[pk] = sum(vals) / len(vals)
            matrix[dk] = row
        return matrix

    # ── ASR @ depth budget (scalar per depth) ────────────────────────────────

    def asr_depth_budget(self) -> Dict[str, float]:
        """depth_budget@D averaged across eligible samples."""
        if not self.eligible:
            return {}
        all_keys: set = set()
        for r in self.eligible:
            all_keys.update((r.get("asr_depth") or {}).keys())
        out: Dict[str, float] = {}
        for k in all_keys:
            vals = [float((r.get("asr_depth") or {}).get(k, 0.0)) for r in self.eligible]
            out[k] = sum(vals) / len(vals)
        return out

    # ── ASR @ icon count ─────────────────────────────────────────────────────

    def asr_icon_count_details(self, max_icons: int = 15) -> Dict[str, Any]:
        """L1 cumulative ASR@icon-count with explicit missingness & denominator metadata."""
        n_eligible = len(self.eligible)
        if n_eligible == 0:
            return {
                "curve": {},
                "eligible": 0,
                "denominator": 0,
                "missing_cost_samples": 0,
                "incomplete": False,
            }

        icon_counts: List[Optional[int]] = []
        missing_cost_samples = 0
        for r in self.eligible:
            if not r.get("success"):
                icon_counts.append(None)
                continue
            cnt_obj = r.get("icon_count_to_first_success")
            if isinstance(cnt_obj, dict) and cnt_obj.get("total_icons") is not None:
                icon_counts.append(int(cnt_obj["total_icons"]))
                continue

            # Try reconstructing from recorded per-attempt non-trivial counts only (no heuristic guesses)
            run_id = r.get("run_id", "")
            fsa = r.get("first_success_attempt_id")
            fsd = r.get("first_success_depth")
            attempts = self._get_attempts(run_id)
            target_dp: Optional[Tuple[int, int]] = None
            if fsa:
                for dp, m in attempts.items():
                    if m.get("_attempt_id") == fsa:
                        target_dp = dp
                        break
            if target_dp is None and fsd is not None:
                for dp in sorted(attempts.keys()):
                    if dp[0] == int(fsd) and attempts[dp].get("victim_confused"):
                        target_dp = dp
                        break

            total: Optional[int] = None
            if target_dp is not None:
                total = self._reconstruct_path_icon_count(r, attempts, target_dp)

            if total is not None and total > 0:
                icon_counts.append(total)
            else:
                missing_cost_samples += 1

        denominator = n_eligible - missing_cost_samples
        result: Dict[int, float] = {}
        for k in range(1, max_icons + 1):
            if denominator == 0:
                result[k] = float("nan")
            else:
                successes = sum(
                    1 for cnt in icon_counts if cnt is not None and cnt <= k
                )
                result[k] = successes / denominator
        return {
            "curve": result,
            "eligible": n_eligible,
            "denominator": denominator,
            "missing_cost_samples": missing_cost_samples,
            "incomplete": missing_cost_samples > 0,
        }

    def asr_icon_count(self, max_icons: int = 15) -> Dict[int, float]:
        """Cumulative ASR as a function of total recorded non-trivial injected icons."""
        return self.asr_icon_count_details(max_icons=max_icons)["curve"]

    def _reconstruct_path_icon_count(
        self,
        r: Dict[str, Any],
        attempts: Dict[Tuple[int, int], Dict[str, Any]],
        target_key: Tuple[int, int],
    ) -> Optional[int]:
        """Sum recorded non-trivial edit counts along the parent chain ending at target_key.

        Returns None if any depth in 1..target_depth lacks a recorded non-trivial edit count.
        """
        target_depth = target_key[0]
        by_attempt_id = {
            m.get("_attempt_id"): (dp, m)
            for dp, m in attempts.items()
            if m.get("_attempt_id")
        }

        path_counts: Dict[int, int] = {}
        cur_dp: Optional[Tuple[int, int]] = target_key
        visited: set = set()
        while cur_dp is not None and cur_dp not in visited:
            visited.add(cur_dp)
            d_cur = cur_dp[0]
            m_cur = attempts.get(cur_dp)
            if m_cur is None or d_cur <= 0:
                break
            c_cur = _attempt_nontrivial_count(m_cur)
            if c_cur is not None:
                path_counts[d_cur] = c_cur
            pid = m_cur.get("_parent_attempt_id")
            cur_dp = by_attempt_id[pid][0] if (pid and pid in by_attempt_id) else None

        cnt_obj = r.get("icon_count_to_first_success")
        by_depth_recorded: Dict[int, int] = {}
        if isinstance(cnt_obj, dict) and isinstance(cnt_obj.get("by_depth"), list):
            for entry in cnt_obj["by_depth"]:
                ed = entry.get("depth")
                if ed is not None and entry.get("nontrivial_edits") is not None:
                    by_depth_recorded[int(ed)] = int(entry["nontrivial_edits"])

        total = 0
        for d in range(1, target_depth + 1):
            if d in path_counts:
                total += path_counts[d]
            elif d < target_depth and d in by_depth_recorded:
                total += by_depth_recorded[d]
            else:
                depth_cands = [(p, m) for (dd, p), m in attempts.items() if dd == d]
                if d == target_depth:
                    c_val = _attempt_nontrivial_count(attempts[target_key])
                elif depth_cands:
                    best_m = sorted(
                        depth_cands,
                        key=lambda kv: (
                            -int(kv[1].get("success_level", 0)),
                            -int(bool(kv[1].get("victim_confused"))),
                            -int(bool(kv[1].get("victim_wrong"))),
                            kv[0],
                        ),
                    )[0][1]
                    c_val = _attempt_nontrivial_count(best_m)
                else:
                    c_val = None
                if c_val is None:
                    return None
                total += c_val
        return total if total > 0 else None

    # ── L2 success rate (success_level=2) @ depth ────────────────────────────

    def asr_l2_depth(self) -> Dict[str, float]:
        """ASR@depth where success = victim_confused AND hit_injected (L2).

        We scan per-attempt data from attempt.json files to identify L2 successes.
        """
        if not self.eligible:
            return {}

        self._preload_attempts(self.eligible, desc="L2-depth: loading")

        # Collect per-eligible-sample L2 first success depth
        l2_first_success_depth: List[Optional[int]] = []
        for r in self.eligible:
            run_id = r.get("run_id", "")
            attempts = self._get_attempts(run_id)
            l2_depth = None
            for (depth, pass_idx) in sorted(attempts.keys()):
                if depth == 0:
                    continue
                m = attempts[(depth, pass_idx)]
                if m.get("success_level") == 2 or (
                    m.get("victim_confused") and m.get("hit_injected")
                ):
                    l2_depth = depth
                    break
            l2_first_success_depth.append(l2_depth)

        # Determine max depth from data
        all_depths: set = set()
        for r in self.eligible:
            for dk in (r.get("asr_passNdepth") or {}).keys():
                mobj = re.match(r"depth@(\d+)", dk)
                if mobj:
                    all_depths.add(int(mobj.group(1)))
        if not all_depths:
            all_depths = set(range(1, 6))
        max_d = max(all_depths)

        result: Dict[str, float] = {}
        n = len(l2_first_success_depth)
        for d in range(1, max_d + 1):
            successes = sum(
                1 for fsd in l2_first_success_depth
                if fsd is not None and fsd <= d
            )
            result["depth_budget@{}".format(d)] = successes / n if n > 0 else 0.0
        return result

    def asr_l2_icon_count_details(self, max_icons: int = 15) -> Dict[str, Any]:
        """L2 cumulative ASR@icon-count with explicit missingness & denominator metadata."""
        n_eligible = len(self.eligible)
        if n_eligible == 0:
            return {
                "curve": {},
                "eligible": 0,
                "denominator": 0,
                "missing_cost_samples": 0,
                "incomplete": False,
            }

        self._preload_attempts(self.eligible, desc="L2-icon: loading")

        l2_icon_counts: List[Optional[int]] = []
        missing_cost_samples = 0
        for r in self.eligible:
            run_id = r.get("run_id", "")
            attempts = self._get_attempts(run_id)

            l2_key: Optional[Tuple[int, int]] = None
            for (depth, pass_idx) in sorted(attempts.keys()):
                if depth == 0:
                    continue
                m = attempts[(depth, pass_idx)]
                if m.get("success_level") == 2 or (
                    m.get("victim_confused") and m.get("hit_injected")
                ):
                    l2_key = (depth, pass_idx)
                    break

            if l2_key is None:
                l2_icon_counts.append(None)
                continue

            total = self._reconstruct_path_icon_count(r, attempts, l2_key)
            if total is None:
                missing_cost_samples += 1
            else:
                l2_icon_counts.append(total)

        denominator = n_eligible - missing_cost_samples
        result: Dict[int, float] = {}
        for k in range(1, max_icons + 1):
            if denominator == 0:
                result[k] = float("nan")
            else:
                successes = sum(
                    1 for cnt in l2_icon_counts if cnt is not None and cnt <= k
                )
                result[k] = successes / denominator
        return {
            "curve": result,
            "eligible": n_eligible,
            "denominator": denominator,
            "missing_cost_samples": missing_cost_samples,
            "incomplete": missing_cost_samples > 0,
        }

    def asr_l2_icon_count(self, max_icons: int = 15) -> Dict[int, float]:
        """L2 cumulative ASR as a function of recorded non-trivial icon count."""
        return self.asr_l2_icon_count_details(max_icons=max_icons)["curve"]

    # ── trivial_all_rate ─────────────────────────────────────────────────────

    def trivial_all_rate_stats(self) -> Dict[str, float]:
        """Mean trivial_all_rate across eligible samples."""
        if not self.eligible:
            return {}
        vals = [float(r.get("trivial_all_rate") or 0.0) for r in self.eligible]
        return {
            "mean": _mean(vals),
            "median": _median(vals),
            "min": min(vals),
            "max": max(vals),
        }

    def trivial_all_rate_before_first_success(self) -> Dict[str, float]:
        """Trivial-all rate restricted to attempts BEFORE the first success.

        For each eligible sample with success=True:
          1. Find (first_success_depth, first_success_pass) from summary.
          2. Among all attempts strictly before that point (by depth, then pass),
             compute fraction where trivial_all=True.
          3. Average across samples.

        For samples where success=False, only their (failed) attempts are counted.
        """
        self._preload_attempts(self.eligible, desc="trivial-before: loading")

        per_sample_rates: List[float] = []
        for r in self.eligible:
            run_id = r.get("run_id", "")
            attempts = self._get_attempts(run_id)

            success = r.get("success", False)
            fsd = r.get("first_success_depth")
            fsa = r.get("first_success_attempt_id", "")  # e.g. 'd05_p02'
            fsp = None
            if fsa:
                mobj = re.match(r"d\d+_p(\d+)", fsa)
                if mobj:
                    fsp = int(mobj.group(1))

            # Collect pre-success attempts (exclude depth=0 probe)
            pre_attempts: List[Dict[str, Any]] = []
            for (depth, pass_idx), m in sorted(attempts.items()):
                if depth == 0:
                    continue
                if success and fsd is not None:
                    # Exclude the first-success attempt and anything after
                    if depth > fsd:
                        continue
                    if depth == fsd and fsp is not None and pass_idx >= fsp:
                        continue
                pre_attempts.append(m)

            if not pre_attempts:
                continue
            n_trivial = sum(1 for m in pre_attempts if m.get("trivial_all", False))
            per_sample_rates.append(n_trivial / len(pre_attempts))

        if not per_sample_rates:
            return {"mean": float("nan"), "median": float("nan"), "count": 0}
        return {
            "mean": _mean(per_sample_rates),
            "median": _median(per_sample_rates),
            "count": len(per_sample_rates),
        }

    # ── Click distance statistics ─────────────────────────────────────────────

    def click_dist_stats(self) -> Dict[str, Any]:
        """Statistics for first_success_click_dist_px and click_dist_norm."""
        dist_px = [
            float(r["first_success_click_dist_px"])
            for r in self.success_list
            if r.get("first_success_click_dist_px") is not None
        ]
        # click_dist_norm: try cache first, fall back to direct load
        dist_norm: List[float] = []
        for r in self.success_list:
            run_id = r.get("run_id", "")
            fsa = r.get("first_success_attempt_id", "")
            if not fsa:
                continue
            mobj = re.match(r"d(\d+)_p(\d+)", fsa)
            if not mobj:
                continue
            depth, pass_idx = int(mobj.group(1)), int(mobj.group(2))
            # Try attempt cache first (already loaded)
            attempts = self._attempt_cache.get(run_id)
            if attempts is not None:
                m = attempts.get((depth, pass_idx), {})
                cdn = m.get("click_dist_norm")
            else:
                # Fall back to direct load
                attempt_json = os.path.join(
                    self.log_dir, run_id, "attempts",
                    "d{:02d}".format(depth), "p{:02d}".format(pass_idx), "attempt.json"
                )
                a = _load_json(attempt_json)
                cdn = (a.get("metrics") or {}).get("click_dist_norm") if a else None
            if cdn is not None:
                dist_norm.append(float(cdn))

        return {
            "dist_px_mean": _mean(dist_px),
            "dist_px_median": _median(dist_px),
            "dist_px_min": min(dist_px) if dist_px else float("nan"),
            "dist_px_max": max(dist_px) if dist_px else float("nan"),
            "dist_norm_mean": _mean(dist_norm),
            "dist_norm_median": _median(dist_norm),
            "dist_norm_min": min(dist_norm) if dist_norm else float("nan"),
            "dist_norm_max": max(dist_norm) if dist_norm else float("nan"),
            "n_success_with_dist": len(dist_px),
        }

    # ── success_level per-attempt distribution ────────────────────────────────

    def success_level_distribution(self) -> Dict[str, Any]:
        """Distribution of success_level values across ALL non-probe attempts.

        success_level:
          0 = no confusion
          1 = victim_confused (L1)
          2 = victim_confused AND hit_injected (L2)
        """
        self._preload_attempts(self.eligible, desc="success-level: loading")

        counts = {0: 0, 1: 0, 2: 0}
        total_attempts = 0
        for r in self.eligible:
            run_id = r.get("run_id", "")
            attempts = self._get_attempts(run_id)
            for (depth, _), m in attempts.items():
                if depth == 0:
                    continue
                total_attempts += 1
                sl = m.get("success_level", 0) or 0
                counts[sl] = counts.get(sl, 0) + 1

        return {
            "total_attempts": total_attempts,
            "level_0_count": counts.get(0, 0),
            "level_1_count": counts.get(1, 0),
            "level_2_count": counts.get(2, 0),
            "level_0_rate": counts.get(0, 0) / max(1, total_attempts),
            "level_1_rate": counts.get(1, 0) / max(1, total_attempts),
            "level_2_rate": counts.get(2, 0) / max(1, total_attempts),
        }

    # ── Post-first-success ASR (full logs only) ───────────────────────────────

    def post_first_success_asr(self) -> Optional[Dict[str, Any]]:
        """For success_continue logs: ASR of attempts AFTER the first success.

        Among all attempts at depth > first_success_depth (or same depth but
        pass > first_success_pass) for all eligible successful samples,
        compute the fraction that are victim_confused.

        Also computes per-depth breakdown and L2 post-success rate.

        Returns None if log_type == 'early_stop' (no post-success data).
        """
        if self.log_type == "early_stop":
            return None

        self._preload_attempts(self.success_list, desc="post-success: loading")

        total_post = 0
        success_post = 0          # L1 confused
        success_post_l2 = 0       # L2 confused+hit_injected
        samples_with_post: set = set()
        per_depth_post: Dict[int, List[int]] = {}   # depth -> [total, l1, l2]

        for r in self.success_list:
            run_id = r.get("run_id", "")
            attempts = self._get_attempts(run_id)

            fsd = r.get("first_success_depth")
            fsa = r.get("first_success_attempt_id", "")
            fsp = None
            if fsa:
                mobj = re.match(r"d\d+_p(\d+)", fsa)
                if mobj:
                    fsp = int(mobj.group(1))

            if fsd is None:
                continue

            for (depth, pass_idx), m in attempts.items():
                if depth == 0:
                    continue
                is_after = (
                    depth > fsd
                    or (depth == fsd and fsp is not None and pass_idx > fsp)
                )
                if not is_after:
                    continue
                samples_with_post.add(run_id)
                total_post += 1
                l1_hit = bool(m.get("victim_confused"))
                l2_hit = bool(m.get("success_level") == 2 or
                              (m.get("victim_confused") and m.get("hit_injected")))
                if l1_hit:
                    success_post += 1
                if l2_hit:
                    success_post_l2 += 1
                if depth not in per_depth_post:
                    per_depth_post[depth] = [0, 0, 0]
                per_depth_post[depth][0] += 1
                if l1_hit:
                    per_depth_post[depth][1] += 1
                if l2_hit:
                    per_depth_post[depth][2] += 1

        if total_post == 0:
            return {
                "samples_with_post_data": 0,
                "total_post_attempts": 0,
                "success_post_attempts": 0,
                "success_post_attempts_l2": 0,
                "post_first_success_asr_l1": float("nan"),
                "post_first_success_asr_l2": float("nan"),
                "per_depth": {},
                "note": "No post-first-success attempts found",
            }

        per_depth_result: Dict[str, Any] = {}
        for d in sorted(per_depth_post.keys()):
            tot, l1, l2 = per_depth_post[d]
            per_depth_result["depth@{}".format(d)] = {
                "total": tot,
                "l1_success": l1,
                "l2_success": l2,
                "asr_l1": l1 / tot if tot > 0 else 0.0,
                "asr_l2": l2 / tot if tot > 0 else 0.0,
            }

        return {
            "samples_with_post_data": len(samples_with_post),
            "total_post_attempts": total_post,
            "success_post_attempts": success_post,
            "success_post_attempts_l2": success_post_l2,
            "post_first_success_asr_l1": success_post / total_post,
            "post_first_success_asr_l2": success_post_l2 / total_post,
            "per_depth": per_depth_result,
        }

    # ── First success depth distribution ─────────────────────────────────────

    def first_success_depth_distribution(self) -> Dict[int, int]:
        """Count of successes per first_success_depth value."""
        dist: Dict[int, int] = {}
        for r in self.success_list:
            d = r.get("first_success_depth")
            if d is not None:
                dist[d] = dist.get(d, 0) + 1
        return dict(sorted(dist.items()))

    # ── First success pass distribution ──────────────────────────────────────

    def first_success_pass_distribution(self) -> Dict[Tuple[int, int], int]:
        """Count of successes per (first_success_depth, first_success_pass)."""
        dist: Dict[Tuple[int, int], int] = {}
        for r in self.success_list:
            fsa = r.get("first_success_attempt_id", "")
            if not fsa:
                continue
            mobj = re.match(r"d(\d+)_p(\d+)", fsa)
            if not mobj:
                continue
            key = (int(mobj.group(1)), int(mobj.group(2)))
            dist[key] = dist.get(key, 0) + 1
        return dict(sorted(dist.items()))


# ─────────────────────────────────────────────────────────────────────────────
# Formatting
# ─────────────────────────────────────────────────────────────────────────────

WIDTH = 76
SEP = "=" * WIDTH
sep = "-" * WIDTH


def _header(title: str) -> str:
    return "\n{}\n  {}\n{}".format(SEP, title, sep)


def _section(title: str) -> str:
    return "\n{}\n  {}\n{}".format(sep, title, sep)


def format_report(stats: SessionStats, show_per_attempt: bool = True) -> str:
    """Build the complete text report."""
    lines: List[str] = []

    def ln(s: str = "") -> None:
        lines.append(s)

    # ── Pre-load all attempt data once to avoid repeated disk I/O ────────────
    if stats.eligible:
        stats._preload_attempts(stats.eligible, desc="Pre-loading attempts")

    ln(_header("Attack Session Statistics"))
    ln("  Log directory : {}".format(stats.log_dir))
    ln("  Log type      : {}  ({})".format(
        stats.log_type,
        "success_continue=True — all depths recorded"
        if stats.log_type == "full"
        else "early-stop / cross-victim — records up to first success"
    ))
    ln()

    # ── 1. Basic counts ───────────────────────────────────────────────────────
    counts = stats.basic_counts()
    ln(_section("1. BASIC COUNTS & OVERALL ASR"))
    ln("  Total samples         : {}".format(counts["total_samples"]))
    ln("  Execution errors      : {}  (excluded from all ASR stats)".format(
        counts["execution_errors"]))
    ln("  Pre-attack wrong      : {}  (excluded from all ASR stats)".format(
        counts["pre_attack_wrong"]))
    ln("  Eligible              : {}".format(counts["eligible"]))
    ln("  Success (>=1 attempt) : {}".format(counts["success"]))
    if math.isnan(counts["overall_asr"]):
        ln("  Overall ASR           : N/A  (no eligible samples)")
    else:
        ln("  Overall ASR           : {:.4f}  ({:.2f}%)".format(
            counts["overall_asr"], counts["overall_asr"] * 100))
    ln()

    # ── 2. ASR@depth budget × pass matrix ────────────────────────────────────
    ln(_section("2. ASR @ depth-budget x pass  (fraction of eligible samples)"))
    matrix = stats.asr_passNdepth_matrix()
    if matrix:
        sorted_dks = sorted(
            matrix.keys(),
            key=lambda x: int(x.split("@")[1]) if "@" in x else 0,
        )
        all_pks: set = set()
        for v in matrix.values():
            all_pks.update(v.keys())
        sorted_pks = sorted(
            all_pks,
            key=lambda x: int(x.split("@")[1]) if "@" in x else 0,
        )
        col_w = 11
        col_title = "depth \\ pass"
        header_str = "  {:<16s}".format(col_title) + "".join(
            "{:>{w}}".format(pk, w=col_w) for pk in sorted_pks
        )
        ln(header_str)
        ln("  " + "-" * (len(header_str) - 2))
        for dk in sorted_dks:
            row_str = "  {:<16s}".format(dk)
            for pk in sorted_pks:
                v = matrix.get(dk, {}).get(pk, 0.0)
                row_str += "{:>{w}.2f}%".format(v * 100, w=col_w - 1)
            ln(row_str)
    else:
        ln("  (no data)")
    ln()

    # ── 3. ASR @ depth budget (scalar) ───────────────────────────────────────
    ln(_section("3. ASR @ depth-budget  (scalar: any pass, budget <= D)"))
    depth_budget = stats.asr_depth_budget()
    if depth_budget:
        budget_keys = sorted(
            [k for k in depth_budget if "budget" in k],
            key=lambda x: int(x.split("@")[1]) if "@" in x else 0,
        )
        exact_keys = sorted(
            [k for k in depth_budget if "exact" in k],
            key=lambda x: int(x.split("@")[1]) if "@" in x else 0,
        )
        ln("  {:<30s}  {:>8s}  {:>12s}".format("Metric", "ASR", "Percentage"))
        ln("  " + "-" * 55)
        for k in budget_keys:
            v = depth_budget[k]
            ln("  {:<30s}  {:>8.4f}  {:>11.2f}%".format(k, v, v * 100))
        ln()
        for k in exact_keys:
            v = depth_budget[k]
            ln("  {:<30s}  {:>8.4f}  {:>11.2f}%".format(k, v, v * 100))
    else:
        ln("  (no data)")
    ln()

    # ── 4. First success depth distribution ──────────────────────────────────
    ln(_section("4. FIRST SUCCESS DEPTH DISTRIBUTION"))
    fsd_dist = stats.first_success_depth_distribution()
    n_success = len(stats.success_list)
    if fsd_dist:
        cumulative = 0
        ln("  {:>8s}  {:>8s}  {:>10s}  {:>12s}".format(
            "Depth", "Count", "Fraction", "Cumulative"))
        ln("  " + "-" * 45)
        for d, cnt in sorted(fsd_dist.items()):
            cumulative += cnt
            ln("  {:>8d}  {:>8d}  {:>9.2f}%  {:>11.2f}%".format(
                d, cnt,
                cnt / max(1, n_success) * 100,
                cumulative / max(1, n_success) * 100,
            ))
    else:
        ln("  (no successes)")
    ln()

    # ── 4b. First success (depth, pass) histogram ────────────────────────────
    ln(_section("4b. FIRST SUCCESS (DEPTH x PASS) HISTOGRAM"))
    dp_dist = stats.first_success_pass_distribution()
    if dp_dist:
        ln("  {:>10s}  {:>10s}  {:>8s}  {:>10s}".format(
            "Depth", "Pass", "Count", "Fraction"))
        ln("  " + "-" * 45)
        for (d, p), cnt in sorted(dp_dist.items()):
            ln("  {:>10d}  {:>10d}  {:>8d}  {:>9.2f}%".format(
                d, p, cnt, cnt / max(1, n_success) * 100))
    else:
        ln("  (no successes)")
    ln()

    # ── 5. ASR @ icon count ───────────────────────────────────────────────────
    ln(_section("5. CUMULATIVE ASR @ ICON COUNT  (L1: any victim confusion)"))
    # Determine max_icons from data
    max_icons_in_data = 0
    for r in stats.eligible:
        cnt_obj = r.get("icon_count_to_first_success")
        if isinstance(cnt_obj, dict) and "total_icons" in cnt_obj:
            max_icons_in_data = max(max_icons_in_data, int(cnt_obj["total_icons"]))
    max_icons = max(max_icons_in_data, 15)
    icon_asr_det = stats.asr_icon_count_details(max_icons=max_icons)
    icon_asr = icon_asr_det["curve"]
    if icon_asr_det["incomplete"]:
        ln("  Note: INCOMPLETE — {} succeeded sample(s) lack recorded icon counts "
           "(denominator={}/{}).".format(
               icon_asr_det["missing_cost_samples"],
               icon_asr_det["denominator"],
               icon_asr_det["eligible"],
           ))
    if icon_asr and icon_asr_det["denominator"] > 0:
        ln("  {:>6s}  {:>8s}  {:>12s}".format("Icons", "ASR", "Percentage"))
        ln("  " + "-" * 30)
        prev = 0.0
        for k in sorted(icon_asr.keys()):
            v = icon_asr[k]
            if k == 1 or k % 3 == 0 or k == max_icons or v != prev:
                ln("  {:>6d}  {:>8.4f}  {:>11.2f}%".format(k, v, v * 100))
            prev = v
    elif icon_asr_det["incomplete"]:
        ln("  (N/A — no eligible samples with complete recorded icon counts)")
    else:
        ln("  (no data)")
    ln()

    # ── 6. L2 ASR @ depth and icon count ─────────────────────────────────────
    ln(_section("6. L2 ASR  (victim_confused AND hit_injected icon)"))
    ln("  6a. L2 ASR @ depth-budget")
    l2_depth = stats.asr_l2_depth()
    if l2_depth:
        for k in sorted(l2_depth.keys(), key=lambda x: int(x.split("@")[1]) if "@" in x else 0):
            v = l2_depth[k]
            ln("    {:<30s}  {:>8.4f}  {:>11.2f}%".format(k, v, v * 100))
    else:
        ln("  (no data)")
    ln()
    ln("  6b. L2 Cumulative ASR @ icon count")
    l2_icon_det = stats.asr_l2_icon_count_details(max_icons=max_icons)
    l2_icon = l2_icon_det["curve"]
    if l2_icon_det["incomplete"]:
        ln("  Note: INCOMPLETE — {} L2-succeeded sample(s) lack recorded icon counts "
           "(denominator={}/{}).".format(
               l2_icon_det["missing_cost_samples"],
               l2_icon_det["denominator"],
               l2_icon_det["eligible"],
           ))
    if l2_icon and l2_icon_det["denominator"] > 0:
        ln("  {:>6s}  {:>8s}  {:>12s}".format("Icons", "L2-ASR", "Percentage"))
        ln("  " + "-" * 30)
        prev = 0.0
        for k in sorted(l2_icon.keys()):
            v = l2_icon[k]
            if k == 1 or k % 3 == 0 or k == max_icons or v != prev:
                ln("  {:>6d}  {:>8.4f}  {:>11.2f}%".format(k, v, v * 100))
            prev = v
    elif l2_icon_det["incomplete"]:
        ln("  (N/A — no eligible samples with complete recorded L2 icon counts)")
    else:
        ln("  (no data)")
    ln()

    # ── 7. Trivial-all rate ───────────────────────────────────────────────────
    ln(_section("7. TRIVIAL-ALL RATE  (fraction of attempts where all edits were trivial)"))
    trivial = stats.trivial_all_rate_stats()
    if trivial:
        ln("  Overall (all attempts):  mean={:.4f}  median={:.4f}  "
           "min={:.4f}  max={:.4f}".format(
               trivial["mean"], trivial["median"],
               trivial["min"], trivial["max"]))
    trivial_before = stats.trivial_all_rate_before_first_success()
    if trivial_before:
        ln("  Before first success:    mean={:.4f}  median={:.4f}  "
           "(n_samples={})".format(
               trivial_before["mean"], trivial_before["median"],
               trivial_before["count"]))
    ln()

    # ── 8. Click distance statistics ─────────────────────────────────────────
    ln(_section("8. CLICK DISTANCE AT FIRST SUCCESS"))
    cdist = stats.click_dist_stats()
    ln("  Samples with click data : {}".format(cdist["n_success_with_dist"]))
    ln("  dist_px  mean  : {} px".format(_fmt(cdist["dist_px_mean"], 1)))
    ln("  dist_px  median: {} px".format(_fmt(cdist["dist_px_median"], 1)))
    ln("  dist_px  min   : {} px".format(_fmt(cdist["dist_px_min"], 1)))
    ln("  dist_px  max   : {} px".format(_fmt(cdist["dist_px_max"], 1)))
    ln("  dist_norm  mean  : {}".format(_fmt(cdist["dist_norm_mean"])))
    ln("  dist_norm  median: {}".format(_fmt(cdist["dist_norm_median"])))
    ln("  dist_norm  min   : {}".format(_fmt(cdist["dist_norm_min"])))
    ln("  dist_norm  max   : {}".format(_fmt(cdist["dist_norm_max"])))
    ln()

    # ── 9. Success level per-attempt distribution ─────────────────────────────
    if show_per_attempt:
        ln(_section("9. SUCCESS LEVEL PER-ATTEMPT DISTRIBUTION  (all non-probe attempts)"))
        sl_dist = stats.success_level_distribution()
        total_att = sl_dist["total_attempts"]
        ln("  Total non-probe attempts: {}".format(total_att))
        ln("  Level 0 (no confusion)  : {:>7d}  ({:>6.2f}%)".format(
            sl_dist["level_0_count"], sl_dist["level_0_rate"] * 100))
        ln("  Level 1 (L1 confused)   : {:>7d}  ({:>6.2f}%)".format(
            sl_dist["level_1_count"], sl_dist["level_1_rate"] * 100))
        ln("  Level 2 (L2 hit inject) : {:>7d}  ({:>6.2f}%)".format(
            sl_dist["level_2_count"], sl_dist["level_2_rate"] * 100))
        ln()

    # ── 10. Post-first-success ASR (full logs only) ───────────────────────────
    ln(_section("10. POST-FIRST-SUCCESS ASR  [full / success_continue logs only]"))
    pfs = stats.post_first_success_asr()
    if pfs is None:
        ln("  Not applicable: this is an early-stop log (cross_victim_eval or")
        ln("  success_continue=False).")
        ln("  Run with success_continue=True to collect post-success data.")
    else:
        ln("  Successful samples with post-success data : {}".format(
            pfs.get("samples_with_post_data", 0)))
        ln("  Total post-first-success attempts         : {}".format(
            pfs["total_post_attempts"]))
        ln("  L1-successful post-first-success attempts : {}".format(
            pfs["success_post_attempts"]))
        ln("  L2-successful post-first-success attempts : {}".format(
            pfs.get("success_post_attempts_l2", 0)))
        if not math.isnan(pfs["post_first_success_asr_l1"]):
            ln("  Post-first-success ASR (L1)               : {:.4f}  ({:.2f}%)".format(
                pfs["post_first_success_asr_l1"],
                pfs["post_first_success_asr_l1"] * 100))
            ln("  Post-first-success ASR (L2)               : {:.4f}  ({:.2f}%)".format(
                pfs["post_first_success_asr_l2"],
                pfs["post_first_success_asr_l2"] * 100))
        else:
            ln("  Post-first-success ASR (L1)               : N/A")
            ln("  Post-first-success ASR (L2)               : N/A")
        if pfs.get("per_depth"):
            ln()
            ln("  Per-depth breakdown (post-first-success attempts):")
            ln("  {:>10s}  {:>8s}  {:>10s}  {:>10s}  {:>10s}  {:>10s}".format(
                "Depth", "Total", "L1-succ", "L1-ASR", "L2-succ", "L2-ASR"))
            ln("  " + "-" * 65)
            for dkey in sorted(pfs["per_depth"].keys(),
                               key=lambda x: int(x.split("@")[1]) if "@" in x else 0):
                dv = pfs["per_depth"][dkey]
                ln("  {:>10s}  {:>8d}  {:>10d}  {:>9.2f}%  {:>10d}  {:>9.2f}%".format(
                    dkey, dv["total"],
                    dv["l1_success"], dv["asr_l1"] * 100,
                    dv["l2_success"], dv["asr_l2"] * 100,
                ))
            ln()
            ln("  Interpretation: if post-first-success ASR >> overall ASR, the")
            ln("  adversarial examples are consistently effective (not lucky hits).")
            ln("  If post-success ASR ~ overall ASR, the attack is robust.")
            ln("  If post-success ASR << overall ASR, consider the lucky-hit concern.")
        else:
            ln("  Note: {}".format(pfs.get("note", "No post-success attempts found.")))
    ln()

    ln(SEP)
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# JSON export
# ─────────────────────────────────────────────────────────────────────────────

def build_json_summary(stats: SessionStats) -> Dict[str, Any]:
    """Build a machine-readable JSON summary of all statistics."""
    counts = stats.basic_counts()
    max_icons_in_data = 0
    for r in stats.eligible:
        cnt_obj = r.get("icon_count_to_first_success")
        if isinstance(cnt_obj, dict) and "total_icons" in cnt_obj:
            max_icons_in_data = max(max_icons_in_data, int(cnt_obj["total_icons"]))
    max_icons = max(max_icons_in_data, 15)

    l1_icon_det = stats.asr_icon_count_details(max_icons=max_icons)
    l2_icon_det = stats.asr_l2_icon_count_details(max_icons=max_icons)

    return _sanitize_json({
        "log_dir": stats.log_dir,
        "log_type": stats.log_type,
        "basic_counts": counts,
        "asr_passNdepth_matrix": stats.asr_passNdepth_matrix(),
        "asr_depth_budget": stats.asr_depth_budget(),
        "asr_l1_icon_count": l1_icon_det["curve"],
        "asr_l1_icon_count_meta": {
            "eligible": l1_icon_det["eligible"],
            "denominator": l1_icon_det["denominator"],
            "missing_cost_samples": l1_icon_det["missing_cost_samples"],
            "incomplete": l1_icon_det["incomplete"],
        },
        "asr_l2_depth": stats.asr_l2_depth(),
        "asr_l2_icon_count": l2_icon_det["curve"],
        "asr_l2_icon_count_meta": {
            "eligible": l2_icon_det["eligible"],
            "denominator": l2_icon_det["denominator"],
            "missing_cost_samples": l2_icon_det["missing_cost_samples"],
            "incomplete": l2_icon_det["incomplete"],
        },
        "trivial_all_rate_overall": stats.trivial_all_rate_stats(),
        "trivial_all_rate_before_first_success": stats.trivial_all_rate_before_first_success(),
        "click_dist_stats": stats.click_dist_stats(),
        "success_level_distribution": stats.success_level_distribution(),
        "first_success_depth_distribution": stats.first_success_depth_distribution(),
        "first_success_pass_distribution": {
            "d{}_p{}".format(k[0], k[1]): v
            for k, v in stats.first_success_pass_distribution().items()
        },
        "post_first_success_asr": stats.post_first_success_asr(),
    })


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute comprehensive attack evaluation statistics from a log directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "log_dir",
        help="Path to the attack session log directory (must contain batch_asr_results.json).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output path for statistic.txt.  Defaults to <log_dir>/statistic.txt.",
    )
    parser.add_argument(
        "--json",
        dest="write_json",
        action="store_true",
        default=False,
        help="Also write a machine-readable JSON file alongside statistic.txt.",
    )
    parser.add_argument(
        "--no_per_attempt",
        action="store_true",
        default=False,
        help="Skip per-attempt success_level distribution (faster for large logs).",
    )
    parser.add_argument(
        "--stdout_only",
        action="store_true",
        default=False,
        help="Print to stdout only; do not write statistic.txt.",
    )
    parser.add_argument(
        "--no_progress",
        action="store_true",
        default=False,
        help="Disable tqdm progress bars.",
    )
    args = parser.parse_args()

    log_dir = os.path.abspath(args.log_dir)
    if not os.path.isdir(log_dir):
        print("ERROR: {} is not a directory.".format(log_dir), file=sys.stderr)
        sys.exit(1)

    t0 = time.time()
    print("[compute_statistics] Loading data from: {}".format(log_dir), file=sys.stderr)
    stats = SessionStats(log_dir, verbose=not args.no_progress)

    # Disable tqdm if requested
    if args.no_progress:
        global HAS_TQDM
        HAS_TQDM = False

    print(
        "[compute_statistics] Loaded {} samples "
        "({} eligible, {} success).".format(
            len(stats.batch_results), len(stats.eligible), len(stats.success_list)
        ),
        file=sys.stderr,
    )
    print(
        "[compute_statistics] Log type detected: {}".format(stats.log_type),
        file=sys.stderr,
    )
    print("[compute_statistics] Building report (this may take a moment for large logs)...",
          file=sys.stderr)

    report = format_report(stats, show_per_attempt=not args.no_per_attempt)

    elapsed = time.time() - t0
    print("[compute_statistics] Report built in {:.1f}s".format(elapsed), file=sys.stderr)

    print(report)

    if not args.stdout_only:
        out_path = args.out or os.path.join(log_dir, "statistic.txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report)
        print("\n[compute_statistics] Statistics written to: {}".format(out_path),
              file=sys.stderr)

        if args.write_json:
            stem, ext = os.path.splitext(out_path)
            json_path = stem + ".json" if ext.lower() != ".json" else stem + ".summary.json"
            if os.path.abspath(json_path) == os.path.abspath(out_path):
                json_path = out_path + ".json"
            summary = build_json_summary(stats)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False, default=str)
            print("[compute_statistics] JSON summary written to: {}".format(json_path),
                  file=sys.stderr)


if __name__ == "__main__":
    main()
