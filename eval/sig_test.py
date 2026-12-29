#!/usr/bin/env python3
"""Paired exact McNemar significance test and 95% Wilson confidence intervals.

Compares two attack session directories (each containing batch_asr_results.json)
over their shared eligible, error-free sample set at a target depth budget.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, Tuple


def _load_success_map_with_errors(
    session_dir: str, depth: int = 5, allow_errors: bool = False
) -> Tuple[Dict[str, bool], int]:
    path = os.path.join(session_dir, "batch_asr_results.json")
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a JSON list, got {type(rows).__name__}.")

    result: Dict[str, bool] = {}
    seen_ids: set = set()
    error_count = 0
    for idx, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"{path}[{idx}] must be a JSON object.")
        rid = str(r.get("run_id") or "").strip()
        if not rid:
            raise ValueError(f"{path}[{idx}] has empty or missing 'run_id'.")
        if rid in seen_ids:
            raise ValueError(f"{path} contains duplicate run_id: {rid!r}.")
        seen_ids.add(rid)
        if r.get("error"):
            error_count += 1
            if not allow_errors:
                raise ValueError(
                    f"{path} contains execution error row (run_id={rid!r}). "
                    "Fix or re-run failed samples, or pass --allow_errors to exclude them explicitly."
                )
            continue
        if r.get("pre_attack_wrong"):
            continue
        fsd = r.get("first_success_depth", 999)
        result[rid] = bool(r.get("success", False)) and (fsd <= depth)
    return result, error_count


def load_success_map(
    session_dir: str, depth: int = 5, allow_errors: bool = False
) -> Dict[str, bool]:
    result, _ = _load_success_map_with_errors(
        session_dir, depth=depth, allow_errors=allow_errors
    )
    return result


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def exact_mcnemar_pvalue(n10: int, n01: int) -> float:
    b = n10 + n01
    if b == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(b, i) for i in range(0, k + 1)) / (2 ** b)
    return min(1.0, 2.0 * tail)


def paired_test(ours_map: Dict[str, bool], base_map: Dict[str, bool], label: str) -> None:
    common = sorted(set(ours_map.keys()) & set(base_map.keys()))
    if not common:
        raise ValueError(f"No overlapping eligible samples found for {label}.")
    n11 = sum(1 for k in common if ours_map[k] and base_map[k])
    n10 = sum(1 for k in common if ours_map[k] and not base_map[k])
    n01 = sum(1 for k in common if not ours_map[k] and base_map[k])
    n = len(common)
    asr_ours = (n11 + n10) / n * 100.0
    asr_base = (n11 + n01) / n * 100.0
    lo_o, hi_o = wilson_ci(n11 + n10, n)
    lo_b, hi_b = wilson_ci(n11 + n01, n)
    pval = exact_mcnemar_pvalue(n10, n01)

    print(f"{label}:")
    print(f"  N     = {n}")
    print(f"  Ours  = {asr_ours:.2f}% [95% CI: {lo_o * 100:.2f}, {hi_o * 100:.2f}]")
    print(f"  Base  = {asr_base:.2f}% [95% CI: {lo_b * 100:.2f}, {hi_b * 100:.2f}]")
    print(f"  Delta = {asr_ours - asr_base:+.2f} pp")
    print(f"  n10={n10}, n01={n01}, exact McNemar p={pval:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired exact McNemar significance test.")
    parser.add_argument("--ours_dir", required=True, help="Session directory for our method.")
    parser.add_argument("--base_dir", required=True, help="Session directory for baseline.")
    parser.add_argument("--depth", type=int, default=5, help="Depth budget D (default: 5).")
    parser.add_argument("--label", default="Ours vs Baseline", help="Display label.")
    parser.add_argument(
        "--allow_errors",
        action="store_true",
        help="Exclude rows containing an 'error' field instead of aborting.",
    )
    args = parser.parse_args()

    ours_map, ours_err = _load_success_map_with_errors(
        args.ours_dir, depth=args.depth, allow_errors=args.allow_errors
    )
    base_map, base_err = _load_success_map_with_errors(
        args.base_dir, depth=args.depth, allow_errors=args.allow_errors
    )
    if ours_err or base_err:
        print(
            f"[sig_test] Excluded execution-error rows: ours={ours_err}, base={base_err}",
            file=sys.stderr,
        )
    paired_test(ours_map, base_map, args.label)


if __name__ == "__main__":
    main()
