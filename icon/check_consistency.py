from __future__ import annotations

import argparse
import random
from typing import List, Tuple

import faiss
import lmdb

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from icon.offline_embedding import KEY_SYSTEM_ID_LIST


def _open_lmdb(path: str) -> lmdb.Environment:
    return lmdb.open(
        path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=64,
    )


def _count_non_system_items(env: lmdb.Environment) -> int:
    cnt = 0
    with env.begin(write=False, buffers=True) as txn:
        with txn.cursor() as cur:
            for k, _ in cur:
                kb = k.tobytes() if isinstance(k, memoryview) else k
                if kb.startswith(b"__system__"):
                    continue
                cnt += 1
    return cnt


def _load_id_list(env: lmdb.Environment) -> List[str]:
    with env.begin(write=False) as txn:
        raw = txn.get(KEY_SYSTEM_ID_LIST)
    if raw is None:
        raise RuntimeError(f"LMDB missing key: {KEY_SYSTEM_ID_LIST!r}")

    import pickle

    ids = pickle.loads(raw)
    if not isinstance(ids, list):
        raise RuntimeError("id_list in LMDB is not a list")
    return [str(x) for x in ids]


def _spot_check(env: lmdb.Environment, ids: List[str], k: int, seed: int) -> Tuple[int, int]:
    if len(ids) == 0:
        return 0, 0

    rng = random.Random(seed)
    sample_size = min(k, len(ids))
    sample_indices = rng.sample(range(len(ids)), sample_size)

    ok = 0
    bad = 0
    with env.begin(write=False) as txn:
        for idx in sample_indices:
            icon_id = ids[idx]
            v = txn.get(icon_id.encode("utf-8"))
            if v is None:
                bad += 1
            else:
                ok += 1
    return ok, bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True, help="Path to merged icons.lmdb")
    ap.add_argument("--faiss", required=True, help="Path to icons.faiss")
    ap.add_argument("--spot_k", type=int, default=256, help="Random spot-check size")
    ap.add_argument("--seed", type=int, default=20260225)
    args = ap.parse_args()

    env = _open_lmdb(args.lmdb)
    try:
        ids = _load_id_list(env)
        id_count = len(ids)
        unique_count = len(set(ids))
        lmdb_non_system = _count_non_system_items(env)

        index = faiss.read_index(args.faiss)
        faiss_total = int(index.ntotal)
        faiss_dim = int(index.d)

        ok, bad = _spot_check(env, ids, args.spot_k, args.seed)

        print("=== Consistency Report ===")
        print(f"LMDB path: {args.lmdb}")
        print(f"FAISS path: {args.faiss}")
        print(f"LMDB non-system items: {lmdb_non_system}")
        print(f"id_list count: {id_count}")
        print(f"id_list unique: {unique_count}")
        print(f"FAISS ntotal: {faiss_total}")
        print(f"FAISS dim: {faiss_dim}")
        print(f"Spot-check ok/bad: {ok}/{bad} (k={min(args.spot_k, id_count)})")

        errors = []
        if unique_count != id_count:
            errors.append(f"id_list has duplicates: total={id_count}, unique={unique_count}")
        if lmdb_non_system != id_count:
            errors.append(f"LMDB non-system ({lmdb_non_system}) != id_list ({id_count})")
        if faiss_total != id_count:
            errors.append(f"FAISS ntotal ({faiss_total}) != id_list ({id_count})")
        if bad > 0:
            errors.append(f"spot-check failed: missing {bad} sampled ids in LMDB")

        if errors:
            print("\n[FAIL]")
            for e in errors:
                print(f"- {e}")
            return 2

        print("\n[PASS] FAISS and LMDB are consistent.")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
