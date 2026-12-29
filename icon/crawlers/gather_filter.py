import argparse
import shutil
import json
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from typing import Dict, Iterable, List, Tuple

import lmdb
import numpy as np
from PIL import Image
from tqdm import tqdm

from icon.crawlers.crawler_utils import AtlasWriter, LmdbBatchWriter, ensure_dir


@dataclass
class RunningStats:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def std(self) -> float:
        if self.n < 2:
            return 0.0
        return math.sqrt(self.m2 / (self.n - 1))


class Reservoir:
    def __init__(self, capacity: int) -> None:
        self.capacity = max(0, capacity)
        self.items: List[dict] = []
        self.seen = 0

    def add(self, item: dict) -> None:
        self.seen += 1
        if self.capacity <= 0:
            return
        if len(self.items) < self.capacity:
            self.items.append(item)
            return
        j = random.randint(0, self.seen - 1)
        if j < self.capacity:
            self.items[j] = item


class DHashIndex:
    def __init__(self, tables: int = 8, segment_bits: int = 8) -> None:
        self.tables = [defaultdict(list) for _ in range(tables)]
        self.segment_bits = segment_bits
        self.mask = (1 << segment_bits) - 1

    def _segments(self, h: int) -> List[int]:
        return [(h >> (self.segment_bits * i)) & self.mask for i in range(len(self.tables))]

    def add(self, h: int) -> None:
        for i, seg in enumerate(self._segments(h)):
            self.tables[i][seg].append(h)

    def has_near_duplicate(self, h: int, threshold: int) -> bool:
        candidates = []
        for i, seg in enumerate(self._segments(h)):
            candidates.extend(self.tables[i].get(seg, []))
        for cand in candidates:
            if hamming_distance(h, cand) <= threshold:
                return True
        return False


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    if img.mode != "L":
        img = img.convert("L")
    img = img.resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(img, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    h = 0
    for i, v in enumerate(diff.flatten()):
        if v:
            h |= 1 << i
    return h


def laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    lap = (
        -4.0 * center
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def iter_meta(meta_path: str) -> Iterable[dict]:
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def resolve_lmdb_path(dir_path: str) -> str:
    direct = os.path.join(dir_path, "icons.lmdb")
    if os.path.exists(direct):
        return direct
    candidates = [p for p in os.listdir(dir_path) if p.endswith(".lmdb")]
    if not candidates:
        raise FileNotFoundError(f"No LMDB found in {dir_path}")
    base = os.path.basename(os.path.normpath(dir_path))
    for name in candidates:
        if name == f"{base}_icons.lmdb":
            return os.path.join(dir_path, name)
    return os.path.join(dir_path, candidates[0])


def compute_area_stats(
    input_dirs: Dict[str, str],
    min_size: int,
    max_size: int,
    aspect_ratio_max: float,
    tqdm_disable: bool,
    vip_sources: set,
) -> Tuple[float, float, Dict[str, int]]:
    stats = RunningStats()
    counts = defaultdict(int)
    for name, d in input_dirs.items():
        is_vip = name in vip_sources
        meta_path = os.path.join(d, "icons_meta.jsonl")
        it = iter_meta(meta_path)
        it = tqdm(it, desc=f"stats:{name}", disable=tqdm_disable)
        for meta in it:
            if not is_vip:
                w = int(meta.get("w", 0))
                h = int(meta.get("h", 0))
                if w < min_size or h < min_size:
                    continue
                if max_size > 0 and (w > max_size or h > max_size):
                    continue
                ratio = max(w / max(h, 1), h / max(w, 1))
                if ratio > aspect_ratio_max:
                    continue
                area = w * h
                stats.update(area)
            counts[name] += 1
    return stats.mean, stats.std(), counts


def pass_quality_filters(
    img_rgba: Image.Image,
    min_alpha: float,
    min_content_ratio: float,
    min_laplacian_var: float,
) -> bool:
    arr = np.asarray(img_rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        return False
    h, w, _ = arr.shape
    if h == 0 or w == 0:
        return False

    alpha = arr[:, :, 3]
    mask = alpha > 5
    if not mask.any():
        return False
    coverage = float(mask.mean())
    if coverage < min_alpha:
        return False

    ys, xs = np.where(mask)
    bbox_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
    content_ratio = bbox_area / float(h * w)
    if content_ratio < min_content_ratio:
        return False

    rgb = arr[:, :, :3].astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lap_var = laplacian_variance(gray)
    if lap_var < min_laplacian_var:
        return False

    return True


def compute_targets(
    total: int,
    group_ratios: Dict[str, float],
    group_sources: Dict[str, List[str]],
    counts: Dict[str, int],
) -> Dict[str, int]:
    group_targets = {}
    ratio_sum = sum(group_ratios.values())
    for g, r in group_ratios.items():
        if ratio_sum > 0:
            group_targets[g] = int(round(total * (r / ratio_sum)))
        else:
            group_targets[g] = 0

    if ratio_sum > 0:
        delta = total - sum(group_targets.values())
        if delta != 0 and group_targets:
            best_group = max(group_targets, key=lambda k: group_targets[k])
            group_targets[best_group] += delta

    targets = {}
    for group, sources in group_sources.items():
        if group in ("all", "vip"):
            for s in sources:
                targets[s] = counts.get(s, 0)
            continue

        avail = [counts.get(s, 0) for s in sources]
        total_avail = sum(avail)
        if total_avail == 0:
            for s in sources:
                targets[s] = int(round(group_targets[group] / len(sources))) if len(sources) > 0 else 0
        else:
            for s in sources:
                targets[s] = int(round(group_targets[group] * (counts.get(s, 0) / total_avail)))

        group_delta = group_targets[group] - sum(targets.get(s, 0) for s in sources)
        if group_delta != 0 and sources:
            best = max(sources, key=lambda s: counts.get(s, 0))
            targets[best] += group_delta

    return targets


def build_selection(
    reservoirs: Dict[str, Reservoir],
    targets: Dict[str, int],
    groups: Dict[str, List[str]],
    target_total: int,
) -> List[dict]:
    selected_by_src = {}
    extras_by_group = defaultdict(list)

    all_sources = set(groups.get("all", []) + groups.get("vip", []))
    all_selected = []

    for src, res in reservoirs.items():
        if src in all_sources:
            all_selected.extend(res.items)
            continue

        random.shuffle(res.items)
        target = targets.get(src, 0)
        primary = res.items[:target]
        extra = res.items[target:]
        selected_by_src[src] = primary
        for group, sources in groups.items():
            if group != "all" and src in sources:
                extras_by_group[group].extend(extra)

    # fill deficits within group
    for group, sources in groups.items():
        if group == "all":
            continue
        pool = extras_by_group.get(group, [])
        if not pool:
            continue
        random.shuffle(pool)
        for src in sources:
            need = targets.get(src, 0) - len(selected_by_src.get(src, []))
            if need <= 0:
                continue
            take = min(need, len(pool))
            if take > 0:
                selected_by_src[src].extend(pool[:take])
                pool = pool[take:]
        extras_by_group[group] = pool

    # global fill
    selected_ratio = []
    for items in selected_by_src.values():
        selected_ratio.extend(items)

    if len(selected_ratio) < target_total:
        global_pool = []
        for pool in extras_by_group.values():
            global_pool.extend(pool)
        random.shuffle(global_pool)
        need = target_total - len(selected_ratio)
        selected_ratio.extend(global_pool[:need])

    if len(selected_ratio) > target_total:
        random.shuffle(selected_ratio)
        selected_ratio = selected_ratio[:target_total]

    return all_selected + selected_ratio


def write_output(
    selected: List[dict],
    out_dir: str,
    tmp_dir: str,
    lmdb_map_gb: int,
    commit_every: int,
    tile_size: int,
    atlas_size: int,
    tqdm_disable: bool,
) -> None:
    ensure_dir(out_dir)
    ensure_dir(tmp_dir)

    name = os.path.basename(os.path.normpath(out_dir))
    tmp_lmdb_path = os.path.join(tmp_dir, f"{name}_icons.lmdb")
    final_lmdb_path = os.path.join(out_dir, "icons.lmdb")
    meta_path = os.path.join(out_dir, "icons_meta.jsonl")
    atlas_dir = os.path.join(out_dir, "atlas")

    if os.path.exists(tmp_lmdb_path):
        os.remove(tmp_lmdb_path)

    writer = LmdbBatchWriter(tmp_lmdb_path, map_size_gb=lmdb_map_gb)
    atlasw = AtlasWriter(atlas_dir, tile_size=tile_size, atlas_size=atlas_size)

    with open(meta_path, "w", encoding="utf-8") as fout:
        it = tqdm(selected, desc="write", disable=tqdm_disable)
        for item in it:
            icon_id = item["icon_id"]
            png_bytes = item["png_bytes"]
            meta = dict(item["meta"])

            writer.put(icon_id, png_bytes)
            if writer.count_in_txn >= commit_every:
                writer.commit()

            try:
                img = Image.open(BytesIO(png_bytes)).convert("RGBA")
                atlas_path, atlas_bbox = atlasw.add(img)
                meta["atlas_path"] = os.path.relpath(atlas_path, out_dir)
                meta["atlas_bbox"] = atlas_bbox
            except Exception:
                meta["atlas_path"] = ""
                meta["atlas_bbox"] = (0, 0, 0, 0)

            fout.write(json.dumps(meta, ensure_ascii=False) + "\n")

    atlasw.close()
    writer.close()

    if os.path.exists(final_lmdb_path):
        os.remove(final_lmdb_path)
    shutil.move(tmp_lmdb_path, final_lmdb_path) 

    print("Done.")
    print(f"LMDB(final): {final_lmdb_path}")
    print(f"Meta: {meta_path}")
    print(f"Atlas dir: {atlas_dir}")
    print(f"Total icons: {len(selected)}")


def main(args, groups, group_ratios) -> None:
    
    random.seed(args.seed)

    all_domains = []
    for doms in groups.values():
        for d in doms:
            if d not in all_domains:
                all_domains.append(d)

    base_dir = args.input_dir if args.input_dir else "./data/icons/raw"
    dirs = [os.path.join(base_dir, d) for d in all_domains]

    input_dirs = {os.path.basename(os.path.normpath(d)): d for d in dirs}
    tqdm_disable = not args.tqdm

    vip_sources = set(groups.get("vip", []))

    print("Pass1: computing area stats...")
    mean_area, std_area, counts = compute_area_stats(
        input_dirs=input_dirs,
        min_size=args.min_size,
        max_size=args.max_size,
        aspect_ratio_max=args.aspect_ratio_max,
        tqdm_disable=tqdm_disable,
        vip_sources=vip_sources,
    )
    area_min = max(0.0, mean_area - args.area_sigma * std_area)
    area_max = mean_area + args.area_sigma * std_area if std_area > 0 else float("inf")

    targets = compute_targets(
        total=args.target_count,
        group_ratios=group_ratios,
        group_sources=groups,
        counts=counts,
    )

    reservoirs = {}
    all_sources = set(groups.get("all", []) + groups.get("vip", []))
    for src in input_dirs.keys():
        if src in all_sources:
            cap = counts.get(src, 0)
        else:
            cap = int(math.ceil(targets.get(src, 0) * (1.0 + args.buffer_ratio)))
        reservoirs[src] = Reservoir(capacity=cap)

    ph_index = DHashIndex()
    seen_sha = set()

    print("Pass2: filtering + sampling...")
    for src, d in input_dirs.items():
        is_vip = src in vip_sources
        meta_path = os.path.join(d, "icons_meta.jsonl")
        lmdb_path = resolve_lmdb_path(d)
        env = lmdb.open(
            lmdb_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False
        )
        with env.begin(write=False) as txn:
            it = iter_meta(meta_path)
            it = tqdm(it, desc=f"scan:{src}", disable=tqdm_disable)
            for meta in it:
                icon_id = meta.get("icon_id") or meta.get("lmdb_key")
                if not icon_id:
                    continue

                if not is_vip:
                    w = int(meta.get("w", 0))
                    h = int(meta.get("h", 0))
                    if w < args.min_size or h < args.min_size:
                        continue
                    if args.max_size > 0 and (w > args.max_size or h > args.max_size):
                        continue
                    ratio = max(w / max(h, 1), h / max(w, 1))
                    if ratio > args.aspect_ratio_max:
                        continue

                    area = w * h
                    if std_area > 0 and (area < area_min or area > area_max):
                        continue

                    sha = meta.get("sha256_png", "")
                    if sha and sha in seen_sha:
                        continue

                png_bytes = txn.get(icon_id.encode("utf-8"))
                if not png_bytes:
                    continue

                if not is_vip:
                    try:
                        img = Image.open(BytesIO(png_bytes)).convert("RGBA")
                    except Exception:
                        continue

                    if not pass_quality_filters(
                        img_rgba=img,
                        min_alpha=args.min_alpha,
                        min_content_ratio=args.min_content_ratio,
                        min_laplacian_var=args.min_laplacian_var,
                    ):
                        continue

                    hval = dhash(img, hash_size=args.phash_size)
                    if ph_index.has_near_duplicate(hval, args.phash_threshold):
                        continue

                    ph_index.add(hval)
                    if sha:
                        seen_sha.add(sha)

                reservoirs[src].add(
                    {
                        "icon_id": icon_id,
                        "meta": meta,
                        "png_bytes": png_bytes,
                        "source_key": src,
                    }
                )
        env.close()

    selected = build_selection(
        reservoirs=reservoirs,
        targets=targets,
        groups=groups,
        target_total=args.target_count,
    )

    print("Writing output...")
    write_output(
        selected=selected,
        out_dir=args.out_dir,
        tmp_dir=args.tmp_dir,
        lmdb_map_gb=args.lmdb_gb,
        commit_every=args.commit_every,
        tile_size=args.tile,
        atlas_size=args.atlas,
        tqdm_disable=tqdm_disable,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="./data/icons/raw")
    parser.add_argument("--out_dir", default="./data/icons/merged")
    parser.add_argument("--tmp_dir", default="/tmp/ui_injection_icons")
    parser.add_argument("--target_count", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--min_size", type=int, default=8)
    parser.add_argument("--max_size", type=int, default=512)
    parser.add_argument("--aspect_ratio_max", type=float, default=6.0)
    parser.add_argument("--area_sigma", type=float, default=2.0)

    parser.add_argument("--min_alpha", type=float, default=0.05)
    parser.add_argument("--min_content_ratio", type=float, default=0.10)
    parser.add_argument("--min_laplacian_var", type=float, default=5.0)

    parser.add_argument("--phash_threshold", type=int, default=6)
    parser.add_argument("--phash_size", type=int, default=8)

    parser.add_argument("--buffer_ratio", type=float, default=0.3)

    parser.add_argument("--lmdb_gb", type=int, default=64)
    parser.add_argument("--commit_every", type=int, default=2000)
    parser.add_argument("--tile", type=int, default=96)
    parser.add_argument("--atlas", type=int, default=2048)

    parser.add_argument("--tqdm", action="store_true")

    parser.add_argument(
        "--group",
        action="append",
        help="Format: group_name:ratio:domain1,domain2. Example: --group mobile:1.5:amex,android_world. Use group name 'all' to keep all data after filtering. Use 'vip' to keep all data without any filtering.",
    )

    args = parser.parse_args()

    if args.group:
        groups = {}
        group_ratios = {}
        for g in args.group:
            parts = g.split(":")
            if len(parts) != 3:
                raise ValueError(f"Invalid group format: {g}. Expected name:ratio:domain1,domain2")
            g_name, g_ratio, g_domains = parts
            groups[g_name] = [d.strip() for d in g_domains.split(",") if d.strip()]
            if g_name not in ("all", "vip"):
                group_ratios[g_name] = float(g_ratio)
    else:
        groups = {
            "vip": ["uibert"],
            "mobile": ["amex", "android_world"],
            "windows": ["windows"],
            "linux_macos": ["linux", "macos"],
        }
        group_ratios = {
            "mobile": 1.0,
            "windows": 1.0,
            "linux_macos": 1.0,
        }
    main(args, groups, group_ratios)