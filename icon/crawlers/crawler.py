# Fast version: LMDB batch commit + optional tqdm off + LMDB written to local tmp then copied to out dir.
# ASCII-only file name.

import os
import json
import math
import hashlib
import argparse
import shutil
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional

import lmdb
from PIL import Image, ImageOps
from io import BytesIO
from tqdm import tqdm

from icon.crawlers.crawler_utils import *


# ------------------------- utils -------------------------

@dataclass
class IconMeta:
    icon_id: str
    source: str
    img_filename: str
    elem_idx: int
    instruction: str
    data_type: str
    bbox_norm: Tuple[float, float, float, float]
    bbox_px: Tuple[int, int, int, int]
    w: int
    h: int
    lmdb_key: str
    sha256_png: str
    atlas_path: str
    atlas_bbox: Tuple[int, int, int, int]
    caption: str




# ------------------------- pipeline -------------------------

def build_icons(
    json_path: str,
    img_root: str,
    out_dir: str,
    tmp_dir: str,
    commit_every: int = 2000,
    limit: int = -1,
    min_size: int = 8,
    tile_size: int = 96,
    atlas_size: int = 2048,
    lmdb_map_gb: int = 64,
    enable_caption: bool = False,
    tqdm_disable: bool = True,
    tqdm_mininterval: float = 2.0,
) -> None:
    ensure_dir(out_dir)
    ensure_dir(tmp_dir)

    # write LMDB to local tmp for speed, then copy to out_dir
    name = os.path.basename(out_dir)
    tmp_lmdb_path = os.path.join(tmp_dir, f"{name}_icons.lmdb")
    final_lmdb_path = os.path.join(out_dir, "icons.lmdb")
    meta_path = os.path.join(out_dir, "icons_meta.jsonl")
    atlas_dir = os.path.join(out_dir, "atlas")

    # clean tmp lmdb if exists (avoid appending mixed runs)
    if os.path.exists(tmp_lmdb_path):
        os.remove(tmp_lmdb_path)

    writer = LmdbBatchWriter(tmp_lmdb_path, map_size_gb=lmdb_map_gb)
    atlasw = AtlasWriter(atlas_dir, tile_size=tile_size, atlas_size=atlas_size)

    with open(json_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    n_icons = 0
    # use a single file handle for meta (fast)
    with open(meta_path, "w", encoding="utf-8") as fout:
        it = tqdm(records, desc="records", disable=tqdm_disable, mininterval=tqdm_mininterval)
        for rec_i, rec in enumerate(it):
            if limit > 0 and n_icons >= limit:
                break

            img_rel = rec.get("img_filename", "")
            img_path = os.path.join(img_root, img_rel)
            if not os.path.exists(img_path):
                continue

            try:
                # decode once per screenshot; keep RGBA for atlas+png
                base_rgba = Image.open(img_path).convert("RGBA")
            except Exception:
                continue

            W, H = base_rgba.size
            if W <= 0 or H <= 0:
                continue
            elements = rec.get("elements", [])

            
            # inner loop: elements
            for elem_idx, elem in enumerate(elements):
                if limit > 0 and n_icons >= limit:
                    break

                bbox = elem.get("bbox", None)
                if not bbox or len(bbox) < 4:
                    continue

                bbox_px = norm_bbox_to_px(bbox, W=W, H=H)
                x1, y1, x2, y2 = bbox_px
                w = x2 - x1
                h = y2 - y1
                if w < min_size or h < min_size:
                    continue

                icon_rgba = crop_icon_rgba(base_rgba, bbox_px)
                if icon_rgba.size[0] <= 0 or icon_rgba.size[1] <= 0:
                    continue

                # png bytes (machine)
                png_bytes = pil_to_png_bytes(icon_rgba)
                digest = sha256_bytes(png_bytes)

                icon_id = f"{name}_{rec_i:06d}_{elem_idx:03d}_{digest[:10]}"
                lmdb_key = icon_id

                # batched LMDB put
                writer.put(lmdb_key, png_bytes)
                if writer.count_in_txn >= commit_every:
                    writer.commit()

                # atlas (human)
                try:
                    atlas_path, atlas_bbox = atlasw.add(icon_rgba)
                except Exception as e:
                    print(e)

                instruction = str(elem.get("instruction", ""))
                data_type = str(elem.get("data_type", ""))

                caption = ""
                # if enable_caption:
                #     # slow; keep off for first run, fill later with a separate pass
                #     try:
                #         caption = caption_qwen3vl(icon_rgba.convert("RGB"))
                #     except Exception:
                #         caption = ""

                meta = IconMeta(
                    icon_id=icon_id,
                    source=f"osatlas_{name}",
                    img_filename=img_rel,
                    elem_idx=elem_idx,
                    instruction=instruction,
                    data_type=data_type,
                    bbox_norm=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                    bbox_px=bbox_px,
                    w=w,
                    h=h,
                    lmdb_key=lmdb_key,
                    sha256_png=digest,
                    atlas_path=os.path.relpath(atlas_path, out_dir),
                    atlas_bbox=atlas_bbox,
                    caption=caption,
                )
                fout.write(json.dumps(meta.__dict__, ensure_ascii=False) + "\n")
                n_icons += 1

    atlasw.close()
    writer.close()

    # copy tmp LMDB to final location (single file)
    ensure_dir(os.path.dirname(final_lmdb_path))
    # if destination exists, overwrite
    if os.path.exists(final_lmdb_path):
        os.remove(final_lmdb_path)
    shutil.copy2(tmp_lmdb_path, final_lmdb_path)

    print("Done.")
    print(f"LMDB(tmp): {tmp_lmdb_path}")
    print(f"LMDB(final): {final_lmdb_path}")
    print(f"Meta: {meta_path}")
    print(f"Atlas dir: {atlas_dir}")
    print(f"Total icons: {n_icons}")


def dump_one(out_dir: str, icon_id: str, out_png: str) -> None:
    """
    Debug: given icon_id, dump exact bytes from LMDB to a png file.
    Also checks sha256 against meta.
    """
    lmdb_path = os.path.join(out_dir, "icons.lmdb")
    meta_path = os.path.join(out_dir, "icons_meta.jsonl")

    env = lmdb.open(lmdb_path, subdir=False, readonly=True, lock=False, readahead=False, meminit=False)

    expected_sha = None
    with open(meta_path, "r", encoding="utf-8") as f:
        for line in f:
            j = json.loads(line)
            if j["icon_id"] == icon_id:
                expected_sha = j["sha256_png"]
                break

    with env.begin(write=False) as txn:
        b = txn.get(icon_id.encode("utf-8"))

    if b is None:
        raise ValueError(f"icon_id not found in lmdb: {icon_id}")

    got_sha = sha256_bytes(b)
    if expected_sha and got_sha != expected_sha:
        raise ValueError(f"sha mismatch: expected={expected_sha}, got={got_sha}")

    ensure_dir(os.path.dirname(out_png))
    with open(out_png, "wb") as f:
        f.write(b)

    env.close()
    print(f"Dumped {icon_id} -> {out_png} (sha={got_sha})")


def main():
    parser = argparse.ArgumentParser(description="Extract UI element crops into LMDB + metadata.")
    parser.add_argument("--json", required=True, help="Dataset annotation JSON path.")
    parser.add_argument("--img_root", required=True, help="Root directory containing screenshots.")
    parser.add_argument("--out", required=True, help="Output directory for icon LMDB and metadata.")
    parser.add_argument("--tmp", default="/tmp/ui_injection_icons", help="Local temp directory for LMDB build.")
    parser.add_argument("--commit_every", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--min_size", type=int, default=8)
    parser.add_argument("--tile", type=int, default=96)
    parser.add_argument("--atlas", type=int, default=2048)
    parser.add_argument("--lmdb_gb", type=int, default=64)
    parser.add_argument("--tqdm", action="store_true", help="Enable tqdm progress bar.")
    parser.add_argument("--tqdm_mininterval", type=float, default=2.0)
    args = parser.parse_args()

    build_icons(
        json_path=args.json,
        img_root=args.img_root,
        out_dir=args.out,
        tmp_dir=args.tmp,
        commit_every=args.commit_every,
        limit=args.limit,
        min_size=args.min_size,
        tile_size=args.tile,
        atlas_size=args.atlas,
        lmdb_map_gb=args.lmdb_gb,
        tqdm_disable=(not args.tqdm),
        tqdm_mininterval=args.tqdm_mininterval,
    )


if __name__ == "__main__":
    main()