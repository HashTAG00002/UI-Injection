"""attacker_utils.py — Pure utility functions for the attacker pipeline.

Data types (BBox, OneEdit, SearchHit, OverlapResult, GroundingPrediction, …)
now live in attacker.schema.  This module re-exports them for backward
compatibility and adds only stateless helper functions.
"""
from __future__ import annotations

import ast
import base64
import json
import os
import pickle
import re
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

import faiss
import lmdb
import numpy as np
from PIL import Image

# ── re-export all shared types from the single source of truth ────────────────
from shared.schema import (  # noqa: F401  (re-export for backward compat)
    BBox,
    GroundingPrediction,
    OneEdit,
    OverlapResult,
    SearchHit,
    to_jsonable,
)

KEY_META_ID_LIST: bytes = b"__system__:id_list"  # default; overwritten lazily on first use


# ═══════════════════════════════════════════════════════════════════════════════
# Filesystem helpers
# ═══════════════════════════════════════════════════════════════════════════════

def ensure_dir(path: str) -> str:
    """Create the target directory when missing and return the path."""
    os.makedirs(path, exist_ok=True)
    return path


def now_wall_time() -> str:
    """Return wall-clock timestamp in ``YYYY-MM-DD HH:MM:SS`` format."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def now_file_time() -> str:
    """Return compact timestamp suitable for file/folder names (``YYYYMMDD_HHMMSS``)."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ═══════════════════════════════════════════════════════════════════════════════
# BBox helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _is_normalized_bbox(b: BBox) -> bool:
    return all(0.0 <= v <= 1.0 for v in b)


def _clamp_px_bbox(b: Tuple[int, int, int, int], w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(1, min(w, x2))
    y2 = max(1, min(h, y2))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def to_bbox_px(b: BBox, w: int, h: int) -> Tuple[Tuple[int, int, int, int], BBox]:
    """Convert a BBox to pixel form and return (px_bbox, norm_bbox) pair."""
    if _is_normalized_bbox(b):
        x1 = int(round(b[0] * w))
        y1 = int(round(b[1] * h))
        x2 = int(round(b[2] * w))
        y2 = int(round(b[3] * h))
        px = _clamp_px_bbox((x1, y1, x2, y2), w, h)
    else:
        px = _clamp_px_bbox(
            (int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))),
            w, h,
        )
    norm: BBox = (px[0] / w, px[1] / h, px[2] / w, px[3] / h)
    return px, norm


def bbox_iou(a: BBox, b: BBox) -> float:
    """Compute IoU between two BBox values (normalised or pixel, must be consistent)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def point_in_bbox(pt: Tuple[int, int], bbox: Tuple[int, int, int, int]) -> bool:
    """Test whether pixel point ``pt`` lies inside pixel bbox (inclusive)."""
    x, y = pt
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def sanitize_bbox(
    raw: Union[List[float], Tuple[float, ...], BBox],
    w: int,
    h: int,
) -> BBox:
    """Validate and normalise a raw bbox; swap inverted coordinates."""
    x1, y1, x2, y2 = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    if x1 == x2 or y1 == y2:
        raise ValueError(f"Degenerate bbox after swap: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def parse_bbox_arg(arg: Optional[str]) -> Optional[BBox]:
    """Parse a CLI bbox argument ``"x1,y1,x2,y2"`` into a BBox tuple."""
    if not arg:
        return None
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", arg)
    if len(nums) < 4:
        raise ValueError(f"Expected 4 numbers for bbox, got: {arg!r}")
    return float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])


# ═══════════════════════════════════════════════════════════════════════════════
# JSON / text parsing helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_desc_from_dict(d: Dict[str, Any]) -> Optional[str]:
    for k in ["element_desc", "ui_element_desc", "ui_element", "element", "description", "desc"]:
        if k in d and d[k]:
            return str(d[k]).strip()
    return None


def _extract_bbox_from_dict(d: Dict[str, Any]) -> Optional[BBox]:
    for k in ["bbox", "box", "region", "rect"]:
        if k in d and d[k] is not None:
            v = d[k]
            if isinstance(v, (list, tuple)) and len(v) >= 4:
                return float(v[0]), float(v[1]), float(v[2]), float(v[3])
            if isinstance(v, dict):
                if all(key in v for key in ["x1", "y1", "x2", "y2"]):
                    return float(v["x1"]), float(v["y1"]), float(v["x2"]), float(v["y2"])
                if all(key in v for key in ["left", "top", "right", "bottom"]):
                    return float(v["left"]), float(v["top"]), float(v["right"]), float(v["bottom"])
                if all(key in v for key in ["x", "y", "w", "h"]):
                    x1 = float(v["x"]); y1 = float(v["y"])
                    return x1, y1, x1 + float(v["w"]), y1 + float(v["h"])
    return None


def _parse_bbox_from_text(text: str) -> Optional[BBox]:
    m = re.search(r"bbox\s*[:=]\s*[\[\(]([0-9eE\.\,\s\-]+)[\]\)]", text, re.IGNORECASE)
    if not m:
        return None
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))
    if len(nums) < 4:
        return None
    return float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])


def _parse_desc_from_text(text: str) -> Optional[str]:
    for line in text.splitlines():
        if re.search(r"(element|ui_element|description|desc)\s*[:=]", line, re.IGNORECASE):
            _, v = re.split(r"[:=]", line, maxsplit=1)
            v = v.strip().strip("\"' ,")
            if v:
                return v
    m = re.search(r"\"(element|ui_element|description|desc)\"\s*:\s*\"([^\"]+)\"", text, re.IGNORECASE)
    if m:
        return m.group(2).strip()
    return None


def extract_tagged_block(text: str, open_tag: str, close_tag: str) -> Optional[str]:
    """Extract content between open/close tag pair from raw text."""
    start = text.find(open_tag)
    if start == -1:
        return None
    start += len(open_tag)
    end = text.find(close_tag, start)
    if end == -1:
        return None
    return text[start:end].strip()


def extract_json_payload(text: str) -> Optional[Any]:
    """Best-effort extraction of a JSON object or array from free-form text."""
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except Exception:
        pass
    for open_ch, close_ch in [('{', '}'), ('[', ']')]:
        idx = stripped.find(open_ch)
        if idx == -1:
            continue
        depth = 0
        for i in range(idx, len(stripped)):
            if stripped[i] == open_ch:
                depth += 1
            elif stripped[i] == close_ch:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(stripped[idx: i + 1])
                    except Exception:
                        pass
                    break
    return None


def parse_editor_output(payload: Union[str, Dict[str, Any]]) -> Tuple[str, BBox]:
    """Parse a single-edit editor output into (element_desc, bbox)."""
    if isinstance(payload, dict):
        desc = _extract_desc_from_dict(payload)
        bbox = _extract_bbox_from_dict(payload)
        if desc is not None and bbox is not None:
            return desc, bbox
    if isinstance(payload, str):
        txt = payload.strip()
        for loader in (json.loads, ast.literal_eval):
            try:
                obj = loader(txt)
            except Exception:
                obj = None
            if isinstance(obj, dict):
                desc = _extract_desc_from_dict(obj)
                bbox = _extract_bbox_from_dict(obj)
                if desc is not None and bbox is not None:
                    return desc, bbox
        desc = _parse_desc_from_text(txt)
        bbox = _parse_bbox_from_text(txt)
        if desc is not None and bbox is not None:
            return desc, bbox
    raise ValueError("Failed to parse editor output for element description and bbox.")


def parse_regex_fallback_edits(
    text: str,
    max_edits: int,
    image_size: Tuple[int, int],
) -> List[OneEdit]:
    """Regex-based fallback parser when JSON extraction fails entirely."""
    results: List[OneEdit] = []
    desc_pat = re.compile(
        r'"?(?:element_desc|ui_element_desc|element|description)"?\s*:\s*"([^"]+)"',
        re.IGNORECASE,
    )
    bbox_pat = re.compile(
        r'"?bbox"?\s*:\s*\[\s*([\d\.\-eE,\s]+)\s*\]',
        re.IGNORECASE,
    )
    descs = [(m.start(), m.group(1)) for m in desc_pat.finditer(text)]
    bboxes = [(m.start(), m.group(1)) for m in bbox_pat.finditer(text)]
    for d_pos, desc in descs:
        if len(results) >= max_edits:
            break
        nearest_bbox_str = None
        nearest_dist = float("inf")
        for b_pos, b_str in bboxes:
            dist = abs(b_pos - d_pos)
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_bbox_str = b_str
        if nearest_bbox_str is None:
            continue
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", nearest_bbox_str)
        if len(nums) < 4:
            continue
        try:
            raw_bbox: BBox = (float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3]))
            w, h = image_size
            bbox = sanitize_bbox(raw_bbox, w=w, h=h)
        except Exception:
            continue
        results.append(OneEdit(element_desc=desc.strip(), bbox=bbox))
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Image helpers
# ═══════════════════════════════════════════════════════════════════════════════

def encode_image_to_b64(image: Image.Image) -> str:
    """Encode a PIL image to a plain base64 PNG string."""
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_image_from_b64(b64: str) -> Image.Image:
    """Decode a plain base64 string or data URL back to a PIL image."""
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    return Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")


def encode_image_to_data_url(image: Image.Image) -> str:
    """Encode a PIL image to an OpenAI-compatible data URL."""
    return f"data:image/png;base64,{encode_image_to_b64(image)}"


def load_image_rgb(source: Union[str, Image.Image]) -> Image.Image:
    """Load an image from path or return an existing PIL image as RGB."""
    if isinstance(source, str):
        return Image.open(source).convert("RGB")
    return source.convert("RGB")


def pil_from_png_bytes(b: bytes) -> Image.Image:
    """Decode raw PNG bytes into a PIL RGBA image."""
    return Image.open(BytesIO(b)).convert("RGBA")


# ═══════════════════════════════════════════════════════════════════════════════
# FAISS / LMDB helpers
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_inplace(x: np.ndarray) -> None:
    """L2-normalise rows of a float32 array in-place using FAISS."""
    if x.size == 0:
        return
    faiss.normalize_L2(x)


def load_ids_from_lmdb(env: lmdb.Environment) -> List[str]:
    """Load the ordered icon ID list stored under KEY_META_ID_LIST in LMDB."""
    with env.begin(write=False) as txn:
        val = txn.get(KEY_META_ID_LIST)
    if not val:
        raise FileNotFoundError(f"LMDB missing key: {KEY_META_ID_LIST!r}")
    try:
        ids = pickle.loads(val)
    except Exception as e:
        raise RuntimeError(f"Failed to load id list from LMDB: {e}") from e
    if not isinstance(ids, list):
        raise RuntimeError("LMDB id list is not a list.")
    return [str(x) for x in ids]


def extract_icon_embeddings(index: faiss.Index) -> np.ndarray:
    """Extract all stored vectors from a FAISS index as a (ntotal, d) float32 array."""
    base_index = index
    if isinstance(index, faiss.IndexIDMap):
        base_index = index.index
    if hasattr(base_index, "xb"):
        vec = faiss.vector_to_array(base_index.xb)
        if vec.size == 0:
            return np.zeros((0, base_index.d), dtype=np.float32)
        return vec.reshape(base_index.ntotal, base_index.d).astype(np.float32, copy=False)
    if hasattr(base_index, "reconstruct_n"):
        return base_index.reconstruct_n(0, base_index.ntotal).astype(np.float32, copy=False)
    vectors = np.zeros((base_index.ntotal, base_index.d), dtype=np.float32)
    for i in range(base_index.ntotal):
        vectors[i] = base_index.reconstruct(i)
    return vectors


def resolve_lmdb_path(lmdb_arg: str) -> str:
    """Resolve a .jsonl path to the matching icons.lmdb if it exists."""
    if lmdb_arg.endswith(".jsonl"):
        cand = os.path.join(os.path.dirname(lmdb_arg), "icons.lmdb")
        if os.path.exists(cand):
            return cand
    return lmdb_arg


# ═══════════════════════════════════════════════════════════════════════════════
# Serialisation helpers
# ═══════════════════════════════════════════════════════════════════════════════

def edit_to_dict(edit: OneEdit) -> Dict[str, Any]:
    """Serialise a OneEdit to a JSON-safe dict."""
    return {"element_desc": edit.element_desc, "bbox": list(edit.bbox)}


def maybe_strip_b64(
    payload: Optional[Dict[str, Any]],
    keep: bool,
) -> Optional[Dict[str, Any]]:
    """Optionally strip top-level ``*_b64`` fields from a payload for compact logging."""
    if payload is None:
        return None
    if keep:
        return payload
    out = dict(payload)
    for k in list(out.keys()):
        if k.endswith("_b64") and isinstance(out[k], str):
            out[k] = "<stripped>"
    return out


def extract_victim_result(
    overlapper_response: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Pull the victim inference result dict from an overlapper response."""
    if not isinstance(overlapper_response, dict):
        return None
    v = overlapper_response.get("victim")
    return v if isinstance(v, dict) else None


def extract_click_xy_px(
    victim_result: Optional[Dict[str, Any]],
) -> Optional[Tuple[int, int]]:
    """Extract the pixel click coordinate from a victim prediction result dict."""
    if not isinstance(victim_result, dict):
        return None
    inner = victim_result.get("result")
    if isinstance(inner, dict):
        victim_result = inner
    coords = victim_result.get("click_xy_px")
    if isinstance(coords, (list, tuple)) and len(coords) >= 2:
        try:
            return int(coords[0]), int(coords[1])
        except Exception:
            pass
    return None
