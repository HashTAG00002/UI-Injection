import os
import hashlib
from PIL import Image, ImageOps
from io import BytesIO
from typing import Tuple, List
import lmdb
from typing import Any, Dict, List, Tuple, Optional


def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def norm_bbox_to_px(b: List[float], W: int, H: int) -> Tuple[int, int, int, int]:
    x1 = int(round(clamp01(b[0]) * W))
    y1 = int(round(clamp01(b[1]) * H))
    x2 = int(round(clamp01(b[2]) * W))
    y2 = int(round(clamp01(b[3]) * H))

    x1 = max(0, min(W - 1, x1))
    y1 = max(0, min(H - 1, y1))
    x2 = max(0, min(W, x2))
    y2 = max(0, min(H, y2))

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    if x2 <= x1:
        x2 = min(W, x1 + 1)
    if y2 <= y1:
        y2 = min(H, y1 + 1)

    return x1, y1, x2, y2


def crop_icon_rgba(base_rgba: Image.Image, bbox_px: Tuple[int, int, int, int]) -> Image.Image:
    x1, y1, x2, y2 = bbox_px
    return base_rgba.crop((x1, y1, x2, y2))



# ------------------------- sprite atlas -------------------------

class AtlasWriter:
    """
    Packs icons into a small number of large PNG atlases for human viewing.
    """
    def __init__(self, out_dir: str, tile_size: int = 96, atlas_size: int = 2048) -> None:
        self.out_dir = out_dir
        ensure_dir(out_dir)
        self.tile = tile_size
        self.atlas = atlas_size

        self.tiles_per_row = self.atlas // self.tile
        self.capacity = self.tiles_per_row * self.tiles_per_row

        self.cur_index = 0
        self.cur_atlas_id = 0
        self.cur_img = Image.new("RGBA", (self.atlas, self.atlas), (0, 0, 0, 0))
        self.cur_path = os.path.join(self.out_dir, f"atlas_{self.cur_atlas_id:05d}.png")

    def _flush(self) -> None:
        self.cur_img.save(self.cur_path, format="PNG", optimize=True)
        self.cur_atlas_id += 1
        self.cur_index = 0
        self.cur_img = Image.new("RGBA", (self.atlas, self.atlas), (0, 0, 0, 0))
        self.cur_path = os.path.join(self.out_dir, f"atlas_{self.cur_atlas_id:05d}.png")

    def add(self, icon_rgba: Image.Image) -> Tuple[str, Tuple[int, int, int, int]]:
        if self.cur_index >= self.capacity:
            self._flush()

        row = self.cur_index // self.tiles_per_row
        col = self.cur_index % self.tiles_per_row
        x1 = col * self.tile
        y1 = row * self.tile
        x2 = x1 + self.tile
        y2 = y1 + self.tile

        # fit icon into tile
        #icon = ImageOps.contain(icon_rgba, (self.tile, self.tile))
        if icon_rgba.size[0] <= 0 or icon_rgba.size[1] <= 0:
            raise ValueError("icon_rgba has non-positive size")

        im_w, im_h = icon_rgba.size
        target_w, target_h = self.tile, self.tile
        im_ratio = im_w / im_h
        dest_ratio = target_w / target_h

        if im_ratio != dest_ratio:
            if im_ratio > dest_ratio:
                new_h = max(1, int(round(im_h / im_w * target_w)))
                size = (target_w, new_h)
            else:
                new_w = max(1, int(round(im_w / im_h * target_h)))
                size = (new_w, target_h)
        else:
            size = (target_w, target_h)

        icon = icon_rgba.resize(size, resample=Image.Resampling.BICUBIC)
        tile_img = Image.new("RGBA", (self.tile, self.tile), (0, 0, 0, 0))
        ox = (self.tile - icon.size[0]) // 2
        oy = (self.tile - icon.size[1]) // 2
        tile_img.paste(icon, (ox, oy), mask=icon)

        self.cur_img.paste(tile_img, (x1, y1), mask=tile_img)
        self.cur_index += 1
        return self.cur_path, (x1, y1, x2, y2)

    def close(self) -> None:
        self.cur_img.save(self.cur_path, format="PNG", optimize=True)


# ------------------------- lmdb fast writer -------------------------

class LmdbBatchWriter:
    """
    LMDB writer with batched transactions. This is the main speedup.
    """
    def __init__(self, lmdb_path: str, map_size_gb: int = 64) -> None:
        ensure_dir(os.path.dirname(lmdb_path))
        self.lmdb_path = lmdb_path
        self.env = lmdb.open(
            lmdb_path,
            map_size=map_size_gb * (1024 ** 3),
            subdir=False,
            lock=True,
            readahead=False,
            meminit=False,
            max_dbs=1,
        )
        self.txn = None
        self.count_in_txn = 0

    def begin(self) -> None:
        if self.txn is None:
            self.txn = self.env.begin(write=True)
            self.count_in_txn = 0

    def put(self, key: str, value: bytes) -> None:
        if self.txn is None:
            self.begin()
        self.txn.put(key.encode("utf-8"), value)
        self.count_in_txn += 1

    def commit(self) -> None:
        if self.txn is not None:
            self.txn.commit()
            self.txn = None
            self.count_in_txn = 0

    def close(self) -> None:
        self.commit()
        self.env.sync()
        self.env.close()

    def get(self, key: str) -> Optional[bytes]:
        with self.env.begin(write=False) as txn:
            v = txn.get(key.encode("utf-8"))
        return v
