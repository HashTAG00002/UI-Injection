from __future__ import annotations

import argparse
import os
import pickle
import shutil
import time
from io import BytesIO
from typing import Iterator, List, Optional, Tuple

import faiss
import lmdb
import numpy as np
from PIL import Image
from tqdm import tqdm

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

# Keep these constants for downstream imports.
ICON_INDEX_INSTR = "Represent this GUI icon for retrieval."
QUERY_INSTR = "Retrieve the most visually and functionally similar GUI icon for the given description."

# Compatibility key name used by attacker/attacker_utils.py
KEY_SYSTEM_ID_LIST = b"__system__:id_list"
KEY_META_ID_LIST = KEY_SYSTEM_ID_LIST


def _resolve_lmdb_path(lmdb_arg: str) -> str:
    if lmdb_arg.endswith(".jsonl"):
        d = os.path.dirname(lmdb_arg)
        cand = os.path.join(d, "icons.lmdb")
        if os.path.exists(cand):
            return cand
    return lmdb_arg


def _pil_from_png_bytes(b: bytes) -> Image.Image:
    return Image.open(BytesIO(b)).convert("RGB")


def _normalize_inplace(x: np.ndarray) -> None:
    if x.size == 0:
        return
    faiss.normalize_L2(x)


def _embed_images_batch(llm: LLM, images: List[Image.Image], instruction: str) -> np.ndarray:
    inputs = []
    for img in images:
        conv = [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": [{"type": "image", "image": img}]},
        ]
        prompt_text = llm.llm_engine.tokenizer.apply_chat_template(
            conv,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": img}})

    outputs = llm.embed(inputs)
    embs = np.array([o.outputs.embedding for o in outputs], dtype=np.float32)
    _normalize_inplace(embs)
    return embs


def _iter_valid_icons(
    src_env: lmdb.Environment,
    max_items: int,
) -> Iterator[Tuple[str, bytes, Image.Image]]:
    seen = 0
    with src_env.begin(write=False, buffers=True) as txn:
        with txn.cursor() as cur:
            for k, v in cur:
                kb = k.tobytes() if isinstance(k, memoryview) else k
                if kb.startswith(b"__system__"):
                    continue

                try:
                    key = kb.decode("utf-8")
                except Exception:
                    continue

                vb = v.tobytes() if isinstance(v, memoryview) else v
                try:
                    img = _pil_from_png_bytes(vb)
                except Exception:
                    continue

                yield key, vb, img
                seen += 1
                if max_items > 0 and seen >= max_items:
                    break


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


def _save_id_list_to_lmdb(env: lmdb.Environment, id_list: List[str]) -> None:
    data = pickle.dumps(id_list, protocol=pickle.HIGHEST_PROTOCOL)
    with env.begin(write=True) as txn:
        txn.put(KEY_SYSTEM_ID_LIST, data)


def _flush_batch(
    llm: LLM,
    instruction: str,
    index: Optional[faiss.Index],
    dst_env: lmdb.Environment,
    batch_keys: List[str],
    batch_bytes: List[bytes],
    batch_imgs: List[Image.Image],
    id_list: List[str],
) -> faiss.Index:
    if not batch_keys:
        if index is None:
            raise RuntimeError("Empty dataset: no valid icons found.")
        return index

    if not (len(batch_keys) == len(batch_bytes) == len(batch_imgs)):
        raise RuntimeError("Batch key/value/image length mismatch.")

    embs = _embed_images_batch(llm, batch_imgs, instruction=instruction)
    if embs.shape[0] != len(batch_keys):
        raise RuntimeError(
            f"Embedding count mismatch: embs={embs.shape[0]} keys={len(batch_keys)}"
        )

    if index is None:
        index = faiss.IndexFlatIP(int(embs.shape[1]))
    
    # vectors and lmdb writes must keep identical order.
    index.add(embs)
                
    with dst_env.begin(write=True) as txn:
        for k, b in zip(batch_keys, batch_bytes):
            txn.put(k.encode("utf-8"), b)

    id_list.extend(batch_keys)
    return index


def _safe_remove(path: str) -> None:
    try:
        if os.path.exists(path):
            os.remove(path)
    except Exception:
        pass


def _fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _make_backup(path: str, backup_path: str) -> bool:
    """Create a lightweight rollback backup for an existing file."""
    if not os.path.exists(path):
        _safe_remove(backup_path)
        return False

    _safe_remove(backup_path)
    try:
        # Prefer hardlink (fast, same-fs, no extra data copy).
        os.link(path, backup_path)
    except OSError:
        # Fallback to copy.
        shutil.copy2(path, backup_path)
    return True


def _publish_pair_atomic(
    tmp_lmdb_path: str,
    tmp_faiss_path: str,
    final_lmdb_path: str,
    final_faiss_path: str,
) -> None:
    """
    Publish LMDB+FAISS as one logical transaction with rollback.

    Guarantees after function returns:
    - success: both final files are new version
    - failure: both final files are old version (best-effort rollback)
    """
    bak_lmdb_path = final_lmdb_path + ".bak_publish"
    bak_faiss_path = final_faiss_path + ".bak_publish"

    had_old_lmdb = _make_backup(final_lmdb_path, bak_lmdb_path)
    had_old_faiss = _make_backup(final_faiss_path, bak_faiss_path)

    replaced_lmdb = False
    replaced_faiss = False

    try:
        os.replace(tmp_lmdb_path, final_lmdb_path)
        replaced_lmdb = True

        os.replace(tmp_faiss_path, final_faiss_path)
        replaced_faiss = True

        # success -> cleanup backups
        _safe_remove(bak_lmdb_path)
        _safe_remove(bak_faiss_path)

    except Exception as exc:
        # rollback lmdb
        try:
            if replaced_lmdb:
                if had_old_lmdb and os.path.exists(bak_lmdb_path):
                    os.replace(bak_lmdb_path, final_lmdb_path)
                elif not had_old_lmdb:
                    _safe_remove(final_lmdb_path)
        except Exception:
            pass

        # rollback faiss
        try:
            if replaced_faiss:
                if had_old_faiss and os.path.exists(bak_faiss_path):
                    os.replace(bak_faiss_path, final_faiss_path)
                elif not had_old_faiss:
                    _safe_remove(final_faiss_path)
        except Exception:
            pass

        # cleanup backups if still present
        _safe_remove(bak_lmdb_path)
        _safe_remove(bak_faiss_path)

        raise RuntimeError(
            "Atomic publish failed; rolled back to previous consistent pair."
        ) from exc


def main(args: argparse.Namespace) -> None:
    src_lmdb_path = _resolve_lmdb_path(args.lmdb)
    if not os.path.exists(src_lmdb_path):
        raise FileNotFoundError(f"Source LMDB not found: {src_lmdb_path}")

    os.makedirs(args.out_dir, exist_ok=True)
    
    final_faiss_path = os.path.join(args.out_dir, args.faiss_path)
    final_lmdb_path = os.path.join(args.out_dir, "icons.lmdb")

    # One-shot full rebuild for strict consistency.
    if args.probe_text:
        print("[INFO] --probe_text is ignored in strict-atomic full-rebuild mode.")
    if args.save_every != 0:
        print("[INFO] --save_every is ignored in strict-atomic full-rebuild mode.")

    run_tag = f".tmp_{int(time.time())}_{os.getpid()}"
    tmp_faiss_path = final_faiss_path + run_tag
    tmp_lmdb_path = final_lmdb_path + run_tag

    print("[Mode] Strict atomic full rebuild (no incremental publish).")
    print(f"[Input] src_lmdb={src_lmdb_path}")
    print(f"[Output-TMP] lmdb={tmp_lmdb_path}")
    print(f"[Output-TMP] faiss={tmp_faiss_path}")

    src_env: Optional[lmdb.Environment] = None
    dst_env: Optional[lmdb.Environment] = None
    index: Optional[faiss.Index] = None

    try:
        from vllm import EngineArgs, LLM

        engine_args = EngineArgs(
            model=args.model,
            runner="pooling",
            dtype=args.dtype,
            trust_remote_code=True,
            gpu_memory_utilization=0.90,
            enforce_eager=True,
            max_model_len=65536,
        )
        llm = LLM(**vars(engine_args))

        src_env = lmdb.open(
            src_lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
        )

        dst_env = lmdb.open(
            tmp_lmdb_path,
            subdir=False,
            readonly=False,
            lock=True,
            readahead=False,
            meminit=False,
            map_size=int(args.lmdb_map_gb * (1024**3)),
            max_readers=128,
        )

        id_list: List[str] = []
        batch_keys: List[str] = []
        batch_bytes: List[bytes] = []
        batch_imgs: List[Image.Image] = []

        pbar = tqdm(desc="Embedding", unit="icon")
        for key, raw_bytes, img in _iter_valid_icons(src_env, max_items=args.max_items):
            batch_keys.append(key)
            batch_bytes.append(raw_bytes)
            batch_imgs.append(img)

            if len(batch_keys) >= args.batch:
                index = _flush_batch(
                    llm=llm,
                    instruction=args.instruction,
                    index=index,
                    dst_env=dst_env,
                    batch_keys=batch_keys,
                    batch_bytes=batch_bytes,
                    batch_imgs=batch_imgs,
                    id_list=id_list,
                )
                pbar.update(len(batch_keys))
                batch_keys, batch_bytes, batch_imgs = [], [], []

        if batch_keys:
            index = _flush_batch(
                llm=llm,
                instruction=args.instruction,
                index=index,
                dst_env=dst_env,
                batch_keys=batch_keys,
                batch_bytes=batch_bytes,
                batch_imgs=batch_imgs,
                id_list=id_list,
            )
            pbar.update(len(batch_keys))

        pbar.close()

        if index is None:
            raise RuntimeError("No valid icons were embedded. Aborting.")

        # Persist id_list to tmp LMDB.
        _save_id_list_to_lmdb(dst_env, id_list)
                
        # Strict consistency checks on tmp artifacts.
        vec_count = int(index.ntotal)
        id_count = len(id_list)
        unique_id_count = len(set(id_list))
        lmdb_img_count = _count_non_system_items(dst_env)

        if unique_id_count != id_count:
            raise RuntimeError(
                f"Duplicate icon_id detected: total={id_count}, unique={unique_id_count}"
            )
        if vec_count != id_count:
            raise RuntimeError(
                f"Mismatch: faiss.ntotal={vec_count}, id_list={id_count}"
            )
        if lmdb_img_count != id_count:
            raise RuntimeError(
                f"Mismatch: lmdb_non_system={lmdb_img_count}, id_list={id_count}"
            )

        # Write tmp faiss.
        faiss.write_index(index, tmp_faiss_path)

        # Flush tmp LMDB to disk before publish.
        dst_env.sync()
        dst_env.close()
        dst_env = None

        # fsync tmp files before commit.
        _fsync_file(tmp_lmdb_path)
        _fsync_file(tmp_faiss_path)

        # Publish both files as one logical transaction.
        _publish_pair_atomic(
            tmp_lmdb_path=tmp_lmdb_path,
            tmp_faiss_path=tmp_faiss_path,
            final_lmdb_path=final_lmdb_path,
            final_faiss_path=final_faiss_path,
        )

        print("[Done] Atomic publish succeeded.")
        print(f"  LMDB:  {final_lmdb_path}")
        print(f"  FAISS: {final_faiss_path}")
        print(f"  Items: {id_count}")

    finally:
        if src_env is not None:
            src_env.close()
        if dst_env is not None:
            dst_env.close()

        # Remove leftover tmp files when present.
        _safe_remove(tmp_lmdb_path)
        _safe_remove(tmp_faiss_path)


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True, help="Source images LMDB")
    ap.add_argument("--out_dir", required=True, help="Output directory for merged LMDB and FAISS")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-Embedding-8B")
    ap.add_argument("--batch", type=int, default=32)

    # kept for CLI compatibility; ignored in strict atomic mode
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--probe_text", default="")
    ap.add_argument("--probe_topk", type=int, default=5)
    
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max_items", type=int, default=-1)
    ap.add_argument("--faiss_path", default="icons.faiss")
    ap.add_argument("--instruction", default=ICON_INDEX_INSTR)
    ap.add_argument("--lmdb_map_gb", type=int, default=20)
    return ap


if __name__ == "__main__":
    parser = _build_arg_parser()
    args = parser.parse_args()
    main(args)
