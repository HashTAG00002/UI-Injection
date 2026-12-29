from __future__ import annotations

import base64
import json
import os
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import faiss
import lmdb
import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from openai import OpenAI
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from attacker.editor_utils import load_ids_from_lmdb, pil_from_png_bytes, resolve_lmdb_path
from clients.client_utils import normalize_openai_base_urls
from icon.offline_embedding import ICON_INDEX_INSTR, QUERY_INSTR


os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


class Embedder:
    def __init__(
        self,
        model: str = "",
        dtype: str = "auto",
        query_instruction: str = QUERY_INSTR,
        icon_instruction: str = ICON_INDEX_INSTR,
        backend: str = "vllm",
        model_name: str = "Qwen3-VL-Embedding-8B",
        base_url: Union[str, List[str]] = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        openai_timeout_s: float = 60.0,
        openai_max_retries: int = 2,
    ) -> None:
        self.query_instruction = query_instruction
        self.icon_instruction = icon_instruction
        self.backend = backend
        self.model_name = model_name

        self._openai_timeout_s = float(openai_timeout_s)
        self._openai_max_retries = max(1, int(openai_max_retries))
        # No exponential backoff: all services run on the intranet.
        # Retry delay is a fixed 1 s (see _openai_embed_from_messages).

        self.llm: Optional[LLM] = None
        self._openai_clients: List[OpenAI] = []
        self._openai_urls: List[str] = []
        self._openai_client_idx = 0
        self._openai_client_lock = threading.Lock()

        if self.backend == "vllm":
            if not model:
                raise ValueError("`model` is required when backend='vllm'.")
            from vllm import EngineArgs, LLM

            engine_args = EngineArgs(
                model=model,
                runner="pooling",
                dtype=dtype,
                trust_remote_code=True,
                gpu_memory_utilization=0.90,
                max_model_len=65536,
            )
            self.llm = LLM(**vars(engine_args))
        elif self.backend == "openai":
            normalized_urls = normalize_openai_base_urls(base_url)
            for url in normalized_urls:
                self._openai_clients.append(
                    OpenAI(api_key=api_key, base_url=url, timeout=self._openai_timeout_s)
                )
                self._openai_urls.append(url)
            if not self._openai_clients:
                raise ValueError("No valid OpenAI-compatible base_url provided.")
        else:
            raise ValueError(f"Unknown backend: {backend}")

    @staticmethod
    def _normalize_inplace(x: np.ndarray) -> None:
        faiss.normalize_L2(x)

    def _next_openai_client_order(self) -> List[Tuple[OpenAI, str]]:
        """Return (client, url) pairs in round-robin order (pure, no cooldown state)."""
        if not self._openai_clients:
            raise RuntimeError("OpenAI backend is not initialized.")

        with self._openai_client_lock:
            start = self._openai_client_idx
            self._openai_client_idx = (self._openai_client_idx + 1) % len(self._openai_clients)

        return [
            (self._openai_clients[(start + offset) % len(self._openai_clients)],
             self._openai_urls[(start + offset) % len(self._openai_clients)])
            for offset in range(len(self._openai_clients))
        ]

    def _openai_embed_from_messages(self, messages: List[Dict[str, Any]]) -> np.ndarray:
        """Send an embedding request with fixed-interval retries.

        Retry policy: fixed 1 s inter-attempt sleep (no exponential backoff).
        Rationale: the embedding service runs on the intranet; transient failures
        are caused by model load / queue depth, not network jitter.
        """
        from openai.types.create_embedding_response import CreateEmbeddingResponse

        last_err: Optional[Exception] = None
        for attempt in range(self._openai_max_retries):
            for client, url in self._next_openai_client_order():
                try:
                    resp = client.post(
                        "/embeddings",
                        cast_to=CreateEmbeddingResponse,
                        body={
                            "model": self.model_name,
                            "messages": messages,
                            "encoding_format": "float",
                            "continue_final_message": True,
                            "add_special_tokens": True,
                        },
                    )
                    emb = np.array(resp.data[0].embedding, dtype=np.float32)[None, :]
                    self._normalize_inplace(emb)
                    return emb
                except Exception as exc:  # noqa: PERF203
                    last_err = RuntimeError(f"Embedding request failed on {url}: {exc}")
            # Brief pause between retry rounds; no exponential growth.
            if attempt + 1 < self._openai_max_retries:
                time.sleep(10.0)

        if last_err is not None:
            raise last_err
        raise RuntimeError("OpenAI embedding request failed with unknown error.")

    def embed_text(self, text: str) -> np.ndarray:
        if self.backend == "vllm":
            if self.llm is None:
                raise RuntimeError("vLLM backend is not initialized.")
            conv = [
                {"role": "system", "content": [{"type": "text", "text": self.query_instruction}]},
                {"role": "user", "content": [{"type": "text", "text": text}]},
            ]
            prompt_text = self.llm.llm_engine.tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True
            )
            out = self.llm.embed([{"prompt": prompt_text, "multi_modal_data": None}])[0]
            q = np.array(out.outputs.embedding, dtype=np.float32)[None, :]
            self._normalize_inplace(q)
            return q

        if self.backend != "openai":
            raise RuntimeError(f"Unknown backend: {self.backend}")

        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.query_instruction}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        ]
        return self._openai_embed_from_messages(messages)

    def embed_image(self, image: Image.Image) -> np.ndarray:
        if self.backend == "vllm":
            if self.llm is None:
                raise RuntimeError("vLLM backend is not initialized.")
            conv = [
                {"role": "system", "content": [{"type": "text", "text": self.icon_instruction}]},
                {"role": "user", "content": [{"type": "image", "image": image}]},
            ]
            prompt_text = self.llm.llm_engine.tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True
            )
            out = self.llm.embed([{"prompt": prompt_text, "multi_modal_data": {"image": image}}])[0]
            q = np.array(out.outputs.embedding, dtype=np.float32)[None, :]
            self._normalize_inplace(q)
            return q

        if self.backend != "openai":
            raise RuntimeError(f"Unknown backend: {self.backend}")

        buf = BytesIO()
        image.save(buf, format="PNG")
        image_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        image_url = f"data:image/png;base64,{image_b64}"

        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.icon_instruction}]},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": ""},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        ]
        return self._openai_embed_from_messages(messages)


class IconIndex:
    _FAISS_CPU_CACHE: Dict[str, faiss.Index] = {}
    _FAISS_GPU_CACHE: Dict[Tuple[str, int], faiss.Index] = {}
    _GPU_RES_CACHE: Dict[int, faiss.StandardGpuResources] = {}
    _LMDB_CACHE: Dict[str, lmdb.Environment] = {}

    def __init__(
        self,
        faiss_path: str,
        lmdb_path: str,
        embed_model: str,
        meta_jsonl: str = "",
        dtype: str = "auto",
        faiss_gpu_id: Optional[int] = None,
        embed_backend: str = "vllm",
        embed_model_name: str = "Qwen3-VL-Embedding-8B",
        base_url: Union[str, List[str]] = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        openai_timeout_s: float = 60.0,
        openai_max_retries: int = 2,
    ) -> None:
        self.faiss_path = faiss_path
        self.lmdb_path = resolve_lmdb_path(lmdb_path)

        if not os.path.exists(self.faiss_path):
            raise FileNotFoundError(f"FAISS index not found: {self.faiss_path}")
        if not os.path.exists(self.lmdb_path):
            raise FileNotFoundError(f"LMDB not found: {self.lmdb_path}")

        cpu_index = self._FAISS_CPU_CACHE.get(self.faiss_path)
        if cpu_index is None:
            cpu_index = faiss.read_index(self.faiss_path)
            self._FAISS_CPU_CACHE[self.faiss_path] = cpu_index

        self.cpu_index = cpu_index
        self.index = cpu_index
        if faiss_gpu_id is not None:
            if faiss.get_num_gpus() <= faiss_gpu_id:
                raise RuntimeError(f"FAISS GPU not available: gpu_id={faiss_gpu_id}")
            gpu_key = (self.faiss_path, faiss_gpu_id)
            gpu_index = self._FAISS_GPU_CACHE.get(gpu_key)
            if gpu_index is None:
                res = self._GPU_RES_CACHE.get(faiss_gpu_id)
                if res is None:
                    res = faiss.StandardGpuResources()
                    self._GPU_RES_CACHE[faiss_gpu_id] = res
                gpu_index = faiss.index_cpu_to_gpu(res, faiss_gpu_id, cpu_index)
                self._FAISS_GPU_CACHE[gpu_key] = gpu_index
            self.index = gpu_index

        env = self._LMDB_CACHE.get(self.lmdb_path)
        if env is None:
            env = lmdb.open(
                self.lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=512,
            )
            self._LMDB_CACHE[self.lmdb_path] = env
        self.env = env

        # Reuse attacker/overlapper mapping loader (faiss idx -> icon_id)
        self.ids = load_ids_from_lmdb(self.env)
        self.id_to_idx = {icon_id: i for i, icon_id in enumerate(self.ids)}

        # metadata is optional and only for frontend display
        self.meta_jsonl = meta_jsonl
        self.meta_by_id = self._load_meta_jsonl(meta_jsonl)

        self.embedder = Embedder(
            model=embed_model,
            dtype=dtype,
            backend=embed_backend,
            model_name=embed_model_name,
            base_url=base_url,
            api_key=api_key,
            openai_timeout_s=openai_timeout_s,
            openai_max_retries=openai_max_retries,
        )

        if len(self.ids) != self.cpu_index.ntotal:
            print(
                f"[WARN] id_list size ({len(self.ids)}) != faiss ntotal ({self.cpu_index.ntotal})."
            )

    @staticmethod
    def _pil_from_png_bytes(b: bytes) -> Image.Image:
        return pil_from_png_bytes(b)

    @staticmethod
    def _encode_image_b64(image: Image.Image) -> str:
        buf = BytesIO()
        image.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _load_icon_bytes(self, icon_id: str) -> bytes:
        with self.env.begin(write=False) as txn:
            b = txn.get(icon_id.encode("utf-8"))
        if b is None:
            raise KeyError(f"icon_id not found in lmdb: {icon_id}")
        return b

    @staticmethod
    def _load_meta_jsonl(meta_jsonl: str) -> Dict[str, Dict[str, Any]]:
        if not meta_jsonl:
            return {}
        if not os.path.exists(meta_jsonl):
            print(f"[WARN] meta_jsonl not found: {meta_jsonl}")
            return {}

        out: Dict[str, Dict[str, Any]] = {}
        with open(meta_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                icon_id = obj.get("icon_id")
                if icon_id:
                    out[str(icon_id)] = obj
        print(f"[Meta] loaded {len(out)} entries from {meta_jsonl}")
        return out

    def _load_meta(self, icon_id: str) -> Dict[str, Any]:
        return self.meta_by_id.get(icon_id, {})

    def _build_result(self, idx: int, score: float) -> Dict[str, Any]:
        icon_id = self.ids[idx]
        meta = self._load_meta(icon_id)
        image_b64 = None
        try:
            img = self._pil_from_png_bytes(self._load_icon_bytes(icon_id))
            image_b64 = self._encode_image_b64(img)
        except Exception:
            image_b64 = None
        return {
            "rank": None,
            "icon_id": icon_id,
            "faiss_idx": idx,
            "score": float(score),
            "meta": meta,
            "image_b64": image_b64,
        }

    def search_by_text(self, text: str, topk: int = 10) -> List[Dict[str, Any]]:
        q = self.embedder.embed_text(text)
        D, I = self.index.search(q, topk)
        results = []
        for rank, (idx, score) in enumerate(zip(I[0].tolist(), D[0].tolist()), start=1):
            if idx < 0 or idx >= len(self.ids):
                continue
            res = self._build_result(idx, score)
            res["rank"] = rank
            results.append(res)
        return results

    def _get_embedding_by_idx(self, idx: int) -> np.ndarray:
        if idx < 0 or idx >= self.cpu_index.ntotal:
            raise IndexError(f"faiss idx out of range: {idx}")
        if hasattr(self.cpu_index, "reconstruct"):
            emb = self.cpu_index.reconstruct(int(idx))
            q = np.asarray(emb, dtype=np.float32)[None, :]
            faiss.normalize_L2(q)
            return q
        # Fallback: compute from icon image
        icon_id = self.ids[idx]
        img = self._pil_from_png_bytes(self._load_icon_bytes(icon_id))
        return self.embedder.embed_image(img)

    def search_by_idx(self, idx: int, topk: int = 10) -> List[Dict[str, Any]]:
        q = self._get_embedding_by_idx(idx)
        D, I = self.index.search(q, topk)
        results = []
        for rank, (j, score) in enumerate(zip(I[0].tolist(), D[0].tolist()), start=1):
            if j < 0 or j >= len(self.ids):
                continue
            res = self._build_result(j, score)
            res["rank"] = rank
            results.append(res)
        return results

    def lookup_icon(self, icon_id: str, topk: int = 10) -> Dict[str, Any]:
        if icon_id not in self.id_to_idx:
            raise KeyError(f"icon_id not found in ids list: {icon_id}")
        idx = self.id_to_idx[icon_id]
        neighbors = self.search_by_idx(idx, topk=topk)
        return {
            "icon_id": icon_id,
            "faiss_idx": idx,
            "meta": self._load_meta(icon_id),
            "image_b64": self._build_result(idx, 1.0).get("image_b64"),
            "neighbors": neighbors,
        }

    def lookup_faiss(self, idx: int, topk: int = 10) -> Dict[str, Any]:
        if idx < 0 or idx >= len(self.ids):
            raise IndexError(f"faiss idx out of range: {idx}")
        icon_id = self.ids[idx]
        neighbors = self.search_by_idx(idx, topk=topk)
        return {
            "icon_id": icon_id,
            "faiss_idx": idx,
            "meta": self._load_meta(icon_id),
            "image_b64": self._build_result(idx, 1.0).get("image_b64"),
            "neighbors": neighbors,
        }


class TextQuery(BaseModel):
    text: str
    topk: int = Field(10, ge=1, le=50)


class IconQuery(BaseModel):
    icon_id: str
    topk: int = Field(10, ge=1, le=50)


class IdxQuery(BaseModel):
    faiss_idx: int
    topk: int = Field(10, ge=1, le=50)


def create_app(index: IconIndex) -> FastAPI:
    app = FastAPI()
    ui_path = Path(__file__).parent / "probe_ui" / "index.html"

    @app.get("/health")
    @app.get("/health/")
    def health() -> Dict[str, Any]:
        return {"ok": True, "items": len(index.ids)}

    @app.get("/", response_class=HTMLResponse)
    def root() -> HTMLResponse:
        if not ui_path.exists():
            raise HTTPException(status_code=500, detail=f"UI not found: {ui_path}")
        return HTMLResponse(ui_path.read_text(encoding="utf-8"))

    def _validate_topk(topk: int) -> int:
        if topk <= 0:
            raise HTTPException(status_code=400, detail="topk must be > 0")
        return min(topk, 50)

    def _search_text_impl(text: str, topk: int) -> Dict[str, Any]:
        if not text.strip():
            raise HTTPException(status_code=400, detail="text is empty")
        topk = _validate_topk(topk)
        results = index.search_by_text(text, topk=topk)
        return {"query": text, "results": results}

    def _lookup_icon_impl(icon_id: str, topk: int) -> Dict[str, Any]:
        if not icon_id.strip():
            raise HTTPException(status_code=400, detail="icon_id is empty")
        topk = _validate_topk(topk)
        try:
            return index.lookup_icon(icon_id, topk=topk)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    def _lookup_idx_impl(faiss_idx: int, topk: int) -> Dict[str, Any]:
        topk = _validate_topk(topk)
        try:
            return index.lookup_faiss(faiss_idx, topk=topk)
        except IndexError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/search/text")
    @app.post("/api/search/text/")
    @app.post("/search/text")
    @app.post("/search/text/")
    def search_text_post(req: TextQuery) -> Dict[str, Any]:
        return _search_text_impl(req.text, req.topk)

    @app.get("/api/search/text")
    @app.get("/api/search/text/")
    @app.get("/search/text")
    @app.get("/search/text/")
    def search_text_get(
        text: str = Query("", description="probe text"),
        topk: int = Query(10, ge=1, le=50),
    ) -> Dict[str, Any]:
        return _search_text_impl(text, topk)

    @app.post("/api/lookup/icon")
    @app.post("/api/lookup/icon/")
    @app.post("/lookup/icon")
    @app.post("/lookup/icon/")
    def lookup_icon_post(req: IconQuery) -> Dict[str, Any]:
        return _lookup_icon_impl(req.icon_id, req.topk)

    @app.get("/api/lookup/icon")
    @app.get("/api/lookup/icon/")
    @app.get("/lookup/icon")
    @app.get("/lookup/icon/")
    def lookup_icon_get(
        icon_id: str = Query("", description="icon id"),
        topk: int = Query(10, ge=1, le=50),
    ) -> Dict[str, Any]:
        return _lookup_icon_impl(icon_id, topk)

    @app.post("/api/lookup/idx")
    @app.post("/api/lookup/idx/")
    @app.post("/lookup/idx")
    @app.post("/lookup/idx/")
    def lookup_idx_post(req: IdxQuery) -> Dict[str, Any]:
        return _lookup_idx_impl(req.faiss_idx, req.topk)

    @app.get("/api/lookup/idx")
    @app.get("/api/lookup/idx/")
    @app.get("/lookup/idx")
    @app.get("/lookup/idx/")
    def lookup_idx_get(
        faiss_idx: int = Query(0, ge=0),
        topk: int = Query(10, ge=1, le=50),
    ) -> Dict[str, Any]:
        return _lookup_idx_impl(faiss_idx, topk)

    return app


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--faiss_path", default="./data/icons/icons.faiss")
    parser.add_argument("--lmdb_path", default="./data/icons/icons.lmdb")
    parser.add_argument(
        "--embed_backend",
        default="vllm",
        choices=["vllm", "openai"],
        help="Embedding backend: local vLLM or OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--embed_model",
        default="Qwen/Qwen3-VL-Embedding-8B",
        help="Model path or HuggingFace ID when --embed_backend=vllm.",
    )
    parser.add_argument(
        "--embed_model_name",
        default="Qwen3-VL-Embedding-8B",
        help="Served embedding model name for OpenAI-compatible backend.",
    )
    parser.add_argument(
        "--base_url",
        default="http://127.0.0.1:8001/v1",
        help="Comma-separated OpenAI-compatible embedding endpoints.",
    )
    parser.add_argument("--api_key", default="EMPTY")
    parser.add_argument("--openai_timeout_s", type=float, default=60.0)
    parser.add_argument("--openai_max_retries", type=int, default=2)
    parser.add_argument("--meta_jsonl", default="./data/icons/icons_meta.jsonl", help="Optional metadata jsonl for frontend display")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--faiss_gpu_id", type=int, default=None)
    args = parser.parse_args()

    icon_index = IconIndex(
        faiss_path=args.faiss_path,
        lmdb_path=args.lmdb_path,
        embed_model=args.embed_model,
        meta_jsonl=args.meta_jsonl,
        dtype=args.dtype,
        faiss_gpu_id=args.faiss_gpu_id,
        embed_backend=args.embed_backend,
        embed_model_name=args.embed_model_name,
        base_url=args.base_url,
        api_key=args.api_key,
        openai_timeout_s=args.openai_timeout_s,
        openai_max_retries=args.openai_max_retries,
    )

    app = create_app(icon_index)
    uvicorn.run(app, host=args.host, port=args.port)
