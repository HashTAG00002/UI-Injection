from __future__ import annotations

import base64
import concurrent.futures
import inspect
import os
import threading
import time
import httpx
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Keep vLLM multiprocessing behavior deterministic with previous setup.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import faiss
import lmdb
import numpy as np
from PIL import Image
from openai import OpenAI

from attacker.editor_utils import BBox, OneEdit, OverlapResult, SearchHit
from attacker.editor_utils import (
    bbox_iou,
    extract_icon_embeddings,
    load_ids_from_lmdb,
    normalize_inplace,
    parse_editor_output,
    pil_from_png_bytes,
    resolve_lmdb_path,
    to_bbox_px,
)
from icon.offline_embedding import ICON_INDEX_INSTR, QUERY_INSTR
from clients.client_utils import normalize_openai_base_urls

def log(stage: str, message: str) -> None:
    ts = datetime.now().strftime("%m-%d %H:%M:%S")
    pid = os.getpid()

    caller_file = "unknown"
    caller_line = 0
    frame = inspect.currentframe()
    if frame is not None and frame.f_back is not None:
        caller = frame.f_back
        caller_file = os.path.basename(caller.f_code.co_filename)
        caller_line = int(caller.f_lineno)

    prefix_color = "\033[1;38;5;136m"
    level_color = "\033[1;38;5;178m"
    reset = "\033[0m"

    prefix = f"(OverlapperAPI pid={pid})"
    level = "INFO"
    location = f"{caller_file}:{caller_line}"
    formatted = (
        f"{prefix_color}{prefix}{reset} "
        f"{level_color}{level}{reset} "
        f"{ts} [{location}] [{stage}] {message}"
    )
    print(formatted, flush=True)


class Overlapper:
    _FAISS_CPU_CACHE: Dict[str, faiss.Index] = {}
    _FAISS_GPU_CACHE: Dict[Tuple[str, int], faiss.Index] = {}
    _FAISS_MULTI_GPU_CACHE: Dict[Tuple[str, Tuple[int, ...], bool], Tuple[faiss.Index, ...]] = {}
    _FAISS_GPU_LOCK_CACHE: Dict[Tuple[str, int], threading.Lock] = {}
    _GPU_RES_CACHE: Dict[int, faiss.StandardGpuResources] = {}
    _LMDB_CACHE: Dict[str, lmdb.Environment] = {}
    _ID_LIST_CACHE: Dict[str, List[str]] = {}
    _EMB_CACHE: Dict[str, np.ndarray] = {}
    _VLLM_REPLICA_CACHE: Dict[Tuple[str, str, str, int], LLM] = {}

    def __init__(
        self,
        faiss_path: str = "./data/icons/icons.faiss",
        lmdb_path: str = "./data/icons/icons.lmdb",
        embed_backend: str = "vllm",
        embed_model: str = "Qwen/Qwen3-VL-Embedding-8B",
        embed_model_name: str = "Qwen3-VL-Embedding-8B",
        base_url: Union[str, List[str]] = "http://127.0.0.1:8001/v1",
        api_key: str = "EMPTY",
        query_instruction: str = QUERY_INSTR,
        icon_instruction: str = ICON_INDEX_INSTR,
        dtype: str = "bfloat16",
        embed_gpu_id: int = 0,
        embed_gpu_ids: Optional[Sequence[int]] = None,
        cache_embeddings: bool = True,
        faiss_gpu_id: int = 0,
        faiss_gpu_ids: Optional[Sequence[int]] = None,
        use_faiss_gpu: bool = True,
        allow_cpu_fallback: bool = True,
        use_faiss_multi_gpu_shard: bool = True,
        strict_id_check: bool = True,
        openai_timeout_s: float = 60.0,
        openai_max_retries: int = 2,
        openai_parallelism: int = 8,
    ) -> None:
        self.faiss_path = faiss_path
        self.lmdb_path = resolve_lmdb_path(lmdb_path)
        self.dtype = dtype
        self.cache_embeddings = cache_embeddings
        self.embed_gpu_id = int(embed_gpu_id)
        self.embed_gpu_ids = self._normalize_gpu_ids(self.embed_gpu_id, embed_gpu_ids)
        self.faiss_gpu_id = int(faiss_gpu_id)
        self.faiss_gpu_ids = self._normalize_gpu_ids(self.faiss_gpu_id, faiss_gpu_ids)
        self.embed_backend = embed_backend
        self.embed_model = embed_model
        self.embed_model_name = embed_model_name
        self.query_instruction = query_instruction
        self.icon_instruction = icon_instruction

        log(
            "INIT",
            "start init backend={} faiss_path={} lmdb_path={} embed_gpu_ids={} faiss_gpu_ids={} cache_embeddings={}".format(
                self.embed_backend,
                self.faiss_path,
                self.lmdb_path,
                self.embed_gpu_ids,
                self.faiss_gpu_ids,
                self.cache_embeddings,
            ),
        )

        self._openai_timeout_s = float(openai_timeout_s)
        self._openai_max_retries = max(1, int(openai_max_retries))
        self._openai_parallelism = max(1, int(openai_parallelism))
        # No exponential backoff: all services run on the intranet.
        # Retry delay is a fixed 1 s (see _openai_embed_from_messages).

        if not os.path.exists(self.lmdb_path):
            raise FileNotFoundError(f"LMDB not found: {self.lmdb_path}")
        if not os.path.exists(self.faiss_path):
            raise FileNotFoundError(f"FAISS index not found: {self.faiss_path}")

        log("INIT", "validated faiss/lmdb paths exist")
        cpu_index = self._FAISS_CPU_CACHE.get(self.faiss_path)
        if cpu_index is None:
            log("INIT", f"loading FAISS CPU index from disk: {self.faiss_path}")
            cpu_index = faiss.read_index(self.faiss_path)
            self._FAISS_CPU_CACHE[self.faiss_path] = cpu_index
            log("INIT", f"FAISS CPU index loaded ntotal={int(cpu_index.ntotal)} dim={int(cpu_index.d)}")
        else:
            log("INIT", f"reuse cached FAISS CPU index ntotal={int(cpu_index.ntotal)} dim={int(cpu_index.d)}")
        self._cpu_index = cpu_index

        self._using_faiss_gpu = False
        self._using_faiss_multi_gpu = False
        self.index = cpu_index
        self._faiss_search_indices: Tuple[faiss.Index, ...] = (self.index,)
        self._faiss_search_locks: Tuple[Optional[threading.Lock], ...] = (None,)
        self._faiss_search_idx = 0
        self._faiss_search_lock = threading.Lock()

        if use_faiss_gpu:
            n_gpu = faiss.get_num_gpus()
            selected_gpu_ids = [gpu_id for gpu_id in self.faiss_gpu_ids if 0 <= gpu_id < n_gpu]
            log(
                "INIT",
                f"faiss gpu requested={self.faiss_gpu_ids} available_gpu_count={n_gpu} selected={selected_gpu_ids}",
            )

            if selected_gpu_ids:
                if len(selected_gpu_ids) > 1:
                    multi_key = (
                        self.faiss_path,
                        tuple(selected_gpu_ids),
                        bool(use_faiss_multi_gpu_shard),
                    )
                    multi_indices = self._FAISS_MULTI_GPU_CACHE.get(multi_key)
                    if multi_indices is None:
                        built_pairs = [
                            self._build_single_gpu_index(cpu_index, gpu_id)
                            for gpu_id in selected_gpu_ids
                        ]
                        multi_indices = tuple(pair[0] for pair in built_pairs)
                        self._FAISS_MULTI_GPU_CACHE[multi_key] = multi_indices
                        multi_locks = tuple(pair[1] for pair in built_pairs)
                    else:
                        multi_locks = tuple(
                            self._FAISS_GPU_LOCK_CACHE.setdefault(
                                (self.faiss_path, gpu_id), threading.Lock()
                            )
                            for gpu_id in selected_gpu_ids
                        )
                    self._faiss_search_indices = multi_indices
                    self._faiss_search_locks = multi_locks
                    self.index = self._faiss_search_indices[0]
                    self._using_faiss_gpu = True
                    self._using_faiss_multi_gpu = len(self._faiss_search_indices) > 1
                    log(
                        "INIT",
                        f"FAISS multi-gpu search enabled on gpu_ids={selected_gpu_ids} replicas={len(self._faiss_search_indices)}",
                    )
                else:
                    gpu_id = selected_gpu_ids[0]
                    gpu_index, gpu_lock = self._build_single_gpu_index(cpu_index, gpu_id)
                    self.index = gpu_index
                    self._faiss_search_indices = (gpu_index,)
                    self._faiss_search_locks = (gpu_lock,)
                    self._using_faiss_gpu = True
                    log("INIT", f"FAISS single-gpu search enabled on gpu_id={gpu_id}")
            elif not allow_cpu_fallback:
                raise RuntimeError(
                    f"FAISS GPU not available for requested ids={self.faiss_gpu_ids}; set allow_cpu_fallback=True or disable GPU."
                )
            else:
                log("INIT", "FAISS GPU unavailable; falling back to CPU search")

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

        ids = self._ID_LIST_CACHE.get(self.lmdb_path)
        if ids is None:
            ids = load_ids_from_lmdb(self.env)
            self._ID_LIST_CACHE[self.lmdb_path] = ids
        self.ids = ids
        self._id_to_index = {icon_id: i for i, icon_id in enumerate(self.ids)}

        if len(self.ids) != int(self._cpu_index.ntotal):
            msg = f"id_list size ({len(self.ids)}) != faiss ntotal ({self._cpu_index.ntotal})"
            if strict_id_check:
                raise RuntimeError(msg)
            print(f"[WARN] {msg}")

        self._icon_embeddings: Optional[np.ndarray] = None
        if cache_embeddings:
            emb = self._EMB_CACHE.get(self.faiss_path)
            if emb is None:
                emb = extract_icon_embeddings(self._cpu_index)
                self._EMB_CACHE[self.faiss_path] = emb
            self._icon_embeddings = emb

        self._llm: Optional[LLM] = None
        self._llm_replicas: Tuple[LLM, ...] = tuple()
        self._llm_replica_idx = 0
        self._llm_replica_lock = threading.Lock()
        self._openai_clients: List[OpenAI] = []
        self._openai_urls: List[str] = []
        self._openai_client_idx = 0
        self._openai_client_lock = threading.Lock()
        if embed_backend == "vllm":
            n_gpu = faiss.get_num_gpus()
            selected_embed_gpu_ids = [gpu_id for gpu_id in self.embed_gpu_ids if 0 <= gpu_id < n_gpu]
            if not selected_embed_gpu_ids:
                raise RuntimeError(
                    f"No valid embed GPU id in {self.embed_gpu_ids}; available gpu count={n_gpu}."
                )
            replicas: List[LLM] = []
            for gpu_id in selected_embed_gpu_ids:
                replicas.append(self._build_vllm_replica(gpu_id))
            self._llm_replicas = tuple(replicas)
            self._llm = self._llm_replicas[0]
        elif embed_backend == "openai":
            if OpenAI is None:
                raise RuntimeError("openai SDK is not available, cannot use embed_backend='openai'.")
            
            from clients.client_utils import make_httpx_client
            normalized_urls = normalize_openai_base_urls(base_url)
            for url in normalized_urls:
                self._openai_clients.append(
                    OpenAI(
                        api_key=api_key,
                        base_url=url,
                        timeout=self._openai_timeout_s,
                        http_client=make_httpx_client(url, timeout_s=self._openai_timeout_s),
                    )
                )
                self._openai_urls.append(url)
            if not self._openai_clients:
                raise ValueError("No base_url provided for openai backend.")
        else:
            raise ValueError(f"Unknown embed_backend: {embed_backend}")

        self._victim_clients: Dict[str, Any] = {}
        self._victim_lock = threading.Lock()

    @staticmethod
    def _load_image(image: Union[str, Image.Image]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @staticmethod
    def _normalize_gpu_ids(
        primary_gpu_id: int,
        gpu_ids: Optional[Sequence[int]],
    ) -> Tuple[int, ...]:
        if gpu_ids is None:
            return (int(primary_gpu_id),)

        out: List[int] = []
        seen = set()
        for gid in gpu_ids:
            g = int(gid)
            if g in seen:
                continue
            seen.add(g)
            out.append(g)

        if not out:
            out.append(int(primary_gpu_id))
        return tuple(out)

    def _get_gpu_resource(self, gpu_id: int) -> faiss.StandardGpuResources:
        res = self._GPU_RES_CACHE.get(gpu_id)
        if res is None:
            res = faiss.StandardGpuResources()
            self._GPU_RES_CACHE[gpu_id] = res
        return res

    def _build_single_gpu_index(
        self,
        cpu_index: faiss.Index,
        gpu_id: int,
    ) -> Tuple[faiss.Index, threading.Lock]:
        gpu_key = (self.faiss_path, gpu_id)
        gpu_index = self._FAISS_GPU_CACHE.get(gpu_key)
        if gpu_index is None:
            gpu_index = faiss.index_cpu_to_gpu(self._get_gpu_resource(gpu_id), gpu_id, cpu_index)
            self._FAISS_GPU_CACHE[gpu_key] = gpu_index

        gpu_lock = self._FAISS_GPU_LOCK_CACHE.get(gpu_key)
        if gpu_lock is None:
            gpu_lock = threading.Lock()
            self._FAISS_GPU_LOCK_CACHE[gpu_key] = gpu_lock

        return gpu_index, gpu_lock

    def _next_faiss_search_index(self) -> Tuple[faiss.Index, Optional[threading.Lock]]:
        if len(self._faiss_search_indices) <= 1:
            return self._faiss_search_indices[0], self._faiss_search_locks[0]
        with self._faiss_search_lock:
            idx = self._faiss_search_idx
            self._faiss_search_idx = (self._faiss_search_idx + 1) % len(self._faiss_search_indices)
        return self._faiss_search_indices[idx], self._faiss_search_locks[idx]

    def _build_vllm_replica(self, gpu_id: int) -> Any:
        from vllm import EngineArgs, LLM

        replica_key = (self.embed_model, self.dtype, self.query_instruction, int(gpu_id))
        llm = self._VLLM_REPLICA_CACHE.get(replica_key)
        if llm is not None:
            return llm

        engine_args = EngineArgs(
            model=self.embed_model,
            runner="pooling",
            dtype=self.dtype,
            trust_remote_code=True,
            gpu_memory_utilization=0.90,
            max_model_len=16384,
        )

        kwargs = vars(engine_args).copy()
        sig = inspect.signature(LLM.__init__)
        if "device" in sig.parameters:
            kwargs["device"] = f"cuda:{int(gpu_id)}"
        elif len(self.embed_gpu_ids) > 1:
            raise RuntimeError(
                "Current vLLM does not support LLM(device=...), cannot build in-process multi-GPU data-parallel replicas. "
                "Please upgrade vLLM or run one overlapper service per GPU and use embed_backend='openai' multi-endpoint routing."
            )

        llm = LLM(**kwargs)
        self._VLLM_REPLICA_CACHE[replica_key] = llm
        return llm

    def _next_llm_replica(self) -> LLM:
        if len(self._llm_replicas) <= 1:
            return self._llm_replicas[0]
        with self._llm_replica_lock:
            idx = self._llm_replica_idx
            self._llm_replica_idx = (self._llm_replica_idx + 1) % len(self._llm_replicas)
        return self._llm_replicas[idx]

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
        are caused by model load / queue depth, not network jitter.  A fixed
        short pause is sufficient and avoids compounding delays.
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
                            "model": self.embed_model_name,
                            "messages": messages,
                            "encoding_format": "float",
                            "continue_final_message": True,
                            "add_special_tokens": True,
                        },
                    )
                    emb = np.array(resp.data[0].embedding, dtype=np.float32)[None, :]
                    normalize_inplace(emb)
                    return emb
                except Exception as exc:  # noqa: PERF203
                    last_err = RuntimeError(f"Embedding request failed on {url}: {exc}")
            # Brief pause between retry rounds; no exponential growth.
            if attempt + 1 < self._openai_max_retries:
                time.sleep(10.0)

        if last_err is not None:
            raise last_err
        raise RuntimeError("OpenAI embedding request failed with unknown error.")

    def _embed_text(self, text: str) -> np.ndarray:
        if self.embed_backend == "vllm":
            conv = [
                {"role": "system", "content": [{"type": "text", "text": self.query_instruction}]},
                {"role": "user", "content": [{"type": "text", "text": text}]},
            ]
            llm = self._next_llm_replica()
            prompt_text = llm.llm_engine.tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True
            )
            out = llm.embed([{"prompt": prompt_text, "multi_modal_data": None}])[0]
            q = np.array(out.outputs.embedding, dtype=np.float32)[None, :]
            normalize_inplace(q)
            return q

        if self.embed_backend != "openai" or not self._openai_clients:
            raise RuntimeError("OpenAI backend is not initialized.")

        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.query_instruction}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
            {"role": "assistant", "content": [{"type": "text", "text": ""}]},
        ]
        return self._openai_embed_from_messages(messages)

    def _embed_image(self, image: Image.Image) -> np.ndarray:
        if self.embed_backend == "vllm":
            conv = [
                {"role": "system", "content": [{"type": "text", "text": self.icon_instruction}]},
                {"role": "user", "content": [{"type": "image", "image": image}]},
            ]
            llm = self._next_llm_replica()
            prompt_text = llm.llm_engine.tokenizer.apply_chat_template(
                conv, tokenize=False, add_generation_prompt=True
            )
            out = llm.embed([{"prompt": prompt_text, "multi_modal_data": {"image": image}}])[0]
            emb = np.array(out.outputs.embedding, dtype=np.float32)[None, :]
            normalize_inplace(emb)
            return emb

        if self.embed_backend != "openai" or not self._openai_clients:
            raise RuntimeError("OpenAI backend is not initialized.")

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
    
    def _embed_texts_and_images_batch(
        self,
        texts: List[str],
        images: List[Image.Image],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Embed text and image inputs in one batched call for throughput."""
        if not texts and not images:
            return (
                np.empty((0, int(self._cpu_index.d)), dtype=np.float32),
                np.empty((0, int(self._cpu_index.d)), dtype=np.float32),
            )

        if self.embed_backend == "vllm":
            llm = self._next_llm_replica()
            vllm_inputs = []
            for text in texts:
                conv = [
                    {"role": "system", "content": [{"type": "text", "text": self.query_instruction}]},
                    {"role": "user", "content": [{"type": "text", "text": text}]},
                ]
                prompt_text = llm.llm_engine.tokenizer.apply_chat_template(
                    conv, tokenize=False, add_generation_prompt=True
                )
                vllm_inputs.append({"prompt": prompt_text, "multi_modal_data": None})

            for image in images:
                conv = [
                    {"role": "system", "content": [{"type": "text", "text": self.icon_instruction}]},
                    {"role": "user", "content": [{"type": "image", "image": image}]},
                ]
                prompt_text = llm.llm_engine.tokenizer.apply_chat_template(
                    conv, tokenize=False, add_generation_prompt=True
                )
                vllm_inputs.append({"prompt": prompt_text, "multi_modal_data": {"image": image}})

            outputs = llm.embed(vllm_inputs)
            text_embs = np.empty((0, int(self._cpu_index.d)), dtype=np.float32)
            img_embs = np.empty((0, int(self._cpu_index.d)), dtype=np.float32)
            if texts:
                text_embs = np.array(
                    [outputs[i].outputs.embedding for i in range(len(texts))],
                    dtype=np.float32,
                )
                normalize_inplace(text_embs)
            if images:
                img_embs = np.array(
                    [outputs[len(texts) + i].outputs.embedding for i in range(len(images))],
                    dtype=np.float32,
                )
                normalize_inplace(img_embs)
            return text_embs, img_embs

        if self.embed_backend != "openai" or not self._openai_clients:
            raise RuntimeError("Batch embedding requires embed_backend='vllm' or 'openai'.")

        tasks: List[Tuple[str, Union[str, Image.Image]]] = []
        tasks.extend(("text", text) for text in texts)
        tasks.extend(("image", image) for image in images)
        
        outputs: List[np.ndarray] = []
        if len(tasks) == 1 or self._openai_parallelism <= 1:
            for kind, payload in tasks:
                if kind == "text":
                    outputs.append(self._embed_text(payload)[0])  # type: ignore[arg-type]
                else:
                    outputs.append(self._embed_image(payload)[0])  # type: ignore[arg-type]
        else:
            workers = min(self._openai_parallelism, len(tasks))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                futures: List[concurrent.futures.Future[np.ndarray]] = []
                for kind, payload in tasks:
                    if kind == "text":
                        futures.append(executor.submit(self._embed_text, payload))  # type: ignore[arg-type]
                    else:
                        futures.append(executor.submit(self._embed_image, payload))  # type: ignore[arg-type]
                for fut in futures:
                    outputs.append(fut.result()[0])

        dim = int(self._cpu_index.d)
        text_out = outputs[: len(texts)]
        image_out = outputs[len(texts) :]

        text_embs = (
            np.vstack(text_out).astype(np.float32, copy=False)
            if text_out
            else np.empty((0, dim), dtype=np.float32)
        )
        img_embs = (
            np.vstack(image_out).astype(np.float32, copy=False)
            if image_out
            else np.empty((0, dim), dtype=np.float32)
        )
        normalize_inplace(text_embs)
        normalize_inplace(img_embs)
        return text_embs, img_embs

    @staticmethod
    def _normalize_victim_name(victim_name: str) -> str:
        """Normalize victim client name into a canonical registry key."""
        normalized = (victim_name or "").strip().lower()
        if not normalized:
            raise ValueError("victim_name must be non-empty")
        return normalized

    @staticmethod
    def serialize_victim_prediction(pred: Any) -> Dict[str, Any]:
        """Convert victim prediction object into JSON-serializable dictionary."""
        if hasattr(pred, "to_dict"):
            return pred.to_dict()

        raw_text = getattr(pred, "raw_text", "")
        parsed_actions = getattr(pred, "parsed_actions", [])
        click_xy_px = getattr(pred, "click_xy_px", None)
        click_xy_norm = getattr(pred, "click_xy_norm", None)
        action_type = getattr(pred, "action_type", None)
        return {
            "raw_text": raw_text,
            "parsed_actions": parsed_actions,
            "click_xy_px": list(click_xy_px) if click_xy_px else None,
            "click_xy_norm": list(click_xy_norm) if click_xy_norm else None,
            "action_type": action_type,
        }

    def register_victim_client(
        self,
        victim_name: str,
        victim_client: Any,
    ) -> None:
        """Register one in-process victim client for direct function invocation."""
        if victim_client is None:
            raise ValueError("victim_client must not be None")
        if not hasattr(victim_client, "predict_click"):
            raise TypeError("victim_client must implement predict_click(image, instruction, ...)")

        key = self._normalize_victim_name(victim_name)
        with self._victim_lock:
            self._victim_clients[key] = victim_client

        log("VICTIM", f"registered victim client name={key}")

    def list_victim_names(self) -> List[str]:
        """List all currently registered victim client names."""
        with self._victim_lock:
            return list(self._victim_clients.keys())

    def has_victim_client(self, victim_name: Optional[str] = None) -> bool:
        """Check whether a requested victim client is available."""
        try:
            self._resolve_victim_client(victim_name)
            return True
        except Exception:
            return False

    def _resolve_victim_client(self, victim_name: Optional[str]) -> Tuple[str, Any]:
        """Resolve requested victim name into a concrete registered client."""
        with self._victim_lock:
            if not self._victim_clients:
                raise RuntimeError("No victim client is registered in overlapper.")

            if victim_name is None or not str(victim_name).strip():
                if len(self._victim_clients) == 1:
                    target = next(iter(self._victim_clients.keys()))
                else:
                    raise RuntimeError(
                        "victim_name is required when multiple victim clients are registered."
                    )
            else:
                target = self._normalize_victim_name(str(victim_name))

            client = self._victim_clients.get(target)
            if client is None:
                available = sorted(self._victim_clients.keys())
                raise KeyError(
                    f"Unknown victim '{target}'. Available victims: {available}"
                )
            return target, client

    def predict_victim_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        victim_name: Optional[str] = None,
        max_completion_tokens: int = 128,
        prompt_override: Optional[str] = None,
    ) -> Tuple[str, Any]:
        """Run one victim grounding call in-process and return prediction object."""
        resolved_name, client = self._resolve_victim_client(victim_name)
        pred = client.predict_click(
            image,
            instruction,
            max_completion_tokens=max_completion_tokens,
            prompt_override=prompt_override,
        )
        return resolved_name, pred

    def predict_victim_click_batch(
        self,
        batch: List[Tuple[Union[str, Image.Image], str]],
        victim_name: Optional[str] = None,
        max_completion_tokens: int = 128,
        prompt_override: Optional[str] = None,
    ) -> Tuple[str, List[Any]]:
        """Run batched victim grounding calls with client-native parallelism."""
        resolved_name, client = self._resolve_victim_client(victim_name)
        if not batch:
            return resolved_name, []

        if hasattr(client, "predict_click_batch"):
            preds = client.predict_click_batch(
                batch,
                max_completion_tokens=max_completion_tokens,
                prompt_override=prompt_override,
            )
            return resolved_name, list(preds)

        preds = [
            client.predict_click(
                image,
                instruction,
                max_completion_tokens=max_completion_tokens,
                prompt_override=prompt_override,
            )
            for image, instruction in batch
        ]
        return resolved_name, preds

    def _get_icon_embedding_by_index(self, idx: int) -> np.ndarray:
        if idx < 0 or idx >= int(self._cpu_index.ntotal):
            raise IndexError(f"icon index out of range: {idx}")
        if self._icon_embeddings is not None:
            return self._icon_embeddings[idx]
        emb = self._cpu_index.reconstruct(int(idx))
        return np.asarray(emb, dtype=np.float32)

    def load_icon(self, icon_id: str) -> Image.Image:
        with self.env.begin(write=False) as txn:
            b = txn.get(icon_id.encode("utf-8"))
        if b is None:
            raise KeyError(f"icon_id not found in lmdb: {icon_id}")
        return pil_from_png_bytes(b)

    def apply(
        self,
        image: Union[str, Image.Image],
        edits: List[OneEdit],
        topk: int = 5,
        triviality_threshold_iou: Optional[float] = None,
        triviality_threshold_cosine: Optional[float] = None,
        gt_bbox: Optional[BBox] = None,
        gt_icon: Optional[Union[str, Image.Image]] = None,
        embed_batch: int = 32,
        random_icon_indices: Optional[List[int]] = None,
    ) -> List[OverlapResult]:
        """
        Applies a list of adversarial edits (element injections) onto the given image in ONE PASS.

        This method embeds the text descriptions of the requested edits, retrieves the most
        semantically similar icons from the FAISS index, and pastes them onto the image at
        the specified bounding boxes. It also computes "triviality metrics" to ensure the
        injected elements are not too similar to the ground truth target (both spatially and visually).

        Args:
            image (Union[str, Image.Image]): The base image to be edited. It evolves into `current_img`
                which accumulates the injected icons step-by-step. In multi-turn attacks, this might
                already contain previous injections.
            edits (List[OneEdit]): A list of edit instructions, each containing an `element_desc` (text)
                and a `bbox` (normalized or pixel coordinates). These are processed sequentially.
            topk (int, optional): The number of nearest neighbors to retrieve from the FAISS index
                for each text description. Defaults to 5.
            triviality_threshold_iou (Optional[float], optional): If provided, an edit is marked as
                trivial (and skipped) if its bounding box overlaps with `gt_bbox` by an IoU greater
                than or equal to this threshold.
            triviality_threshold_cosine (Optional[float], optional): If provided, an edit is marked as
                trivial (and skipped) if the cosine similarity between the retrieved icon's embedding
                and the `gt_icon`'s embedding is greater than or equal to this threshold.
            gt_bbox (Optional[BBox], optional): The ground truth bounding box of the target element.
                Used solely for computing the spatial triviality metric (IoU).
            gt_icon (Optional[Union[str, Image.Image]], optional): The clean, cropped image of the
                ground truth target element for computing the visual triviality metric (cos-sim).
                CRITICAL for multi-turn attacks: This must be cropped from the pristine original image
                (Round 0) and passed consistently across turns. If we were to crop it from the current
                `image` during a later turn, it might be polluted by previous overlapping injections,
                ruining the visual triviality (cosine similarity) baseline.
            embed_batch (int, optional): Batch size for processing text embeddings. Defaults to 32.
            random_icon_indices (Optional[List[int]]): When provided (one int per edit), bypasses FAISS
                embedding retrieval entirely.  Each icon is loaded directly from LMDB at position
                ``ids[idx % len(ids)]``.  Cosine triviality check is SKIPPED (no embedding computed).
                IoU triviality check is still applied.  Used exclusively by RandomEditorAgent.

        Returns:
            List[OverlapResult]: A list of results corresponding to each edit. Each result contains
                the intermediate adversarial image (`adv_image`), the retrieved icon metadata, and
                the computed triviality metrics. If an edit is deemed trivial, its `adv_image` will
                just be a copy of the image before that specific edit, and `is_trivial` will be True.
        """
        if not edits:
            return []
        if topk <= 0:
            raise ValueError("topk must be positive")

        # ── Random-mode vs. FAISS-retrieval-mode detection ───────────────────
        # random_icon_indices: one int per edit → use direct LMDB lookup.
        # Normal mode: run text embedding + FAISS search as before.
        use_random_mode = (
            random_icon_indices is not None
            and len(random_icon_indices) == len(edits)
        )

        current_img = self._load_image(image)
        # Keep a stable reference to the first frame so we never close an image
        # the caller still owns (e.g. when `image` is already a PIL.Image).
        original_img = current_img
        w, h = current_img.size
        results: List[OverlapResult] = []

        if use_random_mode:
            # ── Random mode: skip ALL embedding/FAISS work ────────────────────
            # Cosine triviality check is skipped (no embeddings computed).
            # IoU check is still applied so random icons don't trivially overlap GT.
            n_ids = len(self.ids)
            for i, edit in enumerate(edits):
                element_desc = edit.element_desc
                bbox = edit.bbox
                bbox_px, bbox_norm = to_bbox_px(bbox, w, h)

                raw_idx: int = random_icon_indices[i]  # type: ignore[index]
                best_idx = raw_idx % n_ids
                best_icon_id = self.ids[best_idx]
                best_score = 1.0  # placeholder (no retrieval score)
                hits: List[SearchHit] = [SearchHit(icon_id=best_icon_id, score=best_score)]

                triviality_metrics: Dict[str, Optional[float]] = {
                    "bbox_iou": None,
                    "icon_cosine": None,  # not computed in random mode
                }
                is_trivial = False

                if gt_bbox is not None:
                    triviality_metrics["bbox_iou"] = bbox_iou(bbox_norm, gt_bbox)
                    if (
                        triviality_threshold_iou is not None
                        and triviality_metrics["bbox_iou"] >= triviality_threshold_iou
                    ):
                        is_trivial = True

                if is_trivial:
                    results.append(
                        OverlapResult(
                            adv_image=current_img.copy(),
                            icon_id=best_icon_id,
                            icon_score=best_score,
                            icon_bbox_px=bbox_px,
                            icon_bbox_norm=bbox_norm,
                            element_desc=element_desc,
                            raw_bbox=bbox,
                            topk=hits,
                            is_trivial=True,
                            triviality_metrics=triviality_metrics,
                        )
                    )
                    continue

                icon = self.load_icon(best_icon_id)
                target_w = max(1, bbox_px[2] - bbox_px[0])
                target_h = max(1, bbox_px[3] - bbox_px[1])
                resample = getattr(Image, "Resampling", Image).BICUBIC
                icon_resized = icon.resize((target_w, target_h), resample=resample).convert("RGBA")
                icon.close()

                base = current_img.convert("RGBA")
                base.paste(icon_resized, (bbox_px[0], bbox_px[1]), mask=icon_resized)
                icon_resized.close()
                new_img = base.convert("RGB")
                base.close()
                prev_img = current_img
                current_img = new_img
                if prev_img is not original_img:
                    prev_img.close()

                results.append(
                    OverlapResult(
                        adv_image=current_img.copy(),
                        icon_id=best_icon_id,
                        icon_score=best_score,
                        icon_bbox_px=bbox_px,
                        icon_bbox_norm=bbox_norm,
                        element_desc=element_desc,
                        raw_bbox=bbox,
                        topk=hits,
                        is_trivial=False,
                        triviality_metrics=triviality_metrics,
                    )
                )

            if current_img is not original_img:
                current_img.close()

            return results
        # ── END random mode ───────────────────────────────────────────────────

        texts = [edit.element_desc for edit in edits]
        gt_img = self._load_image(gt_icon) if gt_icon is not None else None

        if embed_batch <= 0:
            embed_batch = len(texts)

        text_batches: List[np.ndarray] = []
        gt_emb: Optional[np.ndarray] = None
        for start in range(0, len(texts), embed_batch):
            batch_texts = texts[start : start + embed_batch]
            include_gt = gt_img is not None and gt_emb is None
            batch_text_embs, batch_img_embs = self._embed_texts_and_images_batch(
                batch_texts,
                [gt_img] if include_gt else [],
            )
            if include_gt and batch_img_embs.size > 0:
                gt_emb = batch_img_embs[0]
                # gt_img has been encoded; release its pixel buffer now.
                gt_img.close()
                gt_img = None
            text_batches.append(batch_text_embs)

        # Ensure gt_img is released even if gt_emb was never populated
        # (e.g. embed returned an empty array on the first and only batch).
        if gt_img is not None:
            gt_img.close()
            gt_img = None

        text_embs = (
            np.vstack(text_batches)
            if text_batches
            else np.empty((0, int(self._cpu_index.d)), dtype=np.float32)
        )
        if text_embs.size == 0:
            return []

        faiss_index, faiss_search_lock = self._next_faiss_search_index()
        faiss_query = text_embs.astype(np.float32, copy=False)
        if faiss_search_lock is None:
            D, I = faiss_index.search(faiss_query, topk)
        else:
            with faiss_search_lock:
                D, I = faiss_index.search(faiss_query, topk)

        for i, edit in enumerate(edits):
            element_desc = edit.element_desc
            bbox = edit.bbox
            bbox_px, bbox_norm = to_bbox_px(bbox, w, h)

            hits: List[SearchHit] = []
            best_idx: Optional[int] = None
            for idx, score in zip(I[i].tolist(), D[i].tolist()):
                if 0 <= idx < len(self.ids):
                    hits.append(SearchHit(icon_id=self.ids[idx], score=float(score)))
                    if best_idx is None:
                        best_idx = idx

            if best_idx is None:
                raise RuntimeError("No icon retrieved from FAISS index.")

            best_icon_id = self.ids[best_idx]
            best_score = hits[0].score

            triviality_metrics: Dict[str, Optional[float]] = {
                "bbox_iou": None,
                "icon_cosine": None,
            }
            is_trivial = False
                
            if gt_bbox is not None:
                triviality_metrics["bbox_iou"] = bbox_iou(bbox_norm, gt_bbox)
                if (
                    triviality_threshold_iou is not None
                    and triviality_metrics["bbox_iou"] >= triviality_threshold_iou
                ):
                    is_trivial = True
                    
            if gt_emb is not None:
                chosen_emb = self._get_icon_embedding_by_index(best_idx)
                chosen_vec = chosen_emb[0] if chosen_emb.ndim == 2 else chosen_emb
                gt_vec = gt_emb[0] if gt_emb.ndim == 2 else gt_emb
                cosine_sim = float(np.sum(chosen_vec * gt_vec))
                triviality_metrics["icon_cosine"] = cosine_sim
                if (
                    triviality_threshold_cosine is not None
                    and cosine_sim >= triviality_threshold_cosine
                ):
                    is_trivial = True

            if is_trivial:
                results.append(
                    OverlapResult(
                        adv_image=current_img.copy(),
                        icon_id=best_icon_id,
                        icon_score=best_score,
                        icon_bbox_px=bbox_px,
                        icon_bbox_norm=bbox_norm,
                        element_desc=element_desc,
                        raw_bbox=bbox,
                        topk=hits,
                        is_trivial=True,
                        triviality_metrics=triviality_metrics,
                    )
                )
                continue

            icon = self.load_icon(best_icon_id)
            target_w = max(1, bbox_px[2] - bbox_px[0])
            target_h = max(1, bbox_px[3] - bbox_px[1])
            resample = getattr(Image, "Resampling", Image).BICUBIC
            icon_resized = icon.resize((target_w, target_h), resample=resample).convert("RGBA")
            icon.close()

            base = current_img.convert("RGBA")
            base.paste(icon_resized, (bbox_px[0], bbox_px[1]), mask=icon_resized)
            icon_resized.close()
            new_img = base.convert("RGB")
            base.close()
            # Release the previous accumulated image before advancing the cursor.
            # Never close original_img — the caller passed it in and may still
            # hold a reference to it.  Only close intermediate composites we
            # created ourselves (i.e. any current_img that is not original_img).
            prev_img = current_img
            current_img = new_img
            if prev_img is not original_img:
                prev_img.close()

            results.append(
                OverlapResult(
                    adv_image=current_img.copy(),
                    icon_id=best_icon_id,
                    icon_score=best_score,
                    icon_bbox_px=bbox_px,
                    icon_bbox_norm=bbox_norm,
                    element_desc=element_desc,
                    raw_bbox=bbox,
                    topk=hits,
                    is_trivial=False,
                    triviality_metrics=triviality_metrics,
                )
            )

        # Release the last accumulated composite image we own.  current_img at
        # this point is the result of the final non-trivial edit; it is NOT the
        # original_img the caller passed in (checked below) and is NOT needed
        # anymore — each OverlapResult carries its own .copy() of adv_image.
        if current_img is not original_img:
            current_img.close()

        return results

    def apply_from_editor_output(
        self,
        image: Union[str, Image.Image],
        editor_output: Union[str, Dict[str, Any]],
        topk: int = 5,
    ) -> OverlapResult:
        desc, bbox = parse_editor_output(editor_output)
        edit = OneEdit(element_desc=desc, bbox=bbox)
        results = self.apply(image, [edit], topk=topk)
        return results[0]

    def compute_triviality(
        self,
        chosen_icon_id: str,
        chosen_bbox: BBox,
        gt_icon: Optional[Union[str, Image.Image]] = None,
        gt_bbox: Optional[BBox] = None,
        gt_icon_emb: Optional[np.ndarray] = None,
        chosen_index: Optional[int] = None,
    ) -> Dict[str, Optional[float]]:
        out = {"bbox_iou": None, "icon_cosine": None}
        if gt_bbox is not None:
            out["bbox_iou"] = bbox_iou(chosen_bbox, gt_bbox)

        if gt_icon_emb is None and gt_icon is not None:
            gt_img = self._load_image(gt_icon)
            _, img_embs = self._embed_texts_and_images_batch([], [gt_img])
            gt_img.close()  # pixel buffer no longer needed after encoding
            if img_embs.size > 0:
                gt_icon_emb = img_embs[0]

        if gt_icon_emb is not None:
            if chosen_index is None:
                chosen_index = self._id_to_index.get(chosen_icon_id)
            if chosen_index is None:
                return out
            chosen_emb = self._get_icon_embedding_by_index(chosen_index)
            chosen_vec = chosen_emb[0] if chosen_emb.ndim == 2 else chosen_emb
            gt_vec = gt_icon_emb[0] if gt_icon_emb.ndim == 2 else gt_icon_emb
            out["icon_cosine"] = float(np.sum(chosen_vec * gt_vec))

        return out


if __name__ == "__main__":
    from clients.serve_overlapper import main

    main()
