"""client_utils.py — URL normalisation helpers + RoutedVictimClientBase.

RoutedVictimClientBase captures all the boilerplate shared between
UITARSGroundingVictimClient and GUIOwlGroundingVictimClient:
  • endpoint list management
  • round-robin + exponential-backoff routing
  • PIL → data-URL encoding
  • vLLM chat call with SDK-compat try/except
  • predict_click_batch with ThreadPoolExecutor
"""
from __future__ import annotations

import ast
import base64
import concurrent.futures
import threading
import time
import httpx
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlsplit, urlunsplit

from openai import OpenAI
from PIL import Image

# Schema is the single source of truth for GroundingPrediction
from shared.schema import GroundingPrediction


# ─────────────────────────────────────────────────────────────────────────────
# URL helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_local_url(url: str) -> bool:
    """Return True if url points to a loopback address."""
    host = (urlsplit(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


def make_httpx_client(url: str, timeout_s: Optional[float] = None) -> httpx.Client:
    """Create an httpx client that bypasses proxies only for local endpoints."""
    kwargs: Dict[str, Any] = {"trust_env": not is_local_url(url)}
    if timeout_s is not None:
        kwargs["timeout"] = float(timeout_s)
    return httpx.Client(**kwargs)


def normalize_openai_base_url(url: str) -> str:
    """Normalise an OpenAI-compatible base URL.

    Appends '/v1' only when no URL path is present (e.g. '127.0.0.1:8000'),
    preserving custom provider prefixes such as '/api/v3', '/compatible-mode/v1',
    or '/v1beta/openai'. Strips a trailing '/chat/completions' if supplied.
    """
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Empty base_url is not allowed")
    if "://" not in raw:
        raw = f"http://{raw}"
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"Invalid base_url (need scheme://host): {url}")
    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        path = path[: -len("/chat/completions")]
    if not path:
        path = "/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def normalize_openai_base_urls(base_url: Union[str, List[str]]) -> List[str]:
    """Normalise one or more endpoint strings, deduplicating the result."""
    if isinstance(base_url, str):
        urls = [item.strip() for item in base_url.split(",") if item.strip()]
        if not urls:
            urls = [base_url]
    else:
        urls = list(base_url)
    out: List[str] = []
    seen: set = set()
    for url in urls:
        n = normalize_openai_base_url(url)
        if n not in seen:
            seen.add(n)
            out.append(n)
    if not out:
        raise ValueError("No valid base_url provided")
    return out

# ─────────────────────────────────────────────────────────────────────────────
# Shared base class for all victim grounding clients
# ─────────────────────────────────────────────────────────────────────────────

class RoutedVictimClientBase(ABC):
    """Round-robin multi-endpoint vLLM client (no exponential backoff).

    Subclasses only need to implement:
        default_grounding_prompt  (class-level str with {instruction} slot)
        _parse_actions(raw_text, width, height) → List[Dict]

    Everything else (routing, retries, image encoding, click extraction,
    batch parallelism) is handled here.
    """

    # Subclasses set this as a class attribute.
    default_grounding_prompt: str = "{instruction}"

    def __init__(
        self,
        base_url: Union[str, List[str]] = "http://127.0.0.1:8000/v1",
        api_key: str = "EMPTY",
        model: str = "model",
        model_type_for_parser: str = "qwen25vl",
        factor: int = 1000,
        timeout_s: float = 120.0,
        max_retries: int = 2,
        parallelism: int = 8,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.model_type_for_parser = model_type_for_parser
        self.factor = int(factor)
        self._max_retries = max(1, int(max_retries))
        self._parallelism = max(1, int(parallelism))

        self.base_urls = normalize_openai_base_urls(base_url)
        self._clients: List[OpenAI] = []
        self._client_urls: List[str] = []
        for url in self.base_urls:
            self._clients.append(
                OpenAI(
                    api_key=api_key,
                    base_url=url,
                    timeout=timeout_s,
                    http_client=make_httpx_client(url, timeout_s=timeout_s),
                )
            )
            self._client_urls.append(url)

        self._client_idx = 0
        self._lock = threading.Lock()

    def _next_client_order(self) -> List[Tuple[OpenAI, str]]:
        """Return (client, url) pairs in round-robin order."""
        with self._lock:
            start = self._client_idx
            self._client_idx = (self._client_idx + 1) % len(self._clients)
        return [
            (self._clients[(start + offset) % len(self._clients)],
             self._client_urls[(start + offset) % len(self._clients)])
            for offset in range(len(self._clients))
        ]

    # ── image helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _load_image(image: Union[str, Image.Image]) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        return Image.open(image).convert("RGB")

    @staticmethod
    def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
        buf = BytesIO()
        img.save(buf, format=fmt)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        buf.close()  # release the in-memory byte buffer immediately
        mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
        return f"data:{mime};base64,{b64}"

    # ── coordinate helpers ────────────────────────────────────────────────────

    @staticmethod
    def _safe_parse_tuple(coord_str: str) -> Optional[Tuple[float, float]]:
        try:
            v = ast.literal_eval(coord_str)
            if isinstance(v, (tuple, list)) and len(v) >= 2:
                return float(v[0]), float(v[1])
        except Exception:
            pass
        return None

    @classmethod
    def _extract_xy(cls, coord_obj: Any) -> Optional[Tuple[float, float]]:
        if isinstance(coord_obj, str):
            return cls._safe_parse_tuple(coord_obj)
        if isinstance(coord_obj, (tuple, list)) and len(coord_obj) >= 2:
            try:
                return float(coord_obj[0]), float(coord_obj[1])
            except Exception:
                pass
        return None

    # ── LLM call ─────────────────────────────────────────────────────────────

    def _call_vllm_chat(
        self,
        prompt_text: str,
        image_data_url: str,
        max_completion_tokens: int = 128,
    ) -> str:
        """Send one multimodal chat request with retries across routed endpoints."""
        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": image_data_url}},
        ]}]
        last_err: Optional[Exception] = None
        for _ in range(self._max_retries):
            for client, url in self._next_client_order():
                try:
                    try:
                        resp = client.chat.completions.create(
                            model=self.model, messages=messages,
                            temperature=0.0, top_p=1.0,
                            max_completion_tokens=max_completion_tokens,
                        )
                    except TypeError:
                        resp = client.chat.completions.create(
                            model=self.model, messages=messages,
                            temperature=0.0, top_p=1.0,
                            max_tokens=max_completion_tokens,
                        )
                    return resp.choices[0].message.content or ""
                except Exception as exc:
                    last_err = RuntimeError(f"Victim request failed on {url}: {exc}")
        if last_err is not None:
            raise last_err
        raise RuntimeError("Victim request failed with unknown error.")

    # ── abstract hook ─────────────────────────────────────────────────────────

    @abstractmethod
    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse structured actions from raw model output. Subclasses implement this."""

    # ── public API ────────────────────────────────────────────────────────────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 128,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space."""
        img = self._load_image(image)
        w, h = img.size
        prompt_text = (prompt_override or self.default_grounding_prompt).format(
            instruction=instruction
        )
        data_url = self._pil_to_data_url(img)
        # Release the PIL pixel buffer now — we only need the base64 data_url.
        # When `image` was already a PIL.Image passed in by the caller, _load_image
        # returns image.convert("RGB") which is always a new object, so closing
        # `img` here never affects the caller's original.
        img.close()
        raw = self._call_vllm_chat(prompt_text, data_url, max_completion_tokens)

        parsed_actions = self._parse_actions(raw, w, h)
        pred = GroundingPrediction(
            raw_text=self._post_process_raw(raw),
            parsed_actions=parsed_actions,
        )

        chosen: Optional[Dict[str, Any]] = None
        for action in parsed_actions:
            if (action.get("action_type") or "").lower() in {"click", "left_click", "tap"}:
                chosen = action
                break
        if chosen is None and parsed_actions:
            chosen = parsed_actions[0]
        if not chosen:
            return pred

        pred.action_type = chosen.get("action_type")
        inputs = chosen.get("action_inputs") or {}
        xy_norm = self._extract_xy(inputs.get("start_box"))
        if xy_norm is None:
            xy_norm = self._extract_xy(inputs.get("point"))
        if xy_norm is None:
            return pred

        x_norm, y_norm = xy_norm
        pred.click_xy_norm = (x_norm, y_norm)
        pred.click_xy_px = (int(x_norm * w), int(y_norm * h))
        return pred

    def _post_process_raw(self, raw: str) -> str:
        """Optional subclass hook to clean raw text before storing in prediction."""
        return raw

    def predict_click_batch(
        self,
        batch: List[Tuple[Union[str, Image.Image], str]],
        max_completion_tokens: int = 128,
        prompt_override: Optional[str] = None,
    ) -> List[GroundingPrediction]:
        """Run multiple grounding requests concurrently via ThreadPoolExecutor."""
        if not batch:
            return []
        if len(batch) == 1 or self._parallelism <= 1:
            return [
                self.predict_click(img, instr, max_completion_tokens, prompt_override)
                for img, instr in batch
            ]
        results: List[Optional[GroundingPrediction]] = [None] * len(batch)
        workers = min(self._parallelism, len(batch))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_to_idx = {
                pool.submit(self.predict_click, img, instr, max_completion_tokens, prompt_override): idx
                for idx, (img, instr) in enumerate(batch)
            }
            for fut, idx in fut_to_idx.items():
                results[idx] = fut.result()
        return [r for r in results if r is not None]
