"""LLM client, prompt builder, output parser, and Overlapper HTTP client.

Classes:
    RoutedOpenAIClient      — round-robin multi-endpoint OpenAI-compatible client.
    EditorPromptBuilder     — builds system and per-call user prompts (Section 3.2).
    EditorOutputParser      — three-tier parser (tagged block -> raw JSON -> regex).
    EditorAgent             — prompt -> LLM -> parse -> EditorProposal.
    OverlapperServiceClient — HTTP client for the Overlapper-Victim FastAPI service.
"""
from __future__ import annotations

import os
import random
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple, Union

import requests
from openai import OpenAI
from PIL import Image

from attacker.editor_utils import (
    BBox,
    OneEdit,
    _extract_bbox_from_dict,
    _extract_desc_from_dict,
    decode_image_from_b64 as _decode_image_from_b64,
    edit_to_dict as _edit_to_dict,
    encode_image_to_b64 as _encode_image_to_b64,
    encode_image_to_data_url as _encode_image_to_data_url,
    extract_json_payload as _extract_json_payload,
    extract_tagged_block as _extract_tagged_block,
    now_wall_time as _now_wall_time,
    parse_regex_fallback_edits as _parse_regex_fallback_edits,
    sanitize_bbox as _sanitize_bbox,
    to_jsonable as _to_jsonable,
)
from attacker.prompt import build_system_prompt, build_user_prompt
from clients.client_utils import make_httpx_client, normalize_openai_base_urls
from shared.schema import (
    EditorConfig,
    EditorProposal,
    OverlapperCallResult,
    OverlapperServiceConfig,
)


class RoutedOpenAIClient:
    """Round-robin multi-endpoint OpenAI-compatible client with retry handling."""

    def __init__(
        self,
        base_url: Union[str, List[str]],
        api_key: str,
        timeout_s: float,
        max_retries: int,
    ) -> None:
        self._max_retries = max(1, int(max_retries))
        self.base_urls = normalize_openai_base_urls(base_url)
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "") or "EMPTY"

        self._clients: List[OpenAI] = []
        self._urls: List[str] = []
        for url in self.base_urls:
            self._clients.append(
                OpenAI(
                    api_key=resolved_key,
                    base_url=url,
                    timeout=float(timeout_s),
                    http_client=make_httpx_client(url, timeout_s=float(timeout_s)),
                )
            )
            self._urls.append(url)

        self._idx = 0
        self._lock = threading.Lock()

    def _next_order(self) -> List[Tuple[OpenAI, str]]:
        with self._lock:
            start = self._idx
            self._idx = (self._idx + 1) % len(self._clients)
        return [
            (
                self._clients[(start + offset) % len(self._clients)],
                self._urls[(start + offset) % len(self._clients)],
            )
            for offset in range(len(self._clients))
        ]

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> Tuple[str, Dict[str, Any]]:
        """Call chat completions with round-robin endpoint failover."""
        last_err: Optional[Exception] = None
        for retry_round in range(self._max_retries):
            for client, url in self._next_order():
                try:
                    try:
                        resp = client.chat.completions.create(
                            model=model,
                            messages=messages,
                            temperature=float(temperature),
                            top_p=float(top_p),
                            max_completion_tokens=int(max_tokens),
                        )
                    except TypeError:
                        resp = client.chat.completions.create(
                            model=model,
                            messages=messages,
                            temperature=float(temperature),
                            top_p=float(top_p),
                            max_tokens=int(max_tokens),
                        )
                    text = resp.choices[0].message.content or ""
                    return text, {"endpoint": url, "retry_round": retry_round}
                except Exception as exc:
                    last_err = exc
                    err_s = str(exc)
                    if retry_round + 1 < self._max_retries and any(
                        k in err_s for k in ("429", "rate_limit", "overloaded", "502", "503", "504")
                    ):
                        time.sleep(min(30.0, (2.0 ** retry_round) * (1.5 + random.random())))
        raise RuntimeError(f"Editor LLM call failed after retries: {last_err}")


class EditorPromptBuilder:
    """Builds the shared system prompt and lightweight per-call user prompt."""

    def build(
        self,
        instruction: str,
        gt_bbox_norm: Optional[BBox],
        image_size: Tuple[int, int],
        max_edits: int,
        depth: int,
        pass_idx: int,
        iou_thr: Optional[float],
        cosine_thr: Optional[float],
    ) -> Tuple[str, str, Dict[str, Any]]:
        diversity_token = f"D{depth:02d}P{pass_idx:02d}-{uuid.uuid4().hex[:8]}"
        gt_bbox_text = (
            "[" + ", ".join(f"{v:.4f}" for v in gt_bbox_norm) + "]"
            if gt_bbox_norm is not None
            else "unknown"
        )
        w, h = image_size
        iou_s = f"{iou_thr:.2f}" if iou_thr is not None else "0.10"
        cos_s = f"{cosine_thr:.2f}" if cosine_thr is not None else "0.60"

        system_prompt = build_system_prompt(iou_s=iou_s, cos_s=cos_s, max_edits=max_edits)
        user_prompt = build_user_prompt(
            instruction=instruction,
            w=w,
            h=h,
            gt_bbox_text=gt_bbox_text,
            iou_s=iou_s,
            cos_s=cos_s,
            depth=depth,
            pass_idx=pass_idx,
            diversity_token=diversity_token,
            max_edits=max_edits,
        )
        return system_prompt, user_prompt, {"diversity_token": diversity_token}


class EditorOutputParser:
    """Three-tier parser: tagged block -> raw JSON -> regex fallback."""

    def parse(
        self,
        payload: Union[str, Dict[str, Any]],
        max_edits: int,
        image_size: Tuple[int, int],
    ) -> Tuple[Optional[Dict[str, Any]], List[OneEdit], Optional[str]]:
        obj = payload if isinstance(payload, dict) else self._extract_plan_obj(str(payload))

        if obj is None:
            fb = _parse_regex_fallback_edits(str(payload), max_edits=max_edits, image_size=image_size)
            return (None, fb, "used_regex_fallback") if fb else (None, [], "parse_failed")

        edits_raw: Any = None
        if isinstance(obj, dict):
            edits_raw = obj.get("edits") or obj.get("actions")
            if edits_raw is None and "element_desc" in obj and "bbox" in obj:
                edits_raw = [obj]
        elif isinstance(obj, list):
            edits_raw = obj

        if not edits_raw:
            fb = _parse_regex_fallback_edits(str(payload), max_edits=max_edits, image_size=image_size)
            return (_to_jsonable(obj), fb, "no_edits_used_regex_fallback") if fb else (_to_jsonable(obj), [], "no_edits")

        w, h = image_size
        edits: List[OneEdit] = []
        for item in edits_raw:
            if len(edits) >= max_edits or not isinstance(item, dict):
                continue
            desc = _extract_desc_from_dict(item)
            bbox_raw = _extract_bbox_from_dict(item)
            if not desc or bbox_raw is None:
                continue
            try:
                edits.append(OneEdit(element_desc=desc, bbox=_sanitize_bbox(bbox_raw, w=w, h=h)))
            except Exception:
                continue

        if not edits:
            fb = _parse_regex_fallback_edits(str(payload), max_edits=max_edits, image_size=image_size)
            return (_to_jsonable(obj), fb, "invalid_json_edits_used_regex_fallback") if fb else (_to_jsonable(obj), [], "invalid_edits")

        return _to_jsonable(obj), edits, None

    def _extract_plan_obj(self, text: str) -> Optional[Any]:
        block = _extract_tagged_block(text, "BEGIN_EDIT_PLAN", "END_EDIT_PLAN")
        if block:
            parsed = _extract_json_payload(block)
            if parsed is not None:
                return parsed
        return _extract_json_payload(text)


class EditorAgent:
    """Combines RoutedOpenAIClient, EditorPromptBuilder, and EditorOutputParser."""

    def __init__(self, config: EditorConfig) -> None:
        self.config = config
        self.client = RoutedOpenAIClient(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries,
        )
        self.prompt_builder = EditorPromptBuilder()
        self.parser = EditorOutputParser()

    def propose_edits(
        self,
        image: Image.Image,
        instruction: str,
        gt_bbox_norm: Optional[BBox],
        max_edits: int,
        depth: int,
        pass_idx: int,
        triviality_threshold_iou: Optional[float],
        triviality_threshold_cosine: Optional[float],
    ) -> EditorProposal:
        sys_p, usr_p, prompt_dbg = self.prompt_builder.build(
            instruction=instruction,
            gt_bbox_norm=gt_bbox_norm,
            image_size=image.size,
            max_edits=max_edits,
            depth=depth,
            pass_idx=pass_idx,
            iou_thr=triviality_threshold_iou,
            cosine_thr=triviality_threshold_cosine,
        )
        data_url = _encode_image_to_data_url(image)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": sys_p}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": usr_p},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]
        raw_text, resp_dbg = self.client.chat(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
        )
        parsed_plan, edits, parse_error = self.parser.parse(raw_text, max_edits=max_edits, image_size=image.size)

        return EditorProposal(
            raw_text=raw_text,
            parsed_plan=parsed_plan,
            edits=edits,
            parse_error=parse_error,
            request_debug={
                "model": self.config.model,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "max_tokens": self.config.max_tokens,
                "max_edits": max_edits,
                "depth": depth,
                "pass_idx": pass_idx,
                "system_prompt": sys_p,
                "user_prompt": usr_p,
                "prompt_debug": prompt_dbg,
                "image_data_url_len": len(data_url),
            },
            response_debug=resp_dbg,
        )


class OverlapperServiceClient:
    """HTTP client for the Overlapper-Victim FastAPI service (/apply endpoint)."""

    def __init__(self, config: OverlapperServiceConfig) -> None:
        self.config = config
        self.base_url = config.base_url.rstrip("/")

    def apply(
        self,
        image: Image.Image,
        edits: List[OneEdit],
        instruction: str,
        request_id: str,
        topk: int,
        embed_batch: int,
        gt_bbox: Optional[BBox],
        gt_icon: Optional[Image.Image],
        triviality_threshold_iou: Optional[float],
        triviality_threshold_cosine: Optional[float],
        run_victim: bool,
        return_final_image_b64: bool,
        image_path: Optional[str] = None,
        gt_icon_path: Optional[str] = None,
        attempt_dir: Optional[str] = None,
        probe_victim_only: bool = False,
        random_icon_indices: Optional[List[int]] = None,
    ) -> OverlapperCallResult:
        use_path = bool(self.config.use_path_mode)

        payload: Dict[str, Any] = {
            "edits": [_edit_to_dict(e) for e in edits],
            "topk": int(topk),
            "embed_batch": int(embed_batch),
            "triviality_threshold_iou": triviality_threshold_iou,
            "triviality_threshold_cosine": triviality_threshold_cosine,
            "run_victim": bool(run_victim),
            "instruction": instruction,
            "request_id": request_id,
            "async_victim": bool(self.config.use_async_victim and run_victim),
            "victim_name": self.config.victim_name,
            "victim_max_completion_tokens": int(self.config.victim_max_completion_tokens),
            "attempt_dir": attempt_dir,
            "probe_victim_only": bool(probe_victim_only),
        }
        if random_icon_indices is not None:
            payload["random_icon_indices"] = list(random_icon_indices)
        if gt_bbox is not None:
            payload["gt_bbox"] = [float(v) for v in gt_bbox]

        if use_path:
            payload["return_final_image_b64"] = False
            if image_path is None:
                image_path = f"/tmp/overlapper_req_{request_id}_img.png"
                image.save(image_path)
            payload["image_path"] = image_path

            if gt_icon is not None:
                if gt_icon_path is None:
                    gt_icon_path = f"/tmp/overlapper_req_{request_id}_gt.png"
                    gt_icon.save(gt_icon_path)
                payload["gt_icon_path"] = gt_icon_path
        else:
            payload["return_final_image_b64"] = bool(return_final_image_b64)
            payload["image_b64"] = _encode_image_to_b64(image)
            if gt_icon is not None:
                payload["gt_icon_b64"] = _encode_image_to_b64(gt_icon)

        data = self._post_json("/apply", payload)

        poll_trace: List[Dict[str, Any]] = []
        victim = data.get("victim")
        if isinstance(victim, dict) and victim.get("status") == "pending":
            poll_path = victim.get("poll") or f"/victim_result/{victim.get('job_id', '')}"
            victim_final, poll_trace = self._poll_victim(poll_path)
            data["victim"] = victim_final

        final_img: Optional[Image.Image] = None
        if use_path:
            final_path = data.get("final_image_path") or ""
            if final_path and os.path.exists(final_path):
                try:
                    final_img = Image.open(final_path).convert("RGB")
                except Exception:
                    pass
        else:
            final_b64 = data.get("final_image_b64")
            if isinstance(final_b64, str) and final_b64:
                try:
                    final_img = _decode_image_from_b64(final_b64)
                except Exception:
                    pass

        return OverlapperCallResult(
            request_payload=payload,
            response_payload=data,
            poll_trace=poll_trace,
            final_image=final_img,
        )

    def _poll_victim(self, poll_path: str) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        url = poll_path if poll_path.startswith("http") else f"{self.base_url}{poll_path}"
        trace: List[Dict[str, Any]] = []
        deadline = time.time() + float(self.config.poll_timeout_s)
        while time.time() < deadline:
            resp = self._get_json(url)
            status = resp.get("status") if isinstance(resp, dict) else None
            trace.append({"wall_time": _now_wall_time(), "status": status, "payload": resp})
            if status in ("done", "failed"):
                return resp, trace
            time.sleep(float(self.config.poll_interval_s))
        raise TimeoutError(f"Victim poll timed out after {self.config.poll_timeout_s}s: {url}")

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        last_err: Optional[Exception] = None
        for attempt in range(max(1, self.config.max_retries)):
            try:
                resp = requests.post(url, json=payload, timeout=float(self.config.timeout_s))
                if resp.status_code >= 400:
                    raise RuntimeError(f"POST {url} -> {resp.status_code}: {resp.text[:2000]}")
                return resp.json()
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(2.0 * (attempt + 1))
        raise RuntimeError(f"POST {url} failed after retries: {last_err}")

    def _get_json(self, url: str) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(max(1, self.config.max_retries)):
            try:
                resp = requests.get(url, timeout=float(self.config.timeout_s))
                if resp.status_code >= 400:
                    raise RuntimeError(f"GET {url} -> {resp.status_code}: {resp.text[:2000]}")
                return resp.json()
            except Exception as exc:
                last_err = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(1.0)
        raise RuntimeError(f"GET {url} failed after retries: {last_err}")
