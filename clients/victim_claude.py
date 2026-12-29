"""victim_claude.py — Claude grounding victim clients.

Provides two transport backends sharing the same coordinate pipeline and parser:
  - ClaudeGroundingVictimClient: native Anthropic SDK (/v1/messages).
  - OpenAICompatClaudeGroundingVictimClient: OpenAI-compatible /chat/completions
    gateway (e.g., OpenRouter, LiteLLM, or self-hosted proxy).

Coordinate pipeline:
  - Landscape (W >= H) screenshots are resized to 1280x720; portrait (H > W)
    screenshots are resized to 720x1280.
  - Claude outputs absolute pixel coordinates in the resized display canvas,
    which are projected back to original pixel space.
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import random
import concurrent.futures
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx
from PIL import Image

from clients.client_utils import make_httpx_client, normalize_openai_base_urls
from shared.schema import GroundingPrediction

_CLAUDE_DISPLAY_LANDSCAPE_W = 1280
_CLAUDE_DISPLAY_LANDSCAPE_H = 720
_CLAUDE_DISPLAY_PORTRAIT_W = 720
_CLAUDE_DISPLAY_PORTRAIT_H = 1280

_CLAUDE_DISPLAY_W = _CLAUDE_DISPLAY_LANDSCAPE_W
_CLAUDE_DISPLAY_H = _CLAUDE_DISPLAY_LANDSCAPE_H

CLAUDE_SYSTEM_PROMPT_TEMPLATE = (
    "<SYSTEM_CAPABILITY>\n"
    "* You are a GUI agent with the ability to interact with a computer screen.\n"
    "* The screen resolution is {disp_w}x{disp_h} pixels.\n"
    "* You will be given a screenshot and a task instruction.\n"
    "* Your goal is to identify the UI element described in the instruction and output a single left-click coordinate.\n"
    "* DO NOT ask for clarification. Always output a coordinate.\n"
    "</SYSTEM_CAPABILITY>\n\n"
    "<OUTPUT_FORMAT>\n"
    "Output ONLY a single JSON object on one line, with no additional text before or after:\n"
    '{{"action": "left_click", "coordinate": [x, y]}}\n'
    "where x is an integer in [0, {disp_w_max}] and y is an integer in [0, {disp_h_max}].\n"
    "If you cannot determine the exact location, output your best guess.\n"
    "</OUTPUT_FORMAT>"
)

# Convenience pre-filled variant for the common landscape case.
# (Exported for backward compat; predict_click always uses the template.)
CLAUDE_SYSTEM_PROMPT = CLAUDE_SYSTEM_PROMPT_TEMPLATE.format(
    disp_w=_CLAUDE_DISPLAY_LANDSCAPE_W,
    disp_h=_CLAUDE_DISPLAY_LANDSCAPE_H,
    disp_w_max=_CLAUDE_DISPLAY_LANDSCAPE_W - 1,
    disp_h_max=_CLAUDE_DISPLAY_LANDSCAPE_H - 1,
)

# User-turn text templates.
# Mirrors AnthropicAgent.predict() first-turn format exactly:
#   messages[0]["content"] = [
#       {"type": "image", ...},
#       {"type": "text", "text": task_instruction},   # ← raw instruction only
#   ]
# The instruction is passed verbatim; ${instruction} is substituted via
# string.Template at call time.
CLAUDE_COMPUTER_PROMPT = "${instruction}"
CLAUDE_MOBILE_PROMPT   = "${instruction}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_claude_click(raw: str) -> Optional[tuple]:
    """Parse Claude's JSON output and return (x_abs, y_abs) in display space.

    Accepts multiple output formats for robustness:

    1. Plain JSON (expected primary format):
       {"action": "left_click", "coordinate": [640, 360]}

    2. Anthropic tool_use format:
       {"type": "tool_use", "name": "computer", "input": {"action": "left_click",
        "coordinate": [640, 360]}}

    3. Markdown code block:
       ```json
       {"action": "left_click", "coordinate": [640, 360]}
       ```

    4. Bare coordinate fallback:
       coordinate: [640, 360]
       or  [640, 360]

    Returns (x, y) as integers in display space, or None if parsing fails.
    """
    if not raw or not raw.strip():
        return None

    # ── Strategy 1: find JSON object containing "coordinate" ──────────────────
    # Extract all {...} blobs (greedy, innermost — handles nested JSON).
    json_candidates = re.findall(r'\{[^{}]*\}', raw, flags=re.DOTALL)
    # Also try multi-line blobs
    if not json_candidates:
        json_candidates = re.findall(r'\{.*?\}', raw, flags=re.DOTALL)

    for blob in reversed(json_candidates):  # last match wins
        try:
            obj = json.loads(blob)
        except Exception:
            continue

        # Format 1: {"action": "left_click", "coordinate": [x, y]}
        coord = obj.get("coordinate")
        if coord is not None:
            try:
                return int(coord[0]), int(coord[1])
            except Exception:
                pass

        # Format 2: Anthropic tool_use — {"type": "tool_use", "input": {"coordinate": ...}}
        inp = obj.get("input") or {}
        coord = inp.get("coordinate")
        if coord is not None:
            try:
                return int(coord[0]), int(coord[1])
            except Exception:
                pass

    # ── Strategy 2: markdown code block ───────────────────────────────────────
    code_blocks = re.findall(
        r'```(?:json)?\s*(.*?)\s*```', raw, flags=re.DOTALL | re.IGNORECASE
    )
    for block in reversed(code_blocks):
        try:
            obj = json.loads(block.strip())
            coord = obj.get("coordinate")
            if coord is not None:
                return int(coord[0]), int(coord[1])
        except Exception:
            pass

    # ── Strategy 3: bare coordinate array ─────────────────────────────────────
    # "coordinate": [640, 360]  or  [640, 360]
    m = re.search(
        r'["\']?coordinate["\']?\s*[:=]?\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]',
        raw, flags=re.IGNORECASE
    )
    if m:
        try:
            return int(m.group(1)), int(m.group(2))
        except Exception:
            pass

    # Bare array anywhere: [640, 360]
    m = re.search(r'\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]', raw)
    if m:
        try:
            x, y = int(m.group(1)), int(m.group(2))
            # Sanity check: must be within 1280×720 (landscape) bounds
            if 0 <= x < _CLAUDE_DISPLAY_W and 0 <= y < _CLAUDE_DISPLAY_H:
                return x, y
        except Exception:
            pass

    return None


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _load_image(image: Union[str, Image.Image]) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def _pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    """Encode a PIL image to base64 string (without data-url prefix)."""
    buf = BytesIO()
    img.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    buf.close()
    return b64


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class ClaudeGroundingVictimClient:
    """Thread-safe Claude grounding client using the native Anthropic SDK."""

    def __init__(
        self,
        base_url: Union[str, List[str]] = "https://api.anthropic.com",
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
        timeout_s: float = 180.0,
        max_retries: int = 5,
        parallelism: int = 8,
    ) -> None:
        import anthropic

        _api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or ""
        if not _api_key:
            raise ValueError(
                "Anthropic API key is required. Set ANTHROPIC_API_KEY or pass api_key=."
            )

        self.model = model
        self._max_retries = max(1, int(max_retries))
        self._parallelism = max(1, int(parallelism))

        self.failed_run_ids: set = set()
        self._failed_lock = threading.Lock()

        resolved_base = base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        if isinstance(resolved_base, str):
            raw_urls = [u.strip() for u in resolved_base.split(",") if u.strip()] or [resolved_base]
        else:
            raw_urls = list(resolved_base)

        def _normalize(url: str) -> str:
            u = url.rstrip("/")
            for suffix in ("/anthropic/v1", "/v1", "/anthropic"):
                if u.endswith(suffix):
                    u = u[: -len(suffix)]
                    break
            return u

        self._base_urls: List[str] = [_normalize(u) for u in raw_urls]
        self._clients: List[Any] = [
            anthropic.Anthropic(
                api_key=_api_key,
                base_url=url,
                timeout=timeout_s,
                max_retries=0,
                http_client=make_httpx_client(url, timeout_s=timeout_s),
            )
            for url in self._base_urls
        ]

        self._client_idx = 0
        self._lock = threading.Lock()

    # ── Routing helpers ────────────────────────────────────────────────────────

    def _next_client_order(self) -> List[Tuple[anthropic.Anthropic, str]]:
        """Return (client, url) pairs in round-robin order."""
        with self._lock:
            start = self._client_idx
            self._client_idx = (self._client_idx + 1) % len(self._clients)
        return [
            (self._clients[(start + i) % len(self._clients)],
             self._base_urls[(start + i) % len(self._clients)])
            for i in range(len(self._clients))
        ]

    # ── _call_claude_native ────────────────────────────────────────────────────

    def _call_claude_native(
        self,
        system_text: str,
        user_text: str,
        image_b64: str,
        max_completion_tokens: int = 256,
    ) -> str:
        """Send a multimodal request via the Anthropic native SDK.

        Message layout (mirrors AnthropicAgent.predict() first-turn format):
            system=  system_text          (passed as top-level system= param)
            user →   image (FIRST) + instruction text (SECOND)
        """
        user_content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image_b64,
                },
            },
            {
                "type": "text",
                "text": user_text,
            },
        ]

        messages = [{"role": "user", "content": user_content}]

        last_err: Optional[Exception] = None
        for attempt_i in range(self._max_retries):
            for client, url in self._next_client_order():
                try:
                    resp = client.messages.create(
                        model=self.model,
                        max_tokens=max_completion_tokens,
                        system=system_text,
                        messages=messages,
                        temperature=0.0,
                    )

                    # Extract text blocks from response
                    text_parts = []
                    for block in resp.content:
                        if getattr(block, "type", None) == "text":
                            text_parts.append(block.text)
                    return "\n".join(text_parts)

                except Exception as exc:
                    err_str = str(exc)
                    last_err = RuntimeError(
                        f"Claude victim request failed on {url}: {exc}"
                    )
                    # Retry strategy
                    # ──────────────────────────────────────────────────────────
                    # timeout_s=180 gives the API ample time for vision inference
                    # (~35-100s per image).  Remaining transient errors:
                    #   502          : upstream gateway hiccup — 3-7 s
                    #   timeout      : dropped connection / VPN blip — 2-5 s
                    #   429          : rate-limit — exponential 15→120 s
                    #   conn error   : socket closed — 5-10 s
                    #   unknown      : short pause then retry — 1-3 s
                    is_502        = "502" in err_str
                    is_timeout    = any(k in err_str for k in [
                        "timeout", "Timeout", "ReadTimeout",
                        "timed out", "interrupted", "Request timed out",
                    ])
                    is_rate_limit = any(k in err_str for k in ["429", "overloaded", "rate_limit"])
                    is_conn_err   = any(k in err_str for k in [
                        "503", "Connection", "RemoteDisconnected",
                        "ConnectError", "ConnectionError",
                    ])

                    if is_rate_limit:
                        sleep_s = min(120.0, 15.0 * (2 ** attempt_i) * (0.8 + 0.4 * random.random()))
                    elif is_502:
                        sleep_s = 3.0 + random.random() * 4.0
                    elif is_timeout:
                        sleep_s = 2.0 + random.random() * 3.0
                    elif is_conn_err:
                        sleep_s = 5.0 + random.random() * 5.0
                    else:
                        sleep_s = 1.0 + random.random() * 2.0

                    print(
                        f"[ClaudeClient] Transient error (attempt {attempt_i+1}/{self._max_retries}): "
                        f"{err_str[:120]} — sleeping {sleep_s:.1f}s"
                    )
                    time.sleep(sleep_s)

        if last_err is not None:
            raise last_err
        raise RuntimeError("Claude victim request failed with unknown error.")

    # ── Failed run-id tracking ────────────────────────────────────────────────

    def record_failed_run_id(self, run_id: str) -> None:
        """Thread-safe: record a run_id that permanently failed (all retries exhausted)."""
        with self._failed_lock:
            self.failed_run_ids.add(run_id)

    def get_failed_run_ids(self) -> List[str]:
        """Return a sorted snapshot of all permanently-failed run_ids."""
        with self._failed_lock:
            return sorted(self.failed_run_ids)

    # ── _parse_actions ────────────────────────────────────────────────────────

    def _parse_actions(self, raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
        """Parse Claude JSON output into normalised action dicts.

        width / height are the DISPLAY dimensions (disp_w × disp_h).
        Returns list with one action dict, or [] if no click found.
        """
        xy = _extract_claude_click(raw_text)
        if xy is None:
            return []
        x_disp, y_disp = xy
        disp_w = width  or _CLAUDE_DISPLAY_W
        disp_h = height or _CLAUDE_DISPLAY_H
        x_norm = x_disp / disp_w
        y_norm = y_disp / disp_h
        return [{
            "action_type": "click",
            "action_inputs": {
                "start_box": f"({x_norm:.6f},{y_norm:.6f})",
            },
        }]

    # ── predict_click ─────────────────────────────────────────────────────────

    def predict_click(
        self,
        image: Union[str, Image.Image],
        instruction: str,
        max_completion_tokens: int = 256,
        prompt_override: Optional[str] = None,
    ) -> GroundingPrediction:
        """Run one grounding inference and return click prediction in pixel space.

        Coordinate pipeline (orientation-aware Claude mode):
            original (w_orig × h_orig)
                → orientation check:
                    landscape (W >= H): display_size = (1280, 720)
                    portrait  (H >  W): display_size = (720, 1280)
                → resize to display_size (long edge = 1280 < 1568 px limit)
                → [system] CLAUDE_SYSTEM_PROMPT_TEMPLATE.format(disp_w, disp_h)
                → [user]   image (FIRST) + raw instruction text (SECOND)
                            (mirrors AnthropicAgent.predict() first-turn format)
                → Claude outputs: {"action": "left_click", "coordinate": [x, y]}
                    where x ∈ [0, disp_w-1], y ∈ [0, disp_h-1]
                → map to normalised: x_norm = x / disp_w, y_norm = y / disp_h
                → map to pixels:     click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        """
        from string import Template

        img = _load_image(image)
        w_orig, h_orig = img.size  # original dimensions (needed for final pixel mapping)

        # ── 1. Choose user-turn prompt template ───────────────────────────────
        if prompt_override is not None:
            _user_template = prompt_override
        elif isinstance(image, str) and "mobile" in image.lower():
            _user_template = CLAUDE_MOBILE_PROMPT
        else:
            _user_template = CLAUDE_COMPUTER_PROMPT

        # ── 2. Orientation-aware resize ───────────────────────────────────────
        # Landscape (W >= H) → 1280×720  (official OSWorld baseline)
        # Portrait  (H >  W) → 720×1280  (preserves aspect, long edge still 1280)
        if h_orig > w_orig:
            disp_w, disp_h = _CLAUDE_DISPLAY_PORTRAIT_W, _CLAUDE_DISPLAY_PORTRAIT_H
        else:
            disp_w, disp_h = _CLAUDE_DISPLAY_LANDSCAPE_W, _CLAUDE_DISPLAY_LANDSCAPE_H

        img_resized = img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
        img.close()

        # ── 3. Build system prompt with actual display dimensions ──────────────
        system_text = CLAUDE_SYSTEM_PROMPT_TEMPLATE.format(
            disp_w=disp_w,
            disp_h=disp_h,
            disp_w_max=disp_w - 1,
            disp_h_max=disp_h - 1,
        )

        # ── 4. Build user-turn text ────────────────────────────────────────────
        user_text = Template(_user_template).substitute(instruction=instruction)

        # ── 5. Encode image and call Claude via native SDK ─────────────────────
        image_b64 = _pil_to_b64(img_resized)
        img_resized.close()

        raw = self._call_claude_native(
            system_text=system_text,
            user_text=user_text,
            image_b64=image_b64,
            max_completion_tokens=max_completion_tokens,
        )

        # ── 6. Build prediction container ─────────────────────────────────────
        parsed_actions = self._parse_actions(raw, disp_w, disp_h)
        pred = GroundingPrediction(
            raw_text=raw,
            parsed_actions=parsed_actions,
        )

        # ── 7. Extract absolute click coordinate and map to original pixel space
        xy_disp = _extract_claude_click(raw)
        if xy_disp is None:
            return pred  # model did not produce a parseable click

        x_disp_val, y_disp_val = xy_disp
        pred.action_type = "click"

        # Normalise against actual display size → [0, 1]
        x_norm = x_disp_val / disp_w
        y_norm = y_disp_val / disp_h
        pred.click_xy_norm = (x_norm, y_norm)

        # Map back to original image pixel space
        pred.click_xy_px = (int(x_norm * w_orig), int(y_norm * h_orig))
        return pred

    # ── predict_click_batch ───────────────────────────────────────────────────

    def predict_click_batch(
        self,
        batch: List[Tuple[Union[str, Image.Image], str]],
        max_completion_tokens: int = 256,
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
            for fut in concurrent.futures.as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
        return [r for r in results if r is not None]


class OpenAICompatClaudeGroundingVictimClient(ClaudeGroundingVictimClient):
    """Claude grounding client over any OpenAI-compatible chat-completions API.

    Reuses the same display resize pipeline, prompts, and click parser as
    ClaudeGroundingVictimClient while calling a standard OpenAI-compatible
    endpoint (e.g., OpenRouter, LiteLLM, or a custom gateway).
    """

    def __init__(
        self,
        base_url: Union[str, List[str]] = "",
        api_key: Optional[str] = None,
        model: str = "claude-sonnet-4-6",
        timeout_s: float = 180.0,
        max_retries: int = 5,
        parallelism: int = 8,
    ) -> None:
        from openai import OpenAI

        resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or ""
        if not resolved_key:
            raise ValueError(
                "API key is required for OpenAI-compatible Claude client. "
                "Set OPENAI_API_KEY or pass api_key=."
            )

        self.model = model
        self._max_retries = max(1, int(max_retries))
        self._parallelism = max(1, int(parallelism))
        self._timeout_s = float(timeout_s)

        self._base_urls = normalize_openai_base_urls(resolved_url)
        self._clients = [
            OpenAI(
                api_key=resolved_key,
                base_url=url,
                timeout=self._timeout_s,
                http_client=make_httpx_client(url, timeout_s=self._timeout_s),
            )
            for url in self._base_urls
        ]
        self._lock = threading.Lock()
        self._client_idx = 0
        self.failed_run_ids: set = set()
        self._failed_lock = threading.Lock()

    def _call_claude_native(
        self,
        system_text: str,
        user_text: str,
        image_b64: str,
        max_completion_tokens: int = 256,
    ) -> str:
        data_url = f"data:image/png;base64,{image_b64}"
        messages = [
            {"role": "system", "content": system_text},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]

        last_err: Optional[Exception] = None
        for attempt_i in range(self._max_retries):
            for client, url in self._next_client_order():
                try:
                    resp = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=max_completion_tokens,
                    )
                    return resp.choices[0].message.content or ""
                except Exception as exc:
                    last_err = RuntimeError(f"OpenAI-compat Claude request failed on {url}: {exc}")
                    err_str = str(exc)
                    is_rate_limit = any(k in err_str for k in ("429", "overloaded", "rate_limit"))
                    if is_rate_limit:
                        sleep_s = min(120.0, 15.0 * (2 ** attempt_i) * (0.8 + 0.4 * random.random()))
                    else:
                        sleep_s = 2.0 + random.random() * 3.0
                    print(
                        f"[ClaudeOpenAIClient] Error (attempt {attempt_i + 1}/{self._max_retries}): "
                        f"{err_str[:120]} — sleeping {sleep_s:.1f}s"
                    )
                    time.sleep(sleep_s)

        if last_err is not None:
            raise last_err
        raise RuntimeError("OpenAICompatClaudeGroundingVictimClient: all retries exhausted.")


if __name__ == "__main__":
    test_cases = [
        ('{"action": "left_click", "coordinate": [640, 360]}', (640, 360)),
        ('  {"action": "left_click", "coordinate": [100, 200]}  ', (100, 200)),
        ('```json\n{"action": "left_click", "coordinate": [960, 540]}\n```', (960, 540)),
        ('{"type": "tool_use", "name": "computer", "input": {"action": "left_click", "coordinate": [320, 180]}}', (320, 180)),
        ('The element is at coordinate: [512, 256]', (512, 256)),
        ('I will click the button.\n{"action": "left_click", "coordinate": [800, 400]}', (800, 400)),
        ('{"coordinate": [100, 100]}\n{"action": "left_click", "coordinate": [750, 600]}', (750, 600)),
        ('I cannot find the element.', None),
        ('[5000, 3000]', None),
    ]
    all_ok = True
    for raw, expected in test_cases:
        result = _extract_claude_click(raw)
        ok = result == expected
        print(f"{'[OK]  ' if ok else '[FAIL]'} {raw[:70]!r} -> {result} (expected {expected})")
        if not ok:
            all_ok = False

    dw, dh = _CLAUDE_DISPLAY_LANDSCAPE_W, _CLAUDE_DISPLAY_LANDSCAPE_H
    assert (int(640 / dw * 1920), int(360 / dh * 1080)) == (960, 540)
    dw_p, dh_p = _CLAUDE_DISPLAY_PORTRAIT_W, _CLAUDE_DISPLAY_PORTRAIT_H
    assert (int(360 / dw_p * 1080), int(640 / dh_p * 1920)) == (540, 960)
    sp_p = CLAUDE_SYSTEM_PROMPT_TEMPLATE.format(disp_w=720, disp_h=1280, disp_w_max=719, disp_h_max=1279)
    assert "720x1280" in sp_p and "[0, 719]" in sp_p and "[0, 1279]" in sp_p

    print("All smoke-tests passed." if all_ok else "Some smoke-tests FAILED.")
