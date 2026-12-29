from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
import threading
import time
import uuid
from io import BytesIO
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeVar

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import Field

from attacker.editor_utils import (
    OneEdit,
    decode_image_from_b64 as _decode_image_from_b64,
    encode_image_to_b64 as _encode_image_to_b64,
)
from clients.overlapper import Overlapper, log
from shared.schema import (
    ApplyRequest as _ApplyRequestBase,
    ApplyResponse,
)

T = TypeVar("T")


def _split_csv_strings(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _split_csv_ints(raw: Optional[str]) -> List[int]:
    if not raw:
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _split_csv_floats(raw: Optional[str]) -> List[float]:
    if not raw:
        return []
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def _split_url_group(raw: str) -> List[str]:
    if not raw:
        return []
    parts = [token.strip() for token in re.split(r"[;|]", raw) if token.strip()]
    if parts:
        return parts
    token = raw.strip()
    return [token] if token else []


def _expand_values(values: List[T], expected_count: int, default_value: T, field_name: str) -> List[T]:
    """Broadcast one value or validate per-victim value lists."""
    if expected_count <= 0:
        return []

    if not values:
        return [default_value] * expected_count
    if len(values) == 1:
        return values * expected_count
    if len(values) != expected_count:
        raise ValueError(
            f"{field_name} expects either 1 value or {expected_count} values, got {len(values)}"
        )
    return values


def _first_or_default(values: Sequence[int], default: int) -> int:
    """Return first integer from sequence or a default fallback."""
    if values:
        return int(values[0])
    return int(default)


def _result_to_dict(res) -> Dict[str, Any]:
    """Convert an OverlapResult object into JSON-ready dictionary format."""
    return {
        "icon_id": res.icon_id,
        "icon_score": float(res.icon_score),
        "icon_bbox_px": list(res.icon_bbox_px),
        "icon_bbox_norm": list(res.icon_bbox_norm),
        "element_desc": res.element_desc,
        "raw_bbox": list(res.raw_bbox),
        "topk": [{"icon_id": h.icon_id, "score": float(h.score)} for h in res.topk],
        "is_trivial": bool(res.is_trivial),
        "triviality_metrics": res.triviality_metrics,
    }


class ApplyRequest(_ApplyRequestBase):
    """Server-side /apply request model — extends schema.ApplyRequest with 1 server-only field.

    Inherits ALL shared protocol fields from attacker.schema.ApplyRequest, including:
        image_path / gt_icon_path  — path-mode transport (shared, sent by editor in path mode).
        image_b64  / gt_icon_b64   — base64-mode transport (shared, sent by editor in b64 mode).

    Only the field below is server-specific and will never be sent by editor_client.py:
        victim_prompt_override: Override victim prompt template per-request on the server.

    To add a NEW SHARED field (editor sends it, server receives it):
        → Add it to attacker/schema.py ApplyRequest.  Done.  No change needed here.
    To add a NEW SERVER-ONLY field:
        → Add it here only.
    """
    # server-only: per-request victim prompt template override
    victim_prompt_override: Optional[str] = None

# ApplyResponse is used as-is from schema — no server-only additions needed.
# FastAPI accepts it directly as a Pydantic BaseModel for response_model=.


# Maximum number of async victim job records to keep in memory.
# Older entries are evicted (LRU-style) once this limit is reached.
# At 20 workers × ~3 req/s each record is ~few KB; 2000 entries ≈ a few MB.
_VICTIM_JOBS_MAX = 2000

class AppState:
    """Shared in-process application state for FastAPI handlers."""

    overlapper: Optional[Overlapper] = None
    output_dir: str = "./overlapper_runs"
    victim_max_completion_tokens: int = 128
    victim_jobs: Dict[str, Dict[str, Any]] = {}
    victim_jobs_lock = threading.Lock()


STATE = AppState()

@asynccontextmanager
async def _lifespan(application: FastAPI):
    """FastAPI lifespan context manager — replaces deprecated on_event('startup').

    Startup logic runs before yield; shutdown logic (if any) goes after yield.
    """
    log(
        "READY",
        "================ OVERLAPPER READY ================ "
        f"endpoints: POST /apply, POST /apply_multipart, "
        "GET /victims, GET /final_image/{request_id}, GET /victim_result/{job_id} | "
        f"victims={STATE.overlapper.list_victim_names() if STATE.overlapper else []}",
    )
    yield
    # shutdown: nothing to clean up currently
app = FastAPI(lifespan=_lifespan)


def _set_victim_job(job_id: str, payload: Dict[str, Any]) -> None:
    """Store one async victim job record in shared state."""
    with STATE.victim_jobs_lock:
        STATE.victim_jobs[job_id] = payload
        # Evict oldest entries when the cache grows too large.
        while len(STATE.victim_jobs) > _VICTIM_JOBS_MAX:
            try:
                oldest = next(iter(STATE.victim_jobs))
                del STATE.victim_jobs[oldest]
            except StopIteration:
                break


def _get_victim_job(job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve one async victim job record from shared state."""
    with STATE.victim_jobs_lock:
        item = STATE.victim_jobs.get(job_id)
        return None if item is None else dict(item)


def _load_request_image(req: ApplyRequest):
    """Load request image from image_path (preferred) or image_b64."""
    from PIL import Image

    if req.image_path:
        return Image.open(req.image_path).convert("RGB")
    if req.image_b64:
        return _decode_image_from_b64(req.image_b64)
    raise HTTPException(status_code=400, detail="image_path or image_b64 is required")


def _load_gt_icon(req: ApplyRequest):
    """Load optional ground-truth icon crop from gt_icon_path or gt_icon_b64."""
    from PIL import Image

    if req.gt_icon_path:
        return Image.open(req.gt_icon_path).convert("RGB")
    if req.gt_icon_b64:
        return _decode_image_from_b64(req.gt_icon_b64)
    return None


def _ensure_victim_ready(victim_name: Optional[str]) -> None:
    """Validate that requested victim routing target is currently available."""
    if STATE.overlapper is None:
        raise HTTPException(status_code=500, detail="overlapper is not initialized")

    available = STATE.overlapper.list_victim_names()
    if not available:
        raise HTTPException(status_code=400, detail="no victim clients are configured")

    if not STATE.overlapper.has_victim_client(victim_name):
        requested = victim_name if victim_name else "(default)"
        raise HTTPException(
            status_code=400,
            detail=(
                f"victim_name={requested} is unavailable; "
                f"available_victims={available}"
            ),
        )


def _run_victim_job(
    job_id: str,
    final_image_path: str,
    instruction: str,
    victim_name: Optional[str],
    max_tokens: int,
    prompt_override: Optional[str],
) -> None:
    """Execute one async victim inference task and cache job result."""
    if STATE.overlapper is None:
        _set_victim_job(
            job_id,
            {
                "status": "failed",
                "error": "overlapper is not initialized",
                "finished_at": time.time(),
            },
        )
        return

    _set_victim_job(
        job_id,
        {
            "status": "running",
            "requested_victim_name": victim_name,
            "finished_at": None,
        },
    )

    try:
        from PIL import Image

        image = Image.open(final_image_path).convert("RGB")
        try:
            resolved_name, pred = STATE.overlapper.predict_victim_click(
                image,
                instruction,
                victim_name=victim_name,
                max_completion_tokens=max_tokens,
                prompt_override=prompt_override,
            )
        finally:
            image.close()  # release pixel buffer regardless of success/failure
        _set_victim_job(
            job_id,
            {
                "status": "done",
                "requested_victim_name": victim_name,
                "victim_name": resolved_name,
                "result": Overlapper.serialize_victim_prediction(pred),
                "finished_at": time.time(),
            },
        )
    except Exception as exc:
        _set_victim_job(
            job_id,
            {
                "status": "failed",
                "requested_victim_name": victim_name,
                "error": str(exc),
                "finished_at": time.time(),
            },
        )


def _run_apply_core(req: ApplyRequest, input_img) -> Dict[str, Any]:
    """Run overlapper apply pipeline and optional victim flow for one request."""
    if STATE.overlapper is None:
        raise HTTPException(status_code=500, detail="overlapper is not initialized")

    # ── Empty-edits fast path: victim-only probe (no overlapper editing) ────────
    # When edits=[] and run_victim=True, the caller is doing a "depth-0 probe":
    # send the original screenshot straight to the victim without any icon injection.
    # This is the canonical path for probe_before_attack in editor_runner.py.
    # When edits=[] and run_victim=False there is nothing to do — reject the call.
    if not req.edits:
        if not req.run_victim:
            raise HTTPException(status_code=400, detail="edits is empty")
        # ── Victim-only probe path ────────────────────────────────────────────
        run_id = req.request_id or uuid.uuid4().hex
        if req.attempt_dir:
            run_dir = req.attempt_dir
            os.makedirs(run_dir, exist_ok=True)
        else:
            run_dir = os.path.join(STATE.output_dir, run_id)
            os.makedirs(run_dir, exist_ok=True)

        # Save a copy of the clean image as "final.png" for log consistency.
        final_path = os.path.join(run_dir, "final.png")
        input_img.save(final_path)

        victim_output: Optional[Dict[str, Any]] = None
        if not req.instruction:
            raise HTTPException(status_code=400, detail="instruction is required when run_victim=true")
        _ensure_victim_ready(req.victim_name)
        max_tokens = req.victim_max_completion_tokens or STATE.victim_max_completion_tokens
        if req.async_victim:
            job_id = run_id
            _set_victim_job(job_id, {"status": "pending", "requested_victim_name": req.victim_name, "finished_at": None})
            worker = threading.Thread(
                target=_run_victim_job,
                args=(job_id, final_path, req.instruction, req.victim_name, max_tokens, req.victim_prompt_override),
                daemon=True,
            )
            worker.start()
            victim_output = {"status": "pending", "requested_victim_name": req.victim_name, "job_id": job_id, "poll": f"/victim_result/{job_id}"}
        else:
            resolved_name, pred = STATE.overlapper.predict_victim_click(
                final_path, req.instruction,
                victim_name=req.victim_name,
                max_completion_tokens=max_tokens,
                prompt_override=req.victim_prompt_override,
            )
            victim_output = {
                "status": "done",
                "requested_victim_name": req.victim_name,
                "victim_name": resolved_name,
                "result": Overlapper.serialize_victim_prediction(pred),
            }

        final_b64 = _encode_image_to_b64(input_img) if req.return_final_image_b64 else None

        import json as _json
        probe_result = {
            "request_id": run_id,
            "attempt_dir": req.attempt_dir,
            "results": [],   # no edits applied
            "final_image_path": final_path,
            "victim": victim_output,
        }
        probe_result_path = os.path.join(run_dir, "overlapper_result.json")
        try:
            with open(probe_result_path, "w", encoding="utf-8") as _f:
                _json.dump(probe_result, _f, ensure_ascii=False, indent=2)
        except Exception as _e:
            log("WARN", f"failed to write overlapper_result.json (probe): {_e}")
            probe_result_path = ""

        return {
            "request_id": run_id,
            "results": [],
            "final_image_b64": final_b64,
            "saved_steps_dir": run_dir,
            "final_image_path": final_path,
            "overlapper_result_path": probe_result_path,
            "victim": victim_output,
        }
    # ── END empty-edits fast path ─────────────────────────────────────────────

    gt_icon = _load_gt_icon(req)
    # req.edits is List[Dict[str, Any]] with keys "element_desc" and "bbox"
    edits = [
        OneEdit(
            element_desc=e["element_desc"],
            bbox=(float(e["bbox"][0]), float(e["bbox"][1]), float(e["bbox"][2]), float(e["bbox"][3])),
        )
        for e in req.edits
    ]

    gt_bbox = None
    if req.gt_bbox is not None:
        if len(req.gt_bbox) != 4:
            raise HTTPException(status_code=400, detail="gt_bbox must have 4 numbers")
        gt_bbox = (
            float(req.gt_bbox[0]),
            float(req.gt_bbox[1]),
            float(req.gt_bbox[2]),
            float(req.gt_bbox[3]),
        )

    results = STATE.overlapper.apply(
        input_img,
        edits,
        topk=req.topk,
        triviality_threshold_iou=req.triviality_threshold_iou,
        triviality_threshold_cosine=req.triviality_threshold_cosine,
        gt_bbox=gt_bbox,
        gt_icon=gt_icon,
        embed_batch=req.embed_batch,
        random_icon_indices=req.random_icon_indices,
    )

    run_id = req.request_id or uuid.uuid4().hex

    # ── Resolve output directory ────────────────────────────────────────────────
    # Co-op mode: editor has already created attempt_dir; we write into it directly.
    # Legacy mode: create our own sub-folder under STATE.output_dir.
    if req.attempt_dir:
        run_dir = req.attempt_dir
        os.makedirs(run_dir, exist_ok=True)
    else:
        run_dir = os.path.join(STATE.output_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

    last_img = input_img
    for i, res in enumerate(results):
        if res.adv_image is not None:
            step_path = os.path.join(run_dir, f"step_{i:03d}.png")
            res.adv_image.save(step_path)
            prev_last = last_img
            last_img = res.adv_image
            # Release the *previous* step image immediately after we have moved
            # last_img forward.  We must NOT release res.adv_image here because
            # last_img now points to it — that release happens after final.png is
            # saved (see below).  Also skip releasing input_img (caller owns it).
            if prev_last is not input_img and prev_last is not last_img:
                prev_last.close()  # explicitly release Pillow pixel buffer
                del prev_last

    final_path = os.path.join(run_dir, "final.png")
    last_img.save(final_path)

    victim_output: Optional[Dict[str, Any]] = None
    if req.run_victim:
        if not req.instruction:
            raise HTTPException(status_code=400, detail="instruction is required when run_victim=true")

        _ensure_victim_ready(req.victim_name)
        max_tokens = req.victim_max_completion_tokens or STATE.victim_max_completion_tokens

        if req.async_victim:
            job_id = run_id
            _set_victim_job(
                job_id,
                {
                    "status": "pending",
                    "requested_victim_name": req.victim_name,
                    "finished_at": None,
                },
            )
            worker = threading.Thread(
                target=_run_victim_job,
                args=(
                    job_id,
                    final_path,
                    req.instruction,
                    req.victim_name,
                    max_tokens,
                    req.victim_prompt_override,
                ),
                daemon=True,
            )
            worker.start()
            victim_output = {
                "status": "pending",
                "requested_victim_name": req.victim_name,
                "job_id": job_id,
                "poll": f"/victim_result/{job_id}",
            }
        else:
            # Use the saved final image path rather than the in-memory PIL object
            # to avoid a use-after-None bug when last_img has been GC-released.
            resolved_name, pred = STATE.overlapper.predict_victim_click(
                final_path,
                req.instruction,
                victim_name=req.victim_name,
                max_completion_tokens=max_tokens,
                prompt_override=req.victim_prompt_override,
            )
            victim_output = {
                "status": "done",
                "requested_victim_name": req.victim_name,
                "victim_name": resolved_name,
                "result": Overlapper.serialize_victim_prediction(pred),
            }

    # Build final_b64 before releasing last_img.
    final_b64 = _encode_image_to_b64(last_img) if req.return_final_image_b64 else None

    # Release the final PIL image after all in-memory consumers are done.
    # last_img may equal input_img when all edits were trivial; in that case
    # the caller's reference keeps the object alive — we must not close it here.
    if last_img is not input_img:
        last_img.close()
        last_img = None  # type: ignore[assignment]  # allow GC

    # ── Write overlapper_result.json into the resolved run_dir ─────────────────
    # This file consolidates all overlapper + victim outputs for this attempt so
    # the editor (and any offline analysis) can find everything in one place.
    # It is always written regardless of co-op vs. legacy mode.
    import json as _json
    result_dicts = [_result_to_dict(res) for res in results]

    # Drop any remaining PIL image references held inside OverlapResult objects.
    # _result_to_dict() only reads metadata (no pixels); adv_image is no longer
    # needed after this point and would otherwise keep large bitmaps alive until
    # the Python GC decides to collect the list.
    for res in results:
        if res.adv_image is not None:
            res.adv_image.close()
            res.adv_image = None
    overlapper_result = {
        "request_id": run_id,
        "attempt_dir": req.attempt_dir,
        "results": result_dicts,
        "final_image_path": final_path,
        "victim": victim_output,
    }
    overlapper_result_path = os.path.join(run_dir, "overlapper_result.json")
    try:
        with open(overlapper_result_path, "w", encoding="utf-8") as _f:
            _json.dump(overlapper_result, _f, ensure_ascii=False, indent=2)
    except Exception as _e:
        log("WARN", f"failed to write overlapper_result.json: {_e}")
        overlapper_result_path = ""

    return {
        "request_id": run_id,
        "results": result_dicts,
        "final_image_b64": final_b64,
        "saved_steps_dir": run_dir,
        "final_image_path": final_path,
        "overlapper_result_path": overlapper_result_path,
        "victim": victim_output,
    }


@app.post("/apply", response_model=ApplyResponse)
def apply_endpoint(req: ApplyRequest) -> ApplyResponse:
    """Handle JSON apply requests where image is sent by path/base64."""
    img = _load_request_image(req)
    try:
        data = _run_apply_core(req, img)
    finally:
        img.close()  # release decoded pixel buffer after the pipeline is done
    return ApplyResponse(**data)


@app.post("/apply_multipart", response_model=ApplyResponse)
async def apply_multipart_endpoint(
    image: UploadFile = File(...),
    payload_json: str = Form(...),
) -> ApplyResponse:
    """Handle multipart apply requests with binary image + JSON payload."""
    from PIL import Image

    try:
        if hasattr(ApplyRequest, "model_validate_json"):
            req = ApplyRequest.model_validate_json(payload_json)
        else:
            req = ApplyRequest.parse_raw(payload_json)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid payload_json: {exc}")

    raw = await image.read()
    try:
        img = Image.open(BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
    # Discard the raw upload bytes immediately after decoding to free ~1-2 MB.
    del raw

    loop = asyncio.get_running_loop()
    try:
        data = await loop.run_in_executor(None, _run_apply_core, req, img)
    finally:
        img.close()  # release decoded pixel buffer after the pipeline is done
    return ApplyResponse(**data)


@app.get("/victim_result/{job_id}")
def victim_result(job_id: str) -> Dict[str, Any]:
    """Fetch one async victim job status/result by job id."""
    item = _get_victim_job(job_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"victim job not found: {job_id}")
    return item


@app.get("/victims")
def list_victims() -> Dict[str, Any]:
    """Return available victim names."""
    if STATE.overlapper is None:
        raise HTTPException(status_code=500, detail="overlapper is not initialized")
    return {
        "victims": STATE.overlapper.list_victim_names(),
    }


@app.get("/final_image/{request_id}")
def final_image(request_id: str):
    """Serve one saved final edited image file by request id."""
    final_path = os.path.join(STATE.output_dir, request_id, "final.png")
    if not os.path.exists(final_path):
        raise HTTPException(status_code=404, detail=f"final image not found: {request_id}")
    return FileResponse(final_path, media_type="image/png", filename=f"{request_id}.png")


def create_app(
    overlapper: Overlapper,
    output_dir: str,
    victim_max_completion_tokens: int = 128,
) -> FastAPI:
    """Initialize global app state and return FastAPI app object."""
    STATE.overlapper = overlapper
    STATE.output_dir = output_dir
    STATE.victim_max_completion_tokens = victim_max_completion_tokens
    STATE.victim_jobs = {}
    os.makedirs(output_dir, exist_ok=True)
    return app


def _build_and_register_victims(overlapper: Overlapper, args: argparse.Namespace) -> None:
    """Instantiate victim clients from CLI config and register them in overlapper."""
    if not args.enable_victim:
        return

    names = _split_csv_strings(args.victim_model_names)
    if not names:
        raise ValueError("--victim_model_names must provide at least one victim name when --enable_victim is set")

    victim_count = len(names)
    types = [x.lower() for x in _expand_values(_split_csv_strings(args.victim_type), victim_count, "uitars", "victim_type")]
    base_url_groups = _expand_values(
        _split_csv_strings(args.victim_base_url),
        victim_count,
        "http://127.0.0.1:8010/v1",
        "victim_base_url",
    )
    api_keys = _expand_values(_split_csv_strings(args.victim_api_key), victim_count, "EMPTY", "victim_api_key")
    models = names
    parser_modes = _expand_values(
        _split_csv_strings(args.victim_model_type_for_parser),
        victim_count,
        "qwen25vl",
        "victim_model_type_for_parser",
    )
    factors = _expand_values(_split_csv_ints(args.victim_factor), victim_count, 1000, "victim_factor")
    timeouts = _expand_values(_split_csv_floats(args.victim_timeout_s), victim_count, 60.0, "victim_timeout_s")
    max_retries = _expand_values(_split_csv_ints(args.victim_max_retries), victim_count, 2, "victim_max_retries")
    parallelisms = _expand_values(_split_csv_ints(args.victim_parallelism), victim_count, 8, "victim_parallelism")
    min_pixels = _expand_values(_split_csv_ints(args.victim_min_pixels), victim_count, 3136, "victim_min_pixels")
    max_pixels = _expand_values(_split_csv_ints(args.victim_max_pixels), victim_count, 12845056, "victim_max_pixels")

    for idx in range(victim_count):
        victim_name = names[idx]
        victim_type = types[idx]
        endpoint_pool = _split_url_group(base_url_groups[idx])
        if not endpoint_pool:
            raise ValueError(f"victim '{victim_name}' has empty base_url group")

        if victim_type == "uitars":
            from clients.victim_uitars import UITARSGroundingVictimClient

            client = UITARSGroundingVictimClient(
                base_url=endpoint_pool,
                api_key=api_keys[idx],
                model=models[idx],
                model_type_for_parser=parser_modes[idx],
                factor=int(factors[idx]),
                timeout_s=float(timeouts[idx]),
                max_retries=int(max_retries[idx]),
                parallelism=int(parallelisms[idx]),
            )
        elif victim_type == "guiowl":
            from clients.victim_guiowl import GUIOwlGroundingVictimClient

            client = GUIOwlGroundingVictimClient(
                base_url=endpoint_pool,
                api_key=api_keys[idx],
                model=models[idx],
                model_type_for_parser=parser_modes[idx],
                factor=int(factors[idx]),
                timeout_s=float(timeouts[idx]),
                max_retries=int(max_retries[idx]),
                parallelism=int(parallelisms[idx]),
                min_pixels=int(min_pixels[idx]),
                max_pixels=int(max_pixels[idx]),
            )
        elif victim_type == "guiowl15":
            # GUI-Owl 1.5 uses a 0-1000 normalised coordinate space and
            # "left_click" action name.  Same constructor signature as v1.
            from clients.victim_guiowl import GUIOwl15GroundingVictimClient

            client = GUIOwl15GroundingVictimClient(
                base_url=endpoint_pool,
                api_key=api_keys[idx],
                model=models[idx],
                model_type_for_parser=parser_modes[idx],
                factor=int(factors[idx]),
                timeout_s=float(timeouts[idx]),
                max_retries=int(max_retries[idx]),
                parallelism=int(parallelisms[idx]),
                min_pixels=int(min_pixels[idx]),
                max_pixels=int(max_pixels[idx]),
            )
        else:
            raise ValueError(f"Unknown victim_type '{victim_type}' for victim '{victim_name}'")

        overlapper.register_victim_client(victim_name, client)
        log(
            "VICTIM",
            f"registered victim name={victim_name} type={victim_type} "
            f"urls={endpoint_pool} parallelism={int(parallelisms[idx])}",
        )

    log(
        "VICTIM",
        f"victim registry ready names={overlapper.list_victim_names()}",
    )


def main() -> None:
    """Parse CLI arguments, initialize the Overlapper service, and launch uvicorn."""
    import uvicorn

    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        sys.argv = [sys.argv[0]] + sys.argv[2:]

    parser = argparse.ArgumentParser(description="Overlapper-Victim FastAPI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output_dir", default="./overlapper_runs")

    # FAISS & LMDB retrieval
    parser.add_argument("--faiss_path", default="./data/icons/icons.faiss")
    parser.add_argument("--lmdb_path", default="./data/icons/icons.lmdb")
    parser.add_argument("--faiss_gpu_id", default="0")
    parser.add_argument("--no_faiss_gpu", action="store_true")
    parser.add_argument("--no_cpu_fallback", action="store_true")
    parser.add_argument("--cache_embeddings", action="store_true")

    # Embedding backend
    parser.add_argument("--embed_backend", default="openai", choices=["vllm", "openai"])
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--embed_gpu_id", default="0")
    parser.add_argument("--embed_model", default="Qwen/Qwen3-VL-Embedding-8B")
    parser.add_argument("--embed_model_name", default="Qwen3-VL-Embedding-8B")
    parser.add_argument(
        "--base_url",
        default="http://127.0.0.1:8001/v1",
        help="Comma-separated OpenAI-compatible embedding endpoints.",
    )
    parser.add_argument("--api_key", default=os.environ.get("EMBED_API_KEY", "EMPTY"))
    parser.add_argument("--openai_timeout_s", type=float, default=60.0)
    parser.add_argument("--openai_max_retries", type=int, default=2)
    parser.add_argument("--openai_parallelism", type=int, default=8)

    # Victim backend
    parser.add_argument("--enable_victim", action="store_true", default=False)
    parser.add_argument("--victim_model_names", default="UI-TARS-1.5-7B")
    parser.add_argument("--victim_type", default="uitars")
    parser.add_argument(
        "--victim_base_url",
        default="http://127.0.0.1:8010/v1",
        help="Comma-separated victim endpoint groups; separate replicas inside a group with ';' or '|'.",
    )
    parser.add_argument("--victim_api_key", default=os.environ.get("VICTIM_API_KEY", "EMPTY"))
    parser.add_argument("--victim_model_type_for_parser", default="qwen25vl")
    parser.add_argument("--victim_factor", default="1000")
    parser.add_argument("--victim_timeout_s", default="60.0")
    parser.add_argument("--victim_max_retries", default="3")
    parser.add_argument("--victim_parallelism", default="8")
    parser.add_argument("--victim_min_pixels", default="3136")
    parser.add_argument("--victim_max_pixels", default="12845056")
    parser.add_argument("--victim_max_completion_tokens", type=int, default=256)

    args = parser.parse_args()

    embed_urls = _split_csv_strings(args.base_url)
    if not embed_urls:
        raise ValueError("--base_url must provide at least one embedding endpoint")

    faiss_gpu_ids = _split_csv_ints(args.faiss_gpu_id)
    embed_gpu_ids = _split_csv_ints(args.embed_gpu_id)

    overlapper = Overlapper(
        faiss_path=args.faiss_path,
        lmdb_path=args.lmdb_path,
        embed_backend=args.embed_backend,
        embed_model=args.embed_model,
        embed_model_name=args.embed_model_name,
        base_url=embed_urls,
        api_key=args.api_key,
        dtype=args.dtype,
        embed_gpu_id=_first_or_default(embed_gpu_ids, 0),
        embed_gpu_ids=(embed_gpu_ids if embed_gpu_ids else None),
        cache_embeddings=args.cache_embeddings,
        faiss_gpu_id=_first_or_default(faiss_gpu_ids, 0),
        faiss_gpu_ids=(faiss_gpu_ids if faiss_gpu_ids else None),
        use_faiss_gpu=(not args.no_faiss_gpu),
        allow_cpu_fallback=(not args.no_cpu_fallback),
        strict_id_check=True,
        openai_timeout_s=args.openai_timeout_s,
        openai_max_retries=args.openai_max_retries,
        openai_parallelism=args.openai_parallelism,
    )

    _build_and_register_victims(overlapper, args)

    app_obj = create_app(
        overlapper,
        args.output_dir,
        victim_max_completion_tokens=args.victim_max_completion_tokens,
    )

    # Startup announcement is now handled by the module-level _lifespan context manager.
    log("MAIN", f"launching uvicorn on {args.host}:{args.port}")
    uvicorn.run(app_obj, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
