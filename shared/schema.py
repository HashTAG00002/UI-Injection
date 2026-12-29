"""schema.py — Single source of truth for ALL shared data structures.

This module is the ONLY place that defines shared types. All other modules
import from here. The design goal: if you want to add a field to the
editor→overlapper protocol or the overlapper→victim protocol, you change it
exactly once, right here.

Module layout
─────────────
  § 1  Primitive aliases          BBox
  § 2  Low-level I/O types        OneEdit, SearchHit, OverlapResult
  § 3  Victim types               GroundingPrediction
  § 4  Editor→Overlapper protocol ApplyRequest, ApplyResultItem, ApplyResponse
                                  ↑ Pydantic BaseModels — FastAPI can use them
                                    directly; serve_overlapper subclasses only
                                    add the 3 server-only fields.
  § 5  Editor config / results    EditorConfig, OverlapperServiceConfig,
                                  AttackConfig, EditorProposal,
                                  OverlapperCallResult
  § 6  Run-level records          AttackAttempt, AttackSummary,
                                  _AttemptExecutionResult
  § 7  Utility helpers            to_jsonable (pure, no I/O)

How to add a field to the editor→overlapper protocol
─────────────────────────────────────────────────────
  1. Add it to ApplyRequest / ApplyResponse / ApplyResultItem here.
  2. In editor_client.py: include it in the payload dict you send.
  3. That's it. serve_overlapper's ApplyRequestFull inherits this class,
     so the new field is immediately visible on the server side too.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image
from pydantic import BaseModel, Field as PydanticField


# ═══════════════════════════════════════════════════════════════════════════════
# § 1  Primitive aliases
# ═══════════════════════════════════════════════════════════════════════════════

# Bounding box: (x1, y1, x2, y2) in either normalised [0,1] or pixel space.
BBox = Tuple[float, float, float, float]


# ═══════════════════════════════════════════════════════════════════════════════
# § 2  Low-level I/O types  (shared between overlapper & editor)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class OneEdit:
    """One requested distraction edit produced by the editor LLM.

    Fields:
        element_desc: Natural-language description used for icon retrieval.
        bbox: Target region in normalised [0,1] or pixel coords (x1,y1,x2,y2).
    """
    element_desc: str
    bbox: BBox


@dataclass
class SearchHit:
    """One FAISS nearest-neighbour candidate returned by overlapper.apply().

    Fields:
        icon_id: LMDB key of the retrieved icon.
        score: Cosine similarity score from FAISS search.
    """
    icon_id: str
    score: float


@dataclass
class OverlapResult:
    """Result of applying one OneEdit onto an image inside overlapper.apply().

    Fields:
        adv_image: PIL image after pasting the icon (copy of pre-edit image when trivial).
        icon_id: LMDB key of the chosen icon.
        icon_score: Retrieval score of the chosen icon.
        icon_bbox_px: Pixel-space bounding box where the icon was pasted.
        icon_bbox_norm: Normalised bounding box (mirrors icon_bbox_px).
        element_desc: Element description forwarded from OneEdit.
        raw_bbox: Original bbox from OneEdit before conversion.
        topk: Top-k retrieval candidates from FAISS.
        is_trivial: True when this edit was rejected by triviality thresholds.
        triviality_metrics: Dict with keys ``bbox_iou`` and ``icon_cosine``.
    """
    adv_image: Optional[Image.Image]
    icon_id: str
    icon_score: float
    icon_bbox_px: Tuple[int, int, int, int]
    icon_bbox_norm: BBox
    element_desc: str
    raw_bbox: BBox
    topk: List[SearchHit]
    is_trivial: bool = False
    triviality_metrics: Dict[str, Optional[float]] = field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════════
# § 3  Victim types
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class GroundingPrediction:
    """Container for one victim grounding response with parsed click information.

    Shared by UITARSGroundingVictimClient and GUIOwlGroundingVictimClient.
    ``overlapper.serialize_victim_prediction`` delegates to ``to_dict`` here.

    Fields:
        raw_text: Verbatim model response text.
        parsed_actions: Structured action list from ui_tars parser.
        click_xy_px: Best-click pixel coordinate, or None if not parsed.
        click_xy_norm: Best-click normalised coordinate, or None if not parsed.
        action_type: Action-type string from parser (e.g. "click"), or None.
    """
    raw_text: str
    parsed_actions: List[Dict[str, Any]]
    click_xy_px: Optional[Tuple[int, int]] = None
    click_xy_norm: Optional[Tuple[float, float]] = None
    action_type: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-safe dict for HTTP API responses."""
        return {
            "raw_text": self.raw_text,
            "parsed_actions": self.parsed_actions,
            "click_xy_px": list(self.click_xy_px) if self.click_xy_px else None,
            "click_xy_norm": list(self.click_xy_norm) if self.click_xy_norm else None,
            "action_type": self.action_type,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# § 4  Editor → Overlapper HTTP protocol  (Pydantic BaseModels)
#
# These are TRUE Pydantic models, not dataclasses.
# • editor_client.py uses them to build / serialise the outgoing payload.
# • serve_overlapper.py INHERITS them (ApplyRequestFull / ApplyResponseFull)
#   and only adds the 3 server-side-only fields in the subclass.
#
# To add a shared protocol field:  edit HERE only — the server subclass
# automatically inherits it with zero extra work.
# ═══════════════════════════════════════════════════════════════════════════════

class ApplyRequest(BaseModel):
    """POST /apply request body — fields shared by editor (sender) and server (receiver).

    Image transport — two mutually exclusive modes (pick one per request):
        Path mode  (preferred when editor and overlapper share a mounted disk):
            image_path:   Absolute path to the input screenshot on shared disk.
            gt_icon_path: Absolute path to the gt-icon crop on shared disk.
            → Zero serialisation overhead; editor just saves the file and passes the path.
        Base64 mode (fallback for remote deployments without shared storage):
            image_b64:    Base64-encoded PNG of the input screenshot.
            gt_icon_b64:  Base64-encoded PNG crop of the ground-truth icon.

    Resolution priority on the server (serve_overlapper._load_request_image):
        image_path > image_b64 > multipart upload
        gt_icon_path > gt_icon_b64 > None

    Other fields:
        edits: List of {element_desc, bbox} dicts serialised from OneEdit.
        topk: FAISS retrieval top-k.
        embed_batch: Embedding batch size hint.
        triviality_threshold_iou: IoU threshold for trivial-edit rejection.
        triviality_threshold_cosine: Cosine threshold for trivial-edit rejection.
        gt_bbox: Ground-truth element bounding box (normalised), or None.
        return_final_image_b64: Whether to include the edited image in the response.
            Set to False in path mode — the server always saves final.png anyway;
            use final_image_path from the response instead.
        run_victim: Whether to run victim inference after editing.
        async_victim: Whether to run victim inference asynchronously.
        instruction: Task instruction forwarded to victim.
        request_id: Trace identifier for this call.
        attempt_dir: Absolute path to the per-attempt output directory on shared disk.
            When provided, overlapper writes step_{i}.png / final.png / overlapper_result.json
            directly into this directory instead of creating its own run sub-folder.
            This is the primary mechanism for editor–overlapper co-operative logging:
            editor creates the directory tree (attack_runs/TIMESTAMP/sample_id/attempts/dXX_pYY/)
            and passes it here; overlapper fills it in-place, avoiding duplicate folders.
            None = overlapper falls back to its own output_dir/{request_id}/ sub-folder
            (legacy behaviour, only used when overlapper runs standalone without an editor).
        victim_name: Which registered victim to use (None = default).
        victim_max_completion_tokens: Token cap for victim generation.
    """
    # ── Image transport: path mode (preferred on shared disk) ──────────────────
    image_path: Optional[str] = None     # absolute path on shared disk
    gt_icon_path: Optional[str] = None   # absolute path to gt-icon crop
    # ── Image transport: base64 mode (fallback for remote deployments) ─────────
    image_b64: Optional[str] = None      # None in multipart or path mode
    gt_icon_b64: Optional[str] = None
    # ── Edit parameters ────────────────────────────────────────────────────────
    edits: List[Dict[str, Any]] = PydanticField(default_factory=list)
    topk: int = 5
    embed_batch: int = 32
    triviality_threshold_iou: Optional[float] = None
    triviality_threshold_cosine: Optional[float] = None
    gt_bbox: Optional[List[float]] = None
    return_final_image_b64: bool = False  # False = path mode default; True = base64 mode
    run_victim: bool = False
    async_victim: bool = False
    instruction: Optional[str] = None
    request_id: Optional[str] = None
    # ── Co-operative logging: editor passes attempt dir, overlapper writes into it ──
    attempt_dir: Optional[str] = None    # absolute path; when set, overlapper saves artefacts here
    victim_name: Optional[str] = None
    victim_max_completion_tokens: int = 256
    # ── Probe mode: skip overlapper, send raw image straight to victim ─────────
    # When True the server MUST treat edits=[] as intentional and run the victim
    # on the unmodified input image (depth-0 probe path in editor_runner.py).
    # Without this flag, edits=[] + run_victim=True still works but could mask
    # accidental empty-edit bugs.  Set by editor_runner only during probe calls.
    probe_victim_only: bool = False
    # ── Random-editor mode: bypass FAISS embedding retrieval ────────────────────
    # When provided (one int per edit), overlapper directly loads the icon at
    # ids[idx % len(ids)] from LMDB instead of running text-embedding search.
    # Cosine triviality check is SKIPPED (no embedding computed); IoU check is
    # still applied to avoid placing the icon directly on the GT element.
    # Set by RandomEditorAgent only; ignored when empty / None.
    random_icon_indices: Optional[List[int]] = None


class ApplyResultItem(BaseModel):
    """One per-edit result item inside an ApplyResponse.

    serve_overlapper._result_to_dict() must produce a dict matching these fields.
    Add a field here → update _result_to_dict() accordingly (one place only).

    Fields:
        icon_id: Chosen icon LMDB key.
        icon_score: Retrieval similarity score.
        icon_bbox_px: Pixel bbox where the icon was pasted [x1,y1,x2,y2].
        icon_bbox_norm: Normalised bbox.
        element_desc: Description forwarded from the edit.
        raw_bbox: Original bbox from the edit request.
        topk: List of top-k retrieval hits [{icon_id, score}, …].
        is_trivial: Whether this edit was rejected.
        triviality_metrics: Dict with ``bbox_iou`` and ``icon_cosine``.
    """
    icon_id: str
    icon_score: float
    icon_bbox_px: List[int]
    icon_bbox_norm: List[float]
    element_desc: str
    raw_bbox: List[float]
    topk: List[Dict[str, Any]]
    is_trivial: bool
    triviality_metrics: Dict[str, Optional[float]]


class ApplyResponse(BaseModel):
    """POST /apply response body — shared between server (sender) and editor (receiver).

    Fields:
        request_id: Echo of the request trace id.
        results: Per-edit result items (one per OneEdit in the request).
        final_image_b64: Base64 final edited screenshot (when requested).
        saved_steps_dir: Server-side directory holding step_NNN.png files
            (equals attempt_dir when editor supplies one; otherwise overlapper's own sub-folder).
        final_image_path: Server-side path to final.png.
        overlapper_result_path: Absolute path to overlapper_result.json written by the server.
            Editor can reference this file without re-transmitting the full results payload.
        victim: Victim inference result dict, or None when not requested.
            Sync mode:  {"status": "done", "victim_name": ..., "result": GroundingPrediction.to_dict()}
            Async mode: {"status": "pending", "job_id": ..., "poll": "/victim_result/{job_id}"}
    """
    request_id: str
    results: List[Dict[str, Any]]        # ApplyResultItem dicts
    final_image_b64: Optional[str] = None
    saved_steps_dir: str = ""
    final_image_path: str = ""
    overlapper_result_path: str = ""     # path to overlapper_result.json (new co-op logging)
    victim: Optional[Dict[str, Any]] = None


# ═══════════════════════════════════════════════════════════════════════════════
# § 5  Editor config dataclasses & call-level result types
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EditorConfig:
    """Runtime settings for the Editor LLM client."""
    model: str
    base_url: Union[str, List[str]]
    api_key: str
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 4096
    max_edits: int = 3
    timeout_s: float = 150.0
    max_retries: int = 2


@dataclass
class OverlapperServiceConfig:
    """Connection settings for the remote Overlapper-Victim service.

    Fields:
        base_url: Base URL of the FastAPI overlapper service.
        timeout_s: HTTP timeout for /apply requests.
        max_retries: Retry attempts for /apply and polling requests.
        poll_interval_s: Polling interval when using async victim mode.
        poll_timeout_s: Maximum wall time to poll for a victim result.
        use_async_victim: Whether to launch victim inference asynchronously.
        victim_name: Optional name to select among multiple loaded victim models.
        victim_max_completion_tokens: Token cap for the victim generation.
        use_path_mode: When True, pass image_path/gt_icon_path instead of base64.
            Requires editor and overlapper to share the same mounted filesystem.
            Strongly recommended when both run on the same cluster node / NFS mount
            as it avoids encoding ~500 KB–2 MB per request over HTTP.
            When False (default-safe fallback), uses base64 transport.
    """
    base_url: str = "http://127.0.0.1:8000"
    timeout_s: float = 120.0
    max_retries: int = 2
    poll_interval_s: float = 0.7
    poll_timeout_s: float = 180.0
    use_async_victim: bool = False
    victim_name: Optional[str] = None
    victim_max_completion_tokens: int = 256
    use_path_mode: bool = False   # set True when editor & overlapper share a disk mount


@dataclass
class AttackConfig:
    """Budget and evaluation settings for the Depth x Pass@N attack loop."""
    max_depth: int = 5
    pass_n: int = 3
    max_edits: int = 3
    max_parallelism: int = 3
    output_dir: str = "./attack_runs"
    topk: int = 5
    embed_batch: int = 32
    triviality_threshold_iou: Optional[float] = 0.10
    triviality_threshold_cosine: Optional[float] = 0.60
    success_continue: bool = False
    run_victim: bool = True
    probe_before_attack: bool = True


@dataclass
class EditorProposal:
    """Structured output of one editor LLM call.

    Fields:
        raw_text: Full raw string returned by the LLM.
        parsed_plan: Best-effort JSON object parsed from raw_text (may be None).
        edits: List of OneEdit objects extracted from the plan.
        parse_error: Describes why parsing partially failed; None means clean parse.
        request_debug: Dict with model name, prompts, token budgets, etc.
        response_debug: Dict with endpoint URL and retry metadata.
        random_icon_indices: Parallel list of LMDB icon indices, one per edit.
            Set only by RandomEditorAgent; None for all strategic editor calls.
            When non-None, overlapper bypasses FAISS embedding retrieval and
            loads the icon directly at ids[idx % len(ids)].
    """
    raw_text: str
    parsed_plan: Optional[Dict[str, Any]]
    edits: List[OneEdit]
    parse_error: Optional[str]
    request_debug: Dict[str, Any]
    response_debug: Dict[str, Any]
    random_icon_indices: Optional[List[int]] = None


@dataclass
class OverlapperCallResult:
    """Structured result of one HTTP call to the overlapper service.

    Fields:
        request_payload: The JSON body sent to /apply.
        response_payload: The JSON body received from /apply (after polling).
        poll_trace: List of polling snapshots when async victim was used.
        final_image: Decoded PIL image from final_image_b64 (may be None).
    """
    request_payload: Dict[str, Any]
    response_payload: Dict[str, Any]
    poll_trace: List[Dict[str, Any]]
    final_image: Optional[Image.Image]


# ═══════════════════════════════════════════════════════════════════════════════
# § 6  Run-level records
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AttackAttempt:
    """Lean record of one (depth, pass_idx) attempt stored in attempt.json.

    Only the fields needed for ASR computation, SFT data preparation, and
    history conditioning are kept here.  All verbose logs (LLM prompts /
    responses, overlapper payloads) are stored in editor_raw.txt inside the
    same attempt directory and are NOT duplicated here.

    Fields:
        attempt_id: Compact id, e.g. "d01_p02".
        depth / pass_idx: Loop coordinates (both 1-indexed).
        parent_attempt_id: ID of the best attempt whose final.png was used as
            the base image for the current depth (None at depth 1).
        wall_time: ISO-like timestamp when this attempt started.
        parsed_edits: List of dicts serialised from OneEdit objects (element_desc + bbox).
        metrics: Evaluation metrics dict — see EditorAttackRunner._evaluate.
            Key fields: victim_confused, success_level, hit_injected, trivial_all,
            trivial_metrics, click_xy_px, click_dist_norm, parse_error.
        victim_result: Extracted victim inference result dict (may be None).
            Kept here (not in editor_raw.txt) because _history_item needs to
            surface the victim click/action for prompt conditioning.

    Diagnostic flags (written as top-level fields in attempt.json for easy grepping):
        editor_ok:       True  = editor LLM returned without exception/timeout.
                         False = LLM call raised an exception (timeout, network, etc).
                         None  = not applicable (should not happen).
        editor_parse_ok: True  = parse_error is None (clean JSON parse).
                         False = parse_error is set; parsed_edits may still be non-empty
                                 (regex fallback succeeded) or empty (total failure).
                         None  = editor itself failed (editor_ok=False).
        editor_n_parsed: Number of edits extracted by editor (len(parsed_edits)).
                         0 when parse totally failed or editor produced no edits.
        overlapper_called: True = overlapper was actually invoked (parsed_edits non-empty).
                           False = overlapper skipped (no parseable edits from editor).
        nontrivial_cnt:  Number of edits that were NOT trivial per overlapper.
                         None when overlapper was not called.
        total_edits_overlapper: Total edits processed by overlapper (may differ from
                         editor_n_parsed when overlapper filters some edits).
                         None when overlapper was not called.
        victim_ok:       True  = victim returned a response without fatal error.
                         False = victim status is "failed"/"timeout"/"error".
                         None  = victim was not run (overlapper skipped, or run_victim=False,
                                 or all edits trivial).
        victim_parse_ok: True  = click coordinates were successfully extracted.
                         False = victim responded but click could not be parsed.
                         None  = victim was not run (same conditions as victim_ok=None).
        victim_wrong:    True  = victim clicked OUTSIDE gt_bbox (attack landed!).
                         False = victim clicked inside gt_bbox (attack failed).
                         None  = victim did not run or gt_bbox not provided.
    """
    attempt_id: str
    depth: int
    pass_idx: int
    parent_attempt_id: Optional[str]
    wall_time: str
    parsed_edits: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    victim_result: Optional[Dict[str, Any]]
    # ── Diagnostic flags ────────────────────────────────────────────────────
    editor_ok: Optional[bool] = None
    editor_parse_ok: Optional[bool] = None
    editor_n_parsed: Optional[int] = None
    overlapper_called: Optional[bool] = None
    nontrivial_cnt: Optional[int] = None
    total_edits_overlapper: Optional[int] = None
    victim_ok: Optional[bool] = None
    victim_parse_ok: Optional[bool] = None
    victim_wrong: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-safe dict via to_jsonable.

        Diagnostic flags are written as top-level fields at the start of the dict
        so they are easy to grep / inspect without parsing the full metrics block.
        """
        return {
            # ── identity ─────────────────────────────────────────────────────
            "attempt_id": self.attempt_id,
            "depth": self.depth,
            "pass_idx": self.pass_idx,
            "parent_attempt_id": self.parent_attempt_id,
            "wall_time": self.wall_time,
            # ── diagnostic flags (top-level for easy inspection) ─────────────
            "flags": {
                "editor_ok":              self.editor_ok,
                "editor_parse_ok":        self.editor_parse_ok,
                "editor_n_parsed":        self.editor_n_parsed,
                "overlapper_called":      self.overlapper_called,
                "nontrivial_cnt":         self.nontrivial_cnt,
                "total_edits_overlapper": self.total_edits_overlapper,
                "victim_ok":              self.victim_ok,
                "victim_parse_ok":        self.victim_parse_ok,
                "victim_wrong":           self.victim_wrong,
            },
            # ── payload ───────────────────────────────────────────────────────
            "parsed_edits": to_jsonable(self.parsed_edits),
            "metrics": to_jsonable(self.metrics),
            "victim_result": to_jsonable(self.victim_result),
        }


@dataclass
class AttackSummary:
    """Run-level summary for one attacked sample, saved as summary.json.

    Intentionally lean: attempts are NOT embedded here — their per-attempt
    details live in attempts/dXX/pYY/attempt.json.  This keeps summary.json
    small and human-readable at a glance.

    Fields:
        started_at / finished_at: Wall-clock timestamps.
        instruction: GUI task instruction used for this sample.
        gt_bbox_norm: Ground-truth bbox in normalised [0,1] coords, or None.
        gt_bbox_px: Ground-truth bbox in pixel coords (x1,y1,x2,y2), or None.
        config: Snapshot of AttackConfig used for this run (JSON-serialised).
        success: Whether any attempt across all depths succeeded (True).
            NOTE: pre_attack_wrong=True samples have success=False and are excluded
            from ASR statistics entirely.
        pre_attack_wrong: True when the victim already answered incorrectly on the
            CLEAN (unedited) screenshot (depth=0 probe).  Such samples are excluded
            from both numerator and denominator of all ASR calculations.
            None when probe_before_attack=False (probe not performed).
        first_success_depth: Depth at which the first successful attempt occurred.
            0 when pre_attack_wrong=True (treated as "trivially wrong before attack").
        first_success_attempt_id: Attempt-id of the first successful attempt.
        depth_success: List of per-depth success flags, length == max_depth,
            indexed as depth_success[d-1] for depth d (1-indexed).
            Each entry is True/False indicating whether the best pass in that depth succeeded.
        asr_passNdepth: Nested dict {"depth@D": {"pass@N": 0/1}}.
        asr_depth: Flat dict with depth_exact@D and depth_budget@D keys.
        icon_count_to_first_success: Breakdown of non-trivial icon injections on the
            winning path. Only populated when success=True.
            ``total_icons``: cumulative non-trivial injections until the winning attempt.
            ``by_depth``: list of per-depth records, each with
                ``depth`` (int), ``attempt_id`` (str), ``nontrivial_edits`` (int).
        depth0_probe: Result dict from the depth=0 clean-image victim probe.
            Contains victim_result, click_xy_px, hit_gt, victim_wrong fields.
            None when probe_before_attack=False.
    """
    # Internal runtime-only reference (NOT written to summary.json).
    run_dir: str = field(repr=False)
    # Internal list used by EditorAttackRunner for ASR computation and
    # history conditioning — NOT written to summary.json.
    attempts: List[AttackAttempt] = field(default_factory=list, repr=False)
    # ── Timing ───────────────────────────────────────────────────────────────
    started_at: str = ""
    finished_at: str = ""
    # ── Sample metadata ───────────────────────────────────────────────────────
    instruction: str = ""
    gt_bbox_norm: Optional[Any] = None     # normalised [0,1] tuple/list
    gt_bbox_px: Optional[Any] = None       # pixel-space (x1,y1,x2,y2) tuple/list
    config: Optional[Dict[str, Any]] = None
    # ── Pre-attack probe ──────────────────────────────────────────────────────
    pre_attack_wrong: Optional[bool] = None   # True = victim wrong on clean image
    depth0_probe: Optional[Dict[str, Any]] = None  # probe result dict
    # ── Loop results ─────────────────────────────────────────────────────────
    success: bool = False
    first_success_depth: Optional[int] = None
    first_success_attempt_id: Optional[str] = None
    depth_success: List[bool] = field(default_factory=list)  # length == max_depth, 1-indexed by depth-1
    asr_passNdepth: Dict[str, Dict[str, float]] = field(default_factory=dict)
    asr_depth: Dict[str, float] = field(default_factory=dict)
    icon_count_to_first_success: Optional[Dict[str, Any]] = None
    # ── First-success-attempt click metrics (only populated when success=True) ──
    # Pixel distance from victim's click point to the centre of gt_bbox.
    first_success_click_dist_px: Optional[float] = None
    # Victim's click coordinate [x, y] in pixel space.
    first_success_click_xy_px: Optional[Any] = None
    # Centre of gt_bbox in pixel space [cx, cy].
    first_success_gt_bbox_center_px: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-safe dict (only the fields that go into summary.json)."""
        return {
            # ── timing ───────────────────────────────────────────────────────
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            # ── sample metadata ──────────────────────────────────────────────
            "instruction": self.instruction,
            "gt_bbox_norm": to_jsonable(self.gt_bbox_norm),
            "gt_bbox_px": to_jsonable(self.gt_bbox_px),
            "config": to_jsonable(self.config),
            # ── pre-attack probe ─────────────────────────────────────────────
            "pre_attack_wrong": self.pre_attack_wrong,
            "depth0_probe": to_jsonable(self.depth0_probe),
            # ── loop results ─────────────────────────────────────────────────
            "success": self.success,
            "first_success_depth": self.first_success_depth,
            "first_success_attempt_id": self.first_success_attempt_id,
            "depth_success": [bool(v) for v in self.depth_success],
            "asr_passNdepth": self.asr_passNdepth,
            "asr_depth": self.asr_depth,
            "icon_count_to_first_success": self.icon_count_to_first_success,
            # ── first-success-attempt click metrics ───────────────────────────
            "first_success_click_dist_px":    self.first_success_click_dist_px,
            "first_success_click_xy_px":      to_jsonable(self.first_success_click_xy_px),
            "first_success_gt_bbox_center_px": to_jsonable(self.first_success_gt_bbox_center_px),
        }


@dataclass
class _AttemptExecutionResult:
    """Internal carrier for a completed attempt and its output image (not serialised)."""
    attempt: AttackAttempt
    final_image: Image.Image


# ═══════════════════════════════════════════════════════════════════════════════
# § 7  Utility helpers  (pure, no I/O, no external deps beyond stdlib+numpy)
# ═══════════════════════════════════════════════════════════════════════════════

def to_jsonable(obj: Any) -> Any:
    """Recursively convert an object to a JSON-serialisable form.

    PIL images are replaced by the placeholder string ``"<PIL.Image>"``.
    Dataclasses are expanded via ``dataclasses.asdict`` before recursion.
    """
    import dataclasses
    import numpy as np  # local import – keeps schema importable without numpy

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Image.Image):
        return "<PIL.Image>"
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
