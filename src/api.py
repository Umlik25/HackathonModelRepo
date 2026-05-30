"""
Minimal OpenWave API for the teammate map/dashboard.

It serves the latest pipeline outputs from output/:
  • GET /problems
  • GET /photos/{filename}
  • GET /videos/{filename}
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from backend_client import BackendIssueClient, load_local_env
from stream_service import (StreamDetectionSession, build_default_detectors,
                            build_default_tracker)

OUTPUT_DIR = ROOT / "output"
ISSUES_PATH = OUTPUT_DIR / "issues.json"
DRAFTS_PATH = OUTPUT_DIR / "problem_drafts.json"
REJECTED_DRAFTS_PATH = OUTPUT_DIR / "rejected_problem_drafts.json"
PHOTOS_DIR = OUTPUT_DIR / "issues"
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}
RUNS: dict[str, StreamDetectionSession] = {}

app = FastAPI(title="OpenWave Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
load_local_env()


class CreateRunRequest(BaseModel):
    run_id: str | None = None
    tracker: str = "botsort"
    stride: int = Field(default=1, ge=1)
    min_frames: int = Field(default=3, ge=1)
    enable_containers: bool = False
    save_outputs: bool = True
    verify_mode: str = "off"
    vlm_provider: str = "nvidia"
    vlm_min_reject_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    backend_base_url: str | None = None
    backend_issues_path: str = "/issues"
    backend_api_key: str | None = None


def _run_or_404(run_id: str) -> StreamDetectionSession:
    session = RUNS.get(run_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return session


def _issue_dicts(issues) -> list[dict]:
    payload = [issue.copy() if isinstance(issue, dict) else issue.to_dict() for issue in issues]
    for problem in payload:
        if "photo_url" not in problem and problem.get("best_frame_path"):
            problem["photo_url"] = (
                f"/runs/{problem['video_id']}/photos/{Path(problem['best_frame_path']).name}"
            )
    return payload


def _validate_run_id(run_id: str) -> str:
    if Path(run_id).name != run_id or not run_id.strip():
        raise HTTPException(status_code=400, detail="Invalid run_id")
    return run_id


def _validate_verify_mode(verify_mode: str) -> str:
    if verify_mode not in {"off", "suspicious", "all"}:
        raise HTTPException(status_code=400, detail="verify_mode must be 'off', 'suspicious', or 'all'")
    return verify_mode


def _validate_vlm_provider(vlm_provider: str) -> str:
    if vlm_provider not in {"nvidia", "openai", "gemini"}:
        raise HTTPException(status_code=400, detail="vlm_provider must be 'nvidia', 'openai', or 'gemini'")
    return vlm_provider


def _decode_image_bytes(raw: bytes):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="Image decoding requires opencv-python-headless and numpy.",
        ) from exc

    data = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image bytes")
    return frame


def _safe_child(base: Path, filename: str) -> Path:
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return base / filename


def _run_dir(run_id: str) -> Path:
    return OUTPUT_DIR / _validate_run_id(run_id)


def _attach_run_artifact_urls(run_id: str, issues: list[dict]) -> list[dict]:
    for issue in issues:
        if issue.get("best_frame_path"):
            issue["photo_url"] = f"/runs/{run_id}/photos/{Path(issue['best_frame_path']).name}"
            issue["evidence_image_url"] = issue["photo_url"]
        if issue.get("tracked_video_url") and issue.get("tracked_video_path"):
            issue["tracked_video_url"] = f"/runs/{run_id}/videos/{Path(issue['tracked_video_path']).name}"
    return issues


def _backend_client(base_url: str | None, issues_path: str, api_key: str | None) -> BackendIssueClient:
    return BackendIssueClient(
        base_url=base_url or os.getenv("BACKEND_BASE_URL"),
        issues_path=issues_path,
        api_key=api_key or os.getenv("BACKEND_API_KEY"),
    )


def _pipeline_args(video_path: Path, out_dir: Path, tracker: str, stride: int,
                   min_frames: int, enable_containers: bool, verify_mode: str,
                   vlm_provider: str, vlm_min_reject_confidence: float,
                   render_tracked_video: bool, gps_source: str,
                   gps_sidecar: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        input=str(video_path),
        tracker=tracker,
        stride=stride,
        min_frames=min_frames,
        conf_road=None,
        conf_litter=0.30,
        conf_optional=0.20,
        no_road=False,
        no_litter=False,
        enable_containers=enable_containers,
        scene_cuts="",
        video_out=None,
        no_video=not render_tracked_video,
        generate_problem_drafts=False,
        vlm_verify=verify_mode != "off",
        vlm_provider=vlm_provider,
        vlm_verify_all=verify_mode == "all",
        vlm_min_reject_confidence=vlm_min_reject_confidence,
        gps_source=gps_source,
        gps_sidecar=gps_sidecar,
        out=str(out_dir),
    )


def _run_video_pipeline(args: SimpleNamespace) -> None:
    from pipeline import process_video

    process_video(args)


@app.post("/runs")
def create_run(request: CreateRunRequest | None = None):
    """Create a live detection run.

    Frames are then sent to POST /runs/{run_id}/frames as JPEG/PNG bytes with
    timestamp/latitude/longitude query parameters. VLM verification is not used
    in this streaming path, so runs stay fast and local.
    """
    request = request or CreateRunRequest()
    if request.tracker not in {"botsort", "bytetrack"}:
        raise HTTPException(status_code=400, detail="tracker must be 'botsort' or 'bytetrack'")
    _validate_verify_mode(request.verify_mode)
    _validate_vlm_provider(request.vlm_provider)
    run_id = _validate_run_id(request.run_id or uuid.uuid4().hex)
    if run_id in RUNS:
        raise HTTPException(status_code=409, detail="Run already exists")

    backend_client = _backend_client(
        request.backend_base_url,
        request.backend_issues_path,
        request.backend_api_key,
    )
    try:
        detectors = build_default_detectors(enable_containers=request.enable_containers)
        tracker = build_default_tracker(prefer=request.tracker)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Could not initialize detection run: {exc}") from exc

    RUNS[run_id] = StreamDetectionSession(
        run_id=run_id,
        detectors=detectors,
        tracker=tracker,
        out_dir=OUTPUT_DIR,
        backend_client=backend_client,
        min_frames=request.min_frames,
        stride=request.stride,
        save_outputs=request.save_outputs,
        verify_mode=request.verify_mode,
        vlm_provider=request.vlm_provider,
        vlm_min_reject_confidence=request.vlm_min_reject_confidence,
    )
    return {
        "run_id": run_id,
        "status": "created",
        "backend_enabled": backend_client.enabled,
        "verify_mode": request.verify_mode,
        "vlm_provider": request.vlm_provider,
        "frames_endpoint": f"/runs/{run_id}/frames",
        "finish_endpoint": f"/runs/{run_id}/finish",
    }


@app.post("/runs/{run_id}/frames")
async def add_run_frame(
    run_id: str,
    request: Request,
    timestamp: float | None = Query(default=None),
    latitude: float | None = Query(default=None),
    longitude: float | None = Query(default=None),
):
    """Accept one encoded frame plus optional GPS.

    Send the raw JPEG/PNG body with Content-Type image/jpeg or image/png.
    Coordinates may arrive per frame; the nearest coordinate is attached to each
    final issue.
    """
    session = _run_or_404(run_id)
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Request body must contain an encoded image frame")
    frame = _decode_image_bytes(raw)
    try:
        return session.add_frame(frame, timestamp=timestamp, latitude=latitude, longitude=longitude)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/runs/{run_id}/finish")
def finish_run(run_id: str, send_to_backend: bool = Query(default=True)):
    session = _run_or_404(run_id)
    issues = session.finish()
    backend_results = session.send_issues_to_backend() if send_to_backend else []
    return {
        "run_id": run_id,
        "status": "finished",
        "issues_count": len(issues),
        "issues": _issue_dicts(issues),
        "rejected_by_verifier": session.rejected_by_verifier,
        "backend_results": backend_results,
    }


@app.post("/video-runs")
async def create_video_run(
    request: Request,
    run_id: str | None = Query(default=None),
    filename: str = Query(default="input.mp4"),
    tracker: str = Query(default="botsort"),
    stride: int = Query(default=2, ge=1),
    min_frames: int = Query(default=3, ge=1),
    enable_containers: bool = Query(default=False),
    verify_mode: str = Query(default="off"),
    vlm_provider: str = Query(default="nvidia"),
    vlm_min_reject_confidence: float = Query(default=0.75, ge=0.0, le=1.0),
    render_tracked_video: bool = Query(default=False),
    gps_source: str = Query(default="simulated"),
    gps_sidecar: str | None = Query(default=None),
    send_to_backend: bool = Query(default=True),
    backend_base_url: str | None = Query(default=None),
    backend_issues_path: str = Query(default="/issues"),
    backend_api_key: str | None = Query(default=None),
):
    """Accept a full video file and process it with the existing core pipeline.

    Send raw video bytes in the request body, e.g. Content-Type: video/mp4. The
    pipeline still reads frames internally, performs detection/tracking/fusion,
    optionally runs VLM verification on final candidates, and then can POST
    backend-friendly issue payloads.
    """
    if tracker not in {"botsort", "bytetrack"}:
        raise HTTPException(status_code=400, detail="tracker must be 'botsort' or 'bytetrack'")
    _validate_verify_mode(verify_mode)
    _validate_vlm_provider(vlm_provider)
    if gps_source not in {"auto", "metadata", "ocr", "sidecar", "simulated"}:
        raise HTTPException(status_code=400, detail="Invalid gps_source")

    suffix = Path(filename).suffix.lower() or ".mp4"
    if suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail="Unsupported video file extension")

    run_id = _validate_run_id(run_id or uuid.uuid4().hex)
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Request body must contain video bytes")

    out_dir = _run_dir(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"input{suffix}"
    video_path.write_bytes(raw)

    args = _pipeline_args(
        video_path=video_path,
        out_dir=out_dir,
        tracker=tracker,
        stride=stride,
        min_frames=min_frames,
        enable_containers=enable_containers,
        verify_mode=verify_mode,
        vlm_provider=vlm_provider,
        vlm_min_reject_confidence=vlm_min_reject_confidence,
        render_tracked_video=render_tracked_video,
        gps_source=gps_source,
        gps_sidecar=gps_sidecar,
    )
    try:
        _run_video_pipeline(args)
    except SystemExit as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    issues_path = out_dir / "issues.json"
    issues = json.loads(issues_path.read_text()) if issues_path.exists() else []
    issues = _attach_run_artifact_urls(run_id, issues)

    backend_client = _backend_client(backend_base_url, backend_issues_path, backend_api_key)
    backend_results = backend_client.send_issues(issues) if send_to_backend else []
    return {
        "run_id": run_id,
        "status": "finished",
        "video_path": str(video_path),
        "issues_count": len(issues),
        "issues": issues,
        "backend_enabled": backend_client.enabled,
        "backend_results": backend_results,
        "artifacts": {
            "issues_json": str(issues_path),
            "photos_url_prefix": f"/runs/{run_id}/photos",
            "videos_url_prefix": f"/runs/{run_id}/videos",
        },
    }


@app.get("/runs/{run_id}/issues")
def get_run_issues(run_id: str):
    session = _run_or_404(run_id)
    issues = session.issues if session.finished else session.preview_issues()
    return {
        "run_id": run_id,
        "finished": session.finished,
        "issues_count": len(issues),
        "issues": _issue_dicts(issues),
        "rejected_by_verifier": session.rejected_by_verifier if session.finished else [],
    }


@app.get("/runs/{run_id}/photos/{filename}")
def get_run_photo(run_id: str, filename: str):
    path = _safe_child(_run_dir(run_id) / "issues", filename)
    if not path.exists() or path.suffix.lower() != ".jpg":
        raise HTTPException(status_code=404, detail="Run photo not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/runs/{run_id}/videos/{filename}")
def get_run_video(run_id: str, filename: str):
    path = _safe_child(_run_dir(run_id), filename)
    if not path.exists() or path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Run video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/problems")
def get_problems():
    if not ISSUES_PATH.exists():
        return []
    problems = json.loads(ISSUES_PATH.read_text())
    for problem in problems:
        if "photo_url" not in problem and problem.get("best_frame_path"):
            problem["photo_url"] = f"/photos/{Path(problem['best_frame_path']).name}"
    return problems


@app.get("/photos/{filename}")
def get_photo(filename: str):
    path = _safe_child(PHOTOS_DIR, filename)
    if not path.exists() or path.suffix.lower() != ".jpg":
        raise HTTPException(status_code=404, detail="Photo not found")
    return FileResponse(path, media_type="image/jpeg")


@app.get("/videos/{filename}")
def get_video(filename: str):
    path = _safe_child(OUTPUT_DIR, filename)
    if not path.exists() or path.suffix.lower() != ".mp4":
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/problem-drafts")
def get_problem_drafts():
    if not DRAFTS_PATH.exists():
        return {"run_id": None, "created_at": None, "drafts": []}
    return json.loads(DRAFTS_PATH.read_text())


def _load_drafts():
    if not DRAFTS_PATH.exists():
        raise HTTPException(status_code=404, detail="Problem drafts not found")
    return json.loads(DRAFTS_PATH.read_text())


def _find_draft(payload: dict, draft_id: str) -> dict:
    for draft in payload.get("drafts", []):
        if draft.get("draft_id") == draft_id or draft.get("source_issue_id") == draft_id:
            return draft
    raise HTTPException(status_code=404, detail="Draft not found")


@app.post("/problem-drafts/{draft_id}/approve")
def approve_problem_draft(draft_id: str):
    payload = _load_drafts()
    draft = _find_draft(payload, draft_id)
    draft["admin_approval_status"] = "approved"
    DRAFTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return draft["problem"]


@app.post("/problem-drafts/{draft_id}/reject")
def reject_problem_draft(draft_id: str):
    payload = _load_drafts()
    draft = _find_draft(payload, draft_id)
    draft["admin_approval_status"] = "rejected"
    DRAFTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    rejected_payload = {"rejected": []}
    if REJECTED_DRAFTS_PATH.exists():
        rejected_payload = json.loads(REJECTED_DRAFTS_PATH.read_text())
    rejected_payload.setdefault("rejected", []).append(draft)
    REJECTED_DRAFTS_PATH.write_text(json.dumps(rejected_payload, indent=2, ensure_ascii=False))
    return {"ok": True, "draft_id": draft_id, "admin_approval_status": "rejected"}
