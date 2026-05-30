"""
Minimal OpenWave API for the teammate map/dashboard.

It serves the latest pipeline outputs from output/:
  • GET /problems
  • GET /photos/{filename}
  • GET /videos/{filename}
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
ISSUES_PATH = OUTPUT_DIR / "issues.json"
DRAFTS_PATH = OUTPUT_DIR / "problem_drafts.json"
REJECTED_DRAFTS_PATH = OUTPUT_DIR / "rejected_problem_drafts.json"
PHOTOS_DIR = OUTPUT_DIR / "issues"

app = FastAPI(title="OpenWave Detection API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_child(base: Path, filename: str) -> Path:
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return base / filename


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
