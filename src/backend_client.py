"""Client for pushing confirmed OpenWave issues to the main backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from categories import category_slug

ROOT = Path(__file__).resolve().parent.parent


def load_local_env() -> None:
    """Load local .env values without overriding real environment variables."""
    for env_path in (ROOT / ".env", ROOT / ".venv" / ".env"):
        if not env_path.exists():
            continue
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _severity(priority_score: int) -> str:
    if priority_score >= 90:
        return "critical"
    if priority_score >= 70:
        return "high"
    if priority_score >= 50:
        return "medium"
    return "low"


def _photo_url(issue) -> str | None:
    explicit = _value(issue, "evidence_image_url") or _value(issue, "photo_url")
    if explicit:
        return explicit
    best_frame_path = _value(issue, "best_frame_path")
    video_id = _value(issue, "video_id")
    if best_frame_path and video_id:
        return f"/runs/{video_id}/photos/{Path(best_frame_path).name}"
    if best_frame_path:
        return f"/photos/{Path(best_frame_path).name}"
    return None


def _value(issue, name: str, default=None):
    if isinstance(issue, dict):
        return issue.get(name, default)
    return getattr(issue, name, default)


def issue_to_backend_payload(issue, source: str = "openwave_ai_patrol") -> dict[str, Any]:
    """Convert an internal Issue object into a backend-friendly payload."""
    category_id = int(_value(issue, "category_id"))
    category = category_slug(category_id)
    confidence = _value(issue, "confidence_avg")
    issue_id = _value(issue, "id")
    video_id = _value(issue, "video_id")
    category_name = _value(issue, "category_name")
    detected_label = _value(issue, "detected_label")
    evidence_count = _value(issue, "evidence_count")
    priority_score = int(_value(issue, "priority_score"))
    return {
        "external_id": issue_id,
        "title": f"{category_name} detected",
        "description": (
            f"AI patrol detected {detected_label} in video {video_id}. "
            f"Evidence count: {evidence_count} frame(s)."
        ),
        "category": category,
        "category_id": category_id,
        "category_name": category_name,
        "severity": _severity(priority_score),
        "priority_score": priority_score,
        "confidence": float(confidence) if confidence is not None else None,
        "latitude": _value(issue, "latitude"),
        "longitude": _value(issue, "longitude"),
        "bbox": list(_value(issue, "bbox_best", [])),
        "status": "open",
        "needs_human_review": bool(_value(issue, "needs_human_review")),
        "evidence_image_url": _photo_url(issue),
        "tracked_video_url": _value(issue, "tracked_video_url"),
        "source": source,
        "detected_at": _value(issue, "created_at"),
        "metadata": {
            "video_id": video_id,
            "scene_id": _value(issue, "scene_id"),
            "detected_label": detected_label,
            "confidence_max": _value(issue, "confidence_max"),
            "first_frame": _value(issue, "first_frame"),
            "last_frame": _value(issue, "last_frame"),
            "duplicate_count": _value(issue, "duplicate_count"),
            "deadline_hours": _value(issue, "deadline_hours"),
            "source_detector": _value(issue, "source_detector"),
        },
    }


@dataclass
class BackendIssueClient:
    """Small HTTP client with a dry-run mode when BACKEND_BASE_URL is absent."""

    base_url: str | None = None
    issues_path: str = "/issues"
    api_key: str | None = None
    timeout: float = 8.0
    source: str = "openwave_ai_patrol"

    @classmethod
    def from_env(cls) -> "BackendIssueClient":
        load_local_env()
        return cls(
            base_url=os.getenv("BACKEND_BASE_URL"),
            issues_path=os.getenv("BACKEND_ISSUES_PATH", "/issues"),
            api_key=os.getenv("BACKEND_API_KEY"),
            timeout=float(os.getenv("BACKEND_TIMEOUT_SEC", "8")),
            source=os.getenv("OPENWAVE_SOURCE", "openwave_ai_patrol"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url)

    def send_issue(self, issue) -> dict[str, Any]:
        payload = issue_to_backend_payload(issue, source=self.source)
        if not self.enabled:
            return {"status": "skipped", "reason": "BACKEND_BASE_URL is not configured", "payload": payload}

        import requests

        url = self.base_url.rstrip("/") + "/" + self.issues_path.strip("/")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        response = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError:
            data = {"text": response.text}
        return {"status": "sent", "status_code": response.status_code, "response": data, "payload": payload}

    def send_issues(self, issues) -> list[dict[str, Any]]:
        return [self.send_issue(issue) for issue in issues]
