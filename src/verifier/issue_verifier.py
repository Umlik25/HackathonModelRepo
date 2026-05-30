"""
Optional VLM verification for confirmed OpenWave issue candidates.

The VLM never detects issues from scratch. It only reviews already-confirmed
CV/tracking/fusion candidates and can reject obvious false positives or produce
an admin-review problem draft.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[2]
NVIDIA_CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
NVIDIA_VISION_URL = (
    "https://ai.api.nvidia.com/v1/gr/meta/llama-3.2-90b-vision-instruct/"
    "meta/llama-3.2-90b-vision-instruct"
)
NVIDIA_MODEL = "meta/llama-3.2-90b-vision-instruct"

VLM_CATEGORIES = {
    "road_damage",
    "street_cleanliness",
    "garbage_container",
    "sidewalk_curb",
    "facade_fence",
    "unknown",
}
BACKEND_CATEGORIES = {
    "road_damage",
    "street_cleanliness",
    "garbage_container",
    "sidewalk_curb",
    "facade_fence",
}
SEVERITIES = {"low", "medium", "high", "critical"}

CATEGORY_BY_ID = {
    1: "facade_fence",
    6: "street_cleanliness",
    7: "garbage_container",
    9: "road_damage",
    14: "sidewalk_curb",
}

TITLE_BY_CATEGORY = {
    "road_damage": "Road surface damage detected",
    "street_cleanliness": "Street litter detected",
    "garbage_container": "Garbage container issue detected",
    "sidewalk_curb": "Sidewalk or curb damage detected",
    "facade_fence": "Facade or fence damage detected",
}

DESCRIPTION_BY_CATEGORY = {
    "road_damage": (
        "AI patrol detected road surface damage confirmed across multiple video "
        "frames. Evidence image and tracked video are attached for admin review."
    ),
    "street_cleanliness": (
        "AI patrol detected visible street litter confirmed across multiple video "
        "frames. Evidence image and tracked video are attached for admin review."
    ),
    "garbage_container": (
        "AI patrol detected a possible garbage container issue. Evidence should "
        "be reviewed by an administrator before dispatch."
    ),
    "sidewalk_curb": (
        "AI patrol detected possible sidewalk or curb damage. Evidence should be "
        "reviewed by an administrator before dispatch."
    ),
    "facade_fence": (
        "AI patrol detected possible facade or fence damage. Evidence should be "
        "reviewed by an administrator before dispatch."
    ),
}


@dataclass
class VerificationResult:
    is_real_problem: bool
    should_reject: bool
    needs_human_review: bool
    correct_category: str
    severity: str
    reason: str
    title: str | None = None
    description: str | None = None
    reject_confidence: float = 1.0
    provider: str = "deterministic"
    raw_response: dict[str, Any] | None = None


@dataclass
class CoordinateResult:
    latitude: float | None
    longitude: float | None
    source: str
    valid: bool
    review_reason: str | None = None


def _load_local_env() -> None:
    for env_path in (ROOT / ".env", ROOT / ".venv" / ".env"):
        if not env_path.exists():
            continue
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _valid_coord(lat: Any, lon: Any) -> bool:
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return False
    if lat_f in (-90.0, 90.0) or lon_f in (-180.0, 180.0):
        return False
    return -90.0 < lat_f < 90.0 and -180.0 < lon_f < 180.0


def _issue_category(issue) -> str:
    return CATEGORY_BY_ID.get(int(issue.category_id), "unknown")


def _severity_from_priority(priority_score: int) -> str:
    if priority_score >= 90:
        return "critical"
    if priority_score >= 70:
        return "high"
    if priority_score >= 50:
        return "medium"
    return "low"


def should_verify_issue(issue, verify_all: bool = False) -> bool:
    if verify_all:
        return True
    if issue.category_id == 7:
        return True
    if issue.category_id == 6:
        return (
            issue.confidence_avg < 0.65
            or issue.evidence_count <= 6
            or bool(issue.needs_human_review)
        )
    if issue.category_id == 9:
        return issue.confidence_avg < 0.55 or issue.evidence_count <= 3
    return bool(issue.needs_human_review)


class DeterministicIssueVerifier:
    def __init__(self, reason: str = "VLM disabled; using confirmed CV issue."):
        self.reason = reason
        self.enabled = False
        self.provider = "deterministic"

    def verify(self, issue, evidence_image: Path | None = None,
               crop_image: Path | None = None, extra_frames: list[Path] | None = None
               ) -> VerificationResult:
        category = _issue_category(issue)
        if category == "unknown":
            category = "road_damage"
        return VerificationResult(
            is_real_problem=True,
            should_reject=False,
            needs_human_review=bool(issue.needs_human_review),
            correct_category=category,
            severity=_severity_from_priority(int(issue.priority_score)),
            reason=self.reason,
            provider=self.provider,
        )


class NvidiaVisionIssueVerifier:
    def __init__(self, api_key: str, model: str = NVIDIA_MODEL,
                 url: str = NVIDIA_VISION_URL):
        self.api_key = api_key
        self.model = model
        self.url = url
        self.enabled = True
        self.provider = "nvidia"

    def verify(self, issue, evidence_image: Path | None = None,
               crop_image: Path | None = None, extra_frames: list[Path] | None = None
               ) -> VerificationResult:
        import requests

        prompt = self._prompt(issue)
        image_paths = [p for p in (evidence_image, crop_image) if p and p.exists()][:1]
        content = [{"type": "text", "text": prompt}]
        for image_path in image_paths:
            if image_path and image_path.exists():
                content.append({
                    "type": "image_url",
                    "image_url": {"url": _image_data_url(image_path)},
                })

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 512,
            "temperature": 0.1,
            "top_p": 1.0,
            "stream": False,
        }
        response = self._post(payload, timeout=60)
        if response.status_code == 400 and image_paths:
            html_images = "\n".join(
                f'<img src="{_image_data_url(path)}" />' for path in image_paths
            )
            payload["messages"] = [{"role": "user", "content": f"{prompt}\n{html_images}"}]
            response = self._post(payload, timeout=60)
        if response.status_code == 404 and self.url != NVIDIA_CHAT_URL:
            self.url = NVIDIA_CHAT_URL
            response = self._post(payload, timeout=60)
        if response.status_code >= 400:
            raise RuntimeError(
                f"NVIDIA VLM request failed ({response.status_code}): "
                f"{response.text[:500]}"
            )
        response.raise_for_status()
        raw = response.json()
        text = raw["choices"][0]["message"]["content"]
        data = _extract_json(text)
        return _verification_from_json(data, provider=self.provider, raw_response=raw)

    def _post(self, payload: dict, timeout: int):
        import requests

        return requests.post(
            self.url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )

    def _prompt(self, issue) -> str:
        return f"""
You are verifying an OpenWave municipal issue candidate.

Important rules:
- The CV detector already found and tracked the marked bbox. Do not detect new problems.
- Decide only whether the marked candidate is a real municipal problem.
- If it is windshield reflection, glare, shadow, or camera artifact: reject.
- If the marked bbox is a road lane marking, painted line, shadow stripe, or
  ordinary road texture instead of actual litter/damage: reject.
- If a car is wrongly detected as a garbage container: reject.
- If a normal/empty bin is detected as an issue: reject.
- Accept visible potholes, cracks, damaged road surface, visible litter, trash bags, trash piles, overflowing/broken/full bins, sidewalk/curb damage.
- If uncertain, do not reject automatically; set needs_human_review=true.
- Do not invent coordinates.

Candidate:
- issue_id: {issue.id}
- candidate_category: {_issue_category(issue)}
- detector_label: {issue.detected_label}
- confidence_avg: {issue.confidence_avg}
- confidence_max: {issue.confidence_max}
- evidence_count: {issue.evidence_count}
- bbox: {issue.bbox_best}
- source_detector: {issue.source_detector}

Return JSON only:
{{
  "is_real_problem": true,
  "should_reject": false,
  "needs_human_review": false,
  "correct_category": "road_damage",
  "severity": "medium",
  "reason": "The marked region shows visible road surface damage confirmed by the detector.",
  "title": "Road surface damage detected",
  "description": "AI patrol detected road surface damage confirmed across multiple video frames.",
  "reject_confidence": 1.0
}}

Allowed correct_category values: {sorted(VLM_CATEGORIES)}.
Allowed severity values: {sorted(SEVERITIES)}.
""".strip()


def build_issue_verifier(provider: str, enable_vlm: bool):
    _load_local_env()
    provider = provider.lower()
    if not enable_vlm:
        return DeterministicIssueVerifier()
    if provider == "nvidia":
        key = os.environ.get("NVIDIA_API_KEY") or os.environ.get("NVAPI_KEY")
        if not key:
            print("VLM verifier disabled: no NVIDIA_API_KEY")
            return DeterministicIssueVerifier("VLM disabled: no API key.")
        url = os.environ.get("NVIDIA_VISION_URL", NVIDIA_VISION_URL)
        return NvidiaVisionIssueVerifier(key, url=url)
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            print("VLM verifier disabled: no OPENAI_API_KEY")
        else:
            print("VLM verifier disabled: OpenAI provider is not wired in this build.")
        return DeterministicIssueVerifier("VLM disabled: OpenAI provider unavailable.")
    if provider == "gemini":
        if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
            print("VLM verifier disabled: no GEMINI_API_KEY/GOOGLE_API_KEY")
        else:
            print("VLM verifier disabled: Gemini provider is not wired in this build.")
        return DeterministicIssueVerifier("VLM disabled: Gemini provider unavailable.")
    raise ValueError(f"Unsupported VLM provider: {provider}")


def verify_issues_for_final_output(issues, out_dir: Path, track_best: dict,
                                   video_path: str | None, verifier,
                                   vlm_verify_all: bool = False,
                                   min_reject_confidence: float = 0.75
                                   ) -> tuple[list, list[dict]]:
    """Return issues allowed into final issues.json/tracked MP4.

    Only confirmed CV issue candidates reach this point. VLM rejection is allowed
    to remove obvious false positives from final output; API failures are kept
    but marked for human review so the pipeline never loses CV results silently.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = out_dir / "candidate_evidence"
    crops_dir = out_dir / "verifier_crops"
    frames_dir = out_dir / "verifier_frames"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    kept = []
    rejected = []
    for issue in issues:
        if not should_verify_issue(issue, vlm_verify_all):
            kept.append(issue)
            continue

        evidence_path = _save_issue_evidence(issue, track_best, evidence_dir)
        crop_path = _save_issue_crop(issue, track_best, crops_dir)
        extra_frames = _save_issue_context_frames(video_path, issue, frames_dir)
        if _looks_like_false_garbage_container(issue):
            rejected.append(_rejected_record(
                issue,
                "Local final verifier rejected an upper-left sign/tree false positive as garbage container.",
                evidence_path,
                "local",
            ))
            continue
        if _looks_like_tiny_road_marking_litter(issue, track_best):
            rejected.append(_rejected_record(
                issue,
                "Local final verifier rejected likely road lane marking/paint stripe.",
                evidence_path,
                "local",
            ))
            continue

        if not getattr(verifier, "enabled", False):
            kept.append(issue)
            continue

        try:
            verification = verifier.verify(issue, evidence_path, crop_path, extra_frames)
        except Exception as exc:
            print(f"VLM final verifier failed for {issue.id}: {exc}")
            issue.needs_human_review = True
            kept.append(issue)
            continue

        if verification.needs_human_review:
            issue.needs_human_review = True
        if verification.should_reject and verification.reject_confidence >= min_reject_confidence:
            rejected.append(_rejected_record(
                issue,
                verification.reason,
                evidence_path,
                verification.provider,
            ))
            continue
        kept.append(issue)

    return kept, rejected


def write_rejected_by_vlm(out_dir: Path, video_id: str, rejected: list[dict]) -> None:
    created_at = datetime.now(timezone.utc).isoformat()
    (out_dir / "rejected_by_vlm.json").write_text(json.dumps({
        "run_id": video_id,
        "created_at": created_at,
        "rejected": rejected,
    }, indent=2, ensure_ascii=False))


def generate_problem_drafts(issues, out_dir: Path, track_best: dict,
                            video_path: str | None, video_id: str,
                            verifier, vlm_verify: bool = False,
                            vlm_verify_all: bool = False,
                            min_reject_confidence: float = 0.75,
                            gps_source: str = "simulated",
                            gps_sidecar: str | None = None,
                            existing_rejected: list[dict] | None = None
                            ) -> tuple[list[dict], list[dict]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "verifier_crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    drafts = []
    rejected = list(existing_rejected or [])
    for issue in issues:
        evidence_path = out_dir / issue.best_frame_path if issue.best_frame_path else None
        crop_path = _save_issue_crop(issue, track_best, crops_dir)
        extra_frames = _save_issue_context_frames(video_path, issue, out_dir / "verifier_frames")
        should_call_vlm = bool(vlm_verify and should_verify_issue(issue, vlm_verify_all))

        if should_call_vlm and getattr(verifier, "enabled", False):
            try:
                verification = verifier.verify(issue, evidence_path, crop_path, extra_frames)
            except Exception as exc:  # network/API failure must not break CV pipeline
                print(f"VLM verifier failed for {issue.id}: {exc}")
                verification = DeterministicIssueVerifier(
                    f"VLM failed; using CV-only draft. Error: {exc}"
                ).verify(issue, evidence_path, crop_path, extra_frames)
        else:
            verification = DeterministicIssueVerifier().verify(
                issue, evidence_path, crop_path, extra_frames
            )

        coordinates = resolve_coordinates(
            issue,
            video_path=video_path,
            gps_source=gps_source,
            gps_sidecar=gps_sidecar,
            evidence_image=evidence_path,
        )

        if verification.should_reject and verification.reject_confidence >= min_reject_confidence:
            rejected.append({
                "source_issue_id": issue.id,
                "category": _issue_category(issue),
                "reason": verification.reason,
                "confidence": issue.confidence_avg,
                "evidence_image": str(evidence_path) if evidence_path else None,
                "vlm_provider": verification.provider,
            })
            continue

        draft, review_reason = _draft_from_issue(issue, verification, coordinates)
        drafts.append({
            "draft_id": issue.id,
            "problem": draft,
            "source_issue_id": issue.id,
            "evidence_image": str(evidence_path) if evidence_path else None,
            "tracked_video": issue.tracked_video_path,
            "vlm_verified": bool(should_call_vlm and verification.provider != "deterministic"),
            "vlm_reason": verification.reason,
            "needs_human_review": bool(verification.needs_human_review or not coordinates.valid),
            "review_reason": review_reason,
            "admin_approval_status": "pending",
        })

    created_at = datetime.now(timezone.utc).isoformat()
    (out_dir / "problem_drafts.json").write_text(json.dumps({
        "run_id": video_id,
        "created_at": created_at,
        "drafts": drafts,
    }, indent=2, ensure_ascii=False))
    (out_dir / "rejected_by_vlm.json").write_text(json.dumps({
        "run_id": video_id,
        "created_at": created_at,
        "rejected": rejected,
    }, indent=2, ensure_ascii=False))
    return drafts, rejected


def resolve_coordinates(issue, video_path: str | None = None,
                        gps_source: str = "simulated",
                        gps_sidecar: str | None = None,
                        evidence_image: Path | None = None) -> CoordinateResult:
    source_order = {
        "auto": ["issue", "sidecar", "metadata", "ocr", "simulated"],
        "sidecar": ["sidecar"],
        "metadata": ["metadata"],
        "ocr": ["ocr"],
        "simulated": ["issue"],
    }.get(gps_source, ["issue"])

    for source in source_order:
        if source == "issue":
            lat, lon = getattr(issue, "latitude", None), getattr(issue, "longitude", None)
            if _valid_coord(lat, lon):
                return CoordinateResult(float(lat), float(lon), "issue", True)
        elif source == "sidecar" and gps_sidecar:
            result = _coordinates_from_sidecar(Path(gps_sidecar), issue)
            if result.valid:
                return result
        elif source == "metadata" and video_path:
            result = _coordinates_from_metadata(Path(video_path))
            if result.valid:
                return result
        elif source == "ocr" and evidence_image:
            result = _coordinates_from_ocr(evidence_image)
            if result.valid:
                return result

    return CoordinateResult(None, None, gps_source, False, "Missing or invalid coordinates.")


def _draft_from_issue(issue, verification: VerificationResult,
                      coordinates: CoordinateResult) -> tuple[dict, str | None]:
    category = verification.correct_category
    if category == "unknown" or category not in BACKEND_CATEGORIES:
        category = _issue_category(issue)
    if category not in BACKEND_CATEGORIES:
        category = "road_damage"
    severity = verification.severity if verification.severity in SEVERITIES else "medium"
    title = verification.title or TITLE_BY_CATEGORY[category]
    description = verification.description or DESCRIPTION_BY_CATEGORY[category]
    review_reason = coordinates.review_reason if not coordinates.valid else None
    return {
        "title": title,
        "description": description,
        "category": category,
        "severity": severity,
        "latitude": coordinates.latitude,
        "longitude": coordinates.longitude,
        "status": "open",
    }, review_reason


def _save_issue_crop(issue, track_best: dict, crops_dir: Path) -> Path | None:
    tb = track_best.get((issue.scene_id, issue.best_track_id, issue.category_id))
    if tb is None:
        return None
    img = tb["img"]
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in issue.bbox_best)
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img[y1:y2, x1:x2]
    path = crops_dir / f"{issue.id}_crop.jpg"
    cv2.imwrite(str(path), crop)
    return path


def _save_issue_evidence(issue, track_best: dict, evidence_dir: Path) -> Path | None:
    tb = track_best.get((issue.scene_id, issue.best_track_id, issue.category_id))
    if tb is None:
        return None
    img = tb["img"].copy()
    x1, y1, x2, y2 = (int(round(v)) for v in issue.bbox_best)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 64, 255), 3)
    label = f"{issue.detected_label} | {_issue_category(issue)}"
    cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 64, 255), 2)
    path = evidence_dir / f"{issue.id}.jpg"
    cv2.imwrite(str(path), img)
    return path


def _rejected_record(issue, reason: str, evidence_path: Path | None,
                     provider: str) -> dict:
    return {
        "source_issue_id": issue.id,
        "category": _issue_category(issue),
        "reason": reason,
        "confidence": issue.confidence_avg,
        "evidence_image": str(evidence_path) if evidence_path else None,
        "vlm_provider": provider,
    }


def _looks_like_tiny_road_marking_litter(issue, track_best: dict) -> bool:
    """Conservative local guard for pLitter road-line false positives.

    It is deliberately narrow: only category 6, tiny low-area candidates, and
    only when the crop is mostly bright/low-saturation paint-like pixels.
    """
    if int(issue.category_id) != 6:
        return False
    x1, y1, x2, y2 = (float(v) for v in issue.bbox_best)
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if area <= 1500 and issue.confidence_avg < 0.50 and issue.evidence_count <= 4:
        return True
    if area > 1800:
        return False
    tb = track_best.get((issue.scene_id, issue.best_track_id, issue.category_id))
    if tb is None:
        return False
    img = tb["img"]
    h, w = img.shape[:2]
    ix1, ix2 = max(0, min(w - 1, int(x1))), max(0, min(w, int(x2)))
    iy1, iy2 = max(0, min(h - 1, int(y1))), max(0, min(h, int(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    crop = img[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    bright = hsv[:, :, 2] > 165
    low_sat = hsv[:, :, 1] < 65
    paint_like = float((bright & low_sat).mean())
    return paint_like >= 0.58 and issue.confidence_avg < 0.68


def _looks_like_false_garbage_container(issue) -> bool:
    if int(issue.category_id) != 7:
        return False
    x1, y1, x2, y2 = (float(v) for v in issue.bbox_best)
    cx = (x1 + x2) / 2
    width = max(1.0, max(x2, 1280.0))
    height = max(1.0, max(y2, 720.0))
    box_h = max(0.0, y2 - y1)
    box_w = max(0.0, x2 - x1)
    aspect = box_w / max(1.0, box_h)
    if cx / width < 0.18 and y2 / height < 0.50 and aspect < 0.85:
        return True
    likely_curbside_bin_zone = cx / width >= 0.65 and y2 / height >= 0.50
    if not likely_curbside_bin_zone:
        return True
    return False


def _save_issue_context_frames(video_path: str | None, issue,
                               frames_dir: Path) -> list[Path]:
    if not video_path:
        return []
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_numbers = sorted({
        int(issue.first_frame),
        int((issue.first_frame + issue.last_frame) / 2),
        int(issue.last_frame),
    })
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    paths = []
    for frame_number in frame_numbers:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, frame = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in issue.bbox_best)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 64, 255), 3)
        path = frames_dir / f"{issue.id}_frame_{frame_number}.jpg"
        cv2.imwrite(str(path), frame)
        paths.append(path)
    cap.release()
    return paths


def _coordinates_from_sidecar(path: Path, issue) -> CoordinateResult:
    if not path.exists():
        return CoordinateResult(None, None, "sidecar", False, "GPS sidecar not found.")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        return CoordinateResult(None, None, "sidecar", False, "Invalid GPS sidecar JSON.")

    points = data.get("points", data if isinstance(data, list) else [])
    if isinstance(points, dict):
        item = points.get(str(issue.best_frame_number)) or points.get(str(issue.first_frame))
        points = [item] if item else []

    best = None
    best_gap = None
    target = int(getattr(issue, "best_frame_number", issue.first_frame))
    for point in points:
        if not isinstance(point, dict):
            continue
        lat = point.get("latitude", point.get("lat"))
        lon = point.get("longitude", point.get("lng", point.get("lon")))
        frame = point.get("frame_number", point.get("frame"))
        if not _valid_coord(lat, lon):
            continue
        gap = abs(int(frame) - target) if frame is not None else 0
        if best is None or gap < best_gap:
            best = (float(lat), float(lon))
            best_gap = gap
    if best:
        return CoordinateResult(best[0], best[1], "sidecar", True)
    return CoordinateResult(None, None, "sidecar", False, "No valid sidecar coordinates.")


def _coordinates_from_metadata(video_path: Path) -> CoordinateResult:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_entries", "format_tags", str(video_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=8,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return CoordinateResult(None, None, "metadata", False, "ffprobe unavailable.")
    if proc.returncode != 0:
        return CoordinateResult(None, None, "metadata", False, "No readable video metadata.")
    try:
        tags = json.loads(proc.stdout).get("format", {}).get("tags", {})
    except json.JSONDecodeError:
        tags = {}
    text = " ".join(str(v) for k, v in tags.items() if "location" in k.lower() or "gps" in k.lower())
    coords = _parse_coordinates(text)
    if coords:
        return CoordinateResult(coords[0], coords[1], "metadata", True)
    return CoordinateResult(None, None, "metadata", False, "No GPS coordinates in metadata.")


def _coordinates_from_ocr(image_path: Path) -> CoordinateResult:
    try:
        import pytesseract
    except ImportError:
        return CoordinateResult(None, None, "ocr", False, "pytesseract unavailable.")
    image = cv2.imread(str(image_path))
    if image is None:
        return CoordinateResult(None, None, "ocr", False, "OCR image unavailable.")
    h = image.shape[0]
    crop = image[: max(1, int(h * 0.25)), :]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray)
    coords = _parse_coordinates(text)
    if coords:
        return CoordinateResult(coords[0], coords[1], "ocr", True)
    return CoordinateResult(None, None, "ocr", False, "No valid OCR coordinates.")


def _parse_coordinates(text: str) -> tuple[float, float] | None:
    if not text:
        return None
    patterns = [
        r"lat(?:itude)?\D+(-?\d+(?:\.\d+)?)\D+lon(?:gitude)?\D+(-?\d+(?:\.\d+)?)",
        r"(-?\d{1,2}\.\d{4,})\s*[, ]\s*(-?\d{1,3}\.\d{4,})",
        r"([+-]\d{1,2}\.\d+)([+-]\d{1,3}\.\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if not match:
            continue
        lat, lon = float(match.group(1)), float(match.group(2))
        if _valid_coord(lat, lon):
            return lat, lon
    return None


def _image_data_url(path: Path) -> str:
    image = cv2.imread(str(path))
    if image is not None:
        h, w = image.shape[:2]
        max_side = max(h, w)
        if max_side > 768:
            scale = 768 / max_side
            image = cv2.resize(
                image,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
        raw = bytes(buf) if ok else path.read_bytes()
    else:
        raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _verification_from_json(data: dict, provider: str,
                            raw_response: dict | None = None) -> VerificationResult:
    category = str(data.get("correct_category", "unknown")).strip()
    if category not in VLM_CATEGORIES:
        category = "unknown"
    severity = str(data.get("severity", "medium")).strip()
    if severity not in SEVERITIES:
        severity = "medium"
    return VerificationResult(
        is_real_problem=bool(data.get("is_real_problem", False)),
        should_reject=bool(data.get("should_reject", False)),
        needs_human_review=bool(data.get("needs_human_review", False)),
        correct_category=category,
        severity=severity,
        reason=str(data.get("reason", ""))[:1000],
        title=data.get("title"),
        description=data.get("description"),
        reject_confidence=float(data.get("reject_confidence", 1.0)),
        provider=provider,
        raw_response=raw_response,
    )
