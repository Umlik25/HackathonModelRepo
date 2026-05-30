"""
IssueFusionAggregator — turns tracklets into UNIQUE municipal issues.

Core rule: a raw detection is not an issue. A *confirmed* group of tracked
detections is one issue. One pothole seen in 30 frames → exactly one issue with
evidence_count=30, duplicate_count=29.

Confirmation: a tracklet is kept only if it
  • appears in ≥ MIN_FRAMES frames,
  • has average confidence ≥ MIN_AVG_CONF,
  • maps to one of our selected categories.
  • is not a camera-fixed artifact (stable bbox center + stable area).

Deduplication / merging (same real object = ONE issue):
  • same scene_id + track_id + category → already one tracklet (TrackletBuilder).
  • track_id changed but same scene/category, nearby frames, similar bbox center → merge.
  • GPS present + same scene/category + nearby location → merge.
  • a matching issue is UPDATED, never duplicated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from categories import (SELECTED_CATEGORIES, base_priority, category_name,
                        deadline_hours, needs_human_review)
from detectors.base import Detection
from tracklet_builder import Tracklet

MIN_FRAMES = 3
MIN_AVG_CONF = 0.35
CATEGORY_MIN_AVG_CONF = {
    7: 0.20,  # garbage-container candidates are VLM/final-verifier checked
}
MERGE_FRAME_GAP = 15      # frames: max gap to treat a new track as the same object
CENTER_DIST_FRAC = 0.18   # boundary bbox centers within this fraction of frame diagonal
GPS_MERGE_M = 25.0        # metres
ARTIFACT_EDGE_FRAC = 0.10
ARTIFACT_COVERAGE_FRAC = 0.40
ARTIFACT_MIN_EVIDENCE = 30
ARTIFACT_CENTER_STD_FRAC = 0.04
ARTIFACT_AREA_CV = 0.25
ARTIFACT_CATEGORIES = {6, 7}
SHORT_ARTIFACT_MIN_EVIDENCE = 3
SHORT_ARTIFACT_CENTER_STD_FRAC = 0.003
SHORT_ARTIFACT_AREA_CV = 0.06
SHORT_ARTIFACT_CATEGORIES = {6, 7}
ROAD_REFLECTION_CATEGORY = 9
ROAD_REFLECTION_MIN_EVIDENCE = 20
ROAD_REFLECTION_CENTER_STD_FRAC = 0.04
ROAD_REFLECTION_AREA_CV = 0.25
ROAD_REFLECTION_X_RANGE = (0.68, 0.90)
ROAD_REFLECTION_Y_RANGE = (0.62, 0.82)


def _center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _haversine_m(a, b):
    r = 6371000
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp = math.radians(b[0] - a[0]); dl = math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def _area(bbox):
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


@dataclass
class Issue:
    id: str
    video_id: str
    scene_id: int
    category_id: int
    category_name: str
    detected_label: str
    confidence_avg: float
    confidence_max: float
    first_frame: int
    last_frame: int
    best_frame_path: str
    bbox_best: tuple[float, float, float, float]
    latitude: float | None
    longitude: float | None
    evidence_count: int
    duplicate_count: int
    priority_score: int
    deadline_hours: int
    status: str
    needs_human_review: bool
    source_detector: str
    tracked_video_path: str | None
    tracked_video_url: str | None
    created_at: str
    updated_at: str
    best_frame_number: int = field(default=0, repr=False)
    best_track_id: int = field(default=-1, repr=False)
    track_keys: list[tuple[int, int, int]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d.pop("best_frame_number", None)
        d.pop("best_track_id", None)
        d.pop("track_keys", None)
        return d


class _Group:
    """A growing cluster of detections representing ONE physical issue."""

    def __init__(self, scene_id: int, category_id: int):
        self.scene_id = scene_id
        self.category_id = category_id
        self.dets: list[Detection] = []
        self.track_keys: set[tuple[int, int, int]] = set()

    def absorb(self, tracklet: Tracklet):
        self.dets.extend(tracklet.detections)
        self.track_keys.add((tracklet.scene_id, tracklet.track_id, tracklet.category_id))

    @property
    def first_frame(self): return min(d.frame_number for d in self.dets)
    @property
    def last_frame(self): return max(d.frame_number for d in self.dets)
    @property
    def best(self): return max(self.dets, key=lambda d: d.confidence)
    def det_at_or_near(self, frame): return min(self.dets, key=lambda d: abs(d.frame_number - frame))


class IssueFusionAggregator:
    def __init__(self, gps_fn: Callable[[int], tuple[float, float]] | None = None,
                 min_frames: int = MIN_FRAMES, min_avg_conf: float = MIN_AVG_CONF,
                 frame_diag: float = 1.0, scene_stats: dict[int, dict] | None = None,
                 frame_size: tuple[int, int] | None = None):
        self.gps_fn = gps_fn
        self.min_frames = min_frames
        self.min_avg_conf = min_avg_conf
        self.frame_diag = frame_diag
        self.scene_stats = scene_stats or {}
        self.frame_size = frame_size
        self.filtered_artifact_count = 0

    def aggregate(self, tracklets: list[Tracklet], video_id: str) -> list[Issue]:
        self.filtered_artifact_count = 0
        confirmed = [t for t in tracklets
                     if t.count >= self.min_frames
                     and t.confidence_avg >= self._min_avg_conf(t.category_id)
                     and t.category_id in SELECTED_CATEGORIES]
        confirmed.sort(key=lambda t: t.first_frame)

        groups: list[_Group] = []
        for t in confirmed:
            g = self._find_group(groups, t)
            if g is None:
                g = _Group(t.scene_id, t.category_id)
                groups.append(g)
            g.absorb(t)

        issues = []
        for group_number, g in enumerate(groups, start=1):
            if self._is_camera_fixed_artifact(g):
                self.filtered_artifact_count += 1
                continue
            issues.append(self._to_issue(g, video_id, group_number))
        return issues

    def _min_avg_conf(self, category_id: int) -> float:
        return CATEGORY_MIN_AVG_CONF.get(category_id, self.min_avg_conf)

    def _find_group(self, groups, t: Tracklet):
        for g in groups:
            if g.scene_id != t.scene_id or g.category_id != t.category_id:
                continue
            gap = t.first_frame - g.last_frame
            if 0 <= gap <= MERGE_FRAME_GAP:                       # id-switch merge
                (ax, ay) = _center(g.det_at_or_near(g.last_frame).bbox)
                (bx, by) = _center(t.detections[0].bbox)
                if math.hypot(ax - bx, ay - by) <= CENTER_DIST_FRAC * self.frame_diag:
                    return g
            if self.gps_fn is not None and abs(gap) <= 4 * MERGE_FRAME_GAP:  # GPS merge
                if _haversine_m(self.gps_fn(g.best.frame_number),
                                self.gps_fn(t.best_detection.frame_number)) <= GPS_MERGE_M:
                    return g
        return None

    def _is_camera_fixed_artifact(self, g: _Group) -> bool:
        stats = self.scene_stats.get(g.scene_id)
        if stats is None:
            return False

        scene_first = int(stats.get("first_frame", g.first_frame))
        scene_last = int(stats.get("last_frame", g.last_frame))
        processed_frames = int(stats.get("processed_frames", 0)) or 1
        scene_len = max(1, scene_last - scene_first + 1)

        starts_near_begin = g.first_frame <= scene_first + ARTIFACT_EDGE_FRAC * scene_len
        ends_near_end = g.last_frame >= scene_last - ARTIFACT_EDGE_FRAC * scene_len
        unique_frames = len({d.frame_number for d in g.dets})
        coverage_ok = (
            unique_frames / processed_frames >= ARTIFACT_COVERAGE_FRAC
            or len(g.dets) >= ARTIFACT_MIN_EVIDENCE
        )
        centers = [_center(d.bbox) for d in g.dets]
        mean_x = sum(x for x, _ in centers) / len(centers)
        mean_y = sum(y for _, y in centers) / len(centers)
        center_std = math.sqrt(
            sum((x - mean_x) ** 2 + (y - mean_y) ** 2 for x, y in centers) / len(centers)
        )
        center_stable = center_std / max(1.0, self.frame_diag) <= ARTIFACT_CENTER_STD_FRAC

        areas = [_area(d.bbox) for d in g.dets]
        mean_area = sum(areas) / len(areas)
        if mean_area <= 0:
            return False
        area_std = math.sqrt(sum((a - mean_area) ** 2 for a in areas) / len(areas))
        area_stable = area_std / mean_area <= ARTIFACT_AREA_CV

        if self._is_road_windshield_reflection(
            g, mean_x, mean_y, unique_frames, center_std, area_std / mean_area
        ):
            return True

        if g.category_id not in ARTIFACT_CATEGORIES:
            return False

        if starts_near_begin and ends_near_end and coverage_ok:
            return center_stable and area_stable

        short_center_stable = (
            center_std / max(1.0, self.frame_diag) <= SHORT_ARTIFACT_CENTER_STD_FRAC
        )
        short_area_stable = area_std / mean_area <= SHORT_ARTIFACT_AREA_CV
        return (
            g.category_id in SHORT_ARTIFACT_CATEGORIES
            and
            unique_frames >= SHORT_ARTIFACT_MIN_EVIDENCE
            and short_center_stable
            and short_area_stable
        )

    def _is_road_windshield_reflection(self, g: _Group, mean_x: float, mean_y: float,
                                       unique_frames: int, center_std: float,
                                       area_cv: float) -> bool:
        if g.category_id != ROAD_REFLECTION_CATEGORY or self.frame_size is None:
            return False
        frame_w, frame_h = self.frame_size
        if frame_w <= 0 or frame_h <= 0:
            return False
        norm_x = mean_x / frame_w
        norm_y = mean_y / frame_h
        in_reflection_zone = (
            ROAD_REFLECTION_X_RANGE[0] <= norm_x <= ROAD_REFLECTION_X_RANGE[1]
            and ROAD_REFLECTION_Y_RANGE[0] <= norm_y <= ROAD_REFLECTION_Y_RANGE[1]
        )
        return (
            in_reflection_zone
            and unique_frames >= ROAD_REFLECTION_MIN_EVIDENCE
            and center_std / max(1.0, self.frame_diag) <= ROAD_REFLECTION_CENTER_STD_FRAC
            and area_cv <= ROAD_REFLECTION_AREA_CV
        )

    def _to_issue(self, g: _Group, video_id: str, n: int) -> Issue:
        best = g.best
        evidence = len(g.dets)
        conf_avg = sum(d.confidence for d in g.dets) / evidence
        conf_max = max(d.confidence for d in g.dets)
        cat = g.category_id

        score = base_priority(cat) + min(10, evidence // 3) + int(conf_max * 10) - 5
        score = max(0, min(100, score))

        lat = lng = None
        if self.gps_fn is not None:
            lat, lng = self.gps_fn(best.frame_number)

        now = datetime.now(timezone.utc).isoformat()
        sources = "+".join(sorted({d.source_detector for d in g.dets}))
        return Issue(
            id=f"{video_id}_iss_{n:03d}",
            video_id=video_id,
            scene_id=g.scene_id,
            category_id=cat,
            category_name=category_name(cat),
            detected_label=best.label,
            confidence_avg=round(conf_avg, 3),
            confidence_max=round(conf_max, 3),
            first_frame=g.first_frame,
            last_frame=g.last_frame,
            best_frame_path="",
            bbox_best=tuple(round(v, 1) for v in best.bbox),
            latitude=round(lat, 6) if lat is not None else None,
            longitude=round(lng, 6) if lng is not None else None,
            evidence_count=evidence,
            duplicate_count=evidence - 1,
            priority_score=score,
            deadline_hours=deadline_hours(cat),
            status="new",
            needs_human_review=needs_human_review(cat, conf_avg),
            source_detector=sources,
            tracked_video_path=None,
            tracked_video_url=None,
            created_at=now,
            updated_at=now,
            best_frame_number=best.frame_number,
            best_track_id=best.track_id if best.track_id is not None else -1,
            track_keys=sorted(g.track_keys),
        )
