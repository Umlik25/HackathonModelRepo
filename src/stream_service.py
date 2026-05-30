"""Streaming detection session for the OpenWave microservice.

The existing CLI pipeline processes a whole video file. This module exposes the
same core idea frame-by-frame: receive frame + GPS, track detections over time,
fuse them into unique issues, and optionally push them to the main backend.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend_client import BackendIssueClient
from detectors.base import Detection, Detector
from issue_fusion import IssueFusionAggregator
from tracklet_builder import TrackletBuilder


@dataclass
class FrameCoordinate:
    frame_number: int
    latitude: float
    longitude: float
    timestamp: float | None = None


class StreamDetectionSession:
    """Stateful frame-by-frame detection run."""

    def __init__(
        self,
        run_id: str,
        detectors: list[Detector],
        tracker,
        out_dir: Path | str = "output/stream_runs",
        backend_client: BackendIssueClient | None = None,
        min_frames: int = 3,
        stride: int = 1,
        save_outputs: bool = True,
        verify_mode: str = "off",
        vlm_provider: str = "nvidia",
        vlm_min_reject_confidence: float = 0.75,
        issue_verifier=None,
    ):
        if verify_mode not in {"off", "suspicious", "all"}:
            raise ValueError("verify_mode must be 'off', 'suspicious', or 'all'")
        self.run_id = run_id
        self.detectors = detectors
        self.tracker = tracker
        self.backend_client = backend_client or BackendIssueClient.from_env()
        self.min_frames = min_frames
        self.stride = max(1, stride)
        self.save_outputs = save_outputs
        self.verify_mode = verify_mode
        self.vlm_provider = vlm_provider
        self.vlm_min_reject_confidence = vlm_min_reject_confidence
        self.issue_verifier = issue_verifier
        self.out_dir = Path(out_dir) / run_id

        self.builder = TrackletBuilder(run_id)
        self.track_best: dict[tuple[int, int, int], dict[str, Any]] = {}
        self.scene_stats = {0: {"first_frame": 0, "last_frame": 0, "processed_frames": 0}}
        self.coordinates: list[FrameCoordinate] = []
        self.frame_count = 0
        self.processed_frames = 0
        self.frame_size: tuple[int, int] | None = None
        self.frame_diag = 1.0
        self.finished = False
        self.issues = []
        self.rejected_by_verifier: list[dict[str, Any]] = []
        self.sent_issue_ids: set[str] = set()

    def add_frame(
        self,
        frame,
        timestamp: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
    ) -> dict[str, Any]:
        if self.finished:
            raise RuntimeError("Cannot add frames after finish()")

        frame_number = self.frame_count
        self.frame_count += 1
        self._remember_frame_size(frame)

        stats = self.scene_stats[0]
        stats["last_frame"] = frame_number
        if latitude is not None and longitude is not None:
            self.coordinates.append(FrameCoordinate(frame_number, float(latitude), float(longitude), timestamp))

        if frame_number % self.stride != 0:
            return {"frame_number": frame_number, "processed": False, "detections": 0}

        detections: list[Detection] = []
        for detector in self.detectors:
            detections.extend(detector.detect_frame(frame, frame_number))
        for detection in detections:
            detection.scene_id = 0

        tracked_pairs = self.tracker.update(detections, frame)
        for detection, track_id in tracked_pairs:
            detection.track_id = int(track_id)
            self.builder.add(detection, int(track_id))
            self._remember_best_frame(detection, frame)

        self.processed_frames += 1
        stats["processed_frames"] += 1
        return {
            "frame_number": frame_number,
            "processed": True,
            "detections": len(detections),
            "tracked": len(tracked_pairs),
        }

    def preview_issues(self):
        return self._aggregate()

    def finish(self):
        if self.finished:
            return self.issues
        self.issues = self._aggregate()
        self.issues = self._verify_issues(self.issues)
        if self.save_outputs:
            self._write_outputs()
        self.finished = True
        return self.issues

    def send_issues_to_backend(self) -> list[dict[str, Any]]:
        issues = self.finish()
        unsent = [issue for issue in issues if issue.id not in self.sent_issue_ids]
        results = self.backend_client.send_issues(unsent)
        for issue in unsent:
            self.sent_issue_ids.add(issue.id)
        return results

    def _aggregate(self):
        gps_fn = self._gps_at_frame if self.coordinates else None
        aggregator = IssueFusionAggregator(
            gps_fn=gps_fn,
            min_frames=self.min_frames,
            frame_diag=self.frame_diag,
            scene_stats=self.scene_stats,
            frame_size=self.frame_size,
        )
        return aggregator.aggregate(self.builder.tracklets(), self.run_id)

    def _gps_at_frame(self, frame_number: int) -> tuple[float, float]:
        nearest = min(self.coordinates, key=lambda item: abs(item.frame_number - frame_number))
        return nearest.latitude, nearest.longitude

    def _remember_frame_size(self, frame) -> None:
        if self.frame_size is not None:
            return
        shape = getattr(frame, "shape", None)
        if shape is None or len(shape) < 2:
            return
        height, width = int(shape[0]), int(shape[1])
        self.frame_size = (width, height)
        self.frame_diag = float(math.hypot(width, height))

    def _remember_best_frame(self, detection: Detection, frame) -> None:
        if detection.track_id is None:
            return
        key = (detection.scene_id, detection.track_id, detection.category_id)
        previous = self.track_best.get(key)
        if previous is not None and detection.confidence <= previous["conf"]:
            return
        image = frame.copy() if hasattr(frame, "copy") else frame
        self.track_best[key] = {"conf": detection.confidence, "img": image, "bbox": detection.bbox}

    def _write_outputs(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        from pipeline import _render_and_save

        _render_and_save(self.issues, self.track_best, self.out_dir, self.run_id)

    def _verify_issues(self, issues):
        if self.verify_mode == "off" or not issues:
            return issues

        from verifier.issue_verifier import (build_issue_verifier,
                                             verify_issues_for_final_output,
                                             write_rejected_by_vlm)

        verifier = self.issue_verifier
        if verifier is None:
            verifier = build_issue_verifier(self.vlm_provider, enable_vlm=True)

        verified, rejected = verify_issues_for_final_output(
            issues=issues,
            out_dir=self.out_dir,
            track_best=self.track_best,
            video_path=None,
            verifier=verifier,
            vlm_verify_all=self.verify_mode == "all",
            min_reject_confidence=self.vlm_min_reject_confidence,
        )
        self.rejected_by_verifier = rejected
        if rejected:
            write_rejected_by_vlm(self.out_dir, self.run_id, rejected)
        return verified


def build_default_detectors(enable_containers: bool = False):
    """Load real CV detectors. This is intentionally not used by unit tests."""
    from detectors import LitterDetector, RoadDamageDetector, build_optional_detectors

    detectors: list[Detector] = []
    detectors.append(RoadDamageDetector())
    detectors.append(LitterDetector())
    detectors.extend(build_optional_detectors(conf=0.20, include_garbage_container=enable_containers))
    return detectors


def build_default_tracker(prefer: str = "botsort"):
    from tracking import MultiDetectorTracker

    return MultiDetectorTracker(prefer=prefer)
