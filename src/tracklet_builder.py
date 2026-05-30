"""
TrackletBuilder.

Groups tracked detections into tracklets keyed by (video_id, scene_id, track_id,
category_id). One tracklet = one object's life as the tracker saw it. The
IssueFusionAggregator then confirms/merges tracklets into unique issues.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from detectors.base import Detection


@dataclass
class Tracklet:
    video_id: str
    scene_id: int
    track_id: int
    category_id: int
    detections: list[Detection] = field(default_factory=list)

    def add(self, det: Detection):
        self.detections.append(det)

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def frames(self) -> list[int]:
        return [d.frame_number for d in self.detections]

    @property
    def first_frame(self) -> int:
        return min(self.frames)

    @property
    def last_frame(self) -> int:
        return max(self.frames)

    @property
    def confidence_avg(self) -> float:
        return sum(d.confidence for d in self.detections) / self.count

    @property
    def best_detection(self) -> Detection:
        return max(self.detections, key=lambda d: d.confidence)


class TrackletBuilder:
    def __init__(self, video_id: str):
        self.video_id = video_id
        self._tracklets: dict[tuple[int, int, int], Tracklet] = {}

    def add(self, det: Detection, track_id: int):
        key = (det.scene_id, track_id, det.category_id)
        t = self._tracklets.get(key)
        if t is None:
            t = Tracklet(self.video_id, det.scene_id, track_id, det.category_id)
            self._tracklets[key] = t
        t.add(det)

    def tracklets(self) -> list[Tracklet]:
        return list(self._tracklets.values())
