"""
Detector abstraction.

Every detector — whatever weights it wraps — turns one video frame into a list
of `Detection`s in ONE normalized format, so the rest of the pipeline (tracking →
tracklets → issue fusion) never cares which model produced what.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Detection:
    """One raw detection in one frame. A raw detection is NOT an issue —
    it becomes an issue only after tracking + temporal confirmation."""
    label: str                               # model's class label, e.g. "Potholes"
    category_id: int                         # mapped official category (1–16)
    confidence: float
    bbox: tuple[float, float, float, float]   # xyxy in pixels
    frame_number: int
    source_detector: str                     # "road-damage" | "litter" | ...
    track_id: int | None = None              # set by the tracker (None until tracked)
    scene_id: int = 0                         # set by the pipeline for scene-aware fusion


class Detector(ABC):
    name: str = "detector"

    @abstractmethod
    def detect_frame(self, frame, frame_number: int) -> list[Detection]:
        """Run the model on one BGR frame and return normalized detections."""
        raise NotImplementedError
