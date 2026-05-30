"""
LitterDetector — high-priority (OpenWave category 6: street cleanliness).

Prefers the pLitterStreet ONNX export when present, then models/litter_road_trash.pt,
and finally the TACO YOLOv8 model at models/litter_taco.pt. Accepted trash-like
classes collapse to a single "litter" label under category 6.

Note: trash on a moving dashcam is small/distant, so confidence is typically low
→ such issues are flagged needs_human_review by the fusion stage.
"""

from __future__ import annotations

from pathlib import Path

from .base import Detector
from .plitter_street import PLITTER_STREET_WEIGHTS, PLitterStreetDetector
from .yolo_detector import YoloDetector

IMPROVED_LITTER_WEIGHTS = "models/litter_road_trash.pt"
LITTER_WEIGHTS = "models/litter_taco.pt"
LITTER_CATEGORY = 6
LITTER_LABELS = {
    "litter",
    "trash",
    "garbage",
    "garbage bag",
    "trash bag",
    "plastic bag",
    "paper bag",
    "plastified paper bag",
    "single use carrier bag",
    "polypropylene bag",
    "plastic film",
    "plastic wrapper",
    "other plastic wrapper",
    "crisp packet",
    "plastic bottle",
    "other plastic bottle",
    "clear plastic bottle",
    "glass bottle",
    "bottle cap",
    "plastic bottle cap",
    "metal bottle cap",
    "drink can",
    "food can",
    "paper",
    "normal paper",
    "magazine paper",
    "wrapping paper",
    "tissues",
    "carton",
    "other carton",
    "drink carton",
    "corrugated carton",
    "meal carton",
    "pizza box",
    "cup",
    "paper cup",
    "plastic cup",
    "disposable plastic cup",
    "foam cup",
    "food waste",
    "disposable food container",
    "foam food container",
    "plastic container",
    "other plastic container",
    "styrofoam piece",
    "unlabeled litter",
    "cigarette",
}


class LitterDetector(Detector):
    def __init__(self, weights: str | None = None, conf: float = 0.30):
        if weights is None and Path(PLITTER_STREET_WEIGHTS).exists():
            self._impl = PLitterStreetDetector(conf=max(conf, 0.35))
        else:
            if weights is None:
                weights = (
                    IMPROVED_LITTER_WEIGHTS
                    if Path(IMPROVED_LITTER_WEIGHTS).exists()
                    else LITTER_WEIGHTS
                )
            self._impl = YoloDetector(
                "litter",
                weights,
                LITTER_CATEGORY,
                conf=conf,
                collapse_label="litter",
                allowed_labels=LITTER_LABELS,
            )
        self.name = self._impl.name

    def detect_frame(self, frame, frame_number: int):
        return self._impl.detect_frame(frame, frame_number)
