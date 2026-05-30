"""
Generic local-YOLO detector.

Loads a pretrained .pt, optionally filters model labels, and maps accepted
detections to a single OpenWave category. Concrete detectors are thin configs
over this.
"""

from __future__ import annotations

import re
from pathlib import Path

from .base import Detection, Detector


def normalize_label(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()


class YoloDetector(Detector):
    def __init__(self, name: str, weights: str, category_id: int,
                 conf: float = 0.35, collapse_label: str | None = None,
                 allowed_labels: set[str] | None = None):
        if not Path(weights).exists():
            raise FileNotFoundError(f"{name}: weights not found: {weights}")
        from ultralytics import YOLO
        self.name = name
        self.category_id = category_id
        self.conf = conf
        self.collapse_label = collapse_label   # if set, report this label for every class
        self.allowed_labels = (
            {normalize_label(label) for label in allowed_labels}
            if allowed_labels is not None else None
        )
        self.model = YOLO(weights)
        print(f"  {name}: {weights}  conf≥{conf}  → category {category_id} "
              f"({len(self.model.names)} model classes)")

    def detect_frame(self, frame, frame_number: int) -> list[Detection]:
        r = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out: list[Detection] = []
        if r.boxes is None:
            return out
        names = r.names
        for b in r.boxes:
            raw_label = names[int(b.cls)]
            if (self.allowed_labels is not None
                    and normalize_label(raw_label) not in self.allowed_labels):
                continue
            label = self.collapse_label or raw_label
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append(Detection(
                label=label, category_id=self.category_id, confidence=float(b.conf),
                bbox=(x1, y1, x2, y2), frame_number=frame_number,
                source_detector=self.name,
            ))
        return out
