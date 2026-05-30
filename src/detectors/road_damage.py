"""
RoadDamageDetector — highest-priority specialist (OpenWave category 9).

Ensembles the strongest available road-damage weights, because on our real
Narimanov dashcam they have complementary strengths (measured):
  • models/pothole_yolov8.pt  — fires on potholes every frame at conf 0.85–0.90
    (strong on THIS footage; carries the demo).
  • models/road_damage_rdd.pt — RDD2022 YOLOv8 (github.com/oracl4/RoadDamageDetection),
    classes Longitudinal/Transverse/Alligator Crack + Potholes. Weaker on this
    footage but adds CRACK coverage the pothole model lacks.

Both map to category 9 and feed the same tracking + fusion, so the same hole seen
by both is merged into one issue. Missing weights are skipped (never block).
"""

from __future__ import annotations

from pathlib import Path

from .base import Detection, Detector

# (weights, conf, collapse_label or None) — first present = primary signal.
ROAD_MODELS = [
    ("models/pothole_yolov8.pt", 0.35, "pothole"),
    ("models/road_damage_rdd.pt", 0.30, None),   # keep RDD class names (crack types)
]
ROAD_DAMAGE_CATEGORY = 9


class RoadDamageDetector(Detector):
    name = "road-damage"

    def __init__(self, models=ROAD_MODELS, conf: float | None = None):
        from ultralytics import YOLO
        self.models = []
        for weights, default_conf, collapse in models:
            if not Path(weights).exists():
                print(f"  ⓘ road-damage: {weights} missing, skipping")
                continue
            m = YOLO(weights)
            self.models.append((m, conf if conf is not None else default_conf, collapse))
            print(f"  road-damage ← {weights}  conf≥{conf or default_conf}  "
                  f"({len(m.names)} classes)")
        if not self.models:
            raise FileNotFoundError("road-damage: no weights found in models/")

    def detect_frame(self, frame, frame_number: int) -> list[Detection]:
        out: list[Detection] = []
        for model, conf, collapse in self.models:
            r = model.predict(frame, conf=conf, verbose=False)[0]
            if r.boxes is None:
                continue
            for b in r.boxes:
                label = collapse or r.names[int(b.cls)]
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                out.append(Detection(
                    label=label, category_id=ROAD_DAMAGE_CATEGORY, confidence=float(b.conf),
                    bbox=(x1, y1, x2, y2), frame_number=frame_number,
                    source_detector=self.name,
                ))
        return out
