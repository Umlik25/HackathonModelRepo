"""
CurbDamageDetector — OpenWave category 14.

Accepts either a dedicated curb checkpoint or a damaged-sidewalk export. The
label allowlist keeps generic pothole/manhole-style classes from becoming
sidewalk/curb issues by accident.
"""

from __future__ import annotations

from pathlib import Path

from .yolo_detector import YoloDetector

CURB_DAMAGE_WEIGHTS = "models/curb_damage.pt"
DAMAGED_SIDEWALK_WEIGHTS = "models/damaged_sidewalk.pt"
SIDEWALK_CURB_CATEGORY = 14
SIDEWALK_CURB_LABELS = {
    "damaged sidewalk",
    "sidewalk damage",
    "broken sidewalk",
    "sidewalk crack",
    "damaged curb",
    "curb damage",
    "broken curb",
    "shifted curb",
    "bordillo roto",
    "losa danada",
    "losa agrietada",
    "losa faltante",
    "losa levantada",
    "suelo levantado",
    "grieta",
}


class CurbDamageDetector(YoloDetector):
    def __init__(self, weights: str | None = None, conf: float = 0.35):
        if weights is None:
            weights = (
                CURB_DAMAGE_WEIGHTS
                if Path(CURB_DAMAGE_WEIGHTS).exists()
                else DAMAGED_SIDEWALK_WEIGHTS
            )
        super().__init__(
            "curb-damage",
            weights,
            SIDEWALK_CURB_CATEGORY,
            conf=conf,
            allowed_labels=SIDEWALK_CURB_LABELS,
        )
