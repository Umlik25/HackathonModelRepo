"""
GarbageContainerDetector — OpenWave category 7.

Only problematic labels are mapped to issues. Normal/empty/healthy bin labels
must stay out of the pipeline so a visible container does not become a problem.
"""

from __future__ import annotations

from .yolo_detector import YoloDetector, normalize_label

GARBAGE_CONTAINER_WEIGHTS = "models/garbage_container.pt"
GARBAGE_CONTAINER_CATEGORY = 7
MIN_GARBAGE_CONTAINER_CONF = 0.20
PROBLEM_LABELS = {
    "dustbin overflow",
    "dustbin_overflow",
    "overflowing bin",
    "overflowing trash bin",
    "full bin",
    "full trash bin",
    "close full",
    "closed full",
    "broken trash can",
    "broken dustbin",
    "garbage",
    "trash flow",
    "garbage pile",
    # Some frames with visibly full bins are classified by this weak model as
    # empty_dustbin. Keep it as a candidate; final verifier/admin review decides
    # whether it is actually empty or overflowing.
    "empty_dustbin",
}


def _looks_like_vehicle_box(bbox, frame_shape) -> bool:
    """Reject large, wide boxes that this weak overflow model confuses with cars."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    if box_w == 0 or box_h == 0 or width == 0 or height == 0:
        return True

    width_ratio = box_w / width
    height_ratio = box_h / height
    area_ratio = (box_w * box_h) / (width * height)
    aspect = box_w / box_h

    if aspect < 0.45 and height_ratio > 0.12:
        return True
    if aspect < 0.55 and height_ratio > 0.18:
        return True
    if width_ratio > 0.35:
        return True
    if area_ratio > 0.08:
        return True
    if aspect > 1.75 and area_ratio > 0.025:
        return True
    if aspect > 2.2 and height_ratio > 0.12:
        return True
    return False


class GarbageContainerDetector(YoloDetector):
    def __init__(self, weights: str = GARBAGE_CONTAINER_WEIGHTS, conf: float = 0.35):
        conf = max(conf, MIN_GARBAGE_CONTAINER_CONF)
        super().__init__(
            "garbage-container",
            weights,
            GARBAGE_CONTAINER_CATEGORY,
            conf=conf,
            allowed_labels=PROBLEM_LABELS,
        )

    def detect_frame(self, frame, frame_number: int):
        detections = super().detect_frame(frame, frame_number)
        out = []
        for det in detections:
            if _looks_like_vehicle_box(det.bbox, frame.shape):
                continue
            if normalize_label(det.label) == "empty dustbin":
                det.label = "trash_bin_candidate"
                det.needs_bin_state_verification = True
            out.append(det)
        return out
