"""
pLitterStreet ONNX detector.

The pLitterStreet YOLOv5l checkpoint is not Ultralytics-v8 compatible as a .pt,
so we run the exported ONNX directly. It detects vehicle-mounted street plastic
litter classes and still returns the project's normalized Detection objects.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .base import Detection, Detector
from .yolo_detector import normalize_label

PLITTER_STREET_WEIGHTS = "models/litter_plitter_street.onnx"
PLITTER_STREET_CATEGORY = 6
PLITTER_STREET_MODEL_SIZE = 640
PLITTER_STREET_NAMES = {
    0: "Plastic",
    1: "Pile",
    2: "Face mask",
    3: "Trash bin",
}
PLITTER_STREET_ISSUE_LABELS = {
    "plastic",
    "pile",
    "face mask",
}


def _letterbox(frame, size: int = PLITTER_STREET_MODEL_SIZE):
    h, w = frame.shape[:2]
    ratio = min(size / h, size / w)
    new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
    pad_w = (size - new_w) / 2
    pad_h = (size - new_h) / 2
    if (w, h) != (new_w, new_h):
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        frame,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, ratio, (pad_w, pad_h)


class PLitterStreetDetector(Detector):
    def __init__(self, weights: str = PLITTER_STREET_WEIGHTS, conf: float = 0.35,
                 iou: float = 0.45):
        if not Path(weights).exists():
            raise FileNotFoundError(f"litter-plitter-street: weights not found: {weights}")
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "litter-plitter-street requires onnxruntime; install requirements.txt"
            ) from exc

        self.name = "litter-plitter-street"
        self.weights = weights
        self.conf = conf
        self.iou = iou
        self.category_id = PLITTER_STREET_CATEGORY
        self._session = ort.InferenceSession(weights, providers=["CPUExecutionProvider"])
        self._input_name = self._session.get_inputs()[0].name
        print(f"  {self.name}: {weights}  conf≥{conf}  → category {self.category_id} "
              f"({len(PLITTER_STREET_NAMES)} model classes)")

    def detect_frame(self, frame, frame_number: int) -> list[Detection]:
        padded, ratio, (pad_w, pad_h) = _letterbox(frame)
        model_input = (
            cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
            .transpose(2, 0, 1)
            .astype(np.float32)
            / 255.0
        )[None]

        pred = self._session.run(None, {self._input_name: model_input})[0][0]
        if pred.size == 0:
            return []

        class_scores = pred[:, 5:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = pred[:, 4] * np.max(class_scores, axis=1)
        keep = confidences >= self.conf
        pred = pred[keep]
        class_ids = class_ids[keep]
        confidences = confidences[keep]
        if len(pred) == 0:
            return []

        xywh = pred[:, :4]
        xyxy = np.empty_like(xywh)
        xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2

        original_h, original_w = frame.shape[:2]
        nms_boxes = []
        original_boxes = []
        for x1, y1, x2, y2 in xyxy:
            x1 = max(0.0, min(original_w - 1.0, (float(x1) - pad_w) / ratio))
            x2 = max(0.0, min(original_w - 1.0, (float(x2) - pad_w) / ratio))
            y1 = max(0.0, min(original_h - 1.0, (float(y1) - pad_h) / ratio))
            y2 = max(0.0, min(original_h - 1.0, (float(y2) - pad_h) / ratio))
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            nms_boxes.append([x1, y1, w, h])
            original_boxes.append((x1, y1, x2, y2))

        selected = cv2.dnn.NMSBoxes(
            nms_boxes,
            confidences.astype(float).tolist(),
            self.conf,
            self.iou,
        )
        out: list[Detection] = []
        for index in np.array(selected).reshape(-1) if len(selected) else []:
            raw_label = PLITTER_STREET_NAMES.get(int(class_ids[index]), "unknown")
            if normalize_label(raw_label) not in PLITTER_STREET_ISSUE_LABELS:
                continue
            out.append(Detection(
                label="litter",
                category_id=self.category_id,
                confidence=float(confidences[index]),
                bbox=original_boxes[index],
                frame_number=frame_number,
                source_detector=self.name,
            ))
        return out
