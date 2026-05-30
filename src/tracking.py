"""
Multi-detector tracking.

All detectors' detections for a frame are merged and fed to ONE Ultralytics
tracker (BoT-SORT preferred — camera-motion compensation suits a moving dashcam;
ByteTrack fallback). The tracker assigns a persistent track_id, so the same
physical object across many frames shares one id — the basis of "one real problem
= one issue, not one per frame".

The Ultralytics trackers want a results object exposing .conf/.cls/.xywh/.xyxy,
len() and boolean-mask indexing; `_Dets` provides exactly that. The tracker
returns rows [x1,y1,x2,y2, track_id, score, cls, det_index]; det_index maps each
tracked box back to the detection we fed in.
"""

from __future__ import annotations

import numpy as np

from detectors.base import Detection


class _Dets:
    """Minimal detections object the Ultralytics trackers accept."""

    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    @property
    def xywh(self):
        x1, y1, x2, y2 = self.xyxy.T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1), (y2 - y1)], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, mask):
        return _Dets(self.xyxy[mask], self.conf[mask], self.cls[mask])


def _load_tracker(prefer: str = "botsort"):
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker

    order = [("botsort", "botsort.yaml", BOTSORT), ("bytetrack", "bytetrack.yaml", BYTETracker)]
    if prefer == "bytetrack":
        order.reverse()
    for name, yaml_name, cls in order:
        try:
            args = IterableSimpleNamespace(**YAML.load(check_yaml(yaml_name)))
            return name, cls(args)
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️  tracker {name} unavailable ({e}); trying next")
    raise RuntimeError("No Ultralytics tracker could be constructed")


class MultiDetectorTracker:
    """Wraps one Ultralytics tracker and tags each detection with a track_id."""

    def __init__(self, prefer: str = "botsort"):
        self.backend, self._tracker = _load_tracker(prefer)

    def update(self, detections: list[Detection], frame) -> list[tuple[Detection, int]]:
        if not detections:
            self._tracker.update(_Dets(np.empty((0, 4)), np.empty((0,)), np.empty((0,))), img=frame)
            return []
        dets = _Dets(
            xyxy=[d.bbox for d in detections],
            conf=[d.confidence for d in detections],
            cls=[d.category_id for d in detections],
        )
        rows = self._tracker.update(dets, img=frame)
        out: list[tuple[Detection, int]] = []
        for row in rows:
            track_id, det_index = int(row[4]), int(row[7])
            if 0 <= det_index < len(detections):
                out.append((detections[det_index], track_id))
        return out
