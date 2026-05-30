"""
Optional detectors (OpenWave categories 7, 14, 1).

These activate only when a local YOLO .pt exists in models/. Some sources are
Roboflow exports; the garbage-container slot can also be filled by a public
Ultralytics-compatible checkpoint. Missing optional weights never block the MVP.

To enable one: export the model from Roboflow (Deploy → "Download weights" /
edge export → a YOLOv8 .pt), save it as the path below, and re-run.

  category 7  garbage container / overflow  → models/garbage_container.pt
              https://universe.roboflow.com/mariswary-deepak-4ajr0/garbage-can-overflow/model/1
              fallback: https://universe.roboflow.com/yolo-bin-project-v1/rubbish-bins-nhtww
  category 14 damaged sidewalk              → models/damaged_sidewalk.pt
              https://universe.roboflow.com/damagedsidewalks/damaged-sidewalks/model/1
  category 1  wall / facade damage          → models/wall_damage.pt
              https://universe.roboflow.com/crackdetection-planb/wall-damage-6n7dh/model/1
"""

from __future__ import annotations

from pathlib import Path

from .curb_damage import (CURB_DAMAGE_WEIGHTS, DAMAGED_SIDEWALK_WEIGHTS,
                          CurbDamageDetector)
from .garbage_container import (GARBAGE_CONTAINER_WEIGHTS,
                                GarbageContainerDetector)
from .yolo_detector import YoloDetector

WALL_DAMAGE_WEIGHTS = "models/wall_damage.pt"


def build_optional_detectors(conf: float = 0.35,
                             include_garbage_container: bool = False) -> list[YoloDetector]:
    """Return a YoloDetector for each optional model whose exported weights exist.
    Missing ones are skipped with a note (never block the app)."""
    active = []
    if include_garbage_container and Path(GARBAGE_CONTAINER_WEIGHTS).exists():
        active.append(GarbageContainerDetector(conf=conf))
    elif not include_garbage_container:
        print("  ⓘ optional detector 'garbage-container' (category 7) inactive — "
              "pass --enable-containers to include it")
    else:
        print("  ⓘ optional detector 'garbage-container' (category 7) inactive — "
              f"drop/export a .pt at {GARBAGE_CONTAINER_WEIGHTS}")

    if Path(CURB_DAMAGE_WEIGHTS).exists() or Path(DAMAGED_SIDEWALK_WEIGHTS).exists():
        active.append(CurbDamageDetector(conf=conf))
    else:
        print("  ⓘ optional detector 'curb-damage' (category 14) inactive — "
              f"drop/export a .pt at {CURB_DAMAGE_WEIGHTS} or {DAMAGED_SIDEWALK_WEIGHTS}")

    if Path(WALL_DAMAGE_WEIGHTS).exists():
        active.append(YoloDetector("wall-damage", WALL_DAMAGE_WEIGHTS, 1, conf=conf))
    else:
        print("  ⓘ optional detector 'wall-damage' (category 1) inactive — "
              f"drop/export a .pt at {WALL_DAMAGE_WEIGHTS}")
    return active
