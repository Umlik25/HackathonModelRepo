"""Detector abstraction + concrete no-training detectors for OpenWave.

Concrete detector modules are imported lazily so tests and lightweight service
code can use ``detectors.base`` without importing cv2/onnxruntime/ultralytics.
"""

from importlib import import_module

from .base import Detection, Detector

__all__ = [
    "Detection", "Detector", "YoloDetector",
    "RoadDamageDetector", "LitterDetector", "PLitterStreetDetector", "GarbageContainerDetector",
    "CurbDamageDetector", "build_optional_detectors",
]

_LAZY_EXPORTS = {
    "YoloDetector": ".yolo_detector",
    "RoadDamageDetector": ".road_damage",
    "LitterDetector": ".litter",
    "PLitterStreetDetector": ".plitter_street",
    "GarbageContainerDetector": ".garbage_container",
    "CurbDamageDetector": ".curb_damage",
    "build_optional_detectors": ".roboflow",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
