"""Detector abstraction + concrete no-training detectors for OpenWave."""

from .base import Detection, Detector
from .yolo_detector import YoloDetector
from .road_damage import RoadDamageDetector
from .litter import LitterDetector
from .plitter_street import PLitterStreetDetector
from .garbage_container import GarbageContainerDetector
from .curb_damage import CurbDamageDetector
from .roboflow import build_optional_detectors

__all__ = [
    "Detection", "Detector", "YoloDetector",
    "RoadDamageDetector", "LitterDetector", "PLitterStreetDetector", "GarbageContainerDetector",
    "CurbDamageDetector", "build_optional_detectors",
]
