"""
OpenWave's 16 official categories + the rule-based logic hanging off them
(priority, deadline, human-review). All deterministic lookup tables — no ML —
so behaviour is explainable to judges.

We deliberately cover only the categories for which a STRONG no-training detector
exists (see SELECTED_CATEGORIES). We do not pretend to detect all 16.
"""

from __future__ import annotations

# id → (slug, human name)
CATEGORIES: dict[int, tuple[str, str]] = {
    1:  ("building_facade",    "Fences & building facades"),
    2:  ("green_zone",         "Green zones"),
    3:  ("fallen_tree",        "Fallen trees"),
    4:  ("flooding",           "Flooding"),
    5:  ("icing",              "Icing"),
    6:  ("street_cleanliness", "Street cleanliness"),
    7:  ("garbage_container",  "Garbage containers"),
    8:  ("unrestored_asphalt", "Dug-up asphalt"),
    9:  ("road_resurfacing",   "Road resurfacing"),
    10: ("advertising_board",  "Advertising boards"),
    11: ("storefront",         "Storefronts / showcases"),
    12: ("park_equipment",     "Parks & playgrounds"),
    13: ("fountain",           "Fountains"),
    14: ("sidewalk_curb",      "Sidewalks & curbs"),
    15: ("construction_fence", "Construction-site fences"),
    16: ("lighting",           "Lighting"),
}

# Only these are actually detected (a strong pretrained model exists for each).
#   9  ← RoadDamageDetector (RDD2022 YOLOv8)
#   6  ← LitterDetector (TACO YOLOv8)
#   7  ← garbage container (optional, Roboflow export)
#   14 ← damaged sidewalk (optional, Roboflow export)
#   1  ← wall/facade damage (optional, Roboflow export)
SELECTED_CATEGORIES = {9, 6, 7, 14, 1}


def category_name(category_id: int) -> str:
    return CATEGORIES.get(category_id, ("unknown", "Unknown"))[1]


def category_slug(category_id: int) -> str:
    return CATEGORIES.get(category_id, ("unknown", "Unknown"))[0]


# ── Rule-based priority & deadlines (NOT ML) ────────────────────────────────
_TIER = {
    "very_high": (90, 4),
    "high":      (70, 24),
    "medium":    (50, 72),
    "low":       (30, 168),
}
CATEGORY_TIER: dict[int, str] = {
    3: "very_high", 4: "very_high", 5: "very_high",
    8: "high", 9: "high", 14: "high", 16: "high",
    6: "medium", 7: "medium", 12: "medium", 15: "medium",
    1: "low", 2: "low", 10: "low", 11: "low", 13: "low",
}


def base_priority(category_id: int) -> int:
    return _TIER[CATEGORY_TIER.get(category_id, "low")][0]


def deadline_hours(category_id: int) -> int:
    return _TIER[CATEGORY_TIER.get(category_id, "low")][1]


# ── Human-review rules ──────────────────────────────────────────────────────
# Categories hard to verify visually without context → always review.
REVIEW_CATEGORIES = {1, 2, 10, 11, 13}
LOW_CONFIDENCE_REVIEW = 0.50


def needs_human_review(category_id: int, confidence_avg: float) -> bool:
    return confidence_avg < LOW_CONFIDENCE_REVIEW or category_id in REVIEW_CATEGORIES
