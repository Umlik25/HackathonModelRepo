"""
Core detection module — the single source of truth for "image -> problems".

Used by both the single-image tester and the video pipeline (see pipeline.py).
Talks to Gemini, returns structured problems with bounding boxes, and can draw
those boxes onto an image.
"""

import json
import os
import time

from google import genai
from google.genai import types
from google.genai import errors as genai_errors
from PIL import Image, ImageDraw, ImageFont

MODEL = "gemini-3.5-flash"

# The 16 official problem categories from the hackathon rules.
CATEGORIES = [
    "building_facade", "green_zone", "fallen_tree", "flooding", "icing",
    "street_cleanliness", "garbage_container", "unrestored_asphalt",
    "road_resurfacing", "advertising_board", "storefront", "park_equipment",
    "fountain", "sidewalk_curb", "construction_fence", "lighting",
]

PROMPT = f"""You are an automated municipal inspection AI for Narimanov district (Baku).
Detect every urban-maintenance problem in this image AND give a bounding box for each.

Allowed categories (use exactly these slugs):
{", ".join(CATEGORIES)}

Return ONLY valid JSON in this exact shape:
{{
  "problems": [
    {{
      "category": "<slug>",
      "severity": <integer 1-10>,
      "description": "<short description>",
      "confidence": <float 0.0-1.0>,
      "box_2d": [<ymin>, <xmin>, <ymax>, <xmax>]
    }}
  ]
}}

box_2d coordinates MUST be integers normalized to a 0-1000 scale
(ymin/xmin = top-left, ymax/xmax = bottom-right).
If you see no problems, return {{"problems": []}}."""

_client = None


def _get_client() -> genai.Client:
    """Lazily create one shared Gemini client."""
    global _client
    if _client is None:
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("No GEMINI_API_KEY found. Put it in .env")
        _client = genai.Client()
    return _client


def detect_problems(image_bytes: bytes, mime_type: str = "image/jpeg", retries: int = 4) -> list[dict]:
    """Send one image to Gemini and return a list of problem dicts.

    Each problem: {category, severity, description, confidence, box_2d}.
    Retries transient API errors (503 overload / 429 rate limit) with backoff.
    Returns [] if nothing is found, the model output can't be parsed, or the
    frame keeps failing — so one bad frame never crashes a whole video run.
    """
    for attempt in range(retries):
        try:
            response = _get_client().models.generate_content(
                model=MODEL,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
            return json.loads(response.text).get("problems", [])
        except genai_errors.APIError as e:
            if getattr(e, "code", None) in (429, 500, 503) and attempt < retries - 1:
                wait = 2 ** attempt  # 1s, 2s, 4s, ...
                print(f"    ⚠️  API {e.code}, retrying in {wait}s ({attempt + 1}/{retries})")
                time.sleep(wait)
                continue
            print(f"    ⚠️  frame skipped (API error {getattr(e, 'code', '?')})")
            return []
        except (json.JSONDecodeError, TypeError, AttributeError):
            return []
    return []


def color_for(severity: int) -> str:
    """Box color by urgency: red (high) / orange (medium) / green (low)."""
    if severity >= 7:
        return "#FF3B30"
    if severity >= 4:
        return "#FF9500"
    return "#34C759"


def draw_boxes(img: Image.Image, problems: list[dict]) -> Image.Image:
    """Return a copy of `img` with a labeled colored box drawn per problem."""
    img = img.convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", max(16, w // 60))
    except OSError:
        font = ImageFont.load_default()

    for p in problems:
        box = p.get("box_2d")
        if not box or len(box) != 4:
            continue
        ymin, xmin, ymax, xmax = box
        left, right = xmin / 1000 * w, xmax / 1000 * w
        top, bottom = ymin / 1000 * h, ymax / 1000 * h
        sev = int(p.get("severity", 0))
        color = color_for(sev)

        draw.rectangle([left, top, right, bottom], outline=color, width=max(3, w // 300))
        label = f"{p.get('category', '?')} · sev {sev}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([left, top - th - 8, left + tw + 10, top], fill=color)
        draw.text((left + 5, top - th - 6), label, fill="white", font=font)

    return img
