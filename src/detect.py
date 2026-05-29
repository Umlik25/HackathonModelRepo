"""
STEP 0 — The heart of the project (Google Gemini version).

Goal: prove that an AI can LOOK at a street photo and return a structured
list of urban problems. If this works, the whole "AI patrol" idea works.

Usage (run from the project root):
    python3 src/detect.py path/to/street_photo.jpg

It prints a clean JSON list of detected problems.
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()  # reads GEMINI_API_KEY from the .env file

MODEL = "gemini-3.5-flash"  # fast, free-tier friendly, strong vision — ideal for a hackathon

# The 16 official problem categories from the hackathon PDF.
CATEGORIES = [
    "building_facade",      # faded paint / peeling facade on buildings & fences
    "green_zone",           # yellowing / dead / unmowed vegetation
    "fallen_tree",          # tree fall not cleared
    "flooding",             # standing water after rain
    "icing",                # ice on sidewalks/streets
    "street_cleanliness",   # litter on streets/sidewalks
    "garbage_container",    # overflowing / damaged bins
    "unrestored_asphalt",   # dug-up asphalt not restored after utility work
    "road_resurfacing",     # potholes / asphalt needing repair
    "advertising_board",    # damaged / ugly ad boards
    "storefront",           # bad-looking shop/cafe windows
    "park_equipment",       # broken benches / playgrounds / sports gear
    "fountain",             # broken / dirty fountains
    "sidewalk_curb",        # bad sidewalk surface / curbs
    "construction_fence",   # ugly construction-site barriers
    "lighting",             # broken light poles / lit zones
]

PROMPT = f"""You are an automated municipal inspection AI for Narimanov district (Baku).
Look at this street image and detect every urban-maintenance problem you can see.

Allowed categories (use exactly these slugs):
{", ".join(CATEGORIES)}

Return ONLY valid JSON in this exact shape:
{{
  "problems": [
    {{
      "category": "<one slug from the list above>",
      "severity": <integer 1-10, where 10 = dangerous/urgent>,
      "description": "<short human-readable description of what you see>",
      "confidence": <float 0.0-1.0>
    }}
  ]
}}

If you see no problems, return {{"problems": []}}.
Be practical: only report real, visible issues."""

MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def detect(image_path: str):
    path = Path(image_path)
    if not path.exists():
        sys.exit(f"File not found: {image_path}")

    mime_type = MEDIA_TYPES.get(path.suffix.lower())
    if mime_type is None:
        sys.exit(f"Unsupported image type: {path.suffix}. Use jpg, png, or webp.")

    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("No GEMINI_API_KEY found. Copy .env.example to .env and paste your key.")

    client = genai.Client()  # reads GEMINI_API_KEY from the environment automatically

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type),
            PROMPT,
        ],
        # Forces the model to return clean JSON — no markdown fences to strip.
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    try:
        result = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        print("⚠️  Model did not return clean JSON. Raw output:\n")
        print(response.text)
        return

    print(json.dumps(result, indent=2, ensure_ascii=False))
    found = len(result.get("problems", []))
    print(f"\n✅ Detected {found} problem(s) in {path.name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 detect.py path/to/street_photo.jpg")
    detect(sys.argv[1])
