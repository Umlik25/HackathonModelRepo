"""
STEP 0.5 — Prove Gemini can return BOUNDING BOXES, then draw them.

Goal: confirm we can localize each problem on the frame (not just classify it),
so every evidence photo can highlight each problem separately.

Gemini returns boxes as [ymin, xmin, ymax, xmax] normalized to 0-1000.

Usage (run from the project root):
    python3 src/detect_boxes.py test.jpg

Writes an annotated copy next to the input: <name>_annotated.jpg
"""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

load_dotenv()

MODEL = "gemini-3.5-flash"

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

MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

# Severity → box color (red = urgent, orange = medium, green = low).
def color_for(severity: int) -> str:
    if severity >= 7:
        return "#FF3B30"
    if severity >= 4:
        return "#FF9500"
    return "#34C759"


def detect_and_draw(image_path: str):
    path = Path(image_path)
    if not path.exists():
        sys.exit(f"File not found: {image_path}")
    mime_type = MEDIA_TYPES.get(path.suffix.lower())
    if mime_type is None:
        sys.exit(f"Unsupported image type: {path.suffix}. Use jpg, png, or webp.")
    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("No GEMINI_API_KEY found. Put it in .env")

    client = genai.Client()
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=path.read_bytes(), mime_type=mime_type),
            PROMPT,
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    try:
        result = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        print("⚠️  Model did not return clean JSON. Raw output:\n")
        print(response.text)
        return

    problems = result.get("problems", [])
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # Draw the boxes onto the image.
    img = Image.open(path).convert("RGB")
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
        # 0-1000 normalized → pixels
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

    out_path = path.with_name(f"{path.stem}_annotated.jpg")
    img.save(out_path, quality=90)
    print(f"\n✅ Detected {len(problems)} problem(s). Annotated image saved to: {out_path.name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python3 src/detect_boxes.py path/to/image.jpg")
    detect_and_draw(sys.argv[1])
