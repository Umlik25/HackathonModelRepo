# Integration Contract — Detection Engine ↔ Map/Dashboard

> Share this with the teammate building the map. It defines exactly how their
> frontend talks to our detection pipeline. Transport: **REST API (FastAPI)**.

## Base
- Our service runs locally, e.g. `http://localhost:8000`
- CORS is open so a separate frontend can call it.

## Endpoints

### `GET /problems`
Returns all detected problems as a JSON array.

```json
[
  {
    "id": "p_001",
    "category": "road_resurfacing",
    "severity": 9,
    "description": "Large deep pothole in the driving lane",
    "confidence": 0.95,
    "lat": 40.4093,
    "lng": 49.8671,
    "timestamp": "2026-05-29T20:20:05Z",
    "bbox": [650, 264, 861, 626],
    "photo_url": "/photos/p_001.jpg"
  }
]
```

| Field | Type | Meaning |
|-------|------|---------|
| `id` | string | Unique problem id |
| `category` | string | One of the 16 slugs (see `docs/requirements_en.md`) |
| `severity` | int 1–10 | 10 = most urgent (drives pin color) |
| `description` | string | Human-readable summary |
| `confidence` | float 0–1 | Model confidence |
| `lat`, `lng` | float | Map pin location |
| `timestamp` | ISO 8601 | When detected (video time) |
| `bbox` | [ymin,xmin,ymax,xmax] | Box on the photo, normalized 0–1000 |
| `photo_url` | string | Path to the annotated freeze-frame |

### `GET /photos/{id}.jpg`
Serves the annotated full-frame photo (problem outlined with a colored box + label).

### `GET /problems/stream` (live mode, optional)
Server-Sent Events: emits each new problem as the video is processed live, so the
map can drop pins in real time. Same object shape as above.

## Two delivery modes (both supported)
1. **Pre-processed replay (primary):** video processed offline; `GET /problems`
   returns the full set; map plays them back synced to the video.
2. **Live:** `GET /problems/stream` pushes detections during the pitch.

## Notes for the map side
- Pin color suggestion: severity ≥7 red, 4–6 orange, ≤3 green.
- Photos already have the bounding box drawn — just display `photo_url`.
- Categories map cleanly to icons if desired (16 fixed slugs).
