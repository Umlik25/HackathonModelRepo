# Integration Contract — Detection Engine ↔ Map/Dashboard

> Share this with the teammate building the map. It defines exactly how their
> frontend talks to our detection pipeline. Transport: **REST API (FastAPI)**.

## Base
- Our service runs locally, e.g. `http://localhost:8000`
- CORS is open so a separate frontend can call it.
- Backend push can be configured through `.env`: `BACKEND_BASE_URL`,
  `BACKEND_ISSUES_PATH`, optional `BACKEND_API_KEY`, `BACKEND_TIMEOUT_SEC`,
  and `OPENWAVE_SOURCE`.
- Optional VLM verification uses provider keys such as `NVIDIA_API_KEY`.
- Start command: `python3 -m uvicorn api:app --app-dir src --host 0.0.0.0 --port 8000`.

## Endpoints

### `POST /runs`
Creates a live/streaming detection run. The service loads the local CV models
and tracker for this run. VLM verification is not enabled in this path.

Request body:

```json
{
  "tracker": "botsort",
  "stride": 1,
  "min_frames": 3,
  "enable_containers": false,
  "verify_mode": "suspicious",
  "vlm_provider": "nvidia",
  "vlm_min_reject_confidence": 0.75,
  "backend_base_url": "http://localhost:3001",
  "backend_issues_path": "/issues"
}
```

Response:

```json
{
  "run_id": "abc123",
  "status": "created",
  "backend_enabled": true,
  "verify_mode": "suspicious",
  "vlm_provider": "nvidia",
  "frames_endpoint": "/runs/abc123/frames",
  "finish_endpoint": "/runs/abc123/finish"
}
```

`verify_mode` controls optional LLM/VLM review:

| Mode | Meaning |
|------|---------|
| `off` | Fast CV-only mode. No LLM/VLM calls. |
| `suspicious` | VLM checks only risky final issue candidates: low confidence, short tracks, litter/container candidates, human-review cases. Recommended for live use when API quota allows. |
| `all` | VLM checks every final issue candidate. Best for offline/demo polish, slowest. |

VLM runs only after tracking/fusion, never on every frame. If the provider API
key is absent, the service keeps the CV result and marks/returns verifier output
without blocking the run.

### `POST /runs/{run_id}/frames`
Accepts one encoded video frame plus optional GPS. Send raw JPEG/PNG bytes in
the request body with `Content-Type: image/jpeg` or `image/png`.

Query parameters:

| Field | Type | Meaning |
|-------|------|---------|
| `timestamp` | float | Frame timestamp in seconds |
| `latitude` | float | GPS latitude for this frame |
| `longitude` | float | GPS longitude for this frame |

Example:

```bash
curl -X POST \
  "http://localhost:8000/runs/abc123/frames?timestamp=12.5&latitude=40.406&longitude=49.845" \
  -H "Content-Type: image/jpeg" \
  --data-binary @frame.jpg
```

### `POST /runs/{run_id}/finish`
Finalizes the stream: tracklets are fused into unique issues, evidence images
are written, and issues are sent to the configured backend unless disabled.

```bash
curl -X POST "http://localhost:8000/runs/abc123/finish?send_to_backend=true"
```

Response includes `issues` and `backend_results`. If `BACKEND_BASE_URL` or
`backend_base_url` is missing, backend sending is skipped and the payload is
returned for inspection.

### `GET /runs/{run_id}/issues`
Returns the current preview issues for an active run, or final issues after
`finish`.

### `POST /video-runs`
Accepts a full video file in the raw request body and runs the existing core
pipeline internally. This is the simplest integration path when the caller can
upload an `.mp4` instead of pushing frames one by one.

Send `Content-Type: video/mp4` and pass options as query parameters:

| Field | Type | Meaning |
|-------|------|---------|
| `run_id` | string | Optional run id; generated if omitted |
| `filename` | string | Original filename, used only for extension validation |
| `stride` | int | Process every Nth frame |
| `min_frames` | int | Minimum detections to confirm one issue |
| `enable_containers` | bool | Include optional garbage-container detector |
| `verify_mode` | string | `off`, `suspicious`, or `all` |
| `render_tracked_video` | bool | Write annotated tracked MP4 |
| `send_to_backend` | bool | POST resulting issues to backend |

Example:

```bash
curl -X POST \
  "http://localhost:8000/video-runs?run_id=demo_video&filename=demo.mp4&stride=2&verify_mode=suspicious" \
  -H "Content-Type: video/mp4" \
  --data-binary @demo.mp4
```

Response contains final `issues`, backend send results, and artifact URL
prefixes such as `/runs/{run_id}/photos`.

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
    "photo_url": "/photos/p_001.jpg",
    "tracked_video_path": "output/Genclik_For_Gemini_202605292155_tracked.mp4",
    "tracked_video_url": "/videos/Genclik_For_Gemini_202605292155_tracked.mp4"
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
| `tracked_video_path` | string | Local/relative path to the annotated MP4 generated by the pipeline |
| `tracked_video_url` | string | URL for the annotated MP4, served by the detection API |

### `GET /photos/{id}.jpg`
Serves the annotated full-frame photo (problem outlined with a colored box + label).

### `GET /videos/{filename}.mp4`
Serves the annotated tracked video generated by the pipeline. The filename comes
from `tracked_video_url`.

## Two delivery modes (both supported)
1. **Pre-processed replay (primary):** video processed offline; `GET /problems`
   returns the full set; map plays them back synced to the video.
2. **Live/microservice:** `POST /runs` → repeated `POST /runs/{run_id}/frames`
   with frame bytes + GPS → `POST /runs/{run_id}/finish` pushes issues to backend.
3. **Video upload microservice:** `POST /video-runs` with raw `.mp4` bytes; the
   service reads frames internally and returns/sends final issues.

## Notes for the map side
- Pin color suggestion: severity ≥7 red, 4–6 orange, ≤3 green.
- Photos already have the bounding box drawn — just display `photo_url`.
- Categories map cleanly to icons if desired (16 fixed slugs).
