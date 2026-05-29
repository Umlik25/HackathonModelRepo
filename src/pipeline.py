"""
Video detection pipeline (Step 2) — the core of our part of the project.

    video → sample frames → skip near-identical frames locally (no API call)
          → Gemini detection (+ bounding boxes)
          → deduplicate (same problem across frames) → annotate + GPS
          → problems.json  (consumed by the teammate's map; see
                             docs/integration_contract.md)

Usage (run from the project root):
    python3 src/pipeline.py video.mp4              # process a video
    python3 src/pipeline.py video.mp4 --fps 1.0    # sample 1 frame/sec (default)
    python3 src/pipeline.py --image test.jpg       # single-image mode (quick test)

Outputs:
    problems.json        # list of problems per the integration contract
    photos/p_XXX.jpg     # annotated freeze-frame per problem
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image

# Allow running as `python3 src/pipeline.py` (sibling imports).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from detector import detect_problems, draw_boxes  # noqa: E402
from gps import SimulatedRoute  # noqa: E402

load_dotenv()


def _bbox_area(box) -> float:
    if not box or len(box) != 4:
        return 0.0
    ymin, xmin, ymax, xmax = box
    return max(0, ymax - ymin) * max(0, xmax - xmin)


def _cv2_to_pil(frame) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _scene_signature(frame):
    """Tiny grayscale fingerprint of a frame for cheap, local comparison."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (64, 64)).astype("int16")


def _scene_diff(a, b) -> float:
    """Mean absolute pixel difference (0–255) between two signatures.
    Small = nearly identical scene (e.g. car stopped); large = scene moved on."""
    return float(np.mean(np.abs(a - b)))


def process_video(video_path: str, sample_fps: float, merge_gap: float,
                  scene_threshold: float, out_dir: Path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    duration = total_frames / video_fps if total_frames else 1.0
    step = max(1, int(round(video_fps / sample_fps)))  # frames between samples
    route = SimulatedRoute()
    base_time = datetime.now(timezone.utc)

    print(f"Video: {video_fps:.1f} fps, {total_frames} frames, ~{duration:.0f}s")
    print(f"Sampling every {step} frames (~{sample_fps} fps); "
          f"scene-change threshold {scene_threshold}\n")

    kept: list[dict] = []         # final deduplicated problems
    open_clusters: dict = {}      # category → currently-open problem record
    last_sig = None               # signature of the last frame we sent to Gemini
    frame_idx, analyzed, skipped = 0, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            t_sec = frame_idx / video_fps
            sig = _scene_signature(frame)

            # Filter A (local, no API): skip frames that barely changed since the
            # last analyzed one (car stopped, identical scene) — saves a Gemini call.
            if last_sig is not None and _scene_diff(sig, last_sig) < scene_threshold:
                skipped += 1
                print(f"  frame @ {t_sec:5.1f}s  ↩ skipped (scene unchanged)")
                frame_idx += 1
                continue
            last_sig = sig

            analyzed += 1
            lat, lng = route.at(t_sec / duration)
            ok_enc, buf = cv2.imencode(".jpg", frame)
            problems = detect_problems(buf.tobytes()) if ok_enc else []
            print(f"  frame @ {t_sec:5.1f}s  ({lat:.5f},{lng:.5f}) → {len(problems)} problem(s)")

            for p in problems:
                _cluster(kept, open_clusters, p, lat, lng, t_sec, base_time, frame, merge_gap)
        frame_idx += 1

    cap.release()
    _write_outputs(kept, out_dir)
    print(f"\n✅ {analyzed} frames analyzed, {skipped} skipped locally (no API call) "
          f"→ {len(kept)} unique problem(s) after dedup")


def _cluster(kept, open_clusters, p, lat, lng, t_sec, base_time, frame, merge_gap):
    """Temporal dedup: the same category in consecutive sampled frames (within
    `merge_gap` seconds) is one problem. A reappearance after a longer gap is a
    new one. Keep the frame with the largest bounding box (the closest shot)."""
    cat = p.get("category")
    area = _bbox_area(p.get("box_2d"))
    cur = open_clusters.get(cat)

    if cur is not None and (t_sec - cur["_last_t"]) <= merge_gap:
        cur["_last_t"] = t_sec
        if area > cur["_area"]:  # better shot of the same problem → replace
            cur.update(_snapshot(p, lat, lng, t_sec, base_time, frame, area))
        return

    record = _snapshot(p, lat, lng, t_sec, base_time, frame, area)
    kept.append(record)
    open_clusters[cat] = record


def _snapshot(p, lat, lng, t_sec, base_time, frame, area):
    return {
        "category": p.get("category"),
        "severity": int(p.get("severity", 0)),
        "description": p.get("description", ""),
        "confidence": float(p.get("confidence", 0.0)),
        "bbox": p.get("box_2d"),
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "timestamp": (base_time + timedelta(seconds=t_sec)).isoformat(),
        "_area": area,
        "_last_t": t_sec,
        "_frame": frame.copy(),  # kept only until we render the photo
    }


def _write_outputs(kept, out_dir: Path):
    photos_dir = out_dir / "photos"
    photos_dir.mkdir(parents=True, exist_ok=True)
    for stale in photos_dir.glob("p_*.jpg"):  # clear previous run's outputs
        stale.unlink()
    records = []
    for i, k in enumerate(kept, start=1):
        pid = f"p_{i:03d}"
        annotated = draw_boxes(_cv2_to_pil(k.pop("_frame")), [{"box_2d": k["bbox"], **k}])
        annotated.save(photos_dir / f"{pid}.jpg", quality=90)
        for tmp in ("_area", "_last_t"):
            k.pop(tmp, None)
        records.append({"id": pid, **k, "photo_url": f"/photos/{pid}.jpg"})
    (out_dir / "problems.json").write_text(json.dumps(records, indent=2, ensure_ascii=False))


def process_image(image_path: str, out_dir: Path):
    path = Path(image_path)
    if not path.exists():
        sys.exit(f"File not found: {image_path}")
    problems = detect_problems(path.read_bytes())
    print(json.dumps({"problems": problems}, indent=2, ensure_ascii=False))
    annotated = draw_boxes(Image.open(path), problems)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{path.stem}_annotated.jpg"
    annotated.save(out, quality=90)
    print(f"\n✅ {len(problems)} problem(s). Annotated image: {out}")


def main():
    ap = argparse.ArgumentParser(description="Video detection pipeline")
    ap.add_argument("input", help="path to a video (or image with --image)")
    ap.add_argument("--image", action="store_true", help="single-image mode")
    ap.add_argument("--fps", type=float, default=1.0, help="frames sampled per second (default 1.0)")
    ap.add_argument("--merge-gap", type=float, default=3.0,
                    help="seconds: same category within this gap = one problem (default 3.0)")
    ap.add_argument("--scene-threshold", type=float, default=6.0,
                    help="skip frames whose mean pixel diff (0-255) vs the last "
                         "analyzed frame is below this (default 6.0; 0 disables)")
    ap.add_argument("--out", default="output", help="output directory (default: output/)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if args.image:
        process_image(args.input, out_dir)
    else:
        process_video(args.input, args.fps, args.merge_gap, args.scene_threshold, out_dir)


if __name__ == "__main__":
    main()
