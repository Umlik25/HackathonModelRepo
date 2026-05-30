"""
OpenWave detection pipeline (no-training, multi-detector).

    video
      → detectors:  RoadDamageDetector (RDD2022 YOLOv8)         → category 9
                  + LitterDetector (TACO YOLOv8)                → category 6
                  + optional Roboflow exports (7 / 14 / 1)
      → normalize all detections into one format
      → BoT-SORT / ByteTrack tracking (persistent track_id)
      → TrackletBuilder (group by video_id, scene_id, track_id, category_id)
      → IssueFusionAggregator (confirm + dedup → UNIQUE issues)
      → output/issues.json + output/issues/<id>.jpg + output/<video_id>_tracked.mp4

Core behaviour: one real problem in the video = ONE issue, not one per frame.

Usage (from project root):
    python3 src/pipeline.py samples/video.mp4
    python3 src/pipeline.py samples/video.mp4 --stride 2          # every 2nd frame (faster)
    python3 src/pipeline.py samples/video.mp4 --no-litter         # road-damage only
    python3 src/pipeline.py samples/video.mp4 --tracker bytetrack
    python3 src/pipeline.py samples/demo.mp4 --scene-cuts 10,20   # 3-scene demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from categories import category_slug  # noqa: E402
from detectors import (LitterDetector, RoadDamageDetector,  # noqa: E402
                       build_optional_detectors)
from gps import SimulatedRoute  # noqa: E402
from issue_fusion import IssueFusionAggregator  # noqa: E402
from tracking import MultiDetectorTracker  # noqa: E402
from tracklet_builder import TrackletBuilder  # noqa: E402

ROAD_CATEGORY_ID = 9
CONTAINER_CATEGORY_ID = 7
ROAD_FALLBACK_MIN_CONF = 0.35
ROAD_FALLBACK_MAX_GAP = 8
ROAD_FALLBACK_CENTER_DIST_FRAC = 0.16
ROAD_FALLBACK_MIN_CENTER_Y_FRAC = 0.60
CONTAINER_FALLBACK_MIN_CONF = 0.20
CONTAINER_FALLBACK_MIN_BOTTOM_Y_FRAC = 0.42


def _priority_color(score: int):
    if score >= 80:
        return (48, 59, 255)      # red (BGR)
    if score >= 60:
        return (0, 149, 255)      # orange
    return (89, 199, 52)          # green


def _parse_scene_cuts(raw: str | None) -> list[float]:
    if not raw:
        return []
    try:
        cuts = [float(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError:
        sys.exit("--scene-cuts must be a comma-separated list of seconds, e.g. 10,20")
    if any(c < 0 for c in cuts):
        sys.exit("--scene-cuts values must be non-negative seconds")
    return sorted(set(cuts))


def _scene_id_for_frame(frame_number: int, fps: float, scene_cuts: list[float]) -> int:
    t_sec = frame_number / (fps or 30.0)
    scene_id = 0
    for cut in scene_cuts:
        if t_sec >= cut:
            scene_id += 1
    return scene_id


def _bbox_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _is_road_fallback_candidate(det, frame_shape) -> bool:
    if det.category_id != ROAD_CATEGORY_ID or det.confidence < ROAD_FALLBACK_MIN_CONF:
        return False
    _, cy = _bbox_center(det.bbox)
    return cy >= ROAD_FALLBACK_MIN_CENTER_Y_FRAC * frame_shape[0]


def _is_container_fallback_candidate(det, frame_shape) -> bool:
    if det.category_id != CONTAINER_CATEGORY_ID or det.confidence < CONTAINER_FALLBACK_MIN_CONF:
        return False
    h, w = frame_shape[:2]
    x1, _, x2, y2 = det.bbox
    cx = (x1 + x2) / 2
    if y2 < CONTAINER_FALLBACK_MIN_BOTTOM_Y_FRAC * h:
        return False
    if cx < 0.18 * w and y2 < 0.50 * h:
        return False
    return True


class _RoadFallbackTracker:
    """Links high-confidence road detections ignored by the main tracker.

    This is only for category 9. It recovers short pothole tracks where BoT-SORT
    drops boxes because the dashcam motion changes the bbox too quickly.
    """

    def __init__(self, frame_diag: float):
        self.frame_diag = frame_diag
        self._next_id = -1
        self._active: dict[int, dict] = {}

    def reset(self):
        self._active.clear()

    def assign(self, det, frame_number: int) -> int:
        cx, cy = _bbox_center(det.bbox)
        best_id = None
        best_dist = None
        max_dist = ROAD_FALLBACK_CENTER_DIST_FRAC * max(1.0, self.frame_diag)
        for track_id, state in self._active.items():
            gap = frame_number - state["last_frame"]
            if gap < 0 or gap > ROAD_FALLBACK_MAX_GAP:
                continue
            px, py = state["center"]
            dist = float(np.hypot(cx - px, cy - py))
            if dist <= max_dist and (best_dist is None or dist < best_dist):
                best_id = track_id
                best_dist = dist
        if best_id is None:
            best_id = self._next_id
            self._next_id -= 1
        self._active[best_id] = {"center": (cx, cy), "last_frame": frame_number}
        return best_id


def _build_detectors(args) -> list:
    detectors = []
    if not args.no_road:
        try:
            detectors.append(RoadDamageDetector(conf=args.conf_road))
        except FileNotFoundError as e:
            print(f"  ⚠️  road-damage detector unavailable ({e})")
    if not args.no_litter:
        try:
            detectors.append(LitterDetector(conf=args.conf_litter))
        except FileNotFoundError as e:
            print(f"  ⚠️  litter detector unavailable ({e})")
    detectors.extend(build_optional_detectors(
        conf=args.conf_optional,
        include_garbage_container=args.enable_containers,
    ))  # cat 7/14/1 if present
    if not detectors:
        sys.exit("No detectors enabled.")
    return detectors


def process_video(args):
    if not Path(args.input).exists():
        sys.exit(f"File not found: {args.input}")
    video_id = Path(args.input).stem

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        sys.exit(f"Could not open video: {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_diag = float(np.hypot(w, h))
    duration_frames = max(1, total)
    scene_cuts = _parse_scene_cuts(args.scene_cuts)

    print(f"Video: {video_id}  {fps:.1f}fps  {total} frames  {w}x{h}  stride={args.stride}")
    if scene_cuts:
        print(f"  Scene cuts: {', '.join(str(c) for c in scene_cuts)}s")
    detectors = _build_detectors(args)
    tracker = MultiDetectorTracker(prefer=args.tracker)
    print(f"  Tracker: {tracker.backend}\n")

    route = SimulatedRoute()
    def gps_fn(frame_number: int):
        return route.at(frame_number / duration_frames)

    builder = TrackletBuilder(video_id)
    road_fallback = _RoadFallbackTracker(frame_diag)
    container_fallback = _RoadFallbackTracker(frame_diag)
    track_best: dict[tuple[int, int, int], dict] = {}
    tracked_by_frame: dict[int, list] = {}
    scene_stats: dict[int, dict] = {}

    frame_idx, processed = 0, 0
    current_scene_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        scene_id = _scene_id_for_frame(frame_idx, fps, scene_cuts)
        stats = scene_stats.setdefault(
            scene_id,
            {"first_frame": frame_idx, "last_frame": frame_idx, "processed_frames": 0},
        )
        stats["last_frame"] = frame_idx
        if frame_idx % args.stride == 0:
            if scene_id != current_scene_id:
                tracker = MultiDetectorTracker(prefer=args.tracker)
                road_fallback.reset()
                container_fallback.reset()
                current_scene_id = scene_id
                print(f"  Scene {scene_id}: tracker reset at frame {frame_idx}")
            dets = []
            for d in detectors:
                dets.extend(d.detect_frame(frame, frame_idx))
            for det in dets:
                det.scene_id = scene_id
            tracked = []
            tracked_pairs = tracker.update(dets, frame)
            tracked_det_ids = {id(det) for det, _ in tracked_pairs}
            for det, tid in tracked_pairs:
                det.track_id = tid
                builder.add(det, tid)
                track_key = (scene_id, tid, det.category_id)
                tb = track_best.get(track_key)
                if tb is None or det.confidence > tb["conf"]:
                    track_best[track_key] = {
                        "conf": det.confidence,
                        "img": frame.copy(),
                        "bbox": det.bbox,
                    }
                tracked.append(det)
            for det in dets:
                if id(det) in tracked_det_ids:
                    continue
                if not (
                    _is_road_fallback_candidate(det, frame.shape)
                    or _is_container_fallback_candidate(det, frame.shape)
                ):
                    continue
                fallback = (
                    road_fallback
                    if det.category_id == ROAD_CATEGORY_ID
                    else container_fallback
                )
                tid = fallback.assign(det, frame_idx)
                det.track_id = tid
                builder.add(det, tid)
                track_key = (scene_id, tid, det.category_id)
                tb = track_best.get(track_key)
                if tb is None or det.confidence > tb["conf"]:
                    track_best[track_key] = {
                        "conf": det.confidence,
                        "img": frame.copy(),
                        "bbox": det.bbox,
                    }
                tracked.append(det)
            tracked_by_frame[frame_idx] = tracked
            processed += 1
            stats["processed_frames"] += 1
            if processed % 25 == 0:
                print(f"  …processed {processed} frames @ {frame_idx}, "
                      f"{len(builder.tracklets())} tracklets")
        frame_idx += 1
    cap.release()

    tracklets = builder.tracklets()
    aggregator = IssueFusionAggregator(gps_fn=gps_fn, min_frames=args.min_frames,
                                       frame_diag=frame_diag, scene_stats=scene_stats,
                                       frame_size=(w, h))
    issues = aggregator.aggregate(tracklets, video_id)
    if aggregator.filtered_artifact_count:
        print(f"  Filtered {aggregator.filtered_artifact_count} camera-fixed artifact(s)")

    out_dir = Path(args.out)
    tracked_video_path = None
    tracked_video_url = None
    if not args.no_video:
        tracked_video_path = Path(args.video_out) if args.video_out else out_dir / f"{video_id}_tracked.mp4"
        tracked_video_url = f"/videos/{tracked_video_path.name}"
        for iss in issues:
            iss.tracked_video_path = str(tracked_video_path)
            iss.tracked_video_url = tracked_video_url

    verifier = None
    rejected_by_verifier = []
    if args.vlm_verify:
        from verifier.issue_verifier import (  # noqa: WPS433
            build_issue_verifier,
            verify_issues_for_final_output,
            write_rejected_by_vlm,
        )
        verifier = build_issue_verifier(args.vlm_provider, enable_vlm=True)
        before_verify = len(issues)
        issues, rejected_by_verifier = verify_issues_for_final_output(
            issues=issues,
            out_dir=out_dir,
            track_best=track_best,
            video_path=args.input,
            verifier=verifier,
            vlm_verify_all=args.vlm_verify_all,
            min_reject_confidence=args.vlm_min_reject_confidence,
        )
        if rejected_by_verifier:
            write_rejected_by_vlm(out_dir, video_id, rejected_by_verifier)
            print(f"VLM/final verifier removed {len(rejected_by_verifier)} "
                  f"of {before_verify} candidate issue(s)")

    if not args.no_video:
        _write_tracked_video(args.input, tracked_video_path, issues, tracked_by_frame,
                             fps, w, h, args.stride)

    _render_and_save(issues, track_best, out_dir, video_id)

    if args.generate_problem_drafts or args.vlm_verify:
        from verifier.issue_verifier import (  # noqa: WPS433
            build_issue_verifier,
            generate_problem_drafts,
        )
        if verifier is None:
            verifier = build_issue_verifier(args.vlm_provider, enable_vlm=args.vlm_verify)
        drafts, rejected = generate_problem_drafts(
            issues=issues,
            out_dir=out_dir,
            track_best=track_best,
            video_path=args.input,
            video_id=video_id,
            verifier=verifier,
            # Final-output verification already ran above when --vlm-verify is set.
            vlm_verify=False,
            vlm_verify_all=args.vlm_verify_all,
            min_reject_confidence=args.vlm_min_reject_confidence,
            gps_source=args.gps_source,
            gps_sidecar=args.gps_sidecar,
            existing_rejected=rejected_by_verifier,
        )
        print(f"Wrote {out_dir / 'problem_drafts.json'} ({len(drafts)} draft(s))")
        if rejected:
            print(f"Wrote {out_dir / 'rejected_by_vlm.json'} ({len(rejected)} rejected)")

    raw = sum(t.count for t in tracklets)
    print(f"\n✅ {processed} frames processed → {len(tracklets)} tracklets "
          f"({raw} raw detections) → {len(issues)} UNIQUE issue(s)")
    for iss in sorted(issues, key=lambda i: -i.priority_score):
        flag = "  ⚑review" if iss.needs_human_review else ""
        print(f"   [{iss.priority_score:3d}] {iss.category_name:26s} '{iss.detected_label}' "
              f"x{iss.evidence_count} conf~{iss.confidence_avg:.2f} via {iss.source_detector}{flag}")
    if tracked_video_path is not None:
        print(f"Tracked video: {tracked_video_path}")


def _render_and_save(issues, track_best, out_dir: Path, video_id: str):
    photos_dir = out_dir / "issues"
    photos_dir.mkdir(parents=True, exist_ok=True)
    for stale in photos_dir.glob(f"{video_id}_iss_*.jpg"):
        stale.unlink()

    for iss in issues:
        tb = track_best.get((iss.scene_id, iss.best_track_id, iss.category_id))
        rel = f"issues/{iss.id}.jpg"
        if tb is not None:
            img = tb["img"].copy()
            x1, y1, x2, y2 = (int(v) for v in iss.bbox_best)
            color = _priority_color(iss.priority_score)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            label = _issue_label(iss)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (x1, max(0, y1 - th - 10)), (x1 + tw + 8, y1), color, -1)
            cv2.putText(img, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)
            cv2.imwrite(str(out_dir / rel), img)
            iss.best_frame_path = rel

    payload = [iss.to_dict() for iss in issues]
    (out_dir / "issues.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    print(f"Wrote {out_dir / 'issues.json'} ({len(payload)} issues) + photos in {photos_dir}/")


def _issue_label(iss):
    label = str(iss.detected_label or category_slug(iss.category_id)).replace("_", " ")
    return f"{label} | {category_slug(iss.category_id)} | P{iss.priority_score}"


def _draw_issue_box(frame, det, iss):
    x1, y1, x2, y2 = (int(v) for v in det.bbox)
    color = _priority_color(iss.priority_score)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    label = _issue_label(iss)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    top = max(0, y1 - th - 10)
    cv2.rectangle(frame, (x1, top), (min(frame.shape[1] - 1, x1 + tw + 8), y1), color, -1)
    cv2.putText(frame, label, (x1 + 4, max(th + 2, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (255, 255, 255), 2)


def _write_tracked_video(input_path: str, video_path: Path, issues, tracked_by_frame,
                         fps: float, width: int, height: int, stride: int):
    video_path.parent.mkdir(parents=True, exist_ok=True)
    issue_by_track_key = {
        tuple(key): iss
        for iss in issues
        for key in iss.track_keys
    }

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        sys.exit(f"Could not reopen video for tracked output: {input_path}")

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps or 30.0,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        sys.exit(f"Could not create tracked video: {video_path}")

    active = {}
    frame_idx = 0
    carry_frames = max(0, stride - 1)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx in tracked_by_frame:
            best_by_issue = {}
            for det in tracked_by_frame[frame_idx]:
                if det.track_id is None:
                    continue
                key = (det.scene_id, det.track_id, det.category_id)
                iss = issue_by_track_key.get(key)
                if iss is None:
                    continue
                prev = best_by_issue.get(iss.id)
                if prev is None or det.confidence > prev[1].confidence:
                    best_by_issue[iss.id] = (iss, det)
            for issue_id, (iss, det) in best_by_issue.items():
                active[issue_id] = (iss, det, frame_idx + carry_frames)

        for issue_id, (iss, det, expires_at) in list(active.items()):
            if frame_idx <= expires_at:
                _draw_issue_box(frame, det, iss)
            else:
                active.pop(issue_id, None)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()


def main():
    ap = argparse.ArgumentParser(description="OpenWave no-training multi-detector pipeline")
    ap.add_argument("input", help="path to a video")
    ap.add_argument("--tracker", choices=["botsort", "bytetrack"], default="botsort")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (default 1)")
    ap.add_argument("--min-frames", type=int, default=3, help="min frames to confirm an issue (default 3)")
    ap.add_argument("--conf-road", type=float, default=None,
                    help="override road-damage confidence (else per-model defaults)")
    ap.add_argument("--conf-litter", type=float, default=0.30)
    ap.add_argument("--conf-optional", type=float, default=0.20)
    ap.add_argument("--no-road", action="store_true", help="disable road-damage detector")
    ap.add_argument("--no-litter", action="store_true", help="disable litter detector")
    ap.add_argument("--enable-containers", action="store_true",
                    help="enable optional garbage-container detector")
    ap.add_argument("--scene-cuts", default="",
                    help="comma-separated scene cut times in seconds, e.g. 10,20")
    ap.add_argument("--video-out", default=None,
                    help="tracked output video path (default output/<video_id>_tracked.mp4)")
    ap.add_argument("--no-video", action="store_true", help="disable tracked video output")
    ap.add_argument("--generate-problem-drafts", action="store_true",
                    help="write problem_drafts.json from confirmed CV issues")
    ap.add_argument("--vlm-verify", action="store_true",
                    help="verify selected candidate issues with an optional VLM")
    ap.add_argument("--vlm-provider", choices=["nvidia", "openai", "gemini"], default="nvidia")
    ap.add_argument("--vlm-verify-all", action="store_true",
                    help="verify every confirmed issue instead of suspicious ones only")
    ap.add_argument("--vlm-min-reject-confidence", type=float, default=0.75,
                    help="minimum VLM reject confidence needed to drop a draft")
    ap.add_argument("--gps-source", choices=["auto", "metadata", "ocr", "sidecar", "simulated"],
                    default="simulated")
    ap.add_argument("--gps-sidecar", default=None, help="path to optional GPS sidecar JSON")
    ap.add_argument("--out", default="output", help="output directory (default output/)")
    args = ap.parse_args()
    process_video(args)


if __name__ == "__main__":
    main()
