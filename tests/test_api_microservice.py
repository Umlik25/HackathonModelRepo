from __future__ import annotations

import sys
import asyncio
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import cv2
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("OpenCV test dependencies are not installed") from exc

import api  # noqa: E402
from detectors.base import Detection  # noqa: E402


class FakeDetector:
    name = "fake-road"

    def detect_frame(self, frame, frame_number: int):
        return [
            Detection(
                label="pothole",
                category_id=9,
                confidence=0.83,
                bbox=(100, 500, 220, 620),
                frame_number=frame_number,
                source_detector=self.name,
            )
        ]


class FakeTracker:
    def update(self, detections, frame):
        return [(detection, 101) for detection in detections]


def _jpeg_frame() -> bytes:
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    if not ok:
        raise RuntimeError("Could not encode test frame")
    return encoded.tobytes()


class ApiMicroserviceTests(unittest.TestCase):
    def setUp(self):
        self._old_detectors = api.build_default_detectors
        self._old_tracker = api.build_default_tracker
        self._old_run_video_pipeline = api._run_video_pipeline
        api.build_default_detectors = lambda enable_containers=False: [FakeDetector()]
        api.build_default_tracker = lambda prefer="botsort": FakeTracker()
        api.RUNS.clear()

    def tearDown(self):
        api.build_default_detectors = self._old_detectors
        api.build_default_tracker = self._old_tracker
        api._run_video_pipeline = self._old_run_video_pipeline
        api.RUNS.clear()

    def test_run_frame_finish_flow_returns_unique_issue(self):
        created = api.create_run(api.CreateRunRequest(run_id="api_test", save_outputs=False))
        self.assertEqual(created["run_id"], "api_test")
        self.assertEqual(created["verify_mode"], "off")

        frame = _jpeg_frame()
        for idx in range(3):
            response = asyncio.run(
                api.add_run_frame(
                    "api_test",
                    _BodyRequest(frame),
                    timestamp=float(idx),
                    latitude=40.4,
                    longitude=49.8,
                )
            )
            self.assertTrue(response["processed"])

        payload = api.finish_run("api_test")

        self.assertEqual(payload["issues_count"], 1)
        self.assertEqual(payload["issues"][0]["category_id"], 9)
        self.assertEqual(payload["rejected_by_verifier"], [])
        self.assertEqual(payload["backend_results"][0]["status"], "skipped")

    def test_video_run_accepts_raw_video_and_returns_issues(self):
        def fake_pipeline(args):
            out_dir = Path(args.out)
            (out_dir / "issues").mkdir(parents=True, exist_ok=True)
            (out_dir / "issues" / "video_api_test_iss_001.jpg").write_bytes(b"jpg")
            (out_dir / "issues.json").write_text(json.dumps([
                {
                    "id": "video_api_test_iss_001",
                    "video_id": "video_api_test",
                    "scene_id": 0,
                    "category_id": 9,
                    "category_name": "Road resurfacing",
                    "detected_label": "pothole",
                    "confidence_avg": 0.8,
                    "confidence_max": 0.9,
                    "first_frame": 1,
                    "last_frame": 3,
                    "best_frame_path": "issues/video_api_test_iss_001.jpg",
                    "bbox_best": [1, 2, 3, 4],
                    "latitude": 40.4,
                    "longitude": 49.8,
                    "evidence_count": 3,
                    "duplicate_count": 2,
                    "priority_score": 77,
                    "deadline_hours": 24,
                    "status": "new",
                    "needs_human_review": False,
                    "source_detector": "fake",
                    "tracked_video_path": None,
                    "tracked_video_url": None,
                    "created_at": "2026-05-30T00:00:00+00:00",
                    "updated_at": "2026-05-30T00:00:00+00:00",
                }
            ]))

        api._run_video_pipeline = fake_pipeline

        payload = asyncio.run(
            api.create_video_run(
                _BodyRequest(b"fake mp4 bytes"),
                run_id="video_api_test",
                filename="clip.mp4",
                tracker="botsort",
                stride=2,
                min_frames=3,
                enable_containers=False,
                verify_mode="off",
                vlm_provider="nvidia",
                vlm_min_reject_confidence=0.75,
                render_tracked_video=False,
                gps_source="simulated",
                gps_sidecar=None,
                send_to_backend=True,
                backend_base_url=None,
                backend_issues_path="/issues",
                backend_api_key=None,
            )
        )

        self.assertEqual(payload["run_id"], "video_api_test")
        self.assertEqual(payload["issues_count"], 1)
        self.assertEqual(payload["issues"][0]["photo_url"], "/runs/video_api_test/photos/video_api_test_iss_001.jpg")
        self.assertEqual(payload["backend_results"][0]["status"], "skipped")


class _BodyRequest:
    def __init__(self, body: bytes):
        self._body = body

    async def body(self) -> bytes:
        return self._body


if __name__ == "__main__":
    unittest.main()
