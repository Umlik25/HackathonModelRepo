from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from backend_client import issue_to_backend_payload  # noqa: E402
from detectors.base import Detection  # noqa: E402
from stream_service import StreamDetectionSession  # noqa: E402

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


class FakeFrame:
    shape = (720, 1280, 3)

    def copy(self):
        return self


class FakeDetector:
    name = "fake-road"

    def detect_frame(self, frame, frame_number: int):
        return [
            Detection(
                label="pothole",
                category_id=9,
                confidence=0.82,
                bbox=(100, 500, 220, 620),
                frame_number=frame_number,
                source_detector=self.name,
            )
        ]


class FakeTracker:
    def update(self, detections, frame):
        return [(detection, 101) for detection in detections]


class RecordingBackend:
    enabled = True

    def __init__(self):
        self.sent = []

    def send_issues(self, issues):
        self.sent.extend(issues)
        return [{"status": "sent", "issue_id": issue.id} for issue in issues]


class RejectingVerifier:
    enabled = True
    provider = "mock"

    def verify(self, issue, evidence_image=None, crop_image=None, extra_frames=None):
        return SimpleNamespace(
            is_real_problem=False,
            should_reject=True,
            needs_human_review=False,
            correct_category="unknown",
            severity="low",
            reason="mock verifier rejected false positive",
            reject_confidence=1.0,
            provider=self.provider,
        )


class StreamServiceTests(unittest.TestCase):
    def test_stream_session_fuses_frames_into_one_issue_with_gps(self):
        session = StreamDetectionSession(
            run_id="run_test",
            detectors=[FakeDetector()],
            tracker=FakeTracker(),
            save_outputs=False,
            min_frames=3,
        )

        for idx in range(3):
            result = session.add_frame(
                FakeFrame(),
                timestamp=float(idx),
                latitude=40.4 + idx * 0.001,
                longitude=49.8 + idx * 0.001,
            )
            self.assertTrue(result["processed"])

        issues = session.finish()

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category_id, 9)
        self.assertEqual(issues[0].evidence_count, 3)
        self.assertEqual(issues[0].latitude, 40.4)
        self.assertEqual(issues[0].longitude, 49.8)

    def test_stream_session_sends_each_issue_once(self):
        backend = RecordingBackend()
        session = StreamDetectionSession(
            run_id="run_send",
            detectors=[FakeDetector()],
            tracker=FakeTracker(),
            backend_client=backend,
            save_outputs=False,
            min_frames=3,
        )
        for _ in range(3):
            session.add_frame(FakeFrame(), latitude=40.4, longitude=49.8)

        first = session.send_issues_to_backend()
        second = session.send_issues_to_backend()

        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertEqual(len(backend.sent), 1)

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_stream_session_can_verify_and_reject_candidates(self):
        session = StreamDetectionSession(
            run_id="run_verify",
            detectors=[FakeDetector()],
            tracker=FakeTracker(),
            save_outputs=False,
            min_frames=3,
            verify_mode="all",
            issue_verifier=RejectingVerifier(),
        )
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for _ in range(3):
            session.add_frame(frame, latitude=40.4, longitude=49.8)

        issues = session.finish()

        self.assertEqual(issues, [])
        self.assertEqual(len(session.rejected_by_verifier), 1)
        self.assertIn("false positive", session.rejected_by_verifier[0]["reason"])

    def test_backend_payload_contains_backend_friendly_issue_fields(self):
        issue = SimpleNamespace(
            id="run_iss_001",
            video_id="run",
            scene_id=0,
            category_id=9,
            category_name="Road resurfacing",
            detected_label="pothole",
            confidence_avg=0.82,
            confidence_max=0.91,
            first_frame=0,
            last_frame=2,
            best_frame_path="issues/run_iss_001.jpg",
            bbox_best=(100, 500, 220, 620),
            latitude=40.4,
            longitude=49.8,
            evidence_count=3,
            duplicate_count=2,
            priority_score=78,
            deadline_hours=24,
            needs_human_review=False,
            source_detector="fake-road",
            tracked_video_url=None,
            created_at="2026-05-30T00:00:00+00:00",
        )

        payload = issue_to_backend_payload(issue)

        self.assertEqual(payload["external_id"], "run_iss_001")
        self.assertEqual(payload["category"], "road_resurfacing")
        self.assertEqual(payload["severity"], "high")
        self.assertEqual(payload["latitude"], 40.4)
        self.assertEqual(payload["evidence_image_url"], "/runs/run/photos/run_iss_001.jpg")


if __name__ == "__main__":
    unittest.main()
