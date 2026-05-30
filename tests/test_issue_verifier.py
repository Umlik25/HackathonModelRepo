from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import cv2
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("opencv-python-headless is not installed in this environment") from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from verifier.issue_verifier import (  # noqa: E402
    BACKEND_CATEGORIES,
    DeterministicIssueVerifier,
    VerificationResult,
    generate_problem_drafts,
    verify_issues_for_final_output,
)


def _issue(category_id=9, label="pothole", lat=40.4, lon=49.8):
    return SimpleNamespace(
        id=f"issue_{category_id}_{label}",
        video_id="demo",
        scene_id=0,
        category_id=category_id,
        category_name="",
        detected_label=label,
        confidence_avg=0.7,
        confidence_max=0.9,
        first_frame=0,
        last_frame=8,
        best_frame_path="",
        bbox_best=(10, 10, 50, 50),
        latitude=lat,
        longitude=lon,
        evidence_count=5,
        duplicate_count=4,
        priority_score=75,
        deadline_hours=24,
        status="new",
        needs_human_review=False,
        source_detector="test",
        tracked_video_path="output/demo_tracked.mp4",
        tracked_video_url="/videos/demo_tracked.mp4",
        created_at="",
        updated_at="",
        best_frame_number=0,
        best_track_id=1,
        track_keys=[(0, 1, category_id)],
    )


class RejectingVerifier:
    enabled = True
    provider = "mock"

    def __init__(self, reason):
        self.reason = reason

    def verify(self, issue, evidence_image=None, crop_image=None, extra_frames=None):
        return VerificationResult(
            is_real_problem=False,
            should_reject=True,
            needs_human_review=False,
            correct_category="unknown",
            severity="low",
            reason=self.reason,
            reject_confidence=1.0,
            provider=self.provider,
        )


class IssueVerifierTests(unittest.TestCase):
    def _run(self, issue, verifier=None, vlm=True):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            img = np.zeros((80, 80, 3), dtype=np.uint8)
            track_best = {(issue.scene_id, issue.best_track_id, issue.category_id): {"img": img}}
            drafts, rejected = generate_problem_drafts(
                [issue],
                out_dir=out_dir,
                track_best=track_best,
                video_path=None,
                video_id="demo",
                verifier=verifier or DeterministicIssueVerifier(),
                vlm_verify=vlm,
                vlm_verify_all=True,
                gps_source="simulated",
            )
            saved = json.loads((out_dir / "problem_drafts.json").read_text())
            return drafts, rejected, saved

    def test_real_pothole_candidate_creates_draft(self):
        drafts, rejected, _ = self._run(_issue(9, "pothole"), vlm=False)
        self.assertEqual(len(rejected), 0)
        self.assertEqual(drafts[0]["problem"]["category"], "road_damage")

    def test_real_litter_candidate_creates_draft(self):
        drafts, rejected, _ = self._run(_issue(6, "litter"), vlm=False)
        self.assertEqual(len(rejected), 0)
        self.assertEqual(drafts[0]["problem"]["category"], "street_cleanliness")

    def test_windshield_reflection_candidate_is_rejected(self):
        _, rejected, _ = self._run(
            _issue(9, "pothole"),
            verifier=RejectingVerifier("windshield reflection"),
        )
        self.assertEqual(len(rejected), 1)
        self.assertIn("windshield", rejected[0]["reason"])

    def test_car_as_bin_candidate_is_rejected(self):
        _, rejected, _ = self._run(
            _issue(7, "full_bin"),
            verifier=RejectingVerifier("car wrongly detected as garbage container"),
        )
        self.assertEqual(len(rejected), 1)
        self.assertIn("car", rejected[0]["reason"])

    def test_missing_coordinates_needs_review(self):
        drafts, _, _ = self._run(_issue(9, "pothole", lat=None, lon=None), vlm=False)
        self.assertTrue(drafts[0]["needs_human_review"])
        self.assertIsNone(drafts[0]["problem"]["latitude"])

    def test_invalid_coordinates_needs_review(self):
        drafts, _, _ = self._run(_issue(9, "pothole", lat=-90, lon=-180), vlm=False)
        self.assertTrue(drafts[0]["needs_human_review"])
        self.assertIsNone(drafts[0]["problem"]["longitude"])

    def test_problem_status_is_always_open(self):
        drafts, _, _ = self._run(_issue(6, "litter"), vlm=False)
        self.assertEqual(drafts[0]["problem"]["status"], "open")

    def test_generated_category_is_allowed(self):
        drafts, _, _ = self._run(_issue(14, "broken curb"), vlm=False)
        self.assertIn(drafts[0]["problem"]["category"], BACKEND_CATEGORIES)

    def test_final_verifier_removes_rejected_issue_before_output(self):
        issue = _issue(6, "litter")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            img = np.zeros((80, 80, 3), dtype=np.uint8)
            track_best = {(issue.scene_id, issue.best_track_id, issue.category_id): {"img": img}}
            kept, rejected = verify_issues_for_final_output(
                [issue],
                out_dir=out_dir,
                track_best=track_best,
                video_path=None,
                verifier=RejectingVerifier("painted road line, not litter"),
                vlm_verify_all=True,
            )
        self.assertEqual(kept, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("painted", rejected[0]["reason"])

    def test_final_verifier_keeps_issue_when_vlm_disabled(self):
        issue = _issue(6, "litter")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            img = np.zeros((80, 80, 3), dtype=np.uint8)
            track_best = {(issue.scene_id, issue.best_track_id, issue.category_id): {"img": img}}
            kept, rejected = verify_issues_for_final_output(
                [issue],
                out_dir=out_dir,
                track_best=track_best,
                video_path=None,
                verifier=DeterministicIssueVerifier(),
                vlm_verify_all=True,
            )
        self.assertEqual(kept, [issue])
        self.assertEqual(rejected, [])

    def test_final_verifier_removes_upper_left_container_false_positive(self):
        issue = _issue(7, "trash_bin_candidate")
        issue.bbox_best = (30, 128, 166, 313)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            track_best = {(issue.scene_id, issue.best_track_id, issue.category_id): {"img": img}}
            kept, rejected = verify_issues_for_final_output(
                [issue],
                out_dir=out_dir,
                track_best=track_best,
                video_path=None,
                verifier=DeterministicIssueVerifier(),
                vlm_verify_all=True,
            )
        self.assertEqual(kept, [])
        self.assertEqual(len(rejected), 1)
        self.assertIn("false positive", rejected[0]["reason"])

    def test_final_verifier_keeps_lower_right_container_candidate(self):
        issue = _issue(7, "trash_bin_candidate")
        issue.bbox_best = (1080, 250, 1215, 390)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            track_best = {(issue.scene_id, issue.best_track_id, issue.category_id): {"img": img}}
            kept, rejected = verify_issues_for_final_output(
                [issue],
                out_dir=out_dir,
                track_best=track_best,
                video_path=None,
                verifier=DeterministicIssueVerifier(),
                vlm_verify_all=True,
            )
        self.assertEqual(kept, [issue])
        self.assertEqual(rejected, [])


if __name__ == "__main__":
    unittest.main()
