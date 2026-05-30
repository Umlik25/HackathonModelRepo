from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from detectors.base import Detection  # noqa: E402
from issue_fusion import IssueFusionAggregator  # noqa: E402
from tracklet_builder import TrackletBuilder  # noqa: E402


def _det(frame, bbox, track_id=1, scene_id=0, conf=0.8, category_id=9, label="pothole"):
    return Detection(
        label=label,
        category_id=category_id,
        confidence=conf,
        bbox=bbox,
        frame_number=frame,
        source_detector="test",
        track_id=track_id,
        scene_id=scene_id,
    )


class IssueFusionTests(unittest.TestCase):
    def test_camera_fixed_artifact_is_filtered(self):
        builder = TrackletBuilder("demo")
        for frame in range(0, 100, 2):
            builder.add(_det(frame, (100, 100, 180, 180), category_id=6, label="litter"), 1)

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
        )

        self.assertEqual(agg.aggregate(builder.tracklets(), "demo"), [])
        self.assertEqual(agg.filtered_artifact_count, 1)

    def test_static_pothole_is_not_filtered_by_artifact_filter(self):
        builder = TrackletBuilder("demo")
        for frame in range(0, 100, 2):
            builder.add(_det(frame, (100, 100, 180, 180)), 1)

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
        )

        issues = agg.aggregate(builder.tracklets(), "demo")
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category_id, 9)
        self.assertEqual(agg.filtered_artifact_count, 0)

    def test_long_road_windshield_reflection_zone_is_filtered(self):
        builder = TrackletBuilder("demo")
        for frame in range(0, 100, 2):
            builder.add(_det(frame, (940, 470, 1050, 545)), 1)

        agg = IssueFusionAggregator(
            frame_diag=1468,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
            frame_size=(1280, 720),
        )

        self.assertEqual(agg.aggregate(builder.tracklets(), "demo"), [])
        self.assertEqual(agg.filtered_artifact_count, 1)

    def test_long_real_track_with_moving_bbox_is_not_filtered(self):
        builder = TrackletBuilder("demo")
        for frame in range(0, 100, 2):
            x = 100 + frame * 3
            builder.add(_det(frame, (x, 100, x + 80 + frame, 180 + frame)), 1)

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
        )
        issues = agg.aggregate(builder.tracklets(), "demo")

        self.assertEqual(len(issues), 1)
        self.assertEqual(agg.filtered_artifact_count, 0)

    def test_short_camera_fixed_track_is_filtered(self):
        builder = TrackletBuilder("demo")
        for frame in range(10, 18, 2):
            builder.add(_det(frame, (100, 100, 180, 180), category_id=6, label="litter"), 1)

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
        )

        self.assertEqual(agg.aggregate(builder.tracklets(), "demo"), [])
        self.assertEqual(agg.filtered_artifact_count, 1)

    def test_short_moving_track_is_not_filtered(self):
        builder = TrackletBuilder("demo")
        for idx, frame in enumerate(range(10, 18, 2)):
            x = 100 + idx * 45
            y = 100 + idx * 20
            builder.add(_det(frame, (x, y, x + 80, y + 80), category_id=6, label="litter"), 1)

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
        )

        self.assertEqual(len(agg.aggregate(builder.tracklets(), "demo")), 1)
        self.assertEqual(agg.filtered_artifact_count, 0)

    def test_same_track_id_in_different_scenes_stays_separate(self):
        builder = TrackletBuilder("demo")
        for idx, frame in enumerate(range(0, 8, 2)):
            x = 100 + idx * 45
            builder.add(_det(frame, (x, 100, x + 80, 180), track_id=1, scene_id=0), 1)
        for idx, frame in enumerate(range(100, 108, 2)):
            x = 100 + idx * 45
            builder.add(_det(frame, (x, 100, x + 80, 180), track_id=1, scene_id=1), 1)

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={
                0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50},
                1: {"first_frame": 100, "last_frame": 199, "processed_frames": 50},
            },
        )
        issues = agg.aggregate(builder.tracklets(), "demo")

        self.assertEqual(len(issues), 2)
        self.assertEqual({i.scene_id for i in issues}, {0, 1})

    def test_low_confidence_garbage_container_candidate_is_confirmed_for_verifier(self):
        builder = TrackletBuilder("demo")
        for idx, frame in enumerate(range(10, 18, 2)):
            builder.add(
                _det(
                    frame,
                    (900 + idx * 35, 300 + idx * 8, 1040 + idx * 35, 430 + idx * 8),
                    category_id=7,
                    label="dustbin_overflow",
                    conf=0.24,
                ),
                7,
            )

        agg = IssueFusionAggregator(
            frame_diag=1000,
            scene_stats={0: {"first_frame": 0, "last_frame": 99, "processed_frames": 50}},
        )
        issues = agg.aggregate(builder.tracklets(), "demo")

        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0].category_id, 7)


if __name__ == "__main__":
    unittest.main()
