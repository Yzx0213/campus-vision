"""Regression tests for annotated-frame hit testing and stitching metadata."""
import unittest

from web.replay_tracks import playback_track


class TestPlaybackGeometry(unittest.TestCase):
    def setUp(self):
        self.key = "cam_15:T51"
        self.parent = "cam_15:T38"
        self.camera = {"width": 120, "height": 90, "processed_frames": 12, "media": {"global": True}}
        self.ids = {"tracklet_to_anon": {self.key: "Anon-042", self.parent: "Anon-042"},
                    "raw_to_stitched": {self.key: self.parent}}
        self.track = {"tracklet_key": self.key, "best_crop_path": "private",
                      "observations": [{"frame_idx": 4, "bbox_xyxy": [12.01, 13.2, 45.99, 49.6],
                                        "conf": 0.83, "embedding": [1, 2]}]}

    def projection(self):
        return playback_track(self.track, self.camera, self.ids)

    def test_only_export_compact_geometry_and_group(self):
        self.assertEqual(self.projection(), {"stitched_key": self.parent, "boxes": [[4, 12, 13, 46, 50]]})
        self.assertEqual(self.track["observations"][0]["conf"], 0.83)

    def test_legacy_and_missing_keys(self):
        del self.ids["raw_to_stitched"]
        self.assertEqual(self.projection()["stitched_key"], self.key)
        del self.ids["tracklet_to_anon"][self.key]
        self.assertIsNone(self.projection())

    def test_ignore_stitches_between_other_ids_or_cameras(self):
        self.ids["tracklet_to_anon"][self.parent] = "Anon-007"
        self.assertEqual(self.projection()["stitched_key"], self.key)
        self.ids["tracklet_to_anon"]["cam_12:T47"] = "Anon-042"
        self.ids["raw_to_stitched"][self.key] = "cam_12:T47"
        self.assertEqual(self.projection()["stitched_key"], self.key)

    def test_no_video_no_boxes(self):
        self.camera["media"] = {"global": False, "local": False}
        self.assertIsNone(self.projection())
        self.camera["media"]["local"] = True
        self.assertIsNotNone(self.projection())
        self.camera["processed_frames"] = 0
        self.assertIsNone(self.projection())

    def test_missing_frames_stay_missing_and_clamp_to_screen(self):
        self.track["observations"].extend([
            {"frame_idx": 9, "bbox_xyxy": [8, 4, 144, 98]},
            {"frame_idx": 0, "bbox_xyxy": [-12, -1, 9, 22]},
        ])
        self.assertEqual(self.projection()["boxes"], [
            [0, 0, 0, 9, 22], [4, 12, 13, 46, 50], [9, 8, 4, 120, 90]
        ])

    def test_invalid_observations_never_create_interactive_targets(self):
        rect = [9, 10, 19, 29]
        self.track["observations"] = [
            None, [], {}, {"frame_idx": -1, "bbox_xyxy": rect}, {"frame_idx": 12, "bbox_xyxy": rect},
            {"frame_idx": 1, "bbox_xyxy": [2, 3, 1, 1]}, {"frame_idx": True, "bbox_xyxy": rect},
            {"frame_idx": 2, "bbox_xyxy": [float("nan"), 3, 4, 5]},
            {"frame_idx": 1, "bbox_xyxy": [2, 3, float("inf"), 1]},
            {"frame_idx": 2, "bbox_xyxy": [2, "3", 8, 14]},
        ]
        self.assertIsNone(self.projection())
