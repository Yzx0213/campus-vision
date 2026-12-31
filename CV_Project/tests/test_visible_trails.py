"""Regression checks for the trajectories actually drawn on replay frames."""
import unittest

import numpy as np

from src.tracking.annotations import FrameAnnotator, VisibleTrails


class VisibleTrailTests(unittest.TestCase):
    def test_no_three_second_cutoff(self):
        history = VisibleTrails()
        for i in range(1200):
            paths = history.advance(i, {1: (i, 300)})
        self.assertEqual(len(paths[1]), 1200)
        self.assertEqual(paths[1][0], (0, 300))
        self.assertEqual(paths[1][-1], (1199, 300))

    def test_departure_only_drops_that_person_and_return_starts_over(self):
        history = VisibleTrails()
        history.advance(0, {1: (10, 30), 2: (45, 40)})
        active = history.advance(1, {2: (47, 40)})
        self.assertEqual(set(active), {2})
        active = history.advance(2, {1: (145, 30), 2: (50, 40)})
        self.assertEqual(list(active[1]), [(145, 30)])
        self.assertEqual(list(active[2]), [(45, 40), (47, 40), (50, 40)])

    def test_empty_frame_seek_and_missing_frame_reset_paths(self):
        history = VisibleTrails()
        history.advance(0, {2: (5, 50)})
        self.assertEqual(history.advance(1, {}), {})
        for i in [2, 4, 1, 1]:
            self.assertEqual(list(history.advance(i, {2: (i, 50)})[2]), [(i, 50)])

    def test_cameras_are_independent_even_for_same_anonymous_id(self):
        a, b = VisibleTrails(), VisibleTrails()
        a.advance(0, {"Anon-002": (10, 20)})
        b.advance(0, {"Anon-002": (310, 220)})
        a.advance(1, {})
        active = b.advance(1, {"Anon-002": (315, 220)})
        self.assertEqual(list(active["Anon-002"]), [(310, 220), (315, 220)])

    def test_explicit_legacy_cap_and_stationary_foot(self):
        capped, full = VisibleTrails(2), VisibleTrails()
        for i in range(20):
            a = capped.advance(i, {1: (i, 20)})
            b = full.advance(i, {1: (20, 20)})
        self.assertEqual(list(a[1]), [(18, 20), (19, 20)])
        self.assertEqual(list(b[1]), [(20, 20)])

    def test_both_video_modes_keep_the_start_pixel_then_clear_it(self):
        frame = np.zeros((270, 600, 3), np.uint8)
        for key in (1, "Anon-001"):
            with self.subTest(key=key):
                painter = FrameAnnotator("A", lambda _: (20, 200, 40),
                                         global_ids=isinstance(key, str), blur_head=False)
                for i in range(80):
                    x = 20 + i * 4
                    image = painter.render(frame, i, i / 10, [(key, (x - 6, 110, x + 6, 200), 0.85)])
                self.assertGreater(int(image[200, 20, 1]), 175)
                self.assertGreater(int(image[200, 165, 1]), 175)
                self.assertFalse(painter.render(frame, 80, 8, [])[70:].any())
                reentered = painter.render(frame, 81, 8.1, [(key, (501, 110, 517, 200), 0.9)])
                self.assertFalse(reentered[200, :490].any())
                self.assertFalse(frame.any())

    def test_masking_does_not_change_source_frame(self):
        rng = np.random.default_rng(36)
        frame = rng.integers(0, 256, size=(270, 600, 3), dtype=np.uint8)
        source = frame.copy()
        painter = FrameAnnotator("B", lambda _: (170, 120, 60), global_ids=False, blur_head=True)
        masked = painter.render(frame, 0, 0, [(1, (80, 60, 180, 260), 0.9)])
        self.assertLess(masked[66:96, 90:170].std(), frame[66:96, 90:170].std() / 3)
        np.testing.assert_array_equal(masked[140:170, 90:170], frame[140:170, 90:170])
        painter.render(frame, 1, 0.1, [])
        np.testing.assert_array_equal(frame, source)
