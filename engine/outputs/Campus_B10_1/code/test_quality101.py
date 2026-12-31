import unittest
import numpy as np
import quality101

WH = (1920, 1080)
OBS_KEYS = {"source_frame", "bbox_xyxy", "conf", "interpolated"}


def stable_desc(base):
    arr = np.asarray(base, dtype=float)
    return np.empty(0, dtype=np.intp) if arr.size == 0 else np.argsort(-arr, kind="mergesort")


def make_track(fps, duration_s, speed_px=120.0, box_wh=(180.0, 540.0), start_xy=(120.0, 220.0), interp_every=0):
    bw, bh = box_wh
    x0, y0 = start_xy
    return [{
        "source_frame": i,
        "bbox_xyxy": [x0 + speed_px * i / fps, y0, x0 + speed_px * i / fps + bw, y0 + bh],
        "conf": 0.95,
        "interpolated": bool(interp_every and i % interp_every == 0),
    } for i in range(int(round(fps * duration_s)))]


class TestProposeWindows(unittest.TestCase):
    def assert_valid_windows(self, windows, fps, wh=WH, limit=3, min_count=1):
        self.assertIsInstance(windows, list)
        self.assertTrue(min_count <= len(windows) <= limit)
        spans = []
        for win in windows:
            self.assertIsInstance(win, list)
            self.assertGreater(len(win), 0)
            frames = [o["source_frame"] for o in win]
            self.assertTrue(all(OBS_KEYS.issubset(o) and o["interpolated"] is False for o in win))
            self.assertTrue(all(a < b for a, b in zip(frames, frames[1:])))
            for o in win:
                x1, y1, x2, y2 = o["bbox_xyxy"]
                self.assertTrue(0.0 <= x1 < x2 <= wh[0] and 0.0 <= y1 < y2 <= wh[1])
            self.assertGreaterEqual(len(win) / float(fps), 2.4 - 1e-6)
            self.assertLessEqual((frames[-1] - frames[0]) / float(fps), 3.0 + 1e-6)
            spans.append((frames[0], frames[-1]))
        spans.sort()
        self.assertTrue(all(a[1] < b[0] for a, b in zip(spans, spans[1:])))

    def test_rejects_degenerate_tracks(self):
        cases = [
            [],
            make_track(25.0, 10.0, speed_px=0.0),
            make_track(25.0, 10.0, box_wh=(12.0, 24.0)),
            make_track(25.0, 2.0),
            make_track(25.0, 10.0, start_xy=(120.0, -30.0)),
            make_track(25.0, 10.0, interp_every=2),
        ]
        for obs in cases:
            self.assertEqual(quality101.propose_windows(obs, 25.0, WH), [])

    def test_10hz_and_25hz_comparable_and_limit(self):
        w10 = quality101.propose_windows(make_track(10.0, 12.0), 10.0, WH, limit=3)
        w25 = quality101.propose_windows(make_track(25.0, 12.0), 25.0, WH, limit=3)
        self.assert_valid_windows(w10, 10.0, limit=3)
        self.assert_valid_windows(w25, 25.0, limit=3)
        d10 = float(np.mean([(w[-1]["source_frame"] - w[0]["source_frame"]) / 10.0 for w in w10]))
        d25 = float(np.mean([(w[-1]["source_frame"] - w[0]["source_frame"]) / 25.0 for w in w25]))
        self.assertLessEqual(abs(d10 - d25), 0.4)
        self.assert_valid_windows(quality101.propose_windows(make_track(25.0, 12.0), 25.0, WH, limit=2), 25.0, limit=2)
        self.assert_valid_windows(quality101.propose_windows(make_track(25.0, 12.0, interp_every=10), 25.0, WH), 25.0)


class TestFuse(unittest.TestCase):
    def assert_index_array(self, out, n):
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (n,))
        self.assertTrue(np.issubdtype(out.dtype, np.integer))
        np.testing.assert_array_equal(np.sort(out), np.arange(n))

    def test_degenerate_fallbacks_and_ties(self):
        empty = np.array([], dtype=float)
        self.assert_index_array(quality101.fuse(empty, empty, empty, 1.0, 1.0), 0)
        base = np.array([2.0, 5.0, 5.0, 2.0, 1.0, 5.0])
        gait = np.array([1.0, 0.1, 9.0, 2.0, 3.0, 4.0])
        qual = np.ones(6, dtype=float)
        ref = stable_desc(base)
        np.testing.assert_array_equal(ref, np.array([1, 2, 5, 0, 3, 4]))
        for sb, sg, w in [(None, 1.0, 0.3), (0.0, 1.0, 0.3), (1.0, None, 0.3), (1.0, 0.0, 0.3), (1.0, 1.0, 0.0)]:
            out = quality101.fuse(base, gait, qual, sb, sg, weight=w, k=5)
            self.assert_index_array(out, len(base))
            np.testing.assert_array_equal(out, ref)
        g_miss = np.where(np.arange(6) == ref[0], np.nan, gait)
        q_miss = np.where(np.arange(6) == ref[0], 0.0, qual)
        q_one = np.where(np.arange(6) == ref[0], 1.0, 0.0)
        np.testing.assert_array_equal(quality101.fuse(base, g_miss, qual, 1.0, 1.0, 0.3, 5), ref)
        np.testing.assert_array_equal(quality101.fuse(base, gait, q_miss, 1.0, 1.0, 0.3, 5), ref)
        np.testing.assert_array_equal(quality101.fuse(base, gait, q_one, 1.0, 1.0, 0.3, 5), ref)
        np.testing.assert_array_equal(quality101.fuse(base, gait, qual, 1.0, 1.0, 0.3, 1), ref)

    def test_reorders_eligible_within_k_only(self):
        base = np.array([1.0, 1.0, 1.0, 0.9, 0.5, 0.1])
        qual = np.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
        out_a = quality101.fuse(base, np.array([0.0, np.nan, 10.0, 0.0, 50.0, 100.0]), qual, 1.0, 1.0, 0.30, 4)
        out_b = quality101.fuse(base, np.array([10.0, np.nan, 0.0, 0.0, 50.0, 100.0]), qual, 1.0, 1.0, 0.30, 4)
        for out in (out_a, out_b):
            self.assert_index_array(out, len(base))
            np.testing.assert_array_equal(out[[1, 3, 4, 5]], np.array([1, 3, 4, 5]))
            self.assertEqual(set(out[[0, 2]].tolist()), {0, 2})
        self.assertNotEqual(out_a[0], out_b[0])

    def test_randomized_invariants(self):
        rng = np.random.default_rng(20261229)
        scales, weights = (None, 0.0, 0.5, 1.0, 2.0, 5.0), (0.0, 0.15, 0.30, 0.60, 1.0)
        saw_active = saw_fallback = False
        for _ in range(80):
            n, k = int(rng.integers(1, 18)), int(rng.integers(1, 8))
            base = np.round(rng.normal(0.0, 1.0, n), 1) if rng.random() < 0.4 else rng.normal(0.0, 1.0, n)
            gait = np.where(rng.random(n) < 0.15, np.nan, np.where(rng.random(n) < 0.05, np.inf, rng.normal(0.0, 1.0, n)))
            qual = np.where(rng.random(n) < 0.10, 0.0, rng.uniform(-0.1, 1.0, n))
            sb, sg = scales[int(rng.integers(len(scales)))], scales[int(rng.integers(len(scales)))]
            w = weights[int(rng.integers(len(weights)))]
            out = quality101.fuse(base, gait, qual, sb, sg, weight=w, k=k)
            self.assert_index_array(out, n)
            ref, m = stable_desc(base), min(k, n)
            elig = np.isfinite(gait[ref[:m]]) & (qual[ref[:m]] > 0.0)
            active = sb not in (None, 0.0) and sg not in (None, 0.0) and w > 0.0 and m >= 2 and bool(elig[0]) and int(elig.sum()) >= 2
            saw_active, saw_fallback = saw_active or active, saw_fallback or not active
            if not active:
                np.testing.assert_array_equal(out, ref)
            else:
                np.testing.assert_array_equal(out[m:], ref[m:])
                np.testing.assert_array_equal(out[:m][~elig], ref[:m][~elig])
                np.testing.assert_array_equal(np.sort(out[:m][elig]), np.sort(ref[:m][elig]))
        self.assertTrue(saw_active and saw_fallback)


if __name__ == "__main__":
    unittest.main()
