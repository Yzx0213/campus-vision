import unittest
import numpy as np
from rank10 import rerank


def ref_rerank(base, gait, valid, sb, sg, weight=0.30):
    base, gait, valid = np.asarray(base, float), np.asarray(gait, float), np.asarray(valid, bool)
    orig = np.argsort(-base, kind="stable")
    if orig.size < 2 or weight == 0 or sb is None or sg is None or sb < 1e-6 or sg < 1e-6:
        return orig
    top = orig[:5]
    if not valid[top[0]]:
        return orig
    pos = np.flatnonzero(valid[top])
    if pos.size < 2:
        return orig
    elig = top[pos]
    g = gait[elig]
    if not np.all(np.isfinite(g)):
        return orig
    b = base[elig]
    score = (b - np.max(b)) / sb + weight * np.clip((g - np.median(g)) / sg, -2.0, 2.0)
    out = orig.copy()
    out[pos] = elig[np.argsort(-score, kind="stable")]
    return out


class TestRerankQA(unittest.TestCase):
    def check(self, base, gait, valid, sb, sg, expected, weight=0.30, use_default=False):
        b, g, v = np.array(base, float), np.array(gait, float), np.array(valid, bool)
        b0, g0, v0 = b.copy(), g.copy(), v.copy()
        out = rerank(b, g, v, sb, sg) if use_default else rerank(b, g, v, sb, sg, weight=weight)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (b.size,))
        self.assertTrue(np.issubdtype(out.dtype, np.integer))
        self.assertTrue(np.array_equal(out, np.asarray(expected, dtype=int)))
        self.assertTrue(np.array_equal(b, b0, equal_nan=True) and np.array_equal(g, g0, equal_nan=True) and np.array_equal(v, v0))
        return out

    def test_hand_numeric_clip_pinned_and_rank6(self):
        base = [7.7, 9.9, 9.0, 10.0, 7.75, 8.5]
        valid = [True, False, True, True, True, True]
        for r6_gait in (1e9, np.nan):
            gait = [r6_gait, np.nan, 2.0, -10.0, 10.0, 1.0]
            self.check(base, gait, valid, 1.0, 1.0, [2, 1, 3, 4, 5, 0], weight=0.5)

    def test_default_weight_and_small_sizes(self):
        self.check([], [], [], 1.0, 1.0, [], use_default=True)
        self.check([3.0], [1.0], [True], 1.0, 1.0, [0], use_default=True)
        self.check([5.0, 4.9, 4.5], [0.0, 2.0, 1.0], [True, True, True], 1.0, 1.0, [1, 0, 2], use_default=True)

    def test_ties_in_base_and_combined_score(self):
        self.check([4.5, 5.0, 4.5, 5.0], [1.0, 0.0, 1.0, 0.0], [True] * 4, 1.0, 1.0, [1, 3, 0, 2], weight=0.5)

    def test_fallback_conditions(self):
        b, g, v, orig = [6.0, 5.5, 5.0, 4.5, 4.0, 3.9], [0.0, 5.0, 4.0, 3.0, 2.0, 1e9], [True] * 6, [0, 1, 2, 3, 4, 5]
        for vm in ([False] * 6, [False, True, True, True, True, True], [True, False, False, False, False, True]):
            self.check(b, g, vm, 1.0, 1.0, orig)
        for sb, sg, w in ((None, 1.0, 0.3), (1.0, None, 0.3), (1e-7, 1.0, 0.3), (1.0, 0.0, 0.3), (1.0, 1.0, 0.0)):
            self.check(b, g, v, sb, sg, orig, weight=w)
        for bad in (np.nan, np.inf, -np.inf):
            self.check(b, [0.0, bad, 4.0, 3.0, 2.0, 1.0], v, 1.0, 1.0, orig)

    def test_randomized_invariants(self):
        rng, scales, weights = np.random.default_rng(2026), (None, 1e-7, 0.5, 1.0, 2.0), (0.0, 0.25, 0.5)
        for n in (0, 1, 2, 3, 4, 5, 6, 8, 12):
            for _ in range(12):
                b = rng.integers(-4, 5, size=n) * 0.5
                g = rng.integers(-6, 7, size=n) * 0.5
                if n and rng.random() < 0.25:
                    g[int(rng.integers(n))] = (np.nan, np.inf, -np.inf)[int(rng.integers(3))]
                v = rng.random(n) < (0.2, 0.6, 0.9)[int(rng.integers(3))]
                sb, sg, w = scales[int(rng.integers(5))], scales[int(rng.integers(5))], weights[int(rng.integers(3))]
                orig = np.argsort(-b, kind="stable")
                out = self.check(b, g, v, sb, sg, ref_rerank(b, g, v, sb, sg, weight=w), weight=w)
                self.assertTrue(np.array_equal(np.sort(out), np.arange(n)))
                self.assertTrue(np.array_equal(out[5:], orig[5:]))
                self.assertTrue(all(out[i] == orig[i] for i in range(min(5, n)) if not v[orig[i]]))


if __name__ == "__main__":
    unittest.main()
