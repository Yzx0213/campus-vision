import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from incoming101 import Stream, plan, inspect, prepare_pair, calibration


def _write_synthetic_jpeg(path: Path, width: int, height: int, value: int = 0) -> None:
    arr = np.full((height, width, 3), value % 256, dtype=np.uint8)
    try:
        from PIL import Image

        Image.fromarray(arr).save(path, format="JPEG")
        return
    except ImportError:
        pass
    try:
        import cv2

        if not cv2.imwrite(str(path), arr):
            raise RuntimeError(f"Failed to write synthetic JPEG: {path}")
        return
    except ImportError:
        pass
    import imageio.v3 as iio

    iio.imwrite(path, arr, extension=".jpg")


def _get_cal_field(cal, name: str):
    if isinstance(cal, dict):
        return cal[name]
    return getattr(cal, name)


class TestIncoming101(unittest.TestCase):
    def test_stream_resize_plan_and_transform_letterbox(self) -> None:
        cases = [
            (960, 540, (1920, 1080, 0, 0), 2.0),
            (800, 600, (1440, 1080, 240, 0), 1.8),
            (960, 270, (1920, 540, 0, 270), 2.0),
        ]
        for width, height, expected_plan, scale in cases:
            with self.subTest(width=width, height=height):
                stream = Stream(Path("synthetic.mp4"), 30.0, width, height, 60)
                w, h, x, y = stream.resize_plan()
                self.assertEqual((w, h, x, y), expected_plan)

                mat = np.asarray(stream.transform(), dtype=float)
                self.assertEqual(mat.shape, (3, 3))
                expected_mat = np.array(
                    [
                        [scale, 0.0, float(x)],
                        [0.0, scale, float(y)],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=float,
                )
                np.testing.assert_allclose(mat, expected_mat, atol=1e-6)

                origin = mat @ np.array([0.0, 0.0, 1.0])
                corner = mat @ np.array([float(width), float(height), 1.0])
                np.testing.assert_allclose(origin, [float(x), float(y), 1.0], atol=1e-6)
                np.testing.assert_allclose(
                    corner, [float(x + w), float(y + h), 1.0], atol=1e-6
                )

    def test_stream_original_box_rounding_and_clipping(self) -> None:
        stream = Stream(Path("pillarbox.mp4"), 30.0, 800, 600, 30)

        interior = stream.original_box([420.0, 90.0, 600.0, 270.0])
        self.assertEqual([float(v) for v in interior], [100.0, 50.0, 200.0, 150.0])

        fractional = stream.original_box([241.0, 2.0, 244.0, 5.0])
        self.assertEqual([float(v) for v in fractional], [0.56, 1.11, 2.22, 2.78])

        clipped = stream.original_box([-50.0, -20.0, 1920.0, 1200.0])
        self.assertEqual([float(v) for v in clipped], [0.0, 0.0, 800.0, 600.0])

    def test_plan_mixed_fps_truncation_and_half_up(self) -> None:
        stream_a = Stream(Path("cam_a"), 30.0, 640, 360, 30)
        stream_b = Stream(Path("cam_b"), 25.0, 640, 360, 15)

        hz, ids, sources = plan([stream_a, stream_b], seconds=60.0)
        self.assertAlmostEqual(hz, 10.0)
        self.assertEqual(ids, [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(isinstance(i, (int, np.integer)) for i in ids))
        self.assertEqual(len(sources), 2)
        self.assertEqual(list(sources[0]), [0, 3, 6, 9, 12, 15])
        self.assertEqual(list(sources[1]), [0, 3, 5, 8, 10, 13])
        for src in sources:
            self.assertEqual(len(src), len(set(src)))

    def test_plan_lower_fps_virtual_ticks_and_offsets(self) -> None:
        slow = Stream(Path("slow_cam"), 4.0, 320, 180, 8)
        fast = Stream(Path("fast_cam"), 20.0, 320, 180, 100)

        hz, ids, sources = plan([slow, fast], seconds=60.0)
        self.assertAlmostEqual(hz, 4.0)
        self.assertEqual(list(ids), [0, 3, 5, 8, 10, 13, 15, 18])
        self.assertEqual(list(sources[0]), [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(list(sources[1]), [0, 5, 10, 15, 20, 25, 30, 35])

        stream_a = Stream(Path("off_a"), 30.0, 320, 180, 45)
        stream_b = Stream(Path("off_b"), 20.0, 320, 180, 20)
        hz_off, ids_off, sources_off = plan(
            [stream_a, stream_b], seconds=60.0, start_a=0.5, start_b=0.4
        )
        self.assertAlmostEqual(hz_off, 10.0)
        self.assertEqual(list(ids_off), [0, 1, 2, 3, 4, 5])
        self.assertEqual(list(sources_off[0]), [15, 18, 21, 24, 27, 30])
        self.assertEqual(list(sources_off[1]), [8, 10, 12, 14, 16, 18])

    def test_plan_invalid_inputs_and_bounds(self) -> None:
        stream_a = Stream(Path("a"), 10.0, 320, 180, 50)
        stream_b = Stream(Path("b"), 10.0, 320, 180, 50)

        invalid_kwargs = [
            {"seconds": math.nan},
            {"seconds": math.inf},
            {"seconds": -math.inf},
            {"seconds": 0.0},
            {"seconds": -2.0},
            {"seconds": 0.05},
            {"start_a": math.nan},
            {"start_b": math.inf},
            {"start_a": -0.1},
            {"start_b": -1.0},
            {"start_a": 10.0},
            {"start_b": 10.0},
        ]
        for kwargs in invalid_kwargs:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    plan([stream_a, stream_b], **kwargs)

        tiny_stream = Stream(Path("tiny"), 10.0, 320, 180, 1)
        with self.assertRaises(ValueError):
            plan([tiny_stream, stream_b], seconds=10.0)

        long_a = Stream(Path("long_a"), 10.0, 320, 180, 4000)
        long_b = Stream(Path("long_b"), 10.0, 320, 180, 4000)
        with self.assertRaises(ValueError):
            plan([long_a, long_b], seconds=305.0)

    def test_inspect_natural_sort_and_default_fps(self) -> None:
        self.assertTrue(callable(prepare_pair))
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            creation_order = [10, 2, 0, 1, 9, 3, 8, 4, 7, 5, 6]
            for idx in creation_order:
                _write_synthetic_jpeg(root / f"image_{idx}.jpg", 64, 36, value=idx * 20)

            stream_default = inspect(root)
            self.assertIsInstance(stream_default, Stream)
            self.assertEqual(stream_default.path.resolve(), root.resolve())
            self.assertAlmostEqual(stream_default.fps, 10.0)
            self.assertEqual(stream_default.width, 64)
            self.assertEqual(stream_default.height, 36)
            self.assertEqual(stream_default.count, 11)

            stream_custom = inspect(root, fps=24.0)
            self.assertAlmostEqual(stream_custom.fps, 24.0)
            self.assertEqual(stream_custom.count, 11)

    def test_inspect_rejects_gaps_and_invalid_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as gap_dir:
            root = Path(gap_dir)
            for idx in (0, 1, 2, 4):
                _write_synthetic_jpeg(root / f"image_{idx}.jpg", 32, 18, value=idx)
            with self.assertRaises(ValueError):
                inspect(root)

        with tempfile.TemporaryDirectory() as empty_dir:
            with self.assertRaises(ValueError):
                inspect(Path(empty_dir))

        with tempfile.TemporaryDirectory() as valid_dir:
            root = Path(valid_dir)
            for idx in (0, 1, 2):
                _write_synthetic_jpeg(root / f"image_{idx}.jpg", 32, 18, value=idx)
            for bad_fps in (0.0, -5.0, math.nan, math.inf):
                with self.subTest(bad_fps=bad_fps):
                    with self.assertRaises(ValueError):
                        inspect(root, fps=bad_fps)

    def test_calibration_scales_k_with_and_without_image_size(self) -> None:
        stream = Stream(Path("cam_cal"), 10.0, 800, 600, 20)
        rot = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        trans = [0.1, -0.2, 1.5]
        dist = [0.01, -0.02, 0.0, 0.0, 0.003]
        expected_k = np.array(
            [
                [900.0, 0.0, 960.0],
                [0.0, 900.0, 540.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            cal_native_path = root / "cal_native.json"
            cal_native_path.write_text(
                json.dumps(
                    {
                        "K": [[500.0, 0.0, 400.0], [0.0, 500.0, 300.0], [0.0, 0.0, 1.0]],
                        "R": rot,
                        "T": trans,
                        "dist": dist,
                    }
                ),
                encoding="utf-8",
            )
            cal_native = calibration(cal_native_path, stream)
            np.testing.assert_allclose(
                np.asarray(_get_cal_field(cal_native, "K"), dtype=float),
                expected_k,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(_get_cal_field(cal_native, "R"), dtype=float),
                np.asarray(rot, dtype=float),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(_get_cal_field(cal_native, "T"), dtype=float).ravel(),
                np.asarray(trans, dtype=float),
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.asarray(_get_cal_field(cal_native, "dist"), dtype=float).ravel(),
                np.asarray(dist, dtype=float),
                atol=1e-6,
            )

            cal_sized_path = root / "cal_sized.json"
            cal_sized_path.write_text(
                json.dumps(
                    {
                        "K": [[1000.0, 0.0, 800.0], [0.0, 1000.0, 600.0], [0.0, 0.0, 1.0]],
                        "R": rot,
                        "T": trans,
                        "dist": dist,
                        "image_size": [1600, 1200],
                    }
                ),
                encoding="utf-8",
            )
            cal_sized = calibration(cal_sized_path, stream)
            np.testing.assert_allclose(
                np.asarray(_get_cal_field(cal_sized, "K"), dtype=float),
                expected_k,
                atol=1e-6,
            )

    def test_calibration_rejects_invalid_rotation(self) -> None:
        stream = Stream(Path("cam_bad_r"), 10.0, 800, 600, 20)
        base_payload = {
            "K": [[500.0, 0.0, 400.0], [0.0, 500.0, 300.0], [0.0, 0.0, 1.0]],
            "T": [0.0, 0.0, 1.0],
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
        }
        invalid_rotations = {
            "non_orthogonal": [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "reflection_det_neg1": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "wrong_shape": [[1.0, 0.0], [0.0, 1.0]],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for label, bad_r in invalid_rotations.items():
                with self.subTest(case=label):
                    payload = dict(base_payload, R=bad_r)
                    cal_path = root / f"{label}.json"
                    cal_path.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        calibration(cal_path, stream)


if __name__ == "__main__":
    unittest.main()
