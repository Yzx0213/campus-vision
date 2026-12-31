"""Acceptance tests for M3 OSNet crop quality scoring, pooling consistency, Flip-TTA, and crop retention."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"

from src.data_manager.schemas import CameraStreamSpec, Tracklet, TrackObservation
from src.reid.osnet_extractor import (
    OSNetExtractor,
    compute_crop_quality,
    extract_tracklet_features,
    pool_tracklet_embeddings,
)


def _pick_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _make_textured_crop(height: int = 128, width: int = 64, blur_ksize: int = 0) -> np.ndarray:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    # Add high-frequency horizontal/vertical stripes
    img[::4, :, :] = 255
    img[:, ::4, :] = 0
    if blur_ksize > 1:
        img = cv2.GaussianBlur(img, (blur_ksize, blur_ksize), sigmaX=4.0)
    return img


class TestCropQualityAndPooling(unittest.TestCase):
    def test_compute_crop_quality_bounds_and_monotonicity(self) -> None:
        sharp_crop = _make_textured_crop(height=128, width=64, blur_ksize=0)
        blurry_crop = _make_textured_crop(height=128, width=64, blur_ksize=15)
        frame_wh = (640, 480)
        interior_box = (200.0, 100.0, 264.0, 228.0)  # 64x128 (h/w=2.0, near ideal 2.4)
        border_box = (0.0, 100.0, 64.0, 228.0)      # touches left edge (<= 2px)
        extreme_ar_box = (200.0, 100.0, 328.0, 164.0)  # 128x64 (h/w=0.5, extreme wide)

        q_sharp_high = compute_crop_quality(sharp_crop, interior_box, frame_wh, det_conf=0.90)
        q_sharp_low_conf = compute_crop_quality(sharp_crop, interior_box, frame_wh, det_conf=0.20)
        q_blurry = compute_crop_quality(blurry_crop, interior_box, frame_wh, det_conf=0.90)
        q_border = compute_crop_quality(sharp_crop, border_box, frame_wh, det_conf=0.90)
        q_extreme_ar = compute_crop_quality(_make_textured_crop(64, 128), extreme_ar_box, frame_wh, det_conf=0.90)

        for q in (q_sharp_high, q_sharp_low_conf, q_blurry, q_border, q_extreme_ar):
            self.assertTrue(np.isfinite(q))
            self.assertGreater(q, 0.0)
            self.assertLessEqual(q, 1.0)

        self.assertGreater(q_sharp_high, q_sharp_low_conf)
        self.assertGreater(q_sharp_high, q_blurry)
        self.assertGreater(q_sharp_high, q_border)
        self.assertGreater(q_sharp_high, q_extreme_ar)

        # Size saturation: boxes >= 48x96 saturate q_size at 1.0 (no linear explosion for huge boxes)
        uniform_crop_med = np.full((120, 50, 3), 128, dtype=np.uint8)
        uniform_crop_huge = np.full((480, 200, 3), 128, dtype=np.uint8)
        q_med = compute_crop_quality(uniform_crop_med, (100.0, 50.0, 150.0, 170.0), (1920, 1080), det_conf=0.80)
        q_huge = compute_crop_quality(uniform_crop_huge, (100.0, 50.0, 300.0, 530.0), (1920, 1080), det_conf=0.80)
        self.assertAlmostEqual(q_med, q_huge, places=6)

        # Empty crop fallback
        self.assertEqual(compute_crop_quality(np.empty((0, 0, 3), dtype=np.uint8), interior_box, frame_wh, 0.5), 1e-4)

    def test_pool_tracklet_embeddings_normalization_and_modes(self) -> None:
        # Unnormalized row vectors: row 0 & 1 point along +X, row 2 (huge raw norm!) points along +Y
        f_good = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        f_outlier = np.array([0.0, 50.0, 0.0, 0.0], dtype=np.float32)
        feats = np.stack([f_good, f_good, f_outlier], axis=0)

        qualities = np.array([0.9, 0.85, 0.05], dtype=np.float32)
        confs = np.array([0.5, 0.5, 0.9], dtype=np.float32)

        v_mean = pool_tracklet_embeddings(feats, qualities=qualities, confs=confs, mode="mean")
        v_conf = pool_tracklet_embeddings(feats, qualities=qualities, confs=confs, mode="confidence_weighted")
        v_qual = pool_tracklet_embeddings(feats, qualities=qualities, confs=confs, mode="quality_weighted")

        for v in (v_mean, v_conf, v_qual):
            self.assertEqual(v.shape, (4,))
            self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0, places=5)

        # Row-wise normalization means outlier raw norm 50.0 does NOT dominate mean pooling
        self.assertGreater(float(v_mean[0]), float(v_mean[1]))
        # Quality-weighted suppresses low-quality outlier most strongly (highest +X component)
        self.assertGreater(float(v_qual[0]), float(v_mean[0]))
        self.assertGreater(float(v_mean[0]), float(v_conf[0]))

        # 3-arg call compatibility: (feats, weights, mode)
        v_qual_3arg = pool_tracklet_embeddings(feats, qualities, "quality_weighted")
        np.testing.assert_allclose(v_qual_3arg, v_qual, atol=1e-6)


class TestOSNetExtractorAndPrivacyRetention(unittest.TestCase):
    REID_WEIGHTS = (
        PROJECT_ROOT
        / "weights"
        / "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"
    )
    DEMO_VIDEO = PROJECT_ROOT / "data" / "synthetic_demo" / "cam_01.mp4"

    def setUp(self) -> None:
        if not self.REID_WEIGHTS.is_file():
            self.skipTest(f"OSNet weights not found: {self.REID_WEIGHTS}")
        self.extractor = OSNetExtractor(
            weights_path=self.REID_WEIGHTS,
            device=_pick_device(),
        )

    def test_extract_crops_flip_tta_and_unit_norm(self) -> None:
        crops = [
            _make_textured_crop(256, 128, blur_ksize=0),
            _make_textured_crop(192, 96, blur_ksize=5),
        ]
        feats_no_tta = self.extractor.extract_crops(crops, flip_tta=False)
        feats_tta = self.extractor.extract_crops(crops, flip_tta=True)

        self.assertEqual(feats_no_tta.shape, (2, 512))
        self.assertEqual(feats_tta.shape, (2, 512))
        np.testing.assert_allclose(np.linalg.norm(feats_no_tta, axis=1), np.ones(2), atol=1e-5)
        np.testing.assert_allclose(np.linalg.norm(feats_tta, axis=1), np.ones(2), atol=1e-5)
        self.assertFalse(np.allclose(feats_no_tta, feats_tta, atol=1e-4))

    def test_extract_tracklet_features_retain_raw_crops_false_vs_true(self) -> None:
        if not self.DEMO_VIDEO.is_file():
            self.skipTest(f"Demo video not found: {self.DEMO_VIDEO}")

        spec = CameraStreamSpec(
            camera_id="cam_01",
            label="Demo Cam 01",
            source_path=str(self.DEMO_VIDEO),
            fps=10.0,
            max_frames=10,
        )
        obs = [
            TrackObservation(frame_idx=i, timestamp_sec=i / 10.0, bbox_xyxy=(180.0, 120.0, 260.0, 320.0), conf=0.85)
            for i in range(5)
        ]

        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as tmp_dir:
            tmp_path = Path(tmp_dir)
            crops_dir_no_save = tmp_path / "crops_disabled"
            crops_dir_no_save.mkdir(parents=True, exist_ok=True)

            trk_no_save = Tracklet(camera_id="cam_01", local_track_id=1, observations=list(obs))
            emb_map = extract_tracklet_features(
                spec=spec,
                tracklets=[trk_no_save],
                extractor=self.extractor,
                crops_out_dir=crops_dir_no_save,
                pooling="quality_weighted",
                flip_tta=True,
                retain_raw_crops=False,
                use_real_timestamps=False,
            )
            self.assertIn("cam_01:T1", emb_map)
            self.assertIsNotNone(trk_no_save.embedding)
            self.assertAlmostEqual(float(np.linalg.norm(trk_no_save.embedding)), 1.0, places=5)
            self.assertGreater(trk_no_save.quality_score, 0.0)
            self.assertIsNone(trk_no_save.best_crop_path)
            self.assertEqual(list(crops_dir_no_save.glob("*.png")), [])

            # When retain_raw_crops=True with blur_head=True, blurred PNG is written
            crops_dir_unblurred = tmp_path / "crops_unblurred"
            crops_dir_blurred = tmp_path / "crops_blurred"

            trk_unblurred = Tracklet(camera_id="cam_01", local_track_id=1, observations=list(obs))
            extract_tracklet_features(
                spec=spec,
                tracklets=[trk_unblurred],
                extractor=self.extractor,
                crops_out_dir=crops_dir_unblurred,
                pooling="quality_weighted",
                blur_head=False,
                retain_raw_crops=True,
                use_real_timestamps=False,
            )

            trk_blurred = Tracklet(camera_id="cam_01", local_track_id=1, observations=list(obs))
            extract_tracklet_features(
                spec=spec,
                tracklets=[trk_blurred],
                extractor=self.extractor,
                crops_out_dir=crops_dir_blurred,
                pooling="quality_weighted",
                blur_head=True,
                blur_kernel_size=25,
                retain_raw_crops=True,
                use_real_timestamps=False,
            )

            self.assertIsNotNone(trk_blurred.best_crop_path)
            blurred_png = Path(trk_blurred.best_crop_path)
            unblurred_png = Path(trk_unblurred.best_crop_path)
            self.assertTrue(blurred_png.is_file())
            self.assertTrue(unblurred_png.is_file())

            img_unblurred = cv2.imdecode(np.fromfile(str(unblurred_png), dtype=np.uint8), cv2.IMREAD_COLOR)
            img_blurred = cv2.imdecode(np.fromfile(str(blurred_png), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(img_unblurred.shape, img_blurred.shape)
            head_h = max(4, int(round(img_unblurred.shape[0] * 0.22)))
            # Lower body unchanged, head region altered (or equal only if completely uniform frame)
            np.testing.assert_array_equal(img_unblurred[head_h + 2 :], img_blurred[head_h + 2 :])


if __name__ == "__main__":
    unittest.main()
