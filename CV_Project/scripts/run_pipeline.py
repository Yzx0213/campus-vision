"""CLI entry point for the Phase 1 + Phase 2 multi-camera tracking & Re-ID pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 + Phase 2 campus MTMCT pipeline")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "base_config.yaml"))
    parser.add_argument("--cameras", required=True, help="Path to cameras YAML config")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "pipeline_run"))
    parser.add_argument("--blur-head", action="store_true", help="Enable Gaussian head blurring for privacy")
    parser.add_argument("--no-video", action="store_true", help="Skip annotated MP4 rendering")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap per camera")
    parser.add_argument(
        "--pooling",
        choices=["mean", "confidence_weighted", "quality_weighted"],
        default=None,
        help="Override reid.pooling from base_config.yaml",
    )
    parser.add_argument(
        "--flip-tta",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override reid.flip_tta from base_config.yaml",
    )
    parser.add_argument(
        "--retain-raw-crops",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override privacy.retain_raw_crops from base_config.yaml",
    )
    parser.add_argument(
        "--use-real-timestamps",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override data.use_real_timestamps from base_config.yaml",
    )
    parser.add_argument("--sim-thresh", type=float, default=None, help="Override cosine similarity threshold")
    parser.add_argument(
        "--assignment-mode",
        choices=["pre_gated_dummy", "legacy_forced"],
        default=None,
        help="Override association.assignment_mode from base_config.yaml",
    )
    parser.add_argument(
        "--temporal-prior-weight",
        type=float,
        default=None,
        help="Override association.temporal_prior_weight from base_config.yaml",
    )
    parser.add_argument(
        "--enable-stitching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override association.enable_same_cam_stitching from base_config.yaml",
    )
    parser.add_argument(
        "--transitive-consistency",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override association.transitive_consistency_check from base_config.yaml",
    )
    args = parser.parse_args()

    run_pipeline(
        base_config_path=args.config,
        cameras_config_path=args.cameras,
        out_dir=args.out,
        blur_head=True if args.blur_head else None,
        save_video=not args.no_video,
        max_frames=args.max_frames,
        pooling=args.pooling,
        similarity_threshold=args.sim_thresh,
        flip_tta=args.flip_tta,
        retain_raw_crops=args.retain_raw_crops,
        use_real_timestamps=args.use_real_timestamps,
        assignment_mode=args.assignment_mode,
        temporal_prior_weight=args.temporal_prior_weight,
        enable_same_cam_stitching=args.enable_stitching,
        transitive_consistency_check=args.transitive_consistency,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
