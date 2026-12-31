"""Generate a lightweight 2-camera campus smoke-test dataset from Ultralytics pedestrian assets.

Outputs (under <PROJECT_ROOT>):
  - data/synthetic_demo/cam_01.mp4
  - data/synthetic_demo/cam_02.mp4
  - data/synthetic_demo/cam_01_frames/ (first 20 frames as JPGs)
  - data/synthetic_demo/ground_truth.json
  - configs/demo_cameras.yaml
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

import ultralytics  # noqa: E402

from src.detection.yolo_detector import YOLODetector  # noqa: E402
from src.reid.osnet_extractor import OSNetExtractor  # noqa: E402


def _make_campus_bg(width: int, height: int, variant: int = 0) -> np.ndarray:
    """Create a subtle paved campus plaza / walkway background."""
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    if variant == 0:
        sky_top, sky_bot = np.array([218, 200, 180]), np.array([235, 224, 210])
        ground_base = np.array([152, 155, 160])
        lawn_color = (96, 138, 102)
        bldg_color = (176, 172, 166)
    else:
        sky_top, sky_bot = np.array([204, 198, 186]), np.array([224, 219, 206])
        ground_base = np.array([140, 146, 152])
        lawn_color = (84, 128, 96)
        bldg_color = (162, 166, 172)

    horizon = int(height * 0.28)
    for y in range(horizon):
        t = y / max(1, horizon - 1)
        bg[y, :] = (sky_top * (1 - t) + sky_bot * t).astype(np.uint8)

    # Subtle distant building silhouettes
    if variant == 0:
        cv2.rectangle(bg, (60, 75), (390, horizon), bldg_color, -1)
        cv2.rectangle(bg, (470, 95), (900, horizon), (186, 182, 174), -1)
        cv2.rectangle(bg, (980, 65), (1240, horizon), (168, 166, 162), -1)
    else:
        cv2.rectangle(bg, (40, 90), (340, horizon), bldg_color, -1)
        cv2.rectangle(bg, (420, 60), (780, horizon), (178, 178, 172), -1)
        cv2.rectangle(bg, (860, 88), (1250, horizon), (166, 162, 158), -1)

    # Lawn strip
    cv2.rectangle(bg, (0, horizon), (width, horizon + 48), lawn_color, -1)

    # Walkway pavement with subtle perspective grid
    pave_top = horizon + 48
    bg[pave_top:, :] = ground_base.astype(np.uint8)
    for y in range(pave_top, height, 42):
        cv2.line(bg, (0, y), (width, y), (132, 136, 142), 1)
    for x in range(0, width, 96):
        cv2.line(bg, (x, pave_top), (x + (x - width // 2) // 4, height), (134, 138, 144), 1)

    return bg


def _extract_person_crops(detector: YOLODetector, reid: OSNetExtractor) -> list[dict]:
    assets_dir = Path(ultralytics.__file__).parent / "assets"
    candidates: list[dict] = []

    for img_name in ("bus.jpg", "zidane.jpg"):
        img_path = assets_dir / img_name
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Missing Ultralytics asset: {img_path}")
        h, w = img.shape[:2]
        dets = detector.detect_frame(img)
        for d in dets:
            x1, y1, x2, y2 = d.bbox_xyxy
            bw, bh = x2 - x1, y2 - y1
            if d.conf < 0.65 or bh < 180 or bw < 60:
                continue
            pad_x = bw * 0.04
            pad_y = bh * 0.03
            cx1 = max(0, int(round(x1 - pad_x)))
            cy1 = max(0, int(round(y1 - pad_y)))
            cx2 = min(w, int(round(x2 + pad_x)))
            cy2 = min(h, int(round(y2 + pad_y)))
            crop = img[cy1:cy2, cx1:cx2].copy()
            # Keep natural aspect ratio scaled to height=250
            scale = 250.0 / crop.shape[0]
            nw = max(64, int(round(crop.shape[1] * scale)))
            resized = cv2.resize(crop, (nw, 250), interpolation=cv2.INTER_AREA)
            candidates.append(
                {
                    "source": img_name,
                    "conf": float(d.conf),
                    "area": float(bw * bh),
                    "aspect": float(bh / max(1.0, bw)),
                    "crop": resized,
                }
            )

    if len(candidates) < 4:
        raise RuntimeError(f"Need at least 4 high-confidence person crops from assets, got {len(candidates)}")

    # Sort to prefer full-body tall crops from bus.jpg + 1 distinct crop from zidane.jpg
    bus_crops = sorted([c for c in candidates if c["source"] == "bus.jpg"], key=lambda x: (-x["aspect"], -x["conf"]))
    zid_crops = sorted([c for c in candidates if c["source"] == "zidane.jpg"], key=lambda x: (-x["conf"], -x["area"]))

    selected: list[dict] = []
    if len(bus_crops) >= 3 and len(zid_crops) >= 1:
        selected = bus_crops[:3] + zid_crops[:1]
    else:
        candidates.sort(key=lambda x: (-x["conf"], -x["area"]))
        selected = candidates[:4]

    feats = reid.extract_crops([c["crop"] for c in selected])
    sim = feats @ feats.T
    print("[demo] Selected 4 pedestrian crops:")
    for i, c in enumerate(selected):
        print(f"  gt_id={i+1}: src={c['source']}, conf={c['conf']:.3f}, size={c['crop'].shape[1]}x{c['crop'].shape[0]}")
    print("[demo] Pairwise OSNet cosine similarity of source crops:")
    print(np.round(sim, 3))
    return selected


def _adjust_appearance(crop: np.ndarray, alpha: float = 1.0, beta: float = 0.0, scale: float = 1.0) -> np.ndarray:
    adj = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if abs(scale - 1.0) > 1e-3:
        h, w = adj.shape[:2]
        adj = cv2.resize(adj, (max(48, int(round(w * scale))), max(120, int(round(h * scale)))), interpolation=cv2.INTER_LINEAR)
    return adj


def _paste_with_shadow(canvas: np.ndarray, crop: np.ndarray, x_center: float, y_foot: float) -> None:
    ch, cw = canvas.shape[:2]
    ph, pw = crop.shape[:2]
    # Ground shadow ellipse under feet
    cv2.ellipse(
        canvas,
        (int(round(x_center)), int(round(y_foot + 2))),
        (max(12, pw // 3), 8),
        0,
        0,
        360,
        (96, 100, 106),
        -1,
    )
    x1 = int(round(x_center - pw / 2.0))
    y1 = int(round(y_foot - ph))
    x2 = x1 + pw
    y2 = y1 + ph

    sx1 = max(0, -x1)
    sy1 = max(0, -y1)
    sx2 = pw - max(0, x2 - cw)
    sy2 = ph - max(0, y2 - ch)
    if sx2 <= sx1 or sy2 <= sy1:
        return

    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
    patch = crop[sy1:sy2, sx1:sx2].astype(np.float32)
    roi = canvas[dy1:dy2, dx1:dx2].astype(np.float32)

    # Light 3px border feather so edges blend naturally
    ah, aw = patch.shape[:2]
    mask = np.ones((ah, aw), dtype=np.float32)
    feather = min(3, ah // 4, aw // 4)
    if feather >= 1:
        ramp = np.linspace(0.35, 1.0, feather, dtype=np.float32)
        mask[:feather, :] = np.minimum(mask[:feather, :], ramp[:, None])
        mask[-feather:, :] = np.minimum(mask[-feather:, :], ramp[::-1, None])
        mask[:, :feather] = np.minimum(mask[:, :feather], ramp[None, :])
        mask[:, -feather:] = np.minimum(mask[:, -feather:], ramp[None, ::-1])
    blended = patch * mask[:, :, None] + roi * (1.0 - mask[:, :, None])
    canvas[dy1:dy2, dx1:dx2] = np.clip(blended, 0, 255).astype(np.uint8)


def main() -> int:
    demo_dir = PROJECT_ROOT / "data" / "synthetic_demo"
    frames_dir = demo_dir / "cam_01_frames"
    demo_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "base_config.yaml").read_text(encoding="utf-8"))
    detector = YOLODetector(
        weights_path=resolve_path_token(base_cfg["detector"]["weights_path"], PROJECT_ROOT),
        conf=0.35,
        iou=0.50,
        device=base_cfg["detector"]["device"],
    )
    reid = OSNetExtractor(
        weights_path=resolve_path_token(base_cfg["reid"]["weights_path"], PROJECT_ROOT),
        arch=base_cfg["reid"]["arch"],
        device=base_cfg["reid"]["device"],
    )
    selected = _extract_person_crops(detector, reid)

    width, height, fps, num_frames = 1280, 720, 10, 120
    bg_cam1 = _make_campus_bg(width, height, variant=0)
    bg_cam2 = _make_campus_bg(width, height, variant=1)

    events = {
        "cam_01": [
            {"gt_id": 1, "start_f": 5, "end_f": 50, "x0": 110, "x1": 1120, "y_foot": 430, "crop": selected[0]["crop"]},
            {"gt_id": 2, "start_f": 15, "end_f": 60, "x0": 110, "x1": 1120, "y_foot": 695, "crop": selected[1]["crop"]},
            {"gt_id": 3, "start_f": 65, "end_f": 110, "x0": 1120, "x1": 120, "y_foot": 565, "crop": selected[2]["crop"]},
        ],
        "cam_02": [
            {"gt_id": 4, "start_f": 5, "end_f": 45, "x0": 110, "x1": 1080, "y_foot": 555, "crop": selected[3]["crop"]},
            {
                "gt_id": 1,
                "start_f": 65,
                "end_f": 110,
                "x0": 120,
                "x1": 1120,
                "y_foot": 435,
                "crop": _adjust_appearance(selected[0]["crop"], alpha=1.05, beta=6.0, scale=0.96),
            },
            {
                "gt_id": 2,
                "start_f": 75,
                "end_f": 118,
                "x0": 120,
                "x1": 1120,
                "y_foot": 695,
                "crop": _adjust_appearance(selected[1]["crop"], alpha=0.94, beta=-5.0, scale=1.03),
            },
        ],
    }

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    gt_records: dict[str, list[dict]] = {"cam_01": [], "cam_02": []}

    for cam_id, bg in (("cam_01", bg_cam1), ("cam_02", bg_cam2)):
        vid_path = demo_dir / f"{cam_id}.mp4"
        writer = cv2.VideoWriter(str(vid_path), fourcc, float(fps), (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to create demo video: {vid_path}")
        try:
            for f_idx in range(num_frames):
                canvas = bg.copy()
                for ev in events[cam_id]:
                    if ev["start_f"] <= f_idx <= ev["end_f"]:
                        prog = (f_idx - ev["start_f"]) / max(1, ev["end_f"] - ev["start_f"])
                        xc = ev["x0"] + (ev["x1"] - ev["x0"]) * prog
                        bob = 3.0 * np.sin(prog * 8.0 * np.pi)
                        yf = ev["y_foot"] + bob
                        _paste_with_shadow(canvas, ev["crop"], xc, yf)
                        if f_idx == ev["start_f"] or f_idx == ev["end_f"]:
                            pass
                writer.write(canvas)
                if cam_id == "cam_01" and f_idx < 20:
                    cv2.imwrite(str(frames_dir / f"{f_idx:06d}.jpg"), canvas)
        finally:
            writer.release()

        for ev in events[cam_id]:
            gt_records[cam_id].append(
                {
                    "gt_id": ev["gt_id"],
                    "start_frame": ev["start_f"],
                    "end_frame": ev["end_f"],
                    "start_time_sec": round(ev["start_f"] / fps, 2),
                    "end_time_sec": round(ev["end_f"] / fps, 2),
                }
            )
        print(f"[demo] Wrote {vid_path} ({num_frames} frames @ {fps} FPS)")

    gt_payload = {
        "description": "Synthetic 2-camera campus smoke-test dataset built from Ultralytics real pedestrian assets",
        "fps": fps,
        "resolution": [width, height],
        "num_frames": num_frames,
        "cameras": gt_records,
        "true_cross_camera_ids": [1, 2],
        "cam_01_only_ids": [3],
        "cam_02_only_ids": [4],
        "expected_global_identities": 4,
        "expected_links": [
            {"gt_id": 1, "src_cam": "cam_01", "dst_cam": "cam_02", "dt_sec": 1.5},
            {"gt_id": 2, "src_cam": "cam_01", "dst_cam": "cam_02", "dt_sec": 1.5},
        ],
        "source_crops": [
            {"gt_id": i + 1, "asset": c["source"], "det_conf": round(c["conf"], 4)}
            for i, c in enumerate(selected)
        ],
    }
    gt_path = demo_dir / "ground_truth.json"
    gt_path.write_text(json.dumps(gt_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    demo_cfg = {
        "dataset": {
            "name": "synthetic_campus_demo",
            "root": "${PROJECT_ROOT}/data/synthetic_demo",
            "fps": fps,
            "resolution": [width, height],
        },
        "cameras": [
            {
                "id": "cam_01",
                "label": "Camera 01 (Demo Plaza)",
                "video_path": "${PROJECT_ROOT}/data/synthetic_demo/cam_01.mp4",
                "frames_dir": None,
                "fps": fps,
                "start_time_sec": 0.0,
                "rois": [{"name": "plaza_zone", "polygon": [[80, 180], [1200, 180], [1200, 710], [80, 710]]}],
            },
            {
                "id": "cam_02",
                "label": "Camera 02 (Demo Walkway)",
                "video_path": "${PROJECT_ROOT}/data/synthetic_demo/cam_02.mp4",
                "frames_dir": None,
                "fps": fps,
                "start_time_sec": 0.0,
                "rois": [{"name": "walkway_zone", "polygon": [[80, 180], [1200, 180], [1200, 710], [80, 710]]}],
            },
        ],
        "topology": [
            {
                "from": "cam_01",
                "to": "cam_02",
                "overlap": False,
                "t_min_sec": 0.5,
                "t_max_sec": 5.0,
                "bidirectional": False,
            }
        ],
    }
    cfg_path = PROJECT_ROOT / "configs" / "demo_cameras.yaml"
    cfg_path.write_text(yaml.safe_dump(demo_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[demo] Wrote {gt_path} and {cfg_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
