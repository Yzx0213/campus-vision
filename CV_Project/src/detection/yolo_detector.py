"""YOLOv8 pedestrian detector wrapper with portable path resolution and SHA256 verification."""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root, verify_weight_sha256  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from ultralytics import YOLO  # noqa: E402

from src.data_manager.schemas import Detection  # noqa: E402


def _manifest_has_weight(weights_path: Path, manifest_path: Path | None = None) -> Path | None:
    """Return the manifest Path if it exists and contains an entry for ``weights_path.name``."""
    candidates: list[Path] = []
    if manifest_path is not None:
        candidates.append(Path(manifest_path))
    else:
        candidates.append(weights_path.parent / "MANIFEST.json")
        candidates.append(resolve_project_root() / "weights" / "MANIFEST.json")

    manifest_file = next((c for c in candidates if c.is_file()), None)
    if manifest_file is None:
        return None
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception:
        return manifest_file
    models = manifest.get("models")
    if isinstance(models, dict):
        for entry in models.values():
            if not isinstance(entry, dict):
                continue
            entry_filename = str(entry.get("filename") or "")
            entry_local = str(entry.get("local_path") or entry.get("path") or "")
            entry_names = {n for n in (entry_filename, Path(entry_local).name if entry_local else "") if n}
            if weights_path.name in entry_names:
                return manifest_file
    return None


def get_peak_vram_mb(device: str | None = None) -> float | None:
    """Return peak CUDA memory allocated in MiB, or ``None`` if CUDA is unavailable."""
    if not torch.cuda.is_available():
        return None
    try:
        if device and str(device).startswith("cuda"):
            dev = torch.device(device)
            bytes_used = torch.cuda.max_memory_allocated(dev)
        else:
            bytes_used = torch.cuda.max_memory_allocated()
        return round(float(bytes_used) / (1024.0 * 1024.0), 2)
    except Exception:
        return round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)


def reset_peak_vram(device: str | None = None) -> None:
    """Reset CUDA peak memory stats when CUDA is available."""
    if not torch.cuda.is_available():
        return
    try:
        if device and str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(torch.device(device))
        else:
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        torch.cuda.reset_peak_memory_stats()


class YOLODetector:
    """Person-focused YOLOv8 detector returning typed ``Detection`` instances."""

    def __init__(
        self,
        weights_path: str | Path,
        conf: float = 0.05,
        iou: float = 0.50,
        imgsz: int = 640,
        classes: Sequence[int] = (0,),
        device: str = "cuda:0",
        manifest_path: str | Path | None = None,
        expected_sha256: str | None = None,
        verify_sha256: bool = True,
        second_size: int = 0,
    ) -> None:
        self.weights_path = resolve_path_token(weights_path, project_root=PROJECT_ROOT)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")

        resolved_manifest = (
            resolve_path_token(manifest_path, project_root=PROJECT_ROOT)
            if manifest_path is not None
            else None
        )
        self.weights_sha256: str | None = None
        if expected_sha256 is not None:
            self.weights_sha256 = verify_weight_sha256(
                self.weights_path,
                manifest_path=resolved_manifest,
                expected_sha256=expected_sha256,
            )
        elif verify_sha256:
            matched_manifest = _manifest_has_weight(self.weights_path, manifest_path=resolved_manifest)
            if matched_manifest is not None:
                self.weights_sha256 = verify_weight_sha256(
                    self.weights_path,
                    manifest_path=matched_manifest,
                )

        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.second_size = int(second_size)
        self.classes = [int(c) for c in classes]
        self.device = str(device)
        self.model = YOLO(str(self.weights_path))

    @staticmethod
    def _parse_result(result) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy()
        dets: list[Detection] = []
        for row, score, cls_id in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            dets.append(Detection(bbox_xyxy=(x1, y1, x2, y2), conf=float(score), cls_id=int(cls_id)))
        return dets

    def detect_frame(self, frame_bgr: np.ndarray, conf: float | None = None) -> list[Detection]:
        eff_conf = self.conf if conf is None else float(conf)
        low = self._predict_at(frame_bgr, eff_conf, self.imgsz)
        if not self.second_size:
            return low
        from src.detection.fusion import fuse_people
        high = self._predict_at(frame_bgr, eff_conf, self.second_size)
        return [d for d in fuse_people(low, high, self.iou) if d.conf >= eff_conf]

    def _predict_at(self, frame_bgr, eff_conf, size):
        results = self.model.predict(
            source=frame_bgr,
            conf=eff_conf,
            iou=self.iou,
            imgsz=size,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        return self._parse_result(results[0]) if results else []

    def detect(self, frame_bgr: np.ndarray, conf: float | None = None) -> list[Detection]:
        """Alias for ``detect_frame`` supporting dynamic ``conf`` override."""
        return self.detect_frame(frame_bgr, conf=conf)

    def detect_batch(self, frames_bgr: list[np.ndarray], conf: float | None = None) -> list[list[Detection]]:
        if self.second_size:
            return [self.detect_frame(f, conf) for f in frames_bgr]
        if not frames_bgr:
            return []
        eff_conf = self.conf if conf is None else float(conf)
        results = self.model.predict(
            source=frames_bgr,
            conf=eff_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            classes=self.classes,
            device=self.device,
            verbose=False,
        )
        return [self._parse_result(r) for r in results]

    def peak_vram_mb(self) -> float | None:
        return get_peak_vram_mb(self.device)
