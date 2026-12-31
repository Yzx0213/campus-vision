"""Comprehensive Phase 0 verification for campus-mtmct."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
from pathlib import Path

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import CACHE_ENV_MAP, configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_path_token, resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

REQUIRED_MODULES = [
    "ultralytics",
    "lap",
    "cv2",
    "numpy",
    "scipy",
    "sklearn",
    "pandas",
    "yaml",
    "matplotlib",
    "PIL",
    "fastapi",
    "uvicorn",
    "motmetrics",
    "huggingface_hub",
    "tqdm",
    "pydantic",
]


def check(name: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" -> {detail}" if detail else ""))
    return ok


def main() -> int:
    all_ok = True
    print(f"=== Phase 0 Environment Verification ({PROJECT_ROOT}) ===")

    # 1. Python & venv
    exe = Path(sys.executable).resolve()
    venv_ok = str(exe).lower().startswith(str((PROJECT_ROOT / ".venv").resolve()).lower())
    py_ok = sys.version_info[:2] == (3, 12)
    all_ok &= check("Python 3.12", py_ok, f"{sys.version.split()[0]}")
    all_ok &= check("Venv under <PROJECT_ROOT>/.venv", venv_ok, str(exe))

    # 2. Cache env vars under <PROJECT_ROOT>/.cache
    cache_root = str((PROJECT_ROOT / ".cache").resolve()).lower()
    env_ok = True
    for k in CACHE_ENV_MAP:
        val = os.environ.get(k, "")
        if not val.lower().startswith(cache_root):
            env_ok = False
            print(f"  Mismatch env {k}={val}")
    all_ok &= check("All cache/temp env vars under <PROJECT_ROOT>/.cache", env_ok)

    # 3. Disk space snapshot
    drives = [str(PROJECT_ROOT)]
    for drv in drives:
        if Path(drv).exists():
            u = shutil.disk_usage(drv)
            print(f"[INFO] Disk {drv} free={u.free / 1e9:.2f} GB / total={u.total / 1e9:.2f} GB")

    # 4. PyTorch + CUDA sm_120 real kernel test
    import torch

    cuda_avail = torch.cuda.is_available()
    cuda_ver = torch.version.cuda or "none"
    cuda_major_minor = tuple(int(p) for p in cuda_ver.split(".")[:2]) if cuda_ver != "none" else (0, 0)
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "none"
    all_ok &= check("PyTorch CUDA available", cuda_avail, f"torch={torch.__version__}, cuda={cuda_ver}, gpu={gpu_name}")
    all_ok &= check("PyTorch CUDA >= 12.8", cuda_major_minor >= (12, 8), f"cuda={cuda_ver}")

    if cuda_avail:
        try:
            a = torch.randn(256, 256, device="cuda:0")
            b = torch.randn(256, 256, device="cuda:0")
            c = a @ b
            torch.cuda.synchronize()
            val = float(c.mean().item())
            cap = torch.cuda.get_device_capability(0)
            all_ok &= check("CUDA real matmul execution", True, f"capability={cap}, mean={val:.6f}")
        except Exception as exc:
            all_ok &= check("CUDA real matmul execution", False, repr(exc))
    else:
        all_ok &= check("CUDA real matmul execution", False, "CUDA unavailable")

    # 5. Core imports
    missing = []
    for mod in REQUIRED_MODULES:
        try:
            importlib.import_module(mod)
        except Exception as exc:
            missing.append(f"{mod} ({exc})")
    all_ok &= check(
        f"Core imports ({len(REQUIRED_MODULES)} modules)",
        len(missing) == 0,
        "all imported" if not missing else f"missing={missing}",
    )

    # 6. YOLOv8s GPU dummy inference
    import numpy as np
    from ultralytics import YOLO

    yolo_path = PROJECT_ROOT / "weights" / "yolov8s.pt"
    if yolo_path.exists():
        try:
            model = YOLO(str(yolo_path))
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            res = model.predict(source=dummy, device="cuda:0", imgsz=640, verbose=False)
            all_ok &= check("YOLOv8s dummy CUDA inference", len(res) == 1, f"weights={yolo_path.name}, boxes={len(res[0].boxes)}")
        except Exception as exc:
            all_ok &= check("YOLOv8s dummy CUDA inference", False, repr(exc))
    else:
        all_ok &= check("YOLOv8s weights exist", False, f"Missing {yolo_path}")

    # 7. OSNet checkpoint load (0 missing backbone keys) + GPU forward pass
    manifest_path = PROJECT_ROOT / "weights" / "MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        reid_info = manifest.get("models", {}).get("reid", {})
        raw_reid = reid_info.get("local_path") or reid_info.get("path") or (f"weights/{reid_info.get('filename', '')}")
        reid_path = resolve_path_token(raw_reid, PROJECT_ROOT)
        arch = reid_info.get("arch", "")
        if reid_path.exists():
            try:
                from src.reid.osnet_arch import load_osnet_feature_extractor

                reid_model, load_report = load_osnet_feature_extractor(
                    weights_path=reid_path,
                    arch=arch,
                    device="cuda:0",
                )
                missing_backbone = load_report["missing_backbone_keys"]
                unexpected_backbone = load_report["unexpected_backbone_keys"]
                shape_mismatches = load_report["shape_mismatches"]
                all_ok &= check(
                    "OSNet backbone weights loaded (0 missing/unexpected/mismatch)",
                    len(missing_backbone) == 0 and len(unexpected_backbone) == 0 and len(shape_mismatches) == 0,
                    f"arch={load_report['arch']}, matched={load_report['matched_keys']}, "
                    f"missing={len(missing_backbone)}, unexpected_backbone={len(unexpected_backbone)}, "
                    f"shape_mismatches={len(shape_mismatches)}",
                )
                with torch.no_grad():
                    x = torch.randn(2, 3, 256, 128, device="cuda:0")
                    feat = reid_model(x)
                    feat = torch.nn.functional.normalize(feat, p=2, dim=1)
                    norms = feat.norm(p=2, dim=1).detach().cpu().tolist()
                shape_ok = tuple(feat.shape) == (2, 512)
                norm_ok = all(abs(n - 1.0) < 1e-4 for n in norms)
                all_ok &= check(
                    "OSNet GPU forward (2x512 L2-normalized)",
                    shape_ok and norm_ok,
                    f"shape={tuple(feat.shape)}, norms={[round(n, 6) for n in norms]}",
                )
            except Exception as exc:
                all_ok &= check("OSNet load & GPU forward", False, repr(exc))
        else:
            all_ok &= check("OSNet weights exist", False, f"Missing {reid_path}")
    else:
        all_ok &= check("Weights MANIFEST.json exists", False, f"Missing {manifest_path}")

    print("=== SUMMARY:", "ALL PASS" if all_ok else "SOME CHECKS FAILED", "===")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
