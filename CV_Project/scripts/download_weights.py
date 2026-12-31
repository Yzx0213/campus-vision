"""Download YOLOv8s and official OSNet pretrained weights into <PROJECT_ROOT>/weights.

All caches and downloads are strictly routed under <PROJECT_ROOT>/.cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import CACHE_ENV_MAP, configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

YOLO_URLS = [
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s.pt",
    "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt",
]

OSNET_REPO_ID = "kaiyangzhou/osnet"
OSNET_ENDPOINTS = [
    "https://huggingface.co",
    "https://hf-mirror.com",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_stream(url: str, dest: Path, min_bytes: int = 1_000_000, timeout: int = 60) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "campus-mtmct/0.1"})
    print(f"[download] Fetching {url} -> {dest}")
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -10
        while True:
            buf = resp.read(1024 * 512)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 20 or pct == 100:
                    print(f"  ... {pct}% ({done / 1e6:.2f} / {total / 1e6:.2f} MB)")
                    last_pct = pct
    size = tmp.stat().st_size
    if size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file too small ({size} bytes) from {url}")
    tmp.replace(dest)
    print(f"[download] Saved {dest.name} ({size / 1e6:.2f} MB)")


def download_yolo(weights_dir: Path, force: bool = False) -> dict:
    dest = weights_dir / "yolov8s.pt"
    if dest.exists() and dest.stat().st_size > 10_000_000 and not force:
        print(f"[yolo] Already exists: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        source_url = "existing_local"
    else:
        last_err = None
        source_url = None
        for url in YOLO_URLS:
            try:
                download_stream(url, dest, min_bytes=10_000_000, timeout=90)
                source_url = url
                break
            except Exception as exc:
                print(f"[yolo] Failed {url}: {exc}")
                last_err = exc
        if source_url is None:
            raise RuntimeError(f"Could not download yolov8s.pt from any URL: {last_err}")

    return {
        "filename": dest.name,
        "local_path": f"weights/{dest.name}",
        "role": "pedestrian_detector",
        "arch": "yolov8s",
        "source_url": source_url,
        "license": "AGPL-3.0 (Ultralytics)",
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def pick_osnet_file(files: list[str]) -> str:
    candidates = [f for f in files if f.lower().endswith((".pth", ".pth.tar", ".pt")) and "osnet" in f.lower()]
    if not candidates:
        raise RuntimeError(f"No OSNet weight files found in {OSNET_REPO_ID}: {files}")

    def rank(name: str) -> tuple[int, str]:
        low = name.lower()
        if "osnet_x1_0" in low and "msmt17" in low and "ain" not in low and "ibn" not in low:
            return (0, name)
        if "osnet_ain_x1_0" in low and "msmt17" in low:
            return (1, name)
        if "osnet_x1_0" in low and "market" in low and "ain" not in low and "ibn" not in low:
            return (2, name)
        if "osnet_ain_x1_0" in low and "market" in low:
            return (3, name)
        if "osnet_x1_0" in low:
            return (4, name)
        if "x1_0" in low:
            return (5, name)
        return (6, name)

    candidates.sort(key=rank)
    print("[osnet] Available candidate weights:")
    for c in candidates:
        print(f"  - {c}")
    selected = candidates[0]
    print(f"[osnet] Selected: {selected}")
    return selected


def infer_osnet_arch(filename: str) -> str:
    low = filename.lower()
    if "osnet_ain_x1_0" in low:
        return "osnet_ain_x1_0"
    if "osnet_ibn_x1_0" in low:
        return "osnet_ibn_x1_0"
    if "osnet_x1_0" in low:
        return "osnet_x1_0"
    if "osnet_x0_75" in low:
        return "osnet_x0_75"
    if "osnet_x0_5" in low:
        return "osnet_x0_5"
    if "osnet_x0_25" in low:
        return "osnet_x0_25"
    return "osnet_unknown"


def download_osnet(weights_dir: Path, force: bool = False) -> dict:
    from huggingface_hub import HfApi

    selected = None
    used_endpoint = None
    last_err = None

    for endpoint in OSNET_ENDPOINTS:
        try:
            print(f"[osnet] Listing repo {OSNET_REPO_ID} via {endpoint}")
            api = HfApi(endpoint=endpoint)
            files = api.list_repo_files(repo_id=OSNET_REPO_ID)
            selected = pick_osnet_file(files)
            used_endpoint = endpoint
            break
        except Exception as exc:
            print(f"[osnet] Endpoint {endpoint} failed: {exc}")
            last_err = exc

    if not selected or not used_endpoint:
        raise RuntimeError(f"Could not query {OSNET_REPO_ID} from any endpoint: {last_err}")

    dest = weights_dir / Path(selected).name
    resolve_url = f"{used_endpoint}/{OSNET_REPO_ID}/resolve/main/{selected}"

    if dest.exists() and dest.stat().st_size > 2_000_000 and not force:
        print(f"[osnet] Already exists: {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
        source_url = resolve_url
    else:
        source_url = None
        for endpoint in [used_endpoint] + [e for e in OSNET_ENDPOINTS if e != used_endpoint]:
            url = f"{endpoint}/{OSNET_REPO_ID}/resolve/main/{selected}"
            try:
                download_stream(url, dest, min_bytes=2_000_000, timeout=120)
                source_url = url
                break
            except Exception as exc:
                print(f"[osnet] Download failed from {url}: {exc}")
                last_err = exc
        if source_url is None:
            raise RuntimeError(f"Could not download {selected}: {last_err}")

    return {
        "filename": dest.name,
        "local_path": f"weights/{dest.name}",
        "role": "person_reid_feature_extractor",
        "arch": infer_osnet_arch(dest.name),
        "repo_id": OSNET_REPO_ID,
        "repo_file": selected,
        "source_url": source_url,
        "license": "MIT (KaiyangZhou/deep-person-reid)",
        "size_bytes": dest.stat().st_size,
        "sha256": sha256_file(dest),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download baseline weights into <PROJECT_ROOT>/weights")
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / "weights")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-yolo", action="store_true")
    parser.add_argument("--skip-osnet", action="store_true")
    args = parser.parse_args()

    weights_dir = args.weights_dir.resolve()
    weights_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = weights_dir / "MANIFEST.json"

    existing = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    models = existing.get("models", {})
    if not args.skip_yolo:
        models["detector"] = download_yolo(weights_dir, force=args.force)
    if not args.skip_osnet:
        models["reid"] = download_osnet(weights_dir, force=args.force)

    try:
        rel_weights_dir = weights_dir.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        rel_weights_dir = str(weights_dir)

    manifest = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "weights_dir": rel_weights_dir,
        "cache_env": {k: CACHE_ENV_MAP[k] for k in ("HF_HOME", "TORCH_HOME", "YOLO_CONFIG_DIR", "TMP")},
        "models": models,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[manifest] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
