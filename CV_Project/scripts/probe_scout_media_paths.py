"""Fast early-stop probe using native tar.exe to discover exact media path layout in scout.tar.gz."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
ARCHIVE = PROJECT_ROOT / "Datasets" / "scout.tar.gz"
TAR_EXE = r"C:\WINDOWS\system32\tar.exe"
MEDIA_EXTS = (".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov", ".mkv")
TIMEOUT_SEC = 180


def main() -> int:
    if not ARCHIVE.is_file():
        print(f"ERROR: Archive missing: {ARCHIVE}", file=sys.stderr)
        return 1

    print(f"[probe] Running {TAR_EXE} -tzf {ARCHIVE} (early-stop after 10 media entries, timeout={TIMEOUT_SEC}s)")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [TAR_EXE, "-tzf", str(ARCHIVE)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    top_dirs: list[str] = []
    seen_top: set[str] = set()
    media_samples: list[str] = []
    non_media_milestones: list[tuple[int, str]] = []
    count = 0
    last_top_2 = None

    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            count += 1
            path = line.strip()
            parts = path.split("/")
            if len(parts) >= 2:
                key2 = f"{parts[0]}/{parts[1]}"
                if key2 not in seen_top:
                    seen_top.add(key2)
                    top_dirs.append(key2)
                    print(f"  [entry #{count:>7}] NEW DIR: {key2}")
                if len(parts) >= 3:
                    key3 = f"{parts[0]}/{parts[1]}/{parts[2]}"
                    if key3 != last_top_2:
                        last_top_2 = key3
                        if len(non_media_milestones) < 40:
                            non_media_milestones.append((count, key3))

            if count % 100_000 == 0:
                elapsed = time.perf_counter() - t0
                print(f"  ... scanned {count:,} entries in {elapsed:.1f}s (latest: {path})")

            if path.lower().endswith(MEDIA_EXTS):
                # Ignore mesh texture pngs if any until we find camera frames, keep all samples
                media_samples.append(f"#{count}: {path}")
                print(f"  [MEDIA #{len(media_samples)}] {path}")
                if len(media_samples) >= 10 and any(s.lower().endswith((".jpg", ".jpeg", ".mp4", ".avi")) for s in media_samples):
                    print("[probe] Found camera media pattern; terminating tar.exe early.")
                    break
                if len(media_samples) >= 25:
                    print("[probe] Collected 25 media samples; terminating tar.exe early.")
                    break

            if time.perf_counter() - t0 > TIMEOUT_SEC:
                print(f"[probe] Reached timeout ({TIMEOUT_SEC}s) at entry #{count:,}; stopping.")
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    elapsed = time.perf_counter() - t0
    print(f"\n[probe] Finished in {elapsed:.1f}s after scanning {count:,} entries.")
    print("Top-level entries:", top_dirs)
    print("First milestones:")
    for idx, p in non_media_milestones[:25]:
        print(f"  #{idx:>7}: {p}")
    print("Media samples:")
    for m in media_samples:
        print(" ", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
