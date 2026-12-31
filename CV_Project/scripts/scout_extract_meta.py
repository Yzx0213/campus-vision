"""Fast early-stop extractor for SCOUT README, calibrations, timestamps, and MOT ground truth.

Stops immediately once scout/annotations/individual_format is reached (~0.58 GB total).
"""

from __future__ import annotations

import shutil
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

ARCHIVE = PROJECT_ROOT / "Datasets" / "scout.tar.gz"
OUT_ROOT = PROJECT_ROOT / "Datasets" / "SCOUT"
ALLOW_PREFIXES = (
    "scout/README.md",
    "scout/calibrations/",
    "scout/timestamps/",
    "scout/annotations/mot_format/",
)
STOP_PREFIX = "scout/annotations/individual_format"


def safe_rel(name: str) -> PurePosixPath | None:
    p = PurePosixPath(name.replace("\\", "/").lstrip("./"))
    if p.is_absolute() or ".." in p.parts or not p.parts:
        return None
    return p


def main() -> int:
    if not ARCHIVE.is_file():
        print(f"ERROR: Archive not found: {ARCHIVE}", file=sys.stderr)
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    extracted_files = 0
    extracted_bytes = 0
    seen_entries = 0

    print(f"[scout-meta] Streaming {ARCHIVE} -> {OUT_ROOT}")
    with tarfile.open(ARCHIVE, mode="r|gz") as tf:
        for member in tf:
            seen_entries += 1
            rel = safe_rel(member.name)
            if rel is None:
                continue
            rel_str = rel.as_posix()

            if rel_str.startswith(STOP_PREFIX):
                print(f"[scout-meta] Reached stop marker '{rel_str}' at entry #{seen_entries}; stopping early.")
                break

            if not member.isfile():
                continue

            if not any(rel_str == pref or rel_str.startswith(pref) for pref in ALLOW_PREFIXES):
                continue

            dest = (OUT_ROOT / Path(*rel.parts)).resolve()
            if OUT_ROOT.resolve() not in dest.parents:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, dest.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            extracted_files += 1
            extracted_bytes += member.size

    elapsed = time.perf_counter() - t0
    output_free = shutil.disk_usage(OUT_ROOT).free / 1e9
    print(f"[scout-meta] DONE in {elapsed:.2f}s | extracted={extracted_files} files ({extracted_bytes / 1e6:.2f} MB)")
    print(f"[scout-meta] Disk free: output={output_free:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
