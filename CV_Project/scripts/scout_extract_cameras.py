"""Single-pass selective extractor for 5 SCOUT sequence_2 cameras using native bsdtar.

Targets: cam_12, cam_15, cam_19, cam_23, cam_24 (~37 GB total).
Smart early-stop: once all 5 cameras have >= 11,500 files extracted and no target output
arrives for 20s, terminates tar.exe cleanly so we don't scan the rest of the 371 GB archive.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
ARCHIVE = PROJECT_ROOT / "Datasets" / "scout.tar.gz"
OUT_ROOT = PROJECT_ROOT / "Datasets" / "SCOUT"
TAR_EXE = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/tar.exe")
TARGETS = ["cam_12", "cam_15", "cam_19", "cam_23", "cam_24"]
TAR_PREFIXES = [f"scout/images/sequence_2/{c}" for c in TARGETS]
MANIFEST_PATH = PROJECT_ROOT / "experiments" / "logs" / "scout_extracted_cameras.json"
MIN_FREE_GB = 30.0
EARLY_STOP_IDLE_SEC = 25.0
MIN_DONE_PER_CAM = 11000


def _reader_thread(pipe, q: queue.Queue) -> None:
    try:
        for line in pipe:
            q.put(line)
    finally:
        q.put(None)


def main() -> int:
    if not ARCHIVE.is_file():
        print(f"ERROR: Archive not found: {ARCHIVE}", file=sys.stderr)
        return 1
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    cmd = [TAR_EXE, "-xzvf", str(ARCHIVE), "-C", str(OUT_ROOT)] + TAR_PREFIXES
    print("[extract] Command:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    q: queue.Queue = queue.Queue()
    reader = threading.Thread(target=_reader_thread, args=(proc.stdout, q), daemon=True)
    reader.start()

    cam_counts: Counter[str] = Counter()
    total_files = 0
    last_target_time = time.perf_counter()
    early_stopped = False
    other_lines: list[str] = []
    aborted_low_disk = False

    try:
        while True:
            try:
                line = q.get(timeout=5.0)
            except queue.Empty:
                if proc.poll() is not None:
                    break
                all_ready = all(cam_counts[c] >= MIN_DONE_PER_CAM for c in TARGETS)
                if all_ready and (time.perf_counter() - last_target_time) >= EARLY_STOP_IDLE_SEC:
                    print(
                        f"[extract] All 5 cameras >= {MIN_DONE_PER_CAM} files and idle "
                        f"{EARLY_STOP_IDLE_SEC:.0f}s; stopping tar.exe early.",
                        flush=True,
                    )
                    early_stopped = True
                    proc.terminate()
                    break
                continue

            if line is None:
                break

            text = line.strip()
            if not text:
                continue
            matched_cam = None
            for c in TARGETS:
                if f"sequence_2/{c}/" in text or text.endswith(f"sequence_2/{c}"):
                    matched_cam = c
                    break
            if matched_cam:
                if text.lower().endswith((".jpg", ".jpeg", ".png")):
                    cam_counts[matched_cam] += 1
                    total_files += 1
                    last_target_time = time.perf_counter()
                    if total_files <= 5 or total_files % 2000 == 0:
                        output_free = shutil.disk_usage(OUT_ROOT).free / 1e9
                        elapsed = time.perf_counter() - t0
                        counts_str = " ".join(f"{c}:{cam_counts[c]}" for c in TARGETS)
                        print(
                            f"  [{elapsed:6.1f}s] total={total_files:>6} | {counts_str} | output_free={output_free:.2f}GB",
                            flush=True,
                        )
                        if output_free < MIN_FREE_GB:
                            print(f"ERROR: Output volume free space dropped below {MIN_FREE_GB} GB; aborting!", flush=True)
                            aborted_low_disk = True
                            proc.terminate()
                            break
            else:
                if len(other_lines) < 30:
                    other_lines.append(text)
                    print(f"  [tar-msg] {text}", flush=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()

    elapsed = time.perf_counter() - t0
    output_free = shutil.disk_usage(OUT_ROOT).free / 1e9

    # Also compute exact disk usage of each extracted directory
    cam_sizes_gb = {}
    actual_counts = {}
    base = OUT_ROOT / "scout" / "images" / "sequence_2"
    for c in TARGETS:
        d = base / c
        if d.is_dir():
            files = [p for p in d.iterdir() if p.is_file()]
            actual_counts[c] = len(files)
            cam_sizes_gb[c] = round(sum(p.stat().st_size for p in files) / 1e9, 2)
        else:
            actual_counts[c] = 0
            cam_sizes_gb[c] = 0.0

    manifest = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(elapsed, 2),
        "early_stopped": early_stopped,
        "aborted_low_disk": aborted_low_disk,
        "return_code": proc.returncode,
        "target_cameras": TARGETS,
        "extracted_counts": actual_counts,
        "cam_sizes_gb": cam_sizes_gb,
        "total_extracted_gb": round(sum(cam_sizes_gb.values()), 2),
        "disk_free_gb": {"output": round(output_free, 2)},
        "other_messages": other_lines,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[extract] DONE in {elapsed:.1f}s | counts={actual_counts} | sizes_gb={cam_sizes_gb}", flush=True)
    print(f"[extract] Disk free: output={output_free:.2f} GB | manifest={MANIFEST_PATH}", flush=True)

    if aborted_low_disk:
        return 2
    if sum(actual_counts.values()) == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
