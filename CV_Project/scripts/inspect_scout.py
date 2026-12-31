"""Read-only inspector and selective extractor for the SCOUT multi-camera dataset.

Strictly NEVER modifies, moves, or writes inside <PROJECT_ROOT>/DwnlData/.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tarfile
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
DEFAULT_DOWNLOADS = PROJECT_ROOT / "DwnlData"
DEFAULT_DATASETS = PROJECT_ROOT / "Datasets"
DEFAULT_SUMMARY = PROJECT_ROOT / "experiments" / "logs" / "scout_summary.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
CALIB_EXTS = {".yaml", ".yml"}
MESH_EXTS = {".ply", ".glb", ".gltf", ".obj"}
ANNOT_EXTS = {".json", ".csv", ".txt", ".xml"}
CAM_REGEX = re.compile(r"^(?:cam|camera|view)[_-]?(\d+)$", re.IGNORECASE)


def format_gb(num_bytes: int | float) -> float:
    return round(num_bytes / 1e9, 2)


def disk_snapshot() -> dict[str, dict[str, float]]:
    usage = shutil.disk_usage(PROJECT_ROOT)
    return {"project": {
        "free_gb": format_gb(usage.free),
        "total_gb": format_gb(usage.total),
        "used_gb": format_gb(usage.used),
    }}


def cmd_status(args: argparse.Namespace) -> int:
    downloads_dir = Path(args.downloads_dir)
    datasets_dir = Path(args.datasets_dir)

    dl_files = []
    if downloads_dir.exists():
        for p in sorted(downloads_dir.rglob("*")):
            if p.is_file():
                st = p.stat()
                dl_files.append(
                    {
                        "rel_path": str(p.relative_to(downloads_dir)),
                        "size_bytes": st.st_size,
                        "size_gb": format_gb(st.st_size),
                        "modified": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                    }
                )

    total_dl_bytes = sum(f["size_bytes"] for f in dl_files)
    latest_mod = max((f["modified"] for f in dl_files), default=None)
    chunk_files = [f for f in dl_files if "scout.tar.gz" in f["rel_path"].lower()]

    ds_entries = []
    if datasets_dir.exists():
        for p in sorted(datasets_dir.iterdir()):
            ds_entries.append({"name": p.name, "is_dir": p.is_dir()})

    report = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "downloads_dir": str(downloads_dir),
        "downloads_file_count": len(dl_files),
        "scout_chunk_count": len(chunk_files),
        "downloads_total_gb": format_gb(total_dl_bytes),
        "latest_modified": latest_mod,
        "datasets_dir": str(datasets_dir),
        "datasets_entries": ds_entries,
        "disks": disk_snapshot(),
        "files_preview": dl_files[:25],
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print("=== SCOUT Download & Storage Status (READ-ONLY on DwnlData) ===")
        print(f"Checked at        : {report['checked_at']}")
        print(f"Downloads dir     : {report['downloads_dir']}")
        print(f"Total files       : {report['downloads_file_count']} (SCOUT archive/chunks: {report['scout_chunk_count']})")
        print(f"Downloaded size   : {report['downloads_total_gb']} GB")
        print(f"Latest modified   : {report['latest_modified']}")
        print(f"Datasets dir      : {report['datasets_dir']} -> {len(ds_entries)} entries: {[e['name'] for e in ds_entries]}")
        for drv, info in report["disks"].items():
            print(f"Disk {drv:<4}         : {info['free_gb']} GB free / {info['total_gb']} GB total")
        if chunk_files:
            print("Note: Partial/chunked scout.tar.gz* files detected (download likely still in progress or awaiting IDM rebuild).")
    return 0


def detect_cam_segment(parts: tuple[str, ...]) -> str | None:
    for seg in parts:
        if CAM_REGEX.match(seg):
            return seg
    return None


def inspect_directory(target: Path, summary_path: Path) -> dict:
    top_dirs = [p.name for p in sorted(target.iterdir()) if p.is_dir()]
    top_files = [p.name for p in sorted(target.iterdir()) if p.is_file()]
    cam_counts: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    calib_files: list[str] = []
    mesh_files: list[str] = []
    annot_files: list[str] = []
    video_files: list[str] = []
    sample_image: Path | None = None
    total_bytes = 0
    total_files = 0

    for p in target.rglob("*"):
        if not p.is_file():
            continue
        total_files += 1
        st = p.stat()
        total_bytes += st.st_size
        rel = p.relative_to(target)
        ext = p.suffix.lower()
        ext_counts[ext] += 1

        cam = detect_cam_segment(rel.parts[:-1])
        if cam and ext in IMAGE_EXTS:
            cam_counts[cam] += 1
            if sample_image is None:
                sample_image = p
        elif ext in VIDEO_EXTS:
            video_files.append(str(rel))
        elif ext in CALIB_EXTS and len(calib_files) < 100:
            calib_files.append(str(rel))
        elif ext in MESH_EXTS and len(mesh_files) < 50:
            mesh_files.append(str(rel))
        elif ext in ANNOT_EXTS and len(annot_files) < 100:
            annot_files.append(str(rel))

    sample_resolution = None
    if sample_image is not None:
        try:
            from PIL import Image

            with Image.open(sample_image) as im:
                sample_resolution = list(im.size)  # [width, height]
        except Exception:
            sample_resolution = None

    disks = disk_snapshot()
    summary = {
        "mode": "directory",
        "path": str(target),
        "inspected_at": datetime.now().isoformat(timespec="seconds"),
        "top_dirs": top_dirs,
        "top_files": top_files,
        "total_files": total_files,
        "total_size_gb": format_gb(total_bytes),
        "detected_cameras": dict(sorted(cam_counts.items())),
        "sample_image": str(sample_image) if sample_image else None,
        "sample_resolution_wh": sample_resolution,
        "video_files_count": len(video_files),
        "video_files_preview": video_files[:30],
        "calibration_files_count": len(calib_files),
        "calibration_files_preview": calib_files[:30],
        "mesh_files_preview": mesh_files[:20],
        "annotation_files_preview": annot_files[:30],
        "extension_counts": dict(ext_counts.most_common(15)),
        "disks": disks,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def inspect_archive(archive: Path, summary_path: Path, sample_limit: int = 0) -> dict:
    top_entries: Counter[str] = Counter()
    cam_counts: Counter[str] = Counter()
    cam_bytes: Counter[str] = Counter()
    ext_counts: Counter[str] = Counter()
    calib_preview: list[str] = []
    mesh_preview: list[str] = []
    annot_preview: list[str] = []
    video_preview: list[str] = []
    total_bytes = 0
    total_members = 0
    truncated = False

    print(f"[inspect] Streaming archive headers (read-only): {archive}")
    with tarfile.open(archive, mode="r|*") as tf:
        for member in tf:
            total_members += 1
            if total_members % 50_000 == 0:
                print(f"  ... scanned {total_members:,} entries ({format_gb(total_bytes)} GB uncompressed so far)")
            if not member.isfile():
                continue
            p = PurePosixPath(member.name.lstrip("./"))
            if not p.parts:
                continue
            top_entries[p.parts[0]] += 1
            total_bytes += member.size
            ext = p.suffix.lower()
            ext_counts[ext] += 1

            cam = detect_cam_segment(p.parts[:-1])
            if cam:
                cam_counts[cam] += 1
                cam_bytes[cam] += member.size
            if ext in CALIB_EXTS and len(calib_preview) < 50:
                calib_preview.append(str(p))
            elif ext in MESH_EXTS and len(mesh_preview) < 30:
                mesh_preview.append(str(p))
            elif ext in ANNOT_EXTS and len(annot_preview) < 50:
                annot_preview.append(str(p))
            elif ext in VIDEO_EXTS and len(video_preview) < 30:
                video_preview.append(str(p))

            if sample_limit > 0 and total_members >= sample_limit:
                truncated = True
                break

    disks = disk_snapshot()
    project_free_gb = disks.get("project", {}).get("free_gb", 0.0)
    uncompressed_gb = format_gb(total_bytes)
    warning = None
    if not truncated and uncompressed_gb > project_free_gb * 0.9:
        warning = (
            f"Uncompressed size ({uncompressed_gb} GB) exceeds 90% of project disk free space ({project_free_gb} GB). "
            "Use `extract-subset` to extract only selected cameras!"
        )

    summary = {
        "mode": "archive",
        "path": str(archive),
        "archive_size_gb": format_gb(archive.stat().st_size),
        "inspected_at": datetime.now().isoformat(timespec="seconds"),
        "truncated_by_sample_limit": truncated,
        "sample_limit": sample_limit,
        "total_members_scanned": total_members,
        "uncompressed_gb_scanned": uncompressed_gb,
        "top_level_entries": dict(top_entries.most_common(30)),
        "detected_cameras": {
            cam: {"files": cam_counts[cam], "size_gb": format_gb(cam_bytes[cam])}
            for cam in sorted(cam_counts)
        },
        "calibration_files_preview": calib_preview,
        "mesh_files_preview": mesh_preview,
        "annotation_files_preview": annot_preview,
        "video_files_preview": video_preview,
        "extension_counts": dict(ext_counts.most_common(15)),
        "disks": disks,
        "disk_warning": warning,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def cmd_inspect(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"ERROR: Path does not exist: {target}", file=sys.stderr)
        return 1
    summary_path = Path(args.summary_out)
    if target.is_dir():
        summary = inspect_directory(target, summary_path)
    else:
        summary = inspect_archive(target, summary_path, sample_limit=args.sample)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[inspect] Saved summary to {summary_path}")
    if summary.get("disk_warning"):
        print(f"WARNING: {summary['disk_warning']}", file=sys.stderr)
    return 0


def safe_rel_path(member_name: str) -> PurePosixPath | None:
    p = PurePosixPath(member_name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        return None
    parts = [part for part in p.parts if part not in ("", ".")]
    return PurePosixPath(*parts) if parts else None


def member_matches_cameras(rel: PurePosixPath, requested_cams: set[str]) -> bool:
    parts_lower = {part.lower() for part in rel.parts[:-1]}
    if parts_lower & requested_cams:
        return True
    # Also match normalized camera numbers (e.g., cam1 vs cam_01)
    req_nums = set()
    for c in requested_cams:
        m = CAM_REGEX.match(c)
        if m:
            req_nums.add(int(m.group(1)))
    if req_nums:
        for seg in rel.parts[:-1]:
            m = CAM_REGEX.match(seg)
            if m and int(m.group(1)) in req_nums:
                return True
    return False


def cmd_extract_subset(args: argparse.Namespace) -> int:
    archive = Path(args.archive)
    if not archive.exists() or not archive.is_file():
        print(f"ERROR: Archive not found: {archive}", file=sys.stderr)
        return 1
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    requested_cams = {c.strip().lower() for c in args.cameras.split(",") if c.strip()}
    if not requested_cams:
        print("ERROR: Specify at least one camera with --cameras", file=sys.stderr)
        return 1

    min_free_bytes = int(args.min_free_gb * 1e9)
    extracted_files = 0
    extracted_bytes = 0
    skipped_files = 0

    print(f"[extract-subset] Archive : {archive}")
    print(f"[extract-subset] Output  : {out_dir}")
    print(f"[extract-subset] Cameras : {sorted(requested_cams)}")

    with tarfile.open(archive, mode="r|*") as tf:
        for member in tf:
            if not member.isfile():
                continue
            rel = safe_rel_path(member.name)
            if rel is None:
                print(f"[extract-subset] Skipping unsafe path: {member.name}")
                skipped_files += 1
                continue

            ext = rel.suffix.lower()
            is_media = ext in IMAGE_EXTS or ext in VIDEO_EXTS
            is_mesh = ext in MESH_EXTS

            should_extract = False
            if is_media:
                should_extract = member_matches_cameras(rel, requested_cams)
            elif is_mesh:
                should_extract = not args.skip_mesh
            else:
                # Extract metadata, annotations, calibrations, docs, etc.
                should_extract = True

            if not should_extract:
                skipped_files += 1
                continue

            free_now = shutil.disk_usage(out_dir).free
            if free_now - member.size < min_free_bytes:
                raise RuntimeError(
                    f"Aborting extraction: free space ({format_gb(free_now)} GB) would drop below "
                    f"--min-free-gb ({args.min_free_gb} GB)."
                )

            dest = (out_dir / Path(*rel.parts)).resolve()
            if out_dir not in dest.parents and dest != out_dir:
                skipped_files += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            src_f = tf.extractfile(member)
            if src_f is None:
                skipped_files += 1
                continue
            with src_f, dest.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
            extracted_files += 1
            extracted_bytes += member.size
            if extracted_files % 2000 == 0:
                print(
                    f"  ... extracted {extracted_files:,} files ({format_gb(extracted_bytes)} GB), "
                    f"free={format_gb(shutil.disk_usage(out_dir).free)} GB"
                )

    print(
        f"[extract-subset] DONE: extracted {extracted_files:,} files ({format_gb(extracted_bytes)} GB), "
        f"skipped {skipped_files:,} files."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SCOUT dataset status, inspection, and selective extraction tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Inspect DwnlData (read-only), Datasets, and disk free space")
    p_status.add_argument("--downloads-dir", default=str(DEFAULT_DOWNLOADS))
    p_status.add_argument("--datasets-dir", default=str(DEFAULT_DATASETS))
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_ins = sub.add_parser("inspect", help="Inspect a SCOUT archive (.tar/.tar.gz) or extracted directory")
    p_ins.add_argument("--path", required=True)
    p_ins.add_argument("--summary-out", default=str(DEFAULT_SUMMARY))
    p_ins.add_argument("--sample", type=int, default=0, help="Limit archive entries scanned (0 = full scan)")
    p_ins.set_defaults(func=cmd_inspect)

    p_ext = sub.add_parser("extract-subset", help="Extract metadata/annotations/calibration + selected cameras only")
    p_ext.add_argument("--archive", required=True)
    p_ext.add_argument("--out", default=str(DEFAULT_DATASETS / "SCOUT"))
    p_ext.add_argument("--cameras", required=True, help="Comma-separated camera folder names, e.g. cam_01,cam_02")
    p_ext.add_argument("--skip-mesh", action="store_true", help="Skip large .ply/.glb 3D mesh files")
    p_ext.add_argument("--min-free-gb", type=float, default=20.0)
    p_ext.set_defaults(func=cmd_extract_subset)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
