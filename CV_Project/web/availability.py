"""Resource checks shared by the task form and the submission endpoint."""
from pathlib import Path
from typing import Any

from src.data_manager.video_loader import DataSourceError, FrameSource

PACKS = {"cam_23": "01", "cam_24": "01", "cam_12": "03", "cam_15": "03", "cam_19": "05"}


def source_status(specs, max_frames: int | None = None) -> dict[str, Any]:
    problems = []
    packs = set()
    for cam in specs:
        src = Path(cam.source_path)
        lo = int(cam.start_frame or 0)
        hi = cam.end_frame
        if hi is not None and max_frames:
            hi = min(hi, lo + max_frames - 1)
        window = f"（第 {lo}–{hi} 帧）" if hi is not None else ""
        try:
            if not src.exists():
                raise DataSourceError("找不到输入文件或目录")
            if lo < 0 or hi is not None and hi < lo:
                raise DataSourceError("帧范围无效")
            with FrameSource.from_spec(cam, use_real_timestamps=False) as source:
                if hi is not None:
                    nums = source.source_frame_ids
                    size = hi - lo + 1
                    if len(nums) < size or any(n != lo+i for i, n in enumerate(nums[:size])):
                        raise DataSourceError("目标帧范围不完整")
                if next(source.iter_frames(max_frames=1), None) is None:
                    raise DataSourceError("起始帧无法解码")
        except (OSError, ValueError, DataSourceError, RuntimeError) as exc:
            reason = str(exc) if str(exc)[:1] and not str(exc)[0].isascii() else "输入无法读取或帧范围为空"
            problems.append(f"{cam.camera_id}{window} {reason}")
            if "scout" in str(src).lower() and cam.camera_id in PACKS:
                packs.add(PACKS[cam.camera_id])
    if not specs:
        problems.append("配置中没有机位")
    hint = "。".join(problems)
    if problems:
        if packs:
            hint += "。请在授权范围内将 " + "、".join(sorted(packs)) + " 号包的相应帧放到本工程 Datasets/SCOUT/scout/images/sequence_2 下，或改用双路合成样例。"
        else:
            hint += "。请核对配置文件内的输入位置，或改用双路合成样例。"
    return {"available": not problems, "availability_note": hint, "required_packs": sorted(packs)}


def media_status(run_dir: Path, cid: str) -> dict[str, bool]:
    return {"global": has_asset(run_dir, f"phase2_association/global_{cid}.mp4"),
            "local": has_asset(run_dir, f"phase1_tracking/tracked_{cid}.mp4")}


def has_asset(run_dir: Path, rel: str | None) -> bool:
    if not rel:
        return False
    p = (run_dir / rel).resolve()
    try:
        return p.is_relative_to(run_dir) and p.is_file() and p.stat().st_size > 0
    except OSError:
        return False


def inventory_key(root: Path) -> tuple:
    """Treat adding / removing exported media or editing analytics as a cache change."""
    result = []
    for folder in (root, root / "phase1_tracking", root / "phase2_association", root / "analytics"):
        if folder.is_dir():
            result.append((folder.name, folder.stat().st_mtime_ns))
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in {".json", ".npz", ".mp4", ".csv", ".png"}:
                    stat = p.stat()
                    result.append((folder.name, p.name, stat.st_size, stat.st_mtime_ns))
    return tuple(result)
