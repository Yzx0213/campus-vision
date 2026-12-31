"""Backend services for the campus MTMCT FastAPI dashboard."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from src.data_manager.video_loader import DataSourceError, load_cameras_config
from web.replay_tracks import playback_track
from web.availability import has_asset, inventory_key, media_status, source_status
from src.utils.paths import resolve_project_root

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
CONFIG_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\.ya?ml$", re.IGNORECASE)
VALID_POOLING_MODES = frozenset({"mean", "confidence_weighted", "quality_weighted"})
NON_CAMERA_CONFIGS = frozenset({"base_config.yaml", "b6_selected.yaml","b7_plaza.yaml","b7_corridor.yaml"})
VALID_PARAM_PRESETS = frozenset({"default", "b6_selected","b7_selected"})


class RunConflictError(RuntimeError):
    """Raised when a queued/running task already targets the same run_id."""


def validate_run_id(run_id: str) -> str:
    if (not RUN_ID_RE.fullmatch(run_id) or ".." in run_id or run_id.endswith(".")
            or re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])", run_id.split(".")[0])):
        raise ValueError(f"非法的运行任务 ID: {run_id}")
    return run_id


def _portable_report(obj: Any) -> Any:
    """Remove machine paths from generated ZIP copies and public summaries."""
    if isinstance(obj, str) and (Path(obj).is_absolute() or re.match(r"^[a-zA-Z]:[/\\]", obj)):
        return obj.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    if isinstance(obj, list):
        return [_portable_report(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _portable_report(v) for k, v in obj.items()}
    return obj


def _rewrite_staging_obj(obj: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(obj, str):
        out = obj
        for old, new in replacements:
            if old in out:
                out = out.replace(old, new)
        return out
    if isinstance(obj, list):
        return [_rewrite_staging_obj(item, replacements) for item in obj]
    if isinstance(obj, dict):
        return {k: _rewrite_staging_obj(v, replacements) for k, v in obj.items()}
    return obj


def _rewrite_staging_paths_in_run(staging_dir: Path, target_dir: Path, summary: dict[str, Any]) -> dict[str, Any]:
    replacements = [
        (str(staging_dir), str(target_dir)),
        (staging_dir.as_posix(), target_dir.as_posix()),
        (staging_dir.name, target_dir.name),
    ]
    # Deduplicate while preserving order (longest patterns first)
    seen: set[str] = set()
    uniq_replacements: list[tuple[str, str]] = []
    for old, new in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        if old and old not in seen and old != new:
            seen.add(old)
            uniq_replacements.append((old, new))

    json_candidates = [
        staging_dir / "run_summary.json",
        staging_dir / "analytics" / "analytics_summary.json",
    ]
    p1_dir = staging_dir / "phase1_tracking"
    if p1_dir.is_dir():
        json_candidates.extend(sorted(p1_dir.glob("tracks_*.json")))

    for jf in json_candidates:
        if not jf.is_file():
            continue
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
            rewritten = _rewrite_staging_obj(payload, uniq_replacements)
            jf.write_text(json.dumps(rewritten, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            continue

    return _rewrite_staging_obj(summary, uniq_replacements)


class RunStore:
    """Safely discovers, loads, analyzes, and exports pipeline run outputs under outputs/."""

    def __init__(self, project_root: Path | None = None, max_detail_cache: int = 16) -> None:
        self.project_root = resolve_project_root(project_root)
        self.outputs_dir = (self.project_root / "outputs").resolve()
        self.configs_dir = (self.project_root / "configs").resolve()
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self._analyze_lock = threading.Lock()
        self._detail_cache_lock = threading.Lock()
        self._max_detail_cache = max(1, int(max_detail_cache))
        self._detail_cache: OrderedDict[tuple[str, tuple], dict[str, Any]] = OrderedDict()

    def resolve_run_dir(self, run_id: str) -> Path:
        clean_id = validate_run_id(run_id)
        target = (self.outputs_dir / clean_id).resolve()
        if self.outputs_dir not in target.parents:
            raise ValueError("检测到非法路径访问")
        if not target.is_dir() or not (target / "run_summary.json").is_file():
            raise FileNotFoundError(f"未找到运行记录: {clean_id}")
        return target

    def resolve_run_file(self, run_id: str, rel_path: str) -> Path:
        run_dir = self.resolve_run_dir(run_id)
        if "\\" in rel_path:
            rel_path = rel_path.replace("\\", "/")
        if rel_path.startswith("/") or ".." in Path(rel_path).parts:
            raise ValueError("检测到非法文件路径")
        target = (run_dir / rel_path).resolve()
        if run_dir not in target.parents:
            raise ValueError("文件访问超出运行目录边界")
        if not target.is_file():
            raise FileNotFoundError(f"文件不存在: {rel_path}")
        return target

    def list_configs(self, max_frames: int | None = None) -> list[dict[str, Any]]:
        configs: list[dict[str, Any]] = []
        if not self.configs_dir.exists():
            return configs
        for p in sorted(self.configs_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".yaml", ".yml"}:
                continue
            if p.name.lower() in NON_CAMERA_CONFIGS:
                continue
            try:
                meta, specs, edges = load_cameras_config(p)
                configs.append(
                    {
                        "filename": p.name,
                        **source_status(specs, max_frames),
                        "dataset_name": meta.get("name", p.stem),
                        "fps": meta.get("fps", 10),
                        "camera_count": len(specs),
                        "cameras": [{"id": s.camera_id, "label": s.label} for s in specs],
                        "topology_count": len(edges),
                        "is_template": "template" in p.name.lower(),
                    }
                )
            except Exception as exc:
                configs.append(
                    {
                        "filename": p.name,
                        "dataset_name": p.stem,
                        "camera_count": 0,
                        "cameras": [],
                        "topology_count": 0,
                        "is_template": True,
                        "available": False,
                        "availability_note": f"配置解析失败，{exc}",
                        "error": str(exc),
                    }
                )
        return configs

    def resolve_config_path(self, config_name: str) -> Path:
        if (
            not CONFIG_NAME_RE.match(config_name)
            or ".." in config_name
            or config_name.lower() in NON_CAMERA_CONFIGS
        ):
            raise ValueError(f"非法的配置文件名: {config_name}")
        target = (self.configs_dir / config_name).resolve()
        if self.configs_dir not in target.parents or not target.is_file():
            raise FileNotFoundError(f"未找到配置文件: {config_name}")
        return target

    @staticmethod
    def _extract_preset_info(cfg_data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        det = cfg_data.get("detector") if isinstance(cfg_data.get("detector"), dict) else {}
        trk = cfg_data.get("tracker") if isinstance(cfg_data.get("tracker"), dict) else {}
        reid = cfg_data.get("reid") if isinstance(cfg_data.get("reid"), dict) else {}
        assoc = cfg_data.get("association") if isinstance(cfg_data.get("association"), dict) else {}
        priv = cfg_data.get("privacy") if isinstance(cfg_data.get("privacy"), dict) else {}
        defaults: dict[str, Any] = {}
        if reid.get("pooling") in VALID_POOLING_MODES:
            defaults["pooling"] = str(reid["pooling"])
        if "flip_tta" in reid:
            defaults["flip_tta"] = bool(reid["flip_tta"])
        if "similarity_threshold" in assoc:
            try:
                val = float(assoc["similarity_threshold"])
                if 0.0 <= val <= 1.0:
                    defaults["similarity_threshold"] = val
            except (TypeError, ValueError):
                pass
        if "blur_head" in priv:
            defaults["blur_head"] = bool(priv["blur_head"])
        if "retain_raw_crops" in priv:
            defaults["retain_raw_crops"] = bool(priv["retain_raw_crops"])
        summary: dict[str, Any] = {}
        for k in ("conf", "iou", "imgsz", "second_size"):
            if k in det and det[k] is not None:
                summary[f"detector.{k}"] = det[k]
        for k in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "track_buffer", "match_thresh"):
            if k in trk and trk[k] is not None:
                summary[f"tracker.{k}"] = trk[k]
        return defaults, summary

    def list_param_presets(self) -> list[dict[str, Any]]:
        presets: list[dict[str, Any]] = []
        base_path = (self.configs_dir / "base_config.yaml").resolve()
        if base_path.is_file():
            try:
                data = yaml.safe_load(base_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("base_config.yaml 必须为 YAML 映射")
                defaults, summary = self._extract_preset_info(data)
                presets.append(
                    {
                        "id": "default",
                        "label": "默认基础预设 (base_config.yaml)",
                        "filename": "base_config.yaml",
                        "available": True,
                        "status_note": "使用当前基础配置运行新任务。",
                        "defaults": defaults,
                        "summary": summary,
                    }
                )
            except Exception as exc:
                presets.append(
                    {
                        "id": "default",
                        "label": "默认基础预设 (base_config.yaml)",
                        "filename": "base_config.yaml",
                        "available": False,
                        "status_note": f"base_config.yaml 解析失败：{exc}",
                        "defaults": None,
                        "summary": None,
                    }
                )
        else:
            presets.append(
                {
                    "id": "default",
                    "label": "默认基础预设 (base_config.yaml)",
                    "filename": "base_config.yaml",
                    "available": False,
                    "status_note": "缺少 configs/base_config.yaml。",
                    "defaults": None,
                    "summary": None,
                }
            )

        b6_path = (self.configs_dir / "b6_selected.yaml").resolve()
        if not b6_path.is_file():
            presets.append(
                {
                    "id": "b6_selected",
                    "label": "B6 优选参数预设 (b6_selected.yaml)",
                    "filename": "b6_selected.yaml",
                    "available": False,
                    "status_note": "未检测到 configs/b6_selected.yaml，B6 优选预设已禁用，保留默认基础预设。",
                    "defaults": None,
                    "summary": None,
                }
            )
        else:
            try:
                data = yaml.safe_load(b6_path.read_text(encoding="utf-8"))
                if (
                    not isinstance(data, dict)
                    or not isinstance(data.get("detector"), dict)
                    or not isinstance(data.get("tracker"), dict)
                ):
                    raise ValueError("需为包含 detector 与 tracker 配置段的完整 base_config.yaml 格式")
                defaults, summary = self._extract_preset_info(data)
                presets.append(
                    {
                        "id": "b6_selected",
                        "label": "B6 优选参数预设 (b6_selected.yaml)",
                        "filename": "b6_selected.yaml",
                        "available": True,
                        "status_note": "已读取 configs/b6_selected.yaml（仅影响新提交任务，不改历史评分）。",
                        "defaults": defaults,
                        "summary": summary,
                    }
                )
            except Exception as exc:
                presets.append(
                    {
                        "id": "b6_selected",
                        "label": "B6 优选参数预设 (b6_selected.yaml)",
                        "filename": "b6_selected.yaml",
                        "available": False,
                        "status_note": f"configs/b6_selected.yaml 无效或解析失败，已禁用：{exc}",
                        "defaults": None,
                        "summary": None,
                    }
                )
        if (self.project_root/'experiments/b7/lock.json').is_file():
            try:
                selected = self.resolve_preset_path('b7_selected','scout_corridor_cam12_15.yaml')
                self.resolve_preset_path('b7_selected','scout_plaza_cam23_24.yaml')
                data = yaml.safe_load(selected.read_bytes())
                defaults,summary = self._extract_preset_info(data)
                presets.append(dict(id='b7_selected',label='B7 机位微调 · 走廊 / 广场',filename=selected.name,
                    available=True,status_note='仅用于 SCOUT 走廊或广场双路。广场自动启用几何约束。',defaults=defaults,summary=summary))
            except (OSError,ValueError,KeyError,TypeError,yaml.YAMLError):
                presets.append(dict(id='b7_selected',label='B7 机位微调',filename='',available=False,
                    status_note='B7 文件与冻结记录不符，请检查实验目录和模型。',defaults=None,summary=None))
        return presets

    def resolve_preset_path(self, preset_id: str, camera_config: str = '') -> Path:
        if str(preset_id or '').strip()=='b7_selected':
            import hashlib
            groups={'scout_corridor_cam12_15.yaml':'corridor','scout_plaza_cam23_24.yaml':'plaza'}
            scene=groups.get(camera_config)
            if scene is None:raise ValueError('B7 只适用于 SCOUT 走廊或广场双机位配置。')
            target=self.configs_dir/f'b7_{scene}.yaml'
            try:
                lock=json.loads((self.project_root/'experiments/b7/lock.json').read_bytes())
                for file in (target,self.configs_dir/camera_config):
                    if file.resolve().parent!=self.configs_dir or hashlib.sha256(file.read_bytes()).hexdigest()!=lock['sha']['configs/'+file.name]:
                        raise ValueError('B7 的机位配置或参数已变化。')
                d=yaml.safe_load(target.read_bytes())
                model=d['detector']['model']
                if model not in ('campus_b7s.pt','campus_b7m.pt') or lock['model']!=model or not (self.project_root/'weights'/model).is_file():
                    raise ValueError('B7 模型不可用。')
            except (OSError,TypeError,KeyError,yaml.YAMLError) as exc:
                raise ValueError('缺少可用的 B7 冻结配置。') from exc
            return target
        clean = str(preset_id or "default").strip()
        if clean not in VALID_PARAM_PRESETS:
            raise ValueError(f"不支持的参数预设: {clean}")
        filename = "base_config.yaml" if clean == "default" else "b6_selected.yaml"
        target = (self.configs_dir / filename).resolve()
        if self.configs_dir not in target.parents or not target.is_file():
            if clean == "b6_selected":
                raise ValueError("未检测到 configs/b6_selected.yaml，B6 优选预设当前不可用，请改用默认基础预设。")
            raise FileNotFoundError(f"缺少基础配置: {target}")
        if clean == "b6_selected":
            try:
                data = yaml.safe_load(target.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"configs/b6_selected.yaml 解析失败：{exc}") from exc
            if (
                not isinstance(data, dict)
                or not isinstance(data.get("detector"), dict)
                or not isinstance(data.get("tracker"), dict)
            ):
                raise ValueError("configs/b6_selected.yaml 格式无效：缺少 detector 或 tracker 配置段。")
        return target

    def invalidate_run_cache(self, run_id: str) -> None:
        clean_id = run_id.strip()
        with self._detail_cache_lock:
            for k in [k for k in self._detail_cache if k[0] == clean_id]:
                self._detail_cache.pop(k, None)

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        if not self.outputs_dir.exists():
            return runs
        for p in self.outputs_dir.iterdir():
            if not p.is_dir() or p.name.startswith("."):
                continue
            summary_file = p / "run_summary.json"
            if not summary_file.is_file():
                continue
            try:
                s = json.loads(summary_file.read_text(encoding="utf-8"))
                mtime = summary_file.stat().st_mtime
                runs.append(
                    {
                        "run_id": p.name,
                        "has_video": any(any(media_status(p, c["camera_id"]).values()) for c in s.get("cameras") or []),
                        "dataset_name": (s.get("dataset") or {}).get("name", p.name),
                        "updated_at": datetime.fromtimestamp(mtime).isoformat(timespec="seconds"),
                        "mtime": mtime,
                        "camera_count": len(s.get("cameras") or []),
                        "total_tracklets": int(s.get("total_tracklets", 0)),
                        "total_identities": int(s.get("total_identities", 0)),
                        "cross_camera_identities": int(s.get("cross_camera_identities", 0)),
                        "total_links": int(s.get("total_links", 0)),
                        "detector_model": s.get("detector_model"),
                        "blur_head": bool(s.get("blur_head", False)),
                        "retain_raw_crops": bool(s.get("retain_raw_crops", False)),
                        "pooling": s.get("pooling", "mean"),
                        "flip_tta": bool(s.get("flip_tta", False)),
                        "similarity_threshold": float(s.get("similarity_threshold", 0.65)),
                        "geometry_enabled": bool(s.get("geometry_enabled", False)),
                        "calibrated_cameras": list(s.get("calibrated_cameras") or []),
                        "geometry_mode": str(s.get("geometry_mode", "none")),
                        "association_scheme": str(
                            s.get("association_scheme")
                            or ("a3" if s.get("geometry_enabled") and s.get("geometry_mode") == "soft_full" else "a0")
                        ),
                        "has_analytics": (p / "analytics" / "analytics_summary.json").is_file(),
                        "paired_candidates": s.get("paired_candidates"),
                    }
                )
            except Exception:
                continue
        runs.sort(key=lambda x: x["mtime"], reverse=True)
        for r in runs:
            r.pop("mtime", None)
        return runs

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        run_dir = self.resolve_run_dir(run_id)
        summary_file = run_dir / "run_summary.json"
        cache_key = (run_id, inventory_key(run_dir))
        analytics_file = run_dir / "analytics" / "analytics_summary.json"

        if analytics_file.is_file():
            with self._detail_cache_lock:
                cached = self._detail_cache.get(cache_key)
                if cached is not None:
                    self._detail_cache.move_to_end(cache_key)
                    return cached

        summary = json.loads(summary_file.read_text(encoding="utf-8"))

        if summary.get('association_scheme') == 'b101':
            from web.b101 import detail_for
            detail = detail_for(run_dir, run_id, summary)
            with self._detail_cache_lock:
                self._detail_cache[cache_key] = detail
                self._detail_cache.move_to_end(cache_key)
                while len(self._detail_cache) > self._max_detail_cache:
                    self._detail_cache.popitem(last=False)
            return detail

        if not analytics_file.is_file():
            with self._analyze_lock:
                if not analytics_file.is_file():
                    from src.analytics.metrics_analytics import analyze_run
                    analyze_run(run_dir)
        analytics = json.loads(analytics_file.read_text(encoding="utf-8"))

        traj_file = run_dir / "analytics" / "trajectories.json"
        trajectories = json.loads(traj_file.read_text(encoding="utf-8")) if traj_file.is_file() else {"trajectories": {}}

        gid_file = run_dir / "phase2_association" / "global_identities.json"
        gid_data = json.loads(gid_file.read_text(encoding="utf-8")) if gid_file.is_file() else {}

        # Load similarity matrix from NPZ
        npz_file = run_dir / "phase2_association" / "tracklet_embeddings.npz"
        sim_block: dict[str, Any] = {"tracklet_keys": [], "matrix": []}
        if npz_file.is_file():
            with np.load(npz_file, allow_pickle=False) as npz:
                keys = [str(k) for k in npz["tracklet_keys"].tolist()]
                mat = npz["similarity_matrix"].astype(np.float32)
                sim_block = {
                    "tracklet_keys": keys,
                    "matrix": [[round(float(v), 4) for v in row] for row in mat.tolist()],
                }

        # Map tracklet_key -> crop URL + frame timing info + per-camera timestamps
        tracklet_crops: dict[str, str] = {}
        tracklet_info: dict[str, dict[str, Any]] = {}
        cam_stats_by_id = {c["camera_id"]: c for c in (summary.get("cameras") or []) if isinstance(c, dict) and "camera_id" in c}
        cam_track_ts: dict[str, list[float]] = {}
        replay_tracks: dict[str, dict] = {}
        raw_analytics_cams = analytics.get("cameras") or {}
        media_by_cam = {cid: media_status(run_dir, cid) for cid in raw_analytics_cams}
        p1_dir = run_dir / "phase1_tracking"
        for cam in summary.get("cameras") or []:
            cam_id = cam["camera_id"]
            t_file = p1_dir / f"tracks_{cam_id}.json"
            if t_file.is_file():
                t_payload = json.loads(t_file.read_text(encoding="utf-8"))
                t_stats = t_payload.get("stats") or {}
                if t_stats.get("frame_timestamps_sec"):
                    cam_track_ts[cam_id] = [round(float(v), 6) for v in t_stats["frame_timestamps_sec"]]
                playback_camera = {**cam, **(raw_analytics_cams.get(cam_id) or {}),
                                   "media": media_by_cam.get(cam_id) or {}}
                for trk in t_payload.get("tracklets") or []:
                    playback = playback_track(trk, playback_camera, gid_data)
                    if playback is not None:
                        replay_tracks[trk["tracklet_key"]] = playback
                    tk = trk["tracklet_key"]
                    tracklet_info[tk] = {
                        "camera_id": cam_id,
                        "local_track_id": trk["local_track_id"],
                        "start_frame": trk["start_frame"],
                        "end_frame": trk["end_frame"],
                        "start_time_sec": trk["start_time_sec"],
                        "end_time_sec": trk["end_time_sec"],
                        "duration_sec": trk["duration_sec"],
                    }
                    crop_file = run_dir / "phase2_association" / "crops" / f"{cam_id}_T{trk['local_track_id']}.png"
                    if summary.get("retain_raw_crops") and crop_file.is_file():
                        tracklet_crops[tk] = f"/api/runs/{run_id}/files/phase2_association/crops/{crop_file.name}"

        cameras_out: dict[str, Any] = {}
        for cam_id, cam_meta in raw_analytics_cams.items():
            meta_copy = dict(cam_meta)
            ts_list = (
                meta_copy.get("frame_timestamps_sec")
                or (cam_stats_by_id.get(cam_id) or {}).get("frame_timestamps_sec")
                or cam_track_ts.get(cam_id)
                or []
            )
            if ts_list:
                meta_copy["frame_timestamps_sec"] = [round(float(v), 6) for v in ts_list]
            else:
                fps = float(meta_copy.get("fps") or 10.0) or 10.0
                n_frames = max(0, int(meta_copy.get("processed_frames") or 0))
                meta_copy["frame_timestamps_sec"] = [round(i / fps, 6) for i in range(n_frames)]
            meta_copy["media"] = media_by_cam[cam_id]
            cameras_out[cam_id] = meta_copy

        enriched_links = []
        tracklet_to_anon = gid_data.get("tracklet_to_anon") or {}
        for lnk in gid_data.get("links") or []:
            src_k = lnk["src_key"]
            dst_k = lnk["dst_key"]
            enriched_links.append(
                {
                    **lnk,
                    "anon_id": tracklet_to_anon.get(src_k, ""),
                    "src_crop_url": tracklet_crops.get(src_k),
                    "dst_crop_url": tracklet_crops.get(dst_k),
                    "src_start_frame": (tracklet_info.get(src_k) or {}).get("start_frame", 0),
                    "dst_start_frame": (tracklet_info.get(dst_k) or {}).get("start_frame", 0),
                }
            )

        # Build file download catalog
        def _url(rel: str) -> str:
            return f"/api/runs/{run_id}/files/{rel}"

        charts = analytics.get("charts") or {}
        bgs = analytics.get("backgrounds") or {}
        download_catalog: dict[str, list[dict[str, Any]]] = {
            "charts": [],
            "tables": [],
            "json": [],
            "videos": [],
        }

        def _add_file(group: str, label: str, rel: str) -> None:
            fp = run_dir / rel
            if has_asset(run_dir, rel):
                download_catalog[group].append(
                    {
                        "label": label,
                        "rel_path": rel,
                        "size_kb": round(fp.stat().st_size / 1024.0, 1),
                        "url": _url(rel),
                    }
                )

        _add_file("charts", "跨镜 Re-ID 匹配对照图", "phase2_association/cross_camera_matches.png")
        if charts.get("region_flow_chart"):
            _add_file("charts", "区域流量与人数统计图", charts["region_flow_chart"])
        if charts.get("topology_flow_map"):
            _add_file("charts", "校园摄像头拓扑流向图", charts["topology_flow_map"])
        for cam_id, rel in sorted((charts.get("heatmaps") or {}).items()):
            _add_file("charts", f"{cam_id} 空间活动热力图", rel)
        for cam_id, rel in sorted((charts.get("trajectory_maps") or {}).items()):
            _add_file("charts", f"{cam_id} 匿名轨迹叠加图", rel)

        _add_file("tables", "跨镜匹配结果表 (CSV)", "phase2_association/cross_camera_matches.csv")
        _add_file("tables", "区域流量与停留统计 (CSV)", "analytics/region_stats.csv")
        _add_file("tables", "分帧人数时序表 (CSV)", "analytics/occupancy_timeseries.csv")
        for cam in summary.get("cameras") or []:
            cid = cam["camera_id"]
            _add_file("tables", f"{cid} 单摄跟踪明细 (CSV)", f"phase1_tracking/tracks_{cid}.csv")

        _add_file("json", "全局匿名身份汇总 (JSON)", "phase2_association/global_identities.json")
        _add_file("json", "分析指标汇总 (JSON)", "analytics/analytics_summary.json")
        _add_file("json", "匿名轨迹坐标数据 (JSON)", "analytics/trajectories.json")
        _add_file("json", "任务运行元信息 (JSON)", "run_summary.json")

        for cam in summary.get("cameras") or []:
            cid = cam["camera_id"]
            _add_file("videos", f"{cid} 全局匿名 ID 视频 (MP4)", f"phase2_association/global_{cid}.mp4")
            _add_file("videos", f"{cid} 单摄本地跟踪视频 (MP4)", f"phase1_tracking/tracked_{cid}.mp4")

        def asset(rel: str | None) -> str | None:
            return _url(rel) if rel and has_asset(run_dir, rel) else None

        def collection(items: dict | None) -> dict:
            return {key: url for key, path in (items or {}).items() if (url := asset(path))}

        chart_urls = {
            "match_sheet": asset("phase2_association/cross_camera_matches.png"),
            "region_flow_chart": asset(charts.get("region_flow_chart")),
            "topology_flow_map": asset(charts.get("topology_flow_map")),
            "heatmaps": collection(charts.get("heatmaps")),
            "trajectory_maps": collection(charts.get("trajectory_maps")),
            "backgrounds": collection(bgs),
        }

        detail = {
            "run_id": run_id,
            "summary": _portable_report(summary),
            "kpis": analytics.get("kpis") or {},
            "cameras": cameras_out,
            "identities": gid_data.get("identities") or [],
            "links": enriched_links,
            "tracklet_to_anon": tracklet_to_anon,
            "tracklet_info": tracklet_info,
            "replay_tracks": replay_tracks,
            "tracklet_crops": tracklet_crops,
            "similarity_matrix": sim_block,
            "region_stats": analytics.get("region_stats") or [],
            "occupancy_timeseries": analytics.get("occupancy_timeseries") or {},
            "topology_graph": analytics.get("topology_graph") or {"nodes": [], "edges": []},
            "trajectories": trajectories.get("trajectories") or {},
            "chart_urls": chart_urls,
            "downloads": download_catalog,
            "export_zip_url": f"/api/runs/{run_id}/export-zip",
            "privacy_status": {
                "anonymous_id_only": True,
                "anonymous_prefix": "Anon-",
                "blur_head": bool(summary.get("blur_head", False)),
                "retain_raw_crops": bool(summary.get("retain_raw_crops", False)),
                "retain_raw_biometrics": bool(summary.get("retain_raw_crops", False)),
                "storage_root": f"outputs/{run_id}",
            },
        }
        with self._detail_cache_lock:
            self._detail_cache[cache_key] = detail
            self._detail_cache.move_to_end(cache_key)
            while len(self._detail_cache) > self._max_detail_cache:
                self._detail_cache.popitem(last=False)
        return detail

    def _populate_export_zip(self, run_dir: Path, run_id: str, file_obj: Any) -> None:
        allowed_exts = {".json", ".csv", ".png"}
        with zipfile.ZipFile(file_obj, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(run_dir.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in allowed_exts:
                    continue
                if ("crops" in p.parts or not p.resolve().is_relative_to(run_dir)
                        or p.name == "cross_camera_matches.png" and (run_dir / "phase2_association/crops").is_dir()):
                    continue
                arcname = f"{run_id}/{p.relative_to(run_dir).as_posix()}"
                if p.suffix.lower() == ".json":
                    data = _portable_report(json.loads(p.read_bytes()))
                    zf.writestr(arcname, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
                else:
                    zf.write(p, arcname=arcname)

    def build_export_zip_iter(self, run_id: str, chunk_size: int = 65536) -> Iterator[bytes]:
        """Stream JSON, CSV, and PNG analytics artifacts as a chunked ZIP via SpooledTemporaryFile."""
        run_dir = self.resolve_run_dir(run_id)
        tmp_dir = (self.project_root / ".cache" / "tmp").resolve()
        tmp_dir.mkdir(parents=True, exist_ok=True)
        spool = tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024, dir=str(tmp_dir))
        try:
            self._populate_export_zip(run_dir, run_id, spool)
            spool.seek(0)
        except Exception:
            spool.close()
            raise

        def _iter() -> Iterator[bytes]:
            try:
                while True:
                    chunk = spool.read(chunk_size)
                    if not chunk:
                        break
                    yield chunk
            finally:
                spool.close()

        return _iter()

    def build_export_zip(self, run_id: str) -> bytes:
        """Pack JSON, CSV, and PNG analytics artifacts into a ZIP archive."""
        return b"".join(self.build_export_zip_iter(run_id))


class _CaptureEntry:
    def __init__(self, video_path: Path) -> None:
        self.video_path = video_path
        self.lock = threading.Lock()
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            self.cap.release()
            raise DataSourceError(f"无法打开视频文件: {video_path}")
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._ref_count = 0
        self._closed = False
        self._released = False

    def acquire(self) -> bool:
        with self.lock:
            if self._closed or self._released:
                return False
            self._ref_count += 1
            return True

    def release(self) -> None:
        with self.lock:
            if self._ref_count > 0:
                self._ref_count -= 1
            if self._closed and self._ref_count == 0 and not self._released:
                self.cap.release()
                self._released = True

    def read_jpeg(self, frame_idx: int, quality: int = 82) -> bytes:
        if frame_idx < 0:
            raise ValueError(f"帧索引不能为负: {frame_idx}")
        if self.frame_count > 0 and frame_idx >= self.frame_count:
            raise ValueError(f"帧索引超出范围: {frame_idx} (总帧数 {self.frame_count})")
        if not self.acquire():
            raise DataSourceError(f"视频捕获句柄已关闭: {self.video_path}")
        try:
            with self.lock:
                if self._released:
                    raise DataSourceError(f"视频捕获句柄已释放: {self.video_path}")
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = self.cap.read()
        finally:
            self.release()
        if not ok or frame is None or frame.size == 0:
            raise FileNotFoundError(f"无法读取第 {frame_idx} 帧")
        ok_enc, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok_enc:
            raise RuntimeError("JPEG 编码失败")
        return enc.tobytes()

    def close(self) -> None:
        with self.lock:
            self._closed = True
            if self._ref_count == 0 and not self._released:
                self.cap.release()
                self._released = True


class FrameCache:
    """Thread-safe VideoCapture pool + bounded LRU JPEG cache for frame-exact browser sync."""

    def __init__(self, store: RunStore, max_jpeg_items: int = 240, max_captures: int = 12) -> None:
        self.store = store
        self.max_jpeg_items = max_jpeg_items
        self.max_captures = max_captures
        self._meta_lock = threading.Lock()
        self._captures: OrderedDict[tuple[str, str, str], _CaptureEntry] = OrderedDict()
        self._jpegs: OrderedDict[tuple[str, str, str, int], bytes] = OrderedDict()

    def _get_video_path(self, run_id: str, camera_id: str, mode: str) -> Path:
        if mode not in {"global", "local"}:
            raise ValueError(f"不支持的播放模式: {mode} (仅支持 global 或 local)")
        if not RUN_ID_RE.match(camera_id):
            raise ValueError(f"非法的摄像头 ID: {camera_id}")
        rel = (
            f"phase2_association/global_{camera_id}.mp4"
            if mode == "global"
            else f"phase1_tracking/tracked_{camera_id}.mp4"
        )
        return self.store.resolve_run_file(run_id, rel)

    def get_frame_jpeg(self, run_id: str, camera_id: str, frame_idx: int, mode: str = "global") -> bytes:
        jpeg_key = (run_id, camera_id, mode, int(frame_idx))
        with self._meta_lock:
            cached = self._jpegs.get(jpeg_key)
            if cached is not None:
                self._jpegs.move_to_end(jpeg_key)
                return cached

        cap_key = (run_id, camera_id, mode)
        entry: _CaptureEntry | None = None
        for _ in range(3):
            with self._meta_lock:
                cand = self._captures.get(cap_key)
                if cand is None:
                    vpath = self._get_video_path(run_id, camera_id, mode)
                    cand = _CaptureEntry(vpath)
                    self._captures[cap_key] = cand
                    while len(self._captures) > self.max_captures:
                        _, old_entry = self._captures.popitem(last=False)
                        old_entry.close()
                else:
                    self._captures.move_to_end(cap_key)
                if cand.acquire():
                    entry = cand
                    break
                if self._captures.get(cap_key) is cand:
                    self._captures.pop(cap_key, None)

        if entry is None:
            raise DataSourceError(f"无法获取有效视频捕获句柄: {run_id}/{camera_id}/{mode}")

        try:
            data = entry.read_jpeg(frame_idx)
        finally:
            entry.release()

        with self._meta_lock:
            self._jpegs[jpeg_key] = data
            self._jpegs.move_to_end(jpeg_key)
            while len(self._jpegs) > self.max_jpeg_items:
                self._jpegs.popitem(last=False)
        return data

    def invalidate_run(self, run_id: str) -> None:
        with self._meta_lock:
            for k in [k for k in self._captures if k[0] == run_id]:
                self._captures.pop(k).close()
            for k in [k for k in self._jpegs if k[0] == run_id]:
                self._jpegs.pop(k, None)

    def close_all(self) -> None:
        with self._meta_lock:
            while self._captures:
                _, entry = self._captures.popitem(last=False)
                entry.close()
            self._jpegs.clear()


class TaskManager:
    """Single-worker async task runner preventing concurrent GPU contention."""

    def __init__(self, store: RunStore, frame_cache: FrameCache) -> None:
        self.store = store
        self.frame_cache = frame_cache
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mtmct_gpu")
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._shutdown = False

    def submit_run(
        self,
        cameras_config: str,
        run_name: str,
        similarity_threshold: float = 0.65,
        pooling: str = "mean",
        flip_tta: bool = False,
        retain_raw_crops: bool = False,
        blur_head: bool = True,
        save_video: bool = True,
        max_frames: int | None = None,
        param_preset: str = "default",
    ) -> dict[str, Any]:
        cfg_path = self.store.resolve_config_path(cameras_config)
        clean_run = validate_run_id(run_name.strip())
        if not (0.0 <= float(similarity_threshold) <= 1.0):
            raise ValueError("相似度阈值必须在 0.0 到 1.0 之间")
        if pooling not in VALID_POOLING_MODES:
            raise ValueError("pooling 仅支持 mean、confidence_weighted 或 quality_weighted")
        if max_frames is not None and int(max_frames) <= 0:
            raise ValueError("max_frames 必须为正整数")

        # Validate camera config & sources before queueing GPU work
        _, specs, _ = load_cameras_config(cfg_path)
        check = source_status(specs, max_frames)
        if not check["available"]:
            raise DataSourceError(check["availability_note"])

        base_cfg_path = self.store.resolve_preset_path(param_preset, cfg_path.name) if str(param_preset).strip()=="b7_selected" else self.store.resolve_preset_path(param_preset)
        clean_preset = str(param_preset or "default").strip()

        job_id = uuid.uuid4().hex[:10]
        now = datetime.now().isoformat(timespec="microseconds")
        task = {
            "job_id": job_id,
            "run_id": clean_run,
            "cameras_config": cameras_config,
            "status": "queued",
            "message": "已排队，等待计算资源",
            "error": None,
            "params": {
                "similarity_threshold": float(similarity_threshold),
                "pooling": pooling,
                "flip_tta": bool(flip_tta),
                "retain_raw_crops": bool(retain_raw_crops),
                "blur_head": bool(blur_head),
                "save_video": bool(save_video),
                "max_frames": int(max_frames) if max_frames is not None else None,
                "param_preset": clean_preset,
                "base_config_file": base_cfg_path.name,
            },
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "summary": None,
        }
        target_dir = self.store.outputs_dir / clean_run
        staging_dir = self.store.outputs_dir / f".staging_{clean_run}_{job_id}"
        return self._enqueue(task,self._run_worker,job_id,clean_run,base_cfg_path,
                             cfg_path,staging_dir,target_dir,task["params"])

    def submit_b101(self, name, job, temp):
        from web.b101 import execute
        name=validate_run_id(name)
        jid=uuid.uuid4().hex[:10]
        config=job["settings"]
        task=dict(job_id=jid,run_id=name,params={**config,"param_preset":"b101"},
                  cameras_config="B10.1 · "+("内置双镜样片" if config["source"]=="sample" else "本地双路视频"),
                  status="queued",message="等待本机 GPU",error=None,summary=None,
                  created_at=datetime.now().isoformat(timespec="microseconds"),started_at=None,finished_at=None)
        return self._enqueue(task,execute,self,jid,name,job,temp)

    def _enqueue(self,task,worker,*args):
        clean_run,job_id=task["run_id"],task["job_id"]
        with self._lock:
            if self._shutdown:
                raise RuntimeError("任务管理器已关闭")
            self._ensure_new(clean_run)
            for existing in self._tasks.values():
                if existing["run_id"].casefold() == clean_run.casefold() and existing["status"] in {"queued", "running"}:
                    raise RunConflictError(f"运行任务 '{clean_run}' 正在队列或执行中，请等待完成后再提交")
            self._tasks[job_id] = task
            try:
                self._executor.submit(worker,*args)
            except Exception:
                self._tasks.pop(job_id, None)
                raise
            return dict(task)

    def _ensure_new(self, clean_run: str) -> None:
        if any(p.name.casefold() == clean_run.casefold() for p in self.store.outputs_dir.iterdir()):
            raise RunConflictError(f"已有同名结果 {clean_run}，已保留原文件。请使用新名称。")

    def _publish(self, clean_run: str, staging_dir: Path, target_dir: Path) -> None:
        # No backup or replacement. Recheck after inference in case another worker finished first.
        with self._lock:
            self._ensure_new(clean_run)
            try:
                staging_dir.rename(target_dir)
            except OSError as exc:
                if target_dir.exists():
                    raise RunConflictError(f"已有同名结果 {clean_run}，本次未覆盖。") from exc
                raise

    def _run_worker(
        self,
        job_id: str,
        clean_run: str,
        base_cfg_path: Path,
        cfg_path: Path,
        staging_dir: Path,
        target_dir: Path,
        params: dict[str, Any],
    ) -> None:
        with self._lock:
            t = self._tasks[job_id]
            t["status"] = "running"
            t["started_at"] = datetime.now().isoformat(timespec="seconds")
            t["message"] = "正在执行 YOLOv8 检测、ByteTrack 跟踪、OSNet 跨镜关联与统计分析..."
        try:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

            from src.pipeline import run_pipeline
            summary = run_pipeline(
                base_config_path=base_cfg_path,
                cameras_config_path=cfg_path,
                out_dir=staging_dir,
                blur_head=params["blur_head"],
                save_video=params["save_video"],
                max_frames=params["max_frames"],
                pooling=params["pooling"],
                similarity_threshold=params["similarity_threshold"],
                run_analytics=True,
                flip_tta=params["flip_tta"],
                retain_raw_crops=params["retain_raw_crops"],
            )
            summary = _rewrite_staging_paths_in_run(staging_dir, target_dir, summary)
            self.frame_cache.invalidate_run(clean_run)
            self.store.invalidate_run_cache(clean_run)
            self._publish(clean_run, staging_dir, target_dir)
            self.frame_cache.invalidate_run(clean_run)
            self.store.invalidate_run_cache(clean_run)

            with self._lock:
                t = self._tasks[job_id]
                t["status"] = "completed"
                t["finished_at"] = datetime.now().isoformat(timespec="seconds")
                t["message"] = (
                    f"完成：全局匿名 ID {summary['total_identities']} 个"
                    f"（跨镜 {summary['cross_camera_identities']} 个，耗时 {summary['total_elapsed_sec']}s）"
                )
                t["summary"] = {
                    "total_identities": summary["total_identities"],
                    "cross_camera_identities": summary["cross_camera_identities"],
                    "total_links": summary["total_links"],
                    "total_elapsed_sec": summary["total_elapsed_sec"],
                }
        except Exception as exc:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            with self._lock:
                t = self._tasks[job_id]
                t["status"] = "failed"
                t["finished_at"] = datetime.now().isoformat(timespec="seconds")
                t["message"] = f"运行失败：{exc}"
                t["error"] = f"{type(exc).__name__}: {exc}"
                t["traceback_tail"] = traceback.format_exc(limit=4)

    def list_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            items = [dict(v) for v in self._tasks.values()]
        items.sort(key=lambda x: x["created_at"], reverse=True)
        return items

    def get_task(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(job_id)
            if task is None:
                raise FileNotFoundError(f"未找到任务 ID: {job_id}")
            return dict(task)

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for v in self._tasks.values() if v["status"] in {"queued", "running"})

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            self._shutdown = True
        self._executor.shutdown(wait=wait)


def get_system_health(project_root: Path, task_manager: TaskManager) -> dict[str, Any]:
    gpu_info: dict[str, Any] = {"cuda_available": False, "name": "CPU", "cuda_version": "none"}
    try:
        import torch

        if torch.cuda.is_available():
            gpu_info = {
                "cuda_available": True,
                "name": torch.cuda.get_device_name(0),
                "cuda_version": torch.version.cuda or "unknown",
                "torch_version": torch.__version__,
            }
    except Exception:
        pass

    return {
        "status": "ok",
        "gpu": gpu_info,
        "active_tasks": task_manager.active_count(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
