"""Environment helper that keeps all caches, temp files, and model dirs under the project root."""

from __future__ import annotations

import os
from pathlib import Path

from src.utils.paths import resolve_project_root

CACHE_ENV_MAP = {
    "UV_CACHE_DIR": ".cache/uv",
    "UV_PYTHON_INSTALL_DIR": ".cache/uv_python",
    "PIP_CACHE_DIR": ".cache/pip",
    "TORCH_HOME": ".cache/torch",
    "HF_HOME": ".cache/huggingface",
    "HUGGINGFACE_HUB_CACHE": ".cache/huggingface/hub",
    "YOLO_CONFIG_DIR": ".cache/ultralytics",
    "MPLCONFIGDIR": ".cache/matplotlib",
    "TMP": ".cache/tmp",
    "TEMP": ".cache/tmp",
}

FORCE_SET_KEYS = {
    "TORCH_HOME",
    "HF_HOME",
    "HUGGINGFACE_HUB_CACHE",
    "YOLO_CONFIG_DIR",
    "MPLCONFIGDIR",
    "TMP",
    "TEMP",
}


def configure_f_drive_env(project_root: Path | str | None = None) -> Path:
    """Create cache directories under ``project_root`` and redirect Python/ML env vars there.

    Args:
        project_root: Optional root directory override; resolved via ``resolve_project_root`` when omitted.

    Returns:
        Resolved ``Path`` to the active project root.
    """
    root = resolve_project_root(project_root)
    os.environ["PROJECT_ROOT"] = str(root)

    for env_key, rel_path in CACHE_ENV_MAP.items():
        target = root / rel_path
        target.mkdir(parents=True, exist_ok=True)
        target_str = str(target)
        if env_key in FORCE_SET_KEYS:
            os.environ[env_key] = target_str
        else:
            os.environ.setdefault(env_key, target_str)

    return root
