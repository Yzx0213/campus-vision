"""Portable project-root discovery, path-token expansion, and SHA256 weight verification."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath

_LEGACY_ROOT_RE = re.compile(r"^[fF]:[\\/]+CV_Project(?:[\\/]+(.*))?$")


def _looks_like_repo_root(candidate: Path) -> bool:
    return (candidate / "configs" / "base_config.yaml").is_file() or (candidate / "pyproject.toml").is_file()


def resolve_project_root(explicit_root: str | Path | None = None) -> Path:
    """Resolve the repository root dynamically without hardcoding a drive letter.

    Precedence:
      1. ``explicit_root`` argument (if provided and non-empty)
      2. ``CAMPUS_MTMCT_ROOT`` environment variable
      3. ``PROJECT_ROOT`` environment variable
      4. Upward directory walk from ``__file__`` looking for ``configs/base_config.yaml`` or ``pyproject.toml``
      5. ``Path.cwd()`` if it contains ``configs/base_config.yaml`` or ``pyproject.toml`` (else ``Path.cwd()``)
    """
    if explicit_root is not None and str(explicit_root).strip():
        return Path(explicit_root).expanduser().resolve()

    for env_key in ("CAMPUS_MTMCT_ROOT", "PROJECT_ROOT"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            return Path(env_val).expanduser().resolve()

    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if _looks_like_repo_root(cand):
            return cand

    cwd = Path.cwd().resolve()
    if _looks_like_repo_root(cwd):
        return cwd
    return cwd


def resolve_path_token(raw_path: str | Path, project_root: str | Path | None = None) -> Path:
    """Expand ``${PROJECT_ROOT}`` / ``$PROJECT_ROOT``, relative paths, and legacy ``F:/CV_Project`` prefixes.

    When ``project_root`` (or ``CAMPUS_MTMCT_ROOT`` / ``PROJECT_ROOT``) points to another directory,
    legacy ``F:/CV_Project/...`` or ``F:\\CV_Project\\...`` strings are transparently remapped onto
    the resolved ``project_root``.
    """
    root = resolve_project_root(project_root)
    text = str(raw_path).strip()
    if not text:
        return root

    if text in ("${PROJECT_ROOT}", "$PROJECT_ROOT"):
        return root

    for token in ("${PROJECT_ROOT}", "$PROJECT_ROOT"):
        if text.startswith(token + "/") or text.startswith(token + "\\"):
            rel_part = text[len(token) :].lstrip("/\\")
            rel_parts = [p for p in PurePosixPath(rel_part.replace("\\", "/")).parts if p not in ("", ".")]
            return (root.joinpath(*rel_parts) if rel_parts else root).resolve()
        if token in text:
            text = text.replace(token, str(root))

    legacy_match = _LEGACY_ROOT_RE.match(text)
    if legacy_match:
        remainder = legacy_match.group(1) or ""
        rel_parts = [p for p in PurePosixPath(remainder.replace("\\", "/")).parts if p not in ("", ".")]
        return (root.joinpath(*rel_parts) if rel_parts else root).resolve()

    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        return (root / candidate).resolve()
    return candidate.resolve()


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA256 digest of ``file_path`` via streaming reads."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_weight_sha256(
    weights_path: str | Path,
    manifest_path: str | Path | None = None,
    expected_sha256: str | None = None,
) -> str:
    """Verify a model weight file's SHA256 against ``expected_sha256`` or ``weights/MANIFEST.json``.

    Raises:
        FileNotFoundError: If ``weights_path`` does not exist.
        RuntimeError: If no expected SHA256 can be found or the computed SHA256 mismatches.
    """
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(f"Weight file not found for SHA256 verification: {path}")

    expected: str | None = expected_sha256.strip().lower() if expected_sha256 and expected_sha256.strip() else None

    if expected is None:
        candidates: list[Path] = []
        if manifest_path is not None:
            candidates.append(Path(manifest_path))
        else:
            candidates.append(path.parent / "MANIFEST.json")
            candidates.append(resolve_project_root() / "weights" / "MANIFEST.json")

        manifest_file = next((c for c in candidates if c.is_file()), None)
        if manifest_file is None:
            tried = ", ".join(str(c) for c in candidates)
            raise RuntimeError(f"Weight manifest not found for SHA256 verification (tried: {tried})")

        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Failed to parse weight manifest {manifest_file}: {exc}") from exc

        models = manifest.get("models")
        if isinstance(models, dict):
            for entry in models.values():
                if not isinstance(entry, dict):
                    continue
                entry_filename = str(entry.get("filename") or "")
                entry_local = str(entry.get("local_path") or entry.get("path") or "")
                entry_names = {n for n in (entry_filename, Path(entry_local).name if entry_local else "") if n}
                if path.name in entry_names:
                    sha = entry.get("sha256")
                    if isinstance(sha, str) and sha.strip():
                        expected = sha.strip().lower()
                        break

        if expected is None:
            raise RuntimeError(
                f"No expected SHA256 entry found for '{path.name}' in manifest {manifest_file}"
            )

    actual = compute_file_sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual
