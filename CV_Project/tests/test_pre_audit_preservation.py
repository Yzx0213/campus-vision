"""Regression test ensuring pre-audit baseline artifacts remain byte-for-byte intact."""

from __future__ import annotations

import hashlib
import unittest
from pathlib import Path

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
BACKUP_ROOT = PROJECT_ROOT / "backups" / "pre_audit_20261222"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestPreAuditArtifactPreservation(unittest.TestCase):
    def _assert_dir_matches_backup(self, rel_dir: str) -> None:
        bdir = BACKUP_ROOT / rel_dir
        rdir = PROJECT_ROOT / rel_dir
        if not bdir.is_dir():
            self.skipTest(f"Pre-audit backup missing: {bdir}")
        self.assertTrue(rdir.is_dir(), msg=f"Target dir missing: {rdir}")

        bfiles = {p.relative_to(bdir).as_posix(): p for p in sorted(bdir.rglob("*")) if p.is_file()}
        mismatches: list[str] = []
        missing: list[str] = []
        for rel, bp in bfiles.items():
            rp = rdir / rel
            if not rp.is_file():
                missing.append(rel)
            elif _sha256_file(bp) != _sha256_file(rp):
                mismatches.append(rel)

        self.assertEqual(missing, [], msg=f"{rel_dir} missing backup files: {missing}")
        self.assertEqual(mismatches, [], msg=f"{rel_dir} modified vs pre-audit backup: {mismatches}")

    def test_protected_experiments_and_review_package_intact(self) -> None:
        for rel_dir in ("experiments/metrics", "experiments/logs", "experiments/vis", "review_package"):
            self._assert_dir_matches_backup(rel_dir)

    def test_protected_outputs_intact(self) -> None:
        for rel_dir in (
            "outputs/phase1_2_demo",
            "outputs/scout_corridor_cam12_15",
            "outputs/scout_plaza_cam23_24",
        ):
            self._assert_dir_matches_backup(rel_dir)


if __name__ == "__main__":
    unittest.main()
