"""Unit tests for the standalone read-only blind review evaluator."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

from src.utils.env_setup import configure_f_drive_env

PROJECT_ROOT = configure_f_drive_env()
CACHE_TMP_DIR = PROJECT_ROOT / ".cache" / "tmp"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import eval_blind_review as ebr


def _write_fixture(
    tmp: Path,
    sheet_rows: list[tuple[str, str]],
    pred_edges_m1: list[tuple[str, str]],
    pred_edges_m2: list[tuple[str, str]] | None = None,
) -> tuple[Path, Path, dict[str, Path]]:
    mapping = [
        {"case_id": "CASE_001", "cam23_key": "cam_23:T1", "cam24_key": "cam_24:T1"},
        {"case_id": "CASE_002", "cam23_key": "cam_23:T2", "cam24_key": "cam_24:T2"},
        {"case_id": "CASE_003", "cam23_key": "cam_23:T3", "cam24_key": "cam_24:T3"},
        {"case_id": "CASE_004", "cam23_key": "cam_23:T4", "cam24_key": "cam_24:T4"},
    ]
    map_p = tmp / "mapping.json"
    map_p.write_text(json.dumps(mapping), encoding="utf-8")

    sheet_p = tmp / "sheet.csv"
    with sheet_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "judgment", "confidence", "notes"])
        for cid, j in sheet_rows:
            w.writerow([cid, j, "", ""])

    m1_p = tmp / "m1.json"
    m1_p.write_text(json.dumps({"links": [{"src_key": a, "dst_key": b} for a, b in pred_edges_m1]}), encoding="utf-8")
    runs = {"m1": m1_p}
    if pred_edges_m2 is not None:
        m2_p = tmp / "m2.json"
        m2_p.write_text(json.dumps({"links": [{"src_key": a, "dst_key": b} for a, b in pred_edges_m2]}), encoding="utf-8")
        runs["m2"] = m2_p
    return sheet_p, map_p, runs


class TestBlindReviewEvaluator(unittest.TestCase):
    def test_blank_sheet_suppresses_metrics_and_never_modifies_csv(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as td:
            sheet_p, map_p, runs = _write_fixture(
                Path(td),
                [("CASE_001", ""), ("CASE_002", ""), ("CASE_003", ""), ("CASE_004", "")],
                [("cam_23:T1", "cam_24:T1"), ("cam_23:T2", "cam_24:T2")],
            )
            before = sheet_p.read_bytes()
            rep = ebr.evaluate_blind_review([sheet_p], [map_p], runs)
            after = sheet_p.read_bytes()
            self.assertEqual(before, after)
            self.assertEqual(rep["status"], "PENDING_HUMAN_REVIEW")
            self.assertEqual(rep["pool_summary"]["blank_pending_count"], 4)
            self.assertIsNone(rep["methods"]["m1"]["verified_precision"])
            self.assertIsNone(rep["methods"]["m1"]["verified_in_pool_recall"])
            self.assertIsNone(rep["methods"]["m1"]["verified_in_pool_f1"])

    def test_complete_labels_and_incomplete_coverage_handling(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as td:
            # Pool has 2 same_person (CASE_001, CASE_003), 1 diff_person (CASE_002), 1 uncertain (CASE_004)
            sheet_p, map_p, runs = _write_fixture(
                Path(td),
                [
                    ("CASE_001", "same_person"),
                    ("CASE_002", "diff_person"),
                    ("CASE_003", "same_person"),
                    ("CASE_004", "uncertain"),
                ],
                [("cam_23:T1", "cam_24:T1"), ("cam_23:T2", "cam_24:T2"), ("cam_23:T4", "cam_24:T4")],
                [("cam_23:T1", "cam_24:T1"), ("cam_23:T99", "cam_24:T99")],
            )
            rep = ebr.evaluate_blind_review([sheet_p], [map_p], runs)
            # m1: 100% covered -> decisive=(1 TP, 1 FP), uncertain=1, pool_pos=2 -> P=0.5, R=0.5, F1=0.5
            m1 = rep["methods"]["m1"]
            self.assertEqual(m1["status"], "VERIFIED_IN_POOL")
            self.assertEqual(m1["uncertain_pred_count"], 1)
            self.assertAlmostEqual(m1["verified_precision"], 0.5, places=4)
            self.assertAlmostEqual(m1["verified_in_pool_recall"], 0.5, places=4)
            self.assertAlmostEqual(m1["verified_in_pool_f1"], 0.5, places=4)

            # m2: out-of-pool edge T99 -> INCOMPLETE_COVERAGE, metrics suppressed!
            m2 = rep["methods"]["m2"]
            self.assertEqual(m2["status"], "INCOMPLETE_COVERAGE")
            self.assertAlmostEqual(m2["in_pool_coverage"], 0.5, places=4)
            self.assertIsNone(m2["verified_precision"])
            self.assertIsNone(m2["verified_in_pool_recall"])
            self.assertEqual(rep["status"], "INCOMPLETE_COVERAGE")

    def test_validation_rejects_duplicate_unknown_and_invalid_labels(self) -> None:
        with tempfile.TemporaryDirectory(dir=str(CACHE_TMP_DIR)) as td:
            d1 = Path(td) / "d1"; d1.mkdir()
            s1, m1, r1 = _write_fixture(d1, [("CASE_001", "same_person"), ("CASE_001", "diff_person")], [])
            with self.assertRaises(ValueError):
                ebr.evaluate_blind_review([s1], [m1], r1)

            d2 = Path(td) / "d2"; d2.mkdir()
            s2, m2, r2 = _write_fixture(d2, [("CASE_999", "same_person")], [])
            with self.assertRaises(ValueError):
                ebr.evaluate_blind_review([s2], [m2], r2)

            d3 = Path(td) / "d3"; d3.mkdir()
            s3, m3, r3 = _write_fixture(d3, [("CASE_001", "maybe_same")], [])
            with self.assertRaises(ValueError):
                ebr.evaluate_blind_review([s3], [m3], r3)


if __name__ == "__main__":
    unittest.main()
