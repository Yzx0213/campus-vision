"""Standalone read-only evaluator for blind human cross-camera review CSV sheets.

Enforces strict data integrity:
- Never modifies any input CSV sheet or mapping JSON.
- Rejects duplicate case_id, unknown case_id, and invalid judgment labels.
- Refuses to output misleading Precision/Recall/F1 when any review row is blank
  or when a method's predicted edges are not fully covered by the review pool.
- Separates ``uncertain`` counts explicitly and labels recall strictly as
  ``verified_in_pool_recall`` (candidate-pool recall, never global recall).
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

VALID_JUDGMENTS: frozenset[str] = frozenset({"same_person", "diff_person", "uncertain"})


def _norm_pair(a: str, b: str) -> tuple[str, str]:
    if a.startswith("cam_24:") and b.startswith("cam_23:"):
        return (b, a)
    if a.startswith("cam_23:") and b.startswith("cam_24:"):
        return (a, b)
    return (a, b) if a <= b else (b, a)


def _load_mappings(mapping_paths: list[Path]) -> tuple[dict[str, tuple[str, str]], dict[tuple[str, str], str]]:
    case_to_pair: dict[str, tuple[str, str]] = {}
    pair_to_case: dict[tuple[str, str], str] = {}
    for mp in mapping_paths:
        rows = json.loads(mp.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"Mapping JSON must be a list of case entries: {mp}")
        for entry in rows:
            cid = str(entry.get("case_id", "")).strip()
            if not cid:
                raise ValueError(f"Empty case_id in mapping file {mp}")
            if cid in case_to_pair:
                raise ValueError(f"Duplicate case_id '{cid}' across mapping files")
            k23 = str(entry["cam23_key"])
            k24 = str(entry["cam24_key"])
            pair = _norm_pair(k23, k24)
            if pair in pair_to_case:
                raise ValueError(
                    f"Duplicate tracklet pair {pair} mapped to both '{pair_to_case[pair]}' and '{cid}'"
                )
            case_to_pair[cid] = pair
            pair_to_case[pair] = cid
    return case_to_pair, pair_to_case


def _load_and_validate_sheets(
    sheet_paths: list[Path],
    case_to_pair: dict[str, tuple[str, str]],
) -> dict[str, str]:
    """Return ``case_id -> judgment`` ('' for blank pending rows). Never writes input files."""
    judgments: dict[str, str] = {}
    for sp in sheet_paths:
        with sp.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or "case_id" not in reader.fieldnames or "judgment" not in reader.fieldnames:
                raise ValueError(f"Sheet CSV missing required columns (case_id, judgment): {sp}")
            for row_idx, row in enumerate(reader, start=2):
                cid = str(row.get("case_id") or "").strip()
                if not cid:
                    raise ValueError(f"Empty case_id at {sp}:{row_idx}")
                if cid not in case_to_pair:
                    raise ValueError(f"Unknown case_id '{cid}' at {sp}:{row_idx}")
                if cid in judgments:
                    raise ValueError(f"Duplicate case_id '{cid}' detected at {sp}:{row_idx}")
                raw_j = str(row.get("judgment") or "").strip()
                if raw_j and raw_j not in VALID_JUDGMENTS:
                    raise ValueError(
                        f"Invalid judgment '{raw_j}' for '{cid}' at {sp}:{row_idx}; "
                        f"expected one of {sorted(VALID_JUDGMENTS)} or blank"
                    )
                judgments[cid] = raw_j
    return judgments


def _load_run_edges(gid_path: Path) -> set[tuple[str, str]]:
    data = json.loads(gid_path.read_text(encoding="utf-8"))
    edges: set[tuple[str, str]] = set()
    for lnk in data.get("links") or []:
        edges.add(_norm_pair(str(lnk["src_key"]), str(lnk["dst_key"])))
    return edges


def evaluate_blind_review(
    sheet_paths: list[Path],
    mapping_paths: list[Path],
    runs: dict[str, Path],
) -> dict[str, Any]:
    case_to_pair, pair_to_case = _load_mappings(mapping_paths)
    judgments = _load_and_validate_sheets(sheet_paths, case_to_pair)

    total_pool = len(case_to_pair)
    missing_from_sheets = sorted(set(case_to_pair.keys()) - set(judgments.keys()))
    n_blank_in_sheets = sum(1 for v in judgments.values() if v == "")
    n_blank_total = n_blank_in_sheets + len(missing_from_sheets)
    n_same = sum(1 for v in judgments.values() if v == "same_person")
    n_diff = sum(1 for v in judgments.values() if v == "diff_person")
    n_unc = sum(1 for v in judgments.values() if v == "uncertain")
    n_labeled = n_same + n_diff + n_unc
    pool_fully_labeled = (n_blank_total == 0) and (total_pool > 0)

    # All confirmed same_person pairs inside the verified candidate pool
    verified_pos_pool = {
        case_to_pair[cid] for cid, val in judgments.items() if val == "same_person"
    }

    methods_out: dict[str, Any] = {}
    overall_status = "PENDING_HUMAN_REVIEW" if not pool_fully_labeled else "VERIFIED_COMPLETE"

    for name, gid_path in runs.items():
        pred_edges = _load_run_edges(gid_path)
        in_pool = [p for p in pred_edges if p in pair_to_case]
        out_of_pool = [p for p in pred_edges if p not in pair_to_case]
        pred_count = len(pred_edges)
        in_pool_count = len(in_pool)
        coverage = (float(in_pool_count) / float(pred_count)) if pred_count > 0 else 1.0

        pred_same = 0
        pred_diff = 0
        pred_unc = 0
        pred_pending = 0
        for p in in_pool:
            cid = pair_to_case[p]
            val = judgments.get(cid, "")
            if val == "same_person":
                pred_same += 1
            elif val == "diff_person":
                pred_diff += 1
            elif val == "uncertain":
                pred_unc += 1
            else:
                pred_pending += 1

        if not pool_fully_labeled:
            m_status = "PENDING_HUMAN_REVIEW"
            prec = None
            rec = None
            f1 = None
        elif len(out_of_pool) > 0:
            m_status = "INCOMPLETE_COVERAGE"
            prec = None
            rec = None
            f1 = None
            overall_status = "INCOMPLETE_COVERAGE"
        else:
            m_status = "VERIFIED_IN_POOL"
            decisive_pred = pred_same + pred_diff
            prec = (float(pred_same) / float(decisive_pred)) if decisive_pred > 0 else None
            rec = (float(pred_same) / float(len(verified_pos_pool))) if len(verified_pos_pool) > 0 else None
            if prec is not None and rec is not None and (prec + rec) > 0.0:
                f1 = 2.0 * prec * rec / (prec + rec)
            else:
                f1 = 0.0 if (prec is not None and rec is not None) else None

        methods_out[name] = {
            "status": m_status,
            "pred_count": pred_count,
            "in_pool_count": in_pool_count,
            "out_of_pool_count": len(out_of_pool),
            "in_pool_coverage": round(coverage, 4),
            "labeled_pred_count": pred_same + pred_diff + pred_unc,
            "decisive_pred_count": pred_same + pred_diff,
            "same_person_count": pred_same if pool_fully_labeled else None,
            "diff_person_count": pred_diff if pool_fully_labeled else None,
            "uncertain_pred_count": pred_unc,
            "pending_pred_count": pred_pending,
            "verified_precision": round(prec, 4) if prec is not None else None,
            "verified_in_pool_recall": round(rec, 4) if rec is not None else None,
            "verified_in_pool_f1": round(f1, 4) if f1 is not None else None,
            "recall_scope_note": (
                "Recall is strictly candidate-pool recall over verified same_person cases in the review pool, "
                "NOT global all-pedestrian recall."
            ),
            "out_of_pool_edges": [f"{a}<->{b}" for a, b in sorted(out_of_pool)],
        }

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": overall_status,
        "read_only_inputs_verified": True,
        "sheets": [str(p) for p in sheet_paths],
        "mappings": [str(p) for p in mapping_paths],
        "pool_summary": {
            "total_cases": total_pool,
            "sheet_rows_present": len(judgments),
            "missing_case_ids_count": len(missing_from_sheets),
            "labeled_count": n_labeled,
            "blank_pending_count": n_blank_total,
            "same_person_count": n_same if pool_fully_labeled else None,
            "diff_person_count": n_diff if pool_fully_labeled else None,
            "uncertain_count": n_unc,
            "pool_fully_labeled": pool_fully_labeled,
        },
        "methods": methods_out,
        "note": (
            "Metrics are suppressed (null) whenever any pool case is blank/pending or any predicted edge falls "
            "outside the review pool. Never treat SCOUT sequence_2 GT or geometry distances as human labels."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only blind human review evaluator")
    parser.add_argument("--sheets", nargs="+", required=True, help="One or more blind review CSV files")
    parser.add_argument("--mappings", nargs="+", required=True, help="Matching private mapping JSON files")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Method specs as name=path/to/global_identities.json",
    )
    parser.add_argument("--out", required=True, help="Output JSON summary path")
    args = parser.parse_args()

    run_map: dict[str, Path] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise ValueError(f"Expected --runs item as name=path, got '{spec}'")
        name, path_s = spec.split("=", 1)
        run_map[name.strip()] = Path(path_s.strip())

    report = evaluate_blind_review(
        sheet_paths=[Path(p) for p in args.sheets],
        mapping_paths=[Path(p) for p in args.mappings],
        runs=run_map,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[eval_blind_review] status={report['status']} | total={report['pool_summary']['total_cases']} "
        f"| labeled={report['pool_summary']['labeled_count']} | pending={report['pool_summary']['blank_pending_count']} "
        f"-> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
