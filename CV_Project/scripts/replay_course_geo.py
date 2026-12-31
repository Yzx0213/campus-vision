"""Recompute six association methods on the two frozen SCOUT windows. No fitting or raw frames."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_blind_review import evaluate_blind_review  # noqa: E402
from team_tools import MAPS, METHODS, dir_of, idfile, load  # noqa: E402
from web.course_metrics import SHEETS  # noqa: E402

# Use the baseline file list. Do not copy locally added frames, images, jobs or model weights.
INPUTS = ("configs/", "Datasets/SCOUT/scout/", "outputs/scout_plaza_b5/",
          "experiments/geo_stage0/", "experiments/revised_metrics/",
          "experiments/geo_stage1/configs/", "experiments/geo_stage1/blind_review_supplement/")


def stage_inputs(temp):
    for record in load(ROOT / "TEAM_MANIFEST.json")["files"]:
        name = record["path"]
        if not name.startswith(INPUTS) or Path(name).suffix.lower() not in {
            ".csv", ".txt", ".json", ".yaml", ".npz", ".npy", ".yml", ".sha256"
        }:
            continue
        source, target = ROOT / name, temp / name
        if not source.resolve().is_relative_to(ROOT) or not target.resolve().is_relative_to(temp):
            raise ValueError("清单路径超出项目范围")
        if hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"复现实验所需文件有变化，请核对 {name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        content = list(csv.DictReader(file))
    result = {(row["src_key"], row["dst_key"]): row for row in content}
    if len(content) != len(result):
        raise ValueError("候选出现重复")
    return result


def links(data):
    return {tuple(sorted((r["src_key"], r["dst_key"]))) for r in data["links"]}


def compare(old, new, expected):
    a = rows(old / "candidate_audit.csv")
    b = rows(new / "candidate_audit.csv")
    if a.keys() != b.keys() or len(a) != expected:
        raise ValueError("候选集合有差异")
    left, right = [load(d / "phase2_association/global_identities.json") for d in (old, new)]
    delta = max(abs(float(a[k]["final_cost"] or 0) - float(b[k]["final_cost"] or 0)) for k in a)
    result = dict(candidates=len(a), sameIds=left["tracklet_to_anon"] == right["tracklet_to_anon"],
                  links=len(links(left)), linkSymmetricDiff=len(links(left) ^ links(right)),
                  assignmentDifference=sum(a[k]["assignment_outcome"] != b[k]["assignment_outcome"] for k in a),
                  maxAbsCostDelta=delta, identicalCandidateRecords=(a == b))
    print(old.parent.parent.name, old.name, result)
    if (not result["sameIds"] or result["linkSymmetricDiff"] or
            result["assignmentDifference"] or not delta < 1e-5):
        raise ValueError("分配、代价或分组不一致")
    return result


def evaluate(temp):
    stage_inputs(temp)
    env = dict(os.environ, CAMPUS_MTMCT_ROOT=str(temp), PROJECT_ROOT=str(temp),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    output = temp / "experiments/geo_stage1"
    for step in ("run-val", "run-test", "check-blind-gap"):
        proc = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_geo_stage1.py"),
                               "--step", step, "--out-subdir", "qa_post"],
                              cwd=temp, env=env, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=300)
        if proc.returncode:
            raise RuntimeError(f"{step} 失败\n{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}")
    comparisons = {f"{split}/{method}": compare(dir_of(split, method),
                   output / "runs" / split / "qa_post" / method, count)
                   for split, count in (("val", 36), ("test", 43)) for method in METHODS}
    coverage = load(output / "blind_review_supplement/coverage_audit_qa_post.json")
    if coverage["brand_new_missing_count"] != 0:
        raise ValueError("存在未经评审的预测")
    name, sha = SHEETS["final"]
    sheet = ROOT / "course_data" / name
    if hashlib.sha256(sheet.read_bytes()).hexdigest() != sha:
        raise ValueError("复核 CSV 有变更")
    expected = evaluate_blind_review([sheet], MAPS, {m: idfile("test", m) for m in METHODS})
    actual = evaluate_blind_review([sheet], [temp / p.relative_to(ROOT) for p in MAPS],
        {m: output / "runs/test/qa_post" / m / "phase2_association/global_identities.json" for m in METHODS})
    if (actual["status"] != "VERIFIED_COMPLETE" or actual["methods"] != expected["methods"]
            or actual["pool_summary"] != expected["pool_summary"]):
        raise ValueError("重新分配的六方案评分与原记录存在差异")
    return dict(source="cached SCOUT tracklets + appearance embeddings, frozen params. No raw images or new fit.",
                splits=comparisons, coverage={k: coverage[k] for k in (
                    "stage0_pool_size", "existing_supplement_pool_size",
                    "union_test_predicted_edges_count", "brand_new_missing_count")},
                labeledCases=actual["pool_summary"], equalToFinal=True,
                scores={m: {k: rec[k] for k in ("pred_count","same_person_count","diff_person_count",
                        "verified_precision","verified_in_pool_recall","verified_in_pool_f1")}
                        for m, rec in actual["methods"].items()})


def main():
    parser = argparse.ArgumentParser(description="复现已冻结的两窗口和六方案，结果另存，不覆盖原始实验。")
    parser.add_argument("--output", type=Path, default=ROOT / "records" /
                        datetime.now().strftime("广场复现_%Y%m%d_%H%M%S_%f.json"))
    args = parser.parse_args()
    cache = ROOT / ".cache" / "tmp"
    if not cache.resolve().is_relative_to(ROOT):
        raise ValueError("临时目录超出项目范围")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache, prefix="replay_") as tmp:
        data = evaluate(Path(tmp).resolve())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"已核对 12 组共 474 条候选记录及 52 例复核计分。记录见 {args.output}")


if __name__ == "__main__":
    main()
