"""Read-only course assessment. Source sheets, panel order and assignments stay on disk."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.eval_blind_review import evaluate_blind_review
from team_tools import MAPS, METHODS, ROOT, dir_of, idfile, load, read_csv

SHEETS = {
    "first": ("Plaza_review_52_completed.csv", "5afa8a73f8e57b30d9fd80f736ced6d606805bbd1ac965bb628970c3fa5909f4"),
    "final": ("Plaza_review_52_final_reviewed.csv", "83b553c22ba083ee0c6d492dba118d92138d9bbcfe5c6494600a505e89d4266e"),
}
CONFIRMED = {10: True, 13: False, 32: True, 35: True, 41: False, 47: False}
NAMES = dict(zip(METHODS, ["外观与时间基线","几何硬门控","固定尺度几何软代价","A2 加时间插值","A2 加动态不确定性","时间插值与动态不确定性"]))
PANELS = ROOT / "experiments"
B5 = PANELS / "post_fix_baseline"


def panel_index() -> dict[str, Path]:
    # Retain the shuffled question numbers used during the independent review.
    page = (ROOT / "01_盲审入口.html").read_text("utf-8-sig")
    rows, _ = json.JSONDecoder().raw_decode(page.split("const items=", 1)[1].lstrip())
    result = {}
    for case_id, rel in rows:
        path = (ROOT / rel).resolve()
        if (path.parent not in {f.resolve().parents[1] / "panels" for f in MAPS}
                or path.name != case_id + ".png" or case_id in result):
            raise ValueError("题图索引重复或越界，已停止读取。")
        result[case_id] = path
    if len(result) != 52:
        raise ValueError("题图索引与已确认的 52 例不一致。")
    return result


def get_panel(case_id: str) -> Path:
    path = panel_index().get(case_id)
    if not path or not path.is_file():
        raise FileNotFoundError("此题图未随主包提供或已移走。")
    return path


def edge(x, y):
    a, b = sorted((x, y))
    if not a.startswith("cam_23:") or not b.startswith("cam_24:"):
        raise ValueError("候选包含非广场机位。")
    return a, b


def records(rows):
    return {edge(r["src_key"], r["dst_key"]): r for r in rows}


def maximum_pairs(pairs):
    """Maximum cardinality of a bipartite matching, regardless of appearance cost."""
    neighbors = {}
    for a, b in pairs:
        neighbors.setdefault(a, set()).add(b)
    owner = {}

    def place(a, seen):
        for b in neighbors[a]:
            if b in seen:
                continue
            seen.add(b)
            if b not in owner or place(owner[b], seen):
                owner[b] = a
                return True
        return False
    return sum(place(a, set()) for a in neighbors)


def baseline():
    data = load(B5 / "b5_metrics.json")["scenarios"]
    result = []
    for row in read_csv(B5 / "scout_revised_table.csv"):
        if row["stage"] != "b5":
            continue
        k = row["scenario"]
        info = data[k]["e2e_reid_tracker_tracklets"]
        ranks = [{"cams": [q["cam_a"], q["cam_b"]], "rank1": q["Rank-1"],
                  "shared": q["shared_eval_ids"]} for q in info.values()]
        result.append({"scenario": k, "map50": float(row["mean_det_mAP@0.5_clear_h50"]),
                       "idf1": float(row["mean_IDF1_all"]), "mota": float(row["mean_MOTA_all"]),
                       "fps": float(row["mean_processing_fps"]), "retrieval": ranks})
    return result


def evaluation(version: str = "final"):
    if version not in SHEETS:
        raise ValueError("请使用 first 或 final。")
    name, expected = SHEETS[version]
    sheet = ROOT / "course_data" / name
    if hashlib.sha256(sheet.read_bytes()).hexdigest() != expected:
        raise ValueError("人工表和已确认的版本不一致，已停止评分。请核对原始 CSV。")
    scored = evaluate_blind_review([sheet], MAPS, {m: idfile("test", m) for m in METHODS})
    if scored["status"] != "VERIFIED_COMPLETE":
        raise ValueError("人工复核未完整覆盖预测，无法给出有效分数。")
    panels = panel_index()
    ids = list(panels)
    pairs = {r["case_id"]: edge(r["cam23_key"], r["cam24_key"]) for f in MAPS for r in load(f)}
    lookup = {pair: key for key, pair in pairs.items()}
    labels = {r["case_id"]: r["judgment"] for r in read_csv(sheet)}
    if (set(pairs) != set(ids) or set(labels) != set(ids) or len(lookup) != len(ids)
            or not set(labels.values()) <= {"same_person", "diff_person"}):
        raise ValueError("题序、映射和有效判断必须完全对应。")
    positive = {key for key in labels if labels[key] == "same_person"}
    if version == "final" and any((ids[num-1] in positive) != flag for num, flag in CONFIRMED.items()):
        raise ValueError("六例复核结论不一致，已停止评分。")

    votes, audits, rejects, scores = {}, {}, {}, []
    for m in METHODS:
        raw = load(idfile("test", m))
        chosen = records(raw["links"])
        audits[m] = records(read_csv(dir_of("test", m) / "candidate_audit.csv"))
        rejects[m] = records(raw["rejected_candidates"])
        official = scored["methods"][m]
        if (official["status"] != "VERIFIED_IN_POOL" or official["out_of_pool_count"]
                or len(chosen) != len(raw["links"]) or not set(chosen) <= set(lookup)
                or set(chosen) != {p for p, r in audits[m].items() if r["assigned"] == "True"}):
            raise ValueError(f"{m} 预测与审计文件不一致，无法复核。")
        selected = votes[m] = {lookup[p] for p in chosen}
        tp = len(selected & positive)
        fp, fn = len(selected - positive), len(positive - selected)
        tn = len(ids) - tp - fp - fn
        p, r, f = tp / len(selected), tp / len(positive), 2 * tp / (2 * tp + fp + fn)
        keys = ("verified_precision", "verified_in_pool_recall", "verified_in_pool_f1")
        if [round(v, 4) for v in (p, r, f)] != [official[k] for k in keys]:
            raise ValueError("交接评分器与混淆矩阵的结果不一致。")
        scores.append(dict(method=m, name=NAMES[m], pred=len(selected),
                           tp=tp, fp=fp, fn=fn, tn=tn, p=p, r=r, f=f))

    cases = []
    for num, i in enumerate(ids, 1):
        key = pairs[i]
        related = {j for j in ids if j != i and set(key).intersection(pairs[j])}
        def numbers(group):
            return sorted(ids.index(j) + 1 for j in group)
        methods = {}
        for m in METHODS:
            rec = audits[m].get(key) or rejects[m].get(key)
            if rec is None:
                raise ValueError(f"{m} 缺少第 {num} 例的候选记录。")
            methods[m] = {"selected": i in votes[m], "sim": float(rec["cosine_sim"]),
                          "outcome": rec.get("assignment_outcome") or rec.get("reason"),
                          "geo": rec.get("geo_status") or "",
                          "cost": float(rec["final_cost"]) if rec.get("final_cost") else None,
                          "compete": numbers(related & votes[m])}
        cases.append({"num": num, "id": i, "same": i in positive, "reviewed": num in CONFIRMED,
                      "panel": f"/api/course/panels/{i}" if panels[i].is_file() else None,
                      "shared": numbers(related & positive) if i in positive else [], "methods": methods})

    frozen = load(PANELS / "geo_stage1/configs/frozen_stage1_params.json")
    return {"version": version, "sheet": name, "sha256": expected, "cases": cases,
            "same": len(positive), "different": len(ids) - len(positive), "scores": scores,
            "selected_union": len(set.union(*votes.values())), "baseline": baseline(),
            "max_pairs": maximum_pairs([pairs[i] for i in positive]),
            "max_after_gate": maximum_pairs([pairs[i] for i in positive if pairs[i] in audits["a3"]]),
            "threshold": frozen["association"]["similarity_threshold"],
            "uses_test_data": frozen["uses_test_data"]}
