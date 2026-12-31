"""Generate classroom tables from the local records. Requires no frames or network."""
from __future__ import annotations
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web.course_metrics import evaluation  # noqa: E402

REASON = {"assigned": "选中", "below_sim_threshold": "低于相似度阈值",
          "lost_competition": "一对一竞争落选", "dummy_rejected_above_boundary": "超过拒配边界",
          "hard_rejected_geometry": "几何条件未通过", "topology_infeasible": "时空拓扑不可行"}
SCENE = {"corridor": "走廊双路", "plaza": "广场双路", "3cam": "广场三路"}


def write(path, headers, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def percent(x):
    return f"{x:.2%}"


def outcome(same, chosen):
    if chosen:
        return "正确关联" if same else "误配"
    return "漏配" if same else "正确排除"


def export(dest):
    first = evaluation("first")
    final = evaluation("final")
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for edition, data in [("独立首轮", first), ("最终复核", final)]:
        a0 = data["scores"][0]
        for m in data["scores"]:
            rows.append([edition, m["method"], m["name"], data["same"], data["different"],
                         *[m[k] for k in ["pred", "tp", "fp", "fn", "tn"]],
                         *[percent(m[k]) for k in ["p", "r", "f"]],
                         *[round(100 * (m[k] - a0[k]), 4) for k in ["p", "r", "f"]]])
    write(dest / "01_六方案两版计分.csv",
          ["人工版本", "方案", "方法", "同人对", "不同人对", "选中", "TP", "FP", "FN", "TN", "精确率",
           "池内召回率", "池内F1", "较A0精确率变化_百分点", "较A0召回变化_百分点", "较A0的F1变化_百分点"], rows)
    methods = [m["method"] for m in final["scores"]]
    header = ["原题序", "匿名案例号", "首轮人工", "最终人工", "六题复核", *methods,
              "A3类别", "余弦相似度", "分配结果", "几何记录", "与已选候选共享端点_题号", "其他同人共享端点_题号"]
    cases = []
    for a, c in zip(first["cases"], final["cases"]):
        assert a["id"] == c["id"]
        b = c["methods"]["a3"]
        cases.append([c["num"], c["id"], *["同一人" if v["same"] else "不同人" for v in [a, c]],
                      "是" if c["reviewed"] else "否", *["选中" if c["methods"][m]["selected"] else "未选" for m in methods],
                      outcome(c["same"], b["selected"]), b["sim"], REASON[b["outcome"]], b["geo"],
                      "、".join(map(str, b["compete"])), "、".join(map(str, c["shared"]))])
    write(dest / "02_52例逐题核验.csv", header, cases)
    write(dest / "03_A3误配与漏配.csv", header, [r for r in cases if r[11] in {"误配", "漏配"}])
    write(dest / "04_六题人工复核.csv", header[:5] + ["判断是否改变"],
          [r[:5] + ["是" if r[2] != r[3] else "否"] for r in cases if r[4] == "是"])
    write(dest / "05_B5检测与跟踪.csv", ["来源","场景","机位","测试起帧","测试止帧",
          "单类检测mAP@0.5_clear_h50","IDF1_all","MOTA_all","原记录处理FPS","双向轨迹检索Rank-1","共享ID数"],
          [["原工程B5", SCENE[r["scenario"]], {"plaza":"23、24","corridor":"12、15","3cam":"19、23、24"}[r["scenario"]],
            *([7200,8399] if r["scenario"]=="corridor" else [8400,9599]),
            percent(r["map50"]), percent(r["idf1"]), percent(r["mota"]), r["fps"],
            percent(r["retrieval"][0]["rank1"]) if len(r["retrieval"])==1 else "不合并",
            r["retrieval"][0]["shared"] if len(r["retrieval"])==1 else "见分机位对原始记录"] for r in final["baseline"]])
    write(dest / "06_两版标注核验值.csv", ["文件名", "SHA-256", "候选对", "同人对", "不同人对", "六方案选中并集",
          "同人对一对一匹配上限", "限制在A3审计候选后的上限"],
          [[d["sheet"], d["sha256"], len(d["cases"]), d["same"], d["different"], d["selected_union"],
            d["max_pairs"], d["max_after_gate"]] for d in [first, final]])
    print(f"已导出两版六方案、52 例、错例与 B5 指标：{dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "records" / datetime.now().strftime("指标_%Y%m%d_%H%M%S"))
    export(parser.parse_args().output)
