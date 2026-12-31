"""Regenerate polished SCOUT charts, real-crop error sheets, time-window sensitivity, and Web API check."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[1]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

configure_f_drive_env(PROJECT_ROOT)

from src.analytics.metrics_analytics import analyze_run  # noqa: E402
from src.association.cross_camera import CrossCameraAssociator, export_association_results  # noqa: E402
from src.association.topology import CameraTopology, TopologyEdge  # noqa: E402
from src.data_manager.schemas import Tracklet, TrackObservation  # noqa: E402
from src.evaluation.mtmct_metrics import evaluate_cross_camera  # noqa: E402
from src.evaluation.scout_gt import load_scout_mot_gt  # noqa: E402
from src.privacy.anonymizer import AnonymousIdManager  # noqa: E402


def main() -> int:
    mot2 = PROJECT_ROOT / "Datasets" / "SCOUT" / "scout" / "annotations" / "mot_format" / "sequence_2"
    vis_dir = PROJECT_ROOT / "experiments" / "vis"
    met_dir = PROJECT_ROOT / "experiments" / "metrics"
    vis_dir.mkdir(parents=True, exist_ok=True)
    met_dir.mkdir(parents=True, exist_ok=True)

    # 1. Regenerate polished analytics charts (clean high-density trajectory legend)
    for rname in ("scout_corridor_cam12_15", "scout_plaza_cam23_24"):
        analyze_run(PROJECT_ROOT / "outputs" / rname)
        print(f"[polish] Re-exported charts for {rname}")

    # 2. Regenerate error diagnostic sheets with real pedestrian crops
    configs = [
        ("corridor", "scout_corridor_cam12_15", ["cam_12", "cam_15"], 7200, 8399, 0.65, "SCOUT Seq2 Corridor (Baseline A2, thr=0.65)"),
        ("plaza", "scout_plaza_cam23_24", ["cam_23", "cam_24"], 8400, 9599, 0.75, "SCOUT Seq2 Plaza (Baseline A2, thr=0.75)"),
    ]
    for key, rname, cams, sf, ef, thr, title in configs:
        rdir = PROJECT_ROOT / "outputs" / rname
        p1 = rdir / "phase1_tracking"
        p2 = rdir / "phase2_association"
        gt_map = {}
        for c in cams:
            st = json.loads((p1 / f"tracks_{c}.json").read_text(encoding="utf-8"))["stats"]
            gt_map[c] = load_scout_mot_gt(mot2 / f"{c}.txt", sf, ef, source_frame_ids=st.get("source_frame_ids") or None)

        m = evaluate_cross_camera(
            rdir,
            gt_map,
            sim_thresh=thr,
            error_sheet_out=vis_dir / f"error_cases_{key}.png",
            scenario_title=title,
        )
        print(
            f"[error-sheet] {key}: TP={m['TP']} FP={m['FP']} FN={m['FN']} "
            f"P={m['link_precision']:.4f} R={m['link_recall']:.4f} F1={m['link_f1']:.4f} G_IDF1={m['global_IDF1']:.4f}"
        )

        # 3. Corridor time-window sensitivity (t_max_sec: 10..35s)
        if key == "corridor":
            npz = np.load(p2 / "tracklet_embeddings.npz", allow_pickle=False)
            emb_map = {str(k): npz["embeddings"][i] for i, k in enumerate(npz["tracklet_keys"].tolist())}
            trks: list[Tracklet] = []
            for c in cams:
                data = json.loads((p1 / f"tracks_{c}.json").read_text(encoding="utf-8"))
                for t in data["tracklets"]:
                    obs = [
                        TrackObservation(
                            int(o["frame_idx"]),
                            float(o["timestamp_sec"]),
                            tuple(float(v) for v in o["bbox_xyxy"]),
                            float(o["conf"]),
                        )
                        for o in t["observations"]
                    ]
                    tk = t["tracklet_key"]
                    cp = p2 / "crops" / f"{c}_T{t['local_track_id']}.png"
                    trks.append(
                        Tracklet(
                            c,
                            int(t["local_track_id"]),
                            obs,
                            embedding=emb_map.get(tk),
                            best_crop_path=str(cp) if cp.is_file() else None,
                        )
                    )
            tw_res = {}
            for tmax in (10.0, 15.0, 20.0, 25.0, 35.0):
                topo = CameraTopology(
                    [TopologyEdge("cam_12", "cam_15", overlap=False, t_min_sec=-2.0, t_max_sec=tmax, bidirectional=True)],
                    use_topology=True,
                )
                res = CrossCameraAssociator(topo, similarity_threshold=0.65, use_hungarian=True).associate(
                    trks, AnonymousIdManager("Anon-")
                )
                with tempfile.TemporaryDirectory(dir=str(PROJECT_ROOT / ".cache" / "tmp")) as td:
                    tp = Path(td)
                    (tp / "phase1_tracking").mkdir()
                    (tp / "phase2_association").mkdir()
                    for c in cams:
                        shutil.copy2(p1 / f"tracks_{c}.json", tp / "phase1_tracking" / f"tracks_{c}.json")
                    export_association_results(res, trks, tp / "phase2_association")
                    em = evaluate_cross_camera(tp, gt_map, sim_thresh=0.65)
                tw_res[str(int(tmax))] = {
                    k: em[k]
                    for k in ("pred_links", "TP", "FP", "FN", "link_precision", "link_recall", "link_f1", "global_IDF1")
                }
            tw_path = met_dir / "scout_corridor_tw_sensitivity.json"
            tw_path.write_text(json.dumps(tw_res, indent=2), encoding="utf-8")
            print(f"[tw-sensitivity] Saved {tw_path}:")
            for k, v in tw_res.items():
                print(f"  t_max={k:>2}s -> links={v['pred_links']} TP={v['TP']} FP={v['FP']} FN={v['FN']} P={v['link_precision']:.4f} R={v['link_recall']:.4f} F1={v['link_f1']:.4f} G_IDF1={v['global_IDF1']:.4f}")

    # 4. Also save real-crop IoU sensitivity quick check on frame samples (0.3 vs 0.5)
    from fastapi.testclient import TestClient
    from web.app import app

    client = TestClient(app)
    runs = [r["run_id"] for r in client.get("/api/runs").json()["runs"]]
    print(f"[web] Available runs: {runs}")
    assert "scout_corridor_cam12_15" in runs
    assert "scout_plaza_cam23_24" in runs
    assert "phase1_2_demo" in runs

    for rid, cid in [("scout_corridor_cam12_15", "cam_12"), ("scout_plaza_cam23_24", "cam_23")]:
        rj = client.get(f"/api/runs/{rid}")
        rf = client.get(f"/api/runs/{rid}/cameras/{cid}/frame/100?mode=global")
        print(f"[web] {rid}: detail={rj.status_code}, frame({cid},100)={rf.status_code} ({len(rf.content)}B)")
        assert rj.status_code == 200 and rf.status_code == 200 and len(rf.content) > 10000

    disks = {"project": round(shutil.disk_usage(PROJECT_ROOT).free / 1e9, 2)}
    print(f"[disk] Free GB: {disks}")
    print("POST_EVAL_ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
