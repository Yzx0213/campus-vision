"""按原合成脚本的位置和时间表复核跟踪结果。只读，不运行模型或访问 SCOUT。"""
import argparse
import ast
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_bytes())


def events():
    # 从指定语句读取合成坐标和缩放常量，不执行原脚本。
    script = ROOT / 'scripts' / 'generate_demo_clips.py'
    tree = ast.parse(script.read_text(encoding='utf-8-sig'))
    event_dict, = (n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'events' for t in n.targets))
    by_camera = {}
    for cam, seq in zip(event_dict.keys, event_dict.values):
        items = []
        for obj in seq.elts:
            data = {ast.literal_eval(k): v for k, v in zip(obj.keys, obj.values)}
            crop = data.pop('crop')
            scale = 1.0
            if isinstance(crop, ast.Call):
                scale, = (ast.literal_eval(k.value) for k in crop.keywords if k.arg == 'scale')
            items.append(dict({k: ast.literal_eval(v) for k, v in data.items()},
                              height=round(250 * scale)))
        by_camera[ast.literal_eval(cam)] = items
    return by_camera


def center(ev, f):
    t = (f - ev['start_f']) / max(1, ev['end_f'] - ev['start_f'])
    x = ev['x0'] + t * (ev['x1'] - ev['x0'])
    y = ev['y_foot'] + 3 * math.sin(t * 8 * math.pi) - ev['height'] / 2
    return x, y


def check(run):
    gt = load(ROOT / 'data' / 'synthetic_demo' / 'ground_truth.json')
    folder = Path(run)
    expected, seen, ids = set(), set(), {}
    print(run, 'fps', gt['fps'])
    for cam, seq in events().items():
        intervals = [(e['gt_id'],e['start_f'],e['end_f']) for e in seq]
        assert intervals == [(e['gt_id'],e['start_frame'],e['end_frame']) for e in gt['cameras'][cam]]
        for i, start, end in intervals:
            expected.update((cam, i, f) for f in range(start, end+1))
        tracks = load(folder / 'phase1_tracking' / ('tracks_' + cam + '.json'))['tracklets']
        for tr in tracks:
            key = tr['tracklet_key']
            hits = set()
            for obs in tr['observations']:
                f = obs['frame_idx']
                l,t,r,b = obs['bbox_xyxy']
                inside = []
                for ev in seq:
                    if ev['start_f'] <= f <= ev['end_f']:
                        x,y = center(ev,f)
                        if l <= x <= r and t <= y <= b:
                            inside.append(ev['gt_id'])
                # 此合成片段中，每个跟踪框都应且仅应含一个素材中心。
                assert len(inside) == 1, (key, f, inside)
                i = inside[0]
                assert (cam,i,f) not in seen, ('duplicate',cam,i,f)
                seen.add((cam,i,f))
                hits.add(i)
            assert len(hits) == 1, ('inconsistent track',key,hits)
            ids[key] = next(iter(hits))
        for i, start, end in intervals:
            missing = [f for f in range(start,end+1) if (cam,i,f) not in seen]
            print(cam, 'event',i, 'expected',end-start+1, 'observed',end-start+1-len(missing),
                  'missing frames',missing)
    assert len(ids) == 6 and len(set(ids.values())) == 4
    result = load(folder / 'phase2_association' / 'global_identities.json')
    assert set(ids) == set(result['tracklet_to_anon'])
    for k1,i in ids.items():
        for k2,j in ids.items():
            assert (i == j) == (result['tracklet_to_anon'][k1] == result['tracklet_to_anon'][k2])
    confirmed = []
    for link in result['links']:
        a,b = link['src_key'],link['dst_key']
        assert ids[a] == ids[b]
        confirmed.append((ids[a], a.split(':')[0], b.split(':')[0]))
    assert sorted(confirmed) == sorted((e['gt_id'],e['src_cam'],e['dst_cam']) for e in gt['expected_links'])
    assert seen <= expected
    print('PASS observations',len(seen),'expected',len(expected),'absent',len(expected-seen),
          'tracks',len(ids),'identities',len(set(ids.values())),'verified links',len(confirmed))


def check_stats(folder):
    gt = load(ROOT / "data/synthetic_demo/ground_truth.json")
    analytic = load(folder / 'analytics/analytics_summary.json')
    assert set(analytic['cameras']) == set(gt['cameras'])
    for cam in gt['cameras']:
        times = analytic['occupancy_timeseries']['cameras'][cam]
        observed = [0] * gt['num_frames']
        for track in load(folder / 'phase1_tracking' / ('tracks_' + cam + '.json'))['tracklets']:
            for item in track['observations']:
                observed[item['frame_idx']] += 1
        assert times == observed, ('inconsistent occupancy', cam)
    print('PASS occupancy in both views. This is a synthetic center check, not mAP.')


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请使用常规 Python 运行，勿使用 -O。")
    parser = argparse.ArgumentParser(description="核对完整的双路合成演示输出，按合成物的时段及中心检查轨迹。")
    parser.add_argument("run", type=Path, nargs="?", default=ROOT / 'outputs/phase1_2_demo')
    args = parser.parse_args()
    check(args.run)
    check_stats(args.run)
