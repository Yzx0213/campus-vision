"""Expose only aggregate scores from the fixed B6 study, never analytics of a new run."""
from __future__ import annotations
import csv
import hashlib
import io
import json
from pathlib import Path
import math

PROJECT=Path(__file__).resolve().parents[1]
DIGESTS={
    'test_scenarios.csv':'566559081f4eca8d83379a90e54958de110e480549cfa9e29090bdd1f41530f9',
    'reid.csv':'dd9c19309ee88c0e9f3807c8e3b5088433889f896f3bdcb57d56e1d7dffd9dc8',
    'supplement.csv':'e241de3ecfeb04dd982c591483060afc2395b2a9f8fbb664f2f04ec033d50a9e',
    'frozen.json':'f6d5b861995f332afd4f83eb5591453e9bef34c1ec53674f44d1f490f299e68e',
}

def fixed_results(root=PROJECT):
    directory=root/'experiments/b6'
    cfg=root/'configs/b6_selected.yaml'
    if not cfg.is_file() or any(not (directory/name).is_file() for name in DIGESTS):
        return dict(available=False,rows=[],reason='本机未包含完整 B6 实验记录。')
    data={name:(directory/name).read_bytes() for name in DIGESTS}
    if any(hashlib.sha256(data[name]).hexdigest()!=digest for name,digest in DIGESTS.items()):
        raise ValueError('B6 实验表与冻结记录不一致，已停止显示该组成绩。')
    frozen=json.loads(data['frozen.json'])
    if hashlib.sha256(cfg.read_bytes()).hexdigest()!=frozen['config_sha256']:
        raise ValueError('B6 参数已改变，已停止显示原成绩。')
    def table(name):
        return csv.DictReader(io.StringIO(data[name].decode('utf-8-sig')))
    ap={(r['scene'],r['stage']):float(r['AP50_95_macro']) for r in table('supplement.csv')}
    retrieval={(r['scene'],r['version']):{
        k:float(r[k]) if r[k] else None for k in ('tracks','skipped','shared','queries','rank1','rank5','reid_map','common_id_count','common_id_rank1')
    } for r in table('reid.csv')}
    rows=[]
    for row in table('test_scenarios.csv'):
        stage,scene=row.pop('stage'),row.pop('scene')
        values={k:float(v) for k,v in row.items()}
        values['AP50_95']=ap[(scene,stage)]
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError('无效实验结果')
        rows.append(dict(scene=scene,stage=stage,reid=retrieval.get((scene,stage)),**values))
    return dict(available=True,rows=rows,detector=frozen['tag'],tracker=frozen['tracker'])
