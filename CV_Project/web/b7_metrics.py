"""Serve integrity-checked aggregate B7 comparisons. No frame paths, camera IDs of people or raw arrays."""
from __future__ import annotations
import csv,hashlib,io,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def fixed_results(root=ROOT):
    exp=root/'experiments/b7'
    marker=exp/'published.json'
    if not marker.is_file():return dict(available=False)
    digest=json.loads(marker.read_bytes())['digests']
    def read(name):
        data=(exp/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest[name]:raise ValueError('Changed B7 data')
        return data
    lock=json.loads(read('lock.json'))
    for sc in ('corridor','plaza'):
        name=f'configs/b7_{sc}.yaml'
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=lock['sha'][name]:
            raise ValueError('Different model settings')
    def numeric_table(filename,keys):
        data=read(filename).decode('utf-8-sig')
        records=[]
        for row in csv.DictReader(io.StringIO(data)):
            labels={k:row.pop(k) for k in keys}
            for k,v in labels.items():
                if v not in {'version':('B5','B6','B7'),'scene':('corridor','plaza','all'),'split':('test','fresh')}[k]:
                    raise ValueError('Unknown record')
            numeric={k:float(v) if v else None for k,v in row.items()}
            if any(not math.isfinite(v) for v in numeric.values() if v is not None):raise ValueError('Invalid number')
            records.append(dict(**labels,**numeric))
        return records
    data=numeric_table('summary.csv',('split','version','scene'))
    reid=numeric_table('reid.csv',('scene','version'))
    supplement=numeric_table('supplement.csv',('split','version'))
    temporal=numeric_table('time_search.csv',('split','scene','version'))
    spatial=numeric_table('plaza_ablation.csv',('split',))
    assert len(spatial)==2
    assert len(data)==15 and len(reid)==4 and len(supplement)==4 and len(temporal) in (8,16)
    return dict(available=True,rows=data,retrieval=reid,supplement=supplement,temporal=temporal,spatial=spatial,model=lock['tag'],tracker=lock['tracker'],flip=lock['flip_tta'])
