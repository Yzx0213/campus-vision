"""Validate human review decisions and export separate, human-confirmed anonymous trajectories.
No automatic positives are carried over. Preserve all original predictions and reported scores.
"""
from b8_display import B,ROOT,PAIRS,load,token,tracks
import argparse,csv,json,hashlib
from pathlib import Path
HEADER=['run_token','scene','tracker','camera_a_track','camera_b_track','decision']

def read_sheet(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if r.fieldnames!=HEADER:raise ValueError('Unexpected CSV header')
        return list(r)

def decisions(rows,run_token,allowed):
    result={};taken=set()
    for row in rows:
        if set(row)!=set(HEADER) or row['run_token']!=run_token:raise ValueError('Review belongs to another run')
        scene,v,a,b,choice=(row[k] for k in HEADER[1:])
        pair=(scene,v,a,b)
        if pair not in allowed or choice not in ('same','different','unsure'):raise ValueError('Unknown candidate or decision')
        if pair in result:raise ValueError('Duplicate decision')
        if choice=='same':
            members={(scene,v,a),(scene,v,b)}
            if members&taken:raise ValueError('Conflicting same-person links. Resolve manually before export.')
            taken.update(members)
        result[pair]=choice
    return result

def eligible():
    choices=set()
    for scene,(cam1,cam2) in PAIRS.items():
        for version in ('B7','B8'):
            r=load(B/f'candidates/test_{scene}_{version}.json')
            for k,opts in r['top5'].items():
                for o in opts:
                    a,b=(k,o['key']) if k.startswith(f'cam_{cam1}:') else (o['key'],k)
                    if not (a.startswith(f'cam_{cam1}:') and b.startswith(f'cam_{cam2}:')):raise ValueError('Camera order')
                    choices.add((scene,version,a,b))
    return choices

def export(sheet,out):
    verdicts=decisions(read_sheet(sheet),token(),eligible())
    if not verdicts:raise ValueError('No human decisions')
    archive={};sources={}
    for (scene,v,a,b),label in sorted(verdicts.items()):
        if label!='same':continue
        key=scene+'_'+v
        if key not in sources:
            sources[key]={k:o for c in PAIRS[scene] for k,o in tracks(v,c).items()}
        counter=len(archive.setdefault(key,[]))+1
        group=dict(anonymous_id=f'{key}-R{counter:03}',scene=scene,tracker=v,review='same',observations=[])
        for k in (a,b):
            for o in sources[key][k]:
                l,t,r,bottom=o['bbox_xyxy']
                group['observations'].append(dict(track=k,frame=o['source_frame'],relative_sec=round(o['frame_idx']/10,1),
                    foot_xy=[round((l+r)*.5,2),round(bottom,2)],interpolated=bool(o.get('interpolated'))))
        group['observations'].sort(key=lambda o:o['frame'])
        archive[key].append(group)
    summary=dict(run_token=token(),input_sha256=hashlib.sha256(Path(sheet).read_bytes()).hexdigest(),
        counts={v:sum(x==v for x in verdicts.values()) for v in ['same','different','unsure']},
        scope='Manual decisions only, independent tracks per scene and tracker. Coordinates remain in the source camera plane.',
        confirmed=archive)
    out=Path(out)
    if out.suffix.lower()!='.json':raise ValueError('Choose a new JSON file')
    out.parent.mkdir(exist_ok=True,parents=True)
    with out.open('x',encoding='utf8') as f:json.dump(summary,f,ensure_ascii=False,indent=2,allow_nan=False)
    print('Manual output',out,summary['counts'])
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sheet',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    export(a.sheet,a.out)