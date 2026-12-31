"""Generate the portable on-device review interface from frozen predictions, without GT identities."""
from pathlib import Path
from collections import defaultdict,Counter
import argparse,hashlib,base64,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'experiments/b8'
E=ROOT/'experiments/b7'
PROOFS=ROOT/'.cache/b8/proofs'
PAIRS={'plaza':(23,24),'corridor':(12,15)}
TITLE='00_B8_同人跟踪与跨镜复核.html'
def load(p):return json.loads(p.read_bytes())
def rows(name):
    with (B/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def value(v):
    if v=='':return None
    try:return float(v) if '.' in v else int(v)
    except ValueError:return v
def token():
    names=[B/'tracking_lock.json',B/'route_lock.json']+sorted((B/'candidates').glob('test_*.json'))
    return hashlib.sha256(b''.join(p.read_bytes() for p in names)).hexdigest()[:12]
def tracks(version,c):
    p=B/f'tracks/test_{c}.json' if version=='B8' else E/f'test/B7_cam_{c}.json'
    return {f"cam_{c}:T{t['local_track_id']}":t['observations'] for t in load(p)['tracklets']}

def align(current,other):
    # Retrieval convenience only. No benchmark mapping or ground-truth information.
    grouped=defaultdict(list)
    for key,obs in other.items():
        for r in obs:grouped[r['frame_idx']].append((key,r['bbox_xyxy']))
    out={}
    for key,obs in current.items():
        counter=Counter()
        for r in obs:
            l,t,x,y=r['bbox_xyxy']
            best=.48;match=None
            for alt,(a,b,c,d) in grouped[r['frame_idx']]:
                area=max(0,min(x,c)-max(l,a))*max(0,min(y,d)-max(t,b))
                iou=area/max(.001,(x-l)*(y-t)+(c-a)*(d-b)-area)
                if iou>best:best=iou;match=alt
            if match:counter[match]+=1
        if counter:
            choice,n=counter.most_common(1)[0]
            if n>=3 and n/len(obs)>=.25:out[key]=choice
    return out

def lookup(scene,version):
    obj=load(B/f'candidates/test_{scene}_{version}.json')
    people={}
    replay=load(ROOT/f'outputs/scout_{scene}_{version.lower()}/phase2_association/global_identities.json')
    anonymous=replay['tracklet_to_anon']
    for c in PAIRS[scene]:
        ts=tracks(version,c);alt=align(ts,tracks('B8' if version=='B7' else 'B7',c))
        for key,obs in ts.items():
            tid=key.split(':T')[-1]
            photos=[]
            for p in sorted((PROOFS/version).glob(f'{c}_{tid}_*.jpg')):
                frame=int(p.stem.split('_')[-1])
                assert any(r['frame_idx']==frame for r in obs)
                photos.append([frame,'data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()])
            if not photos or len(photos)>3:raise ValueError((version,key,len(photos)))
            people[key]=dict(anon=anonymous.get(key),start=obs[0]['frame_idx'],end=obs[-1]['frame_idx'],count=len(obs),other=alt.get(key),photos=photos)
    assert set(obj['top5'])<=set(people)
    return dict(cams=PAIRS[scene],tracks=people,**obj)

def build_page():
    data={k:[{a:value(v) for a,v in row.items() if a!='num_gt_ids'} for row in rows(file)] for k,file in dict(mot='mot_summary',cam='mot',
        windows='blocks',cross='retrieval',links='agreement_diagnostic').items()}
    data['token']=token()
    data['lookup']={s:{v:lookup(s,v) for v in ['B7','B8']} for s in PAIRS}
    temp=(ROOT/'scripts/b8_page.html').read_text(encoding='utf8')
    assert temp.count('__B8_JSON__')==1
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    text=temp.replace('__B8_JSON__',payload)
    for dest in [ROOT/'web/static/b8.html',ROOT.parent/TITLE]:
        dest.write_text(text,encoding='utf8')
    print('Published',token(),len(text),sum(len(d['tracks']) for g in data['lookup'].values() for d in g.values()),'tracks')
if __name__=='__main__':build_page()