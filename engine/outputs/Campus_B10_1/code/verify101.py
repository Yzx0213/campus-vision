"""Offline result checker. Python standard library only. Does not access video or annotations."""
from pathlib import Path
import csv,json,hashlib,sys,math
from collections import defaultdict
D=Path(__file__).resolve().parents[1];R=D/'results'
def load(p):return json.loads(p.read_bytes())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def eq(a,b,tol=1.e-6):
    if not math.isclose(float(a),float(b),abs_tol=tol,rel_tol=tol):raise ValueError((a,b))
def subset(rows,**keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
def audit(split):
    directory=R/split
    data=csvrows(directory/'summary.csv')
    bypart=csvrows(directory/'by_period.csv')
    paired=csvrows(directory/'paired.csv');cover=csvrows(directory/'coverage.csv')
    bykey={(r['scene'],r['cutoff'],r['method']):r for r in data}
    assert len(bykey)==len(data)
    groups=load(D/'design/split.json')['holdout']['pairs']
    test=split=='new';scene_names=list(groups) if test else ['plaza','corridor']
    stages=dict(dev=2,valid=1,supp=1,history=10,new=4)
    details=defaultdict(list)
    for r in bypart:
        for g in (r['scene'],'overall'):details[g,r['cutoff'],r['method']].append(r)
        if test:details['known' if r['scene'] in ['plaza','corridor'] else 'unseen',r['cutoff'],r['method']].append(r)
    assert set(bykey)==set(details)
    for (scene,cut,m),r in bykey.items():
        pieces=details[scene,cut,m];n=int(r['n'])
        assert len(pieces)==stages[split]*(len(scene_names) if scene=='overall' else 1 if scene in scene_names else 2)
        for k in ['n','correct','correct5']:eq(r[k],sum(float(q[k]) for q in pieces))
        if n:
            eq(r['rank1'],float(r['correct'])/n);eq(r['rank5'],float(r['correct5'])/n)
            eq(r['mAP'],sum(int(q['n'])*float(q['mAP'] or 0) for q in pieces)/n)
            assert 0<=float(r['rank1'])<=float(r['rank5'])<=1. and 0<=float(r['mAP'])<=1.
        else:assert not r['rank1'] and not r['rank5'] and not r['mAP']
        if scene.startswith('new') and m=='reference':
            for k in ('n','correct','correct5','mAP'):assert r[k]==bykey[scene,cut,'osnet'][k]
        parent=None
        if m.startswith(('quality_','still','shuffle','fixed_multi')):parent='proposed'
        elif m.startswith('source_'):parent='reference'
        elif '_motion' in m:parent={'auto':'auto','travel':'travel','visual':'appearance','simple':'uncalibrated','portable':'generic'}[m.split('_')[0]]
        if parent:assert r['correct5']==bykey[scene,cut,parent]['correct5']
    for r in paired:
        a,c=r['scene'],r['cutoff'];m,ref=r['method'],r['comparator']
        q,z=bykey[a,c,m],bykey[a,c,ref]
        for k,v in [('rank1','delta_rank1'),('rank5','delta_rank5'),('mAP','delta_map')]:eq(float(q[k])-float(z[k]),r[v])
        if not ref.startswith('shuffle_mean'):eq(int(r['wins'])-int(r['losses']),float(q['correct'])-float(z['correct']))
    for r in cover:
        ref=r['source'];scene=r['scene'];cut=r['cutoff'];v=bykey[scene,cut,ref]
        name=('source_' if ref=='reference' else 'quality_')+r['policy']+('_hq' if r['size']=='512' else '')
        eq(int(r['rescued'])-int(r['lost']),float(bykey[scene,cut,name]['correct'])-float(v['correct']))
        assert int(r['rescued'])<=int(r['actionable_errors'])<=int(r['error_in5'])<=int(r['errors'])
    for r in csvrows(directory/'gates.csv'):
        assert int(r['proposals'])==sum(int(r[k]) for k in ('matches','conflicts','unresolved'))
        assert int(r['joint_found'])<=int(r['joint_people'])
    if split=='history':
        for scene,n,first,fifth in [('plaza',110,73,101),('corridor',38,11,25)]:
            r=bykey[scene,'0.3','reference'];eq(r['n'],n);eq(r['correct'],first);eq(r['correct5'],fifth)
    print(split,len(data),'summary rows,',len(paired),'paired rows OK')
def main():
    if not __debug__:raise RuntimeError('Run without -O')
    frozen=D/'design/frozen.json';spec=load(frozen)
    seal=load(R/'seal.json')
    assert digest(frozen)==seal['policy'] and seal['n_banks']==len(seal['banks'])==16
    assert digest(R/'tracking_seal.json')==seal['stable']
    assert len(load(R/'tracking_seal.json')['entries'])==32
    assert all(digest(D/k)==v for k,v in spec['code'].items())
    parts=load(D/'design/split.json')['holdout']
    assert set((r['clip'],r['scene']) for r in seal['banks'])=={(s,k) for s in parts['test'] for k in parts['pairs']}
    assert sum(sum(r['rows']) for r in seal['banks'])==load(R/'cost.json')['new']['described']
    for key in ['dev','valid','history','supp','new']:audit(key)
    mot=csvrows(R/'new/continuity.csv')
    for scene in {r['scene'] for r in mot}:
        r=[q for q in mot if q['scene']==scene]
        assert len(r)==2 and r[0]['windows']==r[1]['windows']
        for q in r:
            assert int(q['measured'])<=int(q['continuous'])<=int(q['same80'])<=int(q['windows'])
    assert sum(int(r['frames']) for r in csvrows(R/'new/per_camera.csv'))==24000
    assert sum(int(r['frames']) for r in csvrows(R/'inference.csv'))==26880
    for r in csvrows(R/'new/pipeline.csv'):
        assert int(r['hit_both'])<=int(r['hit_either'])<=int(r['mapped'])<=int(r['gt_common'])
    manifest=D/'MANIFEST.json'
    if manifest.exists():
        files=load(manifest)['sha256']
        for p,ref in files.items():
            file=(D/p).resolve()
            if D not in file.parents or not file.is_file() or digest(file)!=ref:raise RuntimeError('File differs: '+p)
        print('Checked',len(files),'packaged files')
    print('PASS')
if __name__=='__main__':main()
