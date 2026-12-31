"""Portable checks, assignment replay, and blind scoring. Python 3.10+, standard library only."""
import argparse,csv,json,hashlib,sys
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from datetime import datetime
ROOT=Path(__file__).resolve().parent
E=ROOT/'experiments'; S=E/'geo_stage1'; D='PRIVATE_KEY_DO_NOT_OPEN_DURING_REVIEW'
METHODS=('a0','a1','a2','a3_interp','a3_dyn','a3')
MAPS=[E/'geo_stage0'/'blind_review'/D/'blind_key_mapping.json',S/'blind_review_supplement'/D/'supplement_key_mapping.json']
def load(f):return json.loads(f.read_bytes())
def read_csv(f):
    with f.open('r',encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def file_digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def check():
    manifest=load(ROOT/'TEAM_MANIFEST.json')
    bad=[]
    for row in manifest['files']:
        p=ROOT/row['path']
        if not p.is_file() or p.stat().st_size!=row['bytes'] or file_digest(p)!=row['sha256']:
            bad.append(row['path'])
    if bad:raise ValueError('Missing or changed files\n'+'\n'.join(bad))
    print('OK |',len(manifest['files']),'files match SHA-256')
def optimum(edges):
    graph=defaultdict(set)
    for x,y in edges:graph[x].add(y);graph[y].add(x)
    unseen=set(graph);chosen=set()
    while unseen:
        pending={unseen.pop()}; group=set()
        while pending:
            u=pending.pop()
            group.add(u);pending.update(graph[u]-group)
        unseen-=group
        left=sorted(x for x in group if x.startswith('cam_23:'))
        right=sorted(group-set(left))
        @lru_cache(None)
        def solve(i,used):
            if i==len(left):return (0.,())
            x=left[i]
            score,links=solve(i+1,used)
            for y in sorted(graph[x]):
                bit=1<<right.index(y)
                if bit & used:continue
                value,rest=solve(i+1,used|bit)
                value+=edges[x,y]
                if value>score:score,links=value,((x,y),)+rest
            return score,links
        chosen.update(solve(0,0)[1])
    return chosen
def dir_of(split,name):return S/'runs'/split/'qa_r2'/name
def idfile(split,name):return dir_of(split,name)/'phase2_association'/'global_identities.json'
def replay():
    n=0
    for split in ['val','test']:
        for name in METHODS:
            rows=read_csv(dir_of(split,name)/'candidate_audit.csv')
            edges={(r['src_key'],r['dst_key']):float(r['dummy_pair_threshold'])-float(r['final_cost']) for r in rows if r['eligible_for_hungarian']=='True'}
            x=optimum(edges)
            y={(e['src_key'],e['dst_key']) for e in load(idfile(split,name))['links']}
            if x!=y or len(rows)!=(36 if split=='val' else 43):raise ValueError(f'Unexpected assignment {split}/{name}')
            print(f'{split:5} {name:12} candidates={len(rows)}  links={len(x)}  OK')
            n+=len(rows)
    print('12 assignments reproduced from',n,'candidate records. No raw frames, GT, or model inference used.')
def review(sheet):
    sys.path.insert(0,str(ROOT/'scripts'))
    from eval_blind_review import evaluate_blind_review
    report=evaluate_blind_review([Path(sheet).resolve()],MAPS,{m:idfile('test',m) for m in METHODS})
    out=ROOT/'team_results';out.mkdir(exist_ok=True)
    save=out/('review_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
    report['sheets']=[Path(sheet).name];report['mappings']=[str(f.relative_to(ROOT)) for f in MAPS]
    with save.open('x',encoding='utf-8') as h:json.dump(report,h,ensure_ascii=False,indent=2)
    pool=report['pool_summary']
    print(report['status'],str(pool['labeled_count'])+'/'+str(pool['total_cases']),'|',save)
    if report['status']=='VERIFIED_COMPLETE':
        print('method | precision | verified_in_pool_recall | in_pool_F1 | uncertain')
        for m,v in report['methods'].items():print(m,v['verified_precision'],v['verified_in_pool_recall'],v['verified_in_pool_f1'],v['uncertain_pred_count'])
    else:print('Incomplete review or coverage. No conclusion about accuracy.')
def check_data(parts):
    known={'01','02','03','04','05'}
    if not parts:parts=sorted(known)
    if not set(parts)<=known:raise ValueError('Choose one or more of 01, 02, 03, 04, 05')
    failed=[];total=0
    for part in sorted(set(parts)):
        name,=list((ROOT/'handoff').glob(part+'_*.json'))
        meta=load(name)
        beg,end=meta['frame_range']
        want={f'Datasets/SCOUT/scout/images/sequence_2/cam_{cam}/image_{i}.jpg' for cam in meta['cameras'] for i in range(beg,end+1)}
        if len(want)!=len(meta['files']) or want!={row[0] for row in meta['files']}:raise ValueError('Unexpected image manifest '+part)
        bad=[]
        for rel,size,h in meta['files']:
            f=ROOT/rel
            if not f.is_file() or f.stat().st_size!=size or hashlib.sha256(f.read_bytes()).hexdigest()!=h:bad.append(rel)
        print(meta['part'], len(want)-len(bad),'/',len(want),'OK' if not bad else 'missing or changed: '+str(len(bad)))
        failed.extend(bad);total+=len(want)
    if failed:raise ValueError('Check data parts. First missing/changed file: '+failed[0])
    print('Verified images:',total)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['check','replay','review','data'])
    ap.add_argument('files',nargs='*')
    args=ap.parse_args()
    if args.action=='review':
        if len(args.files)!=1:ap.error('Pass the exported CSV as the second argument.')
        review(args.files[0])
    elif args.action=='data':check_data(args.files)
    elif args.action=='check':check()
    else:replay()
