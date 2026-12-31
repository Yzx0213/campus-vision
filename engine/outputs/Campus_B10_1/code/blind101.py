"""Optional targeted peer review. Operates only on authorized local intermediates.
Predictions determine the sample. No labels, scores, model names, camera numbers
or video times go to the reviewer. The per-query key stays outside both zips.
"""
from pathlib import Path
import json,hashlib,csv,argparse,sys
BASE=Path(__file__).resolve().parents[1]
RULES=BASE/'design/blind_audit.json'
NOTICE=BASE/'results/blind_audit.json'
CHOICES=['same','different','uncertain']
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def commit():
    from common101 import R,D,save,now
    assert not any(p.exists() for p in (RULES,R/'distance/seal.json',R/'repeat/seal.json'))
    save(RULES,dict(created=now(),version=1,seed=19010741,
        sample='Two strata. D far only the eight unseen views, and R old only 20/21. In each use a seeded random sample up to 10 queries whose first choice changed between routed and motion, and up to 12 unchanged queries. Keep both alternatives of changed queries. Collapse duplicates and reverse pairs. Shuffle edges and vary displayed sides. No ground-truth filtering. Optional qualitative audit of changes, not a random cross-camera accuracy estimate.',
        viewing='Five spaced non-interpolated observations on each track. Mask top 30 percent of the box. No claim of anonymity. A human may decline to decide. Do not merge unknowns into negative votes.',
        clips={'distance':['far',['new34','new67','sibling','oblique']],'repeat':['old',['road20']]},
        code=sha(__file__),view=sha(BASE/'code/blind101.html')))
def build(output,private):
    from common101 import W,R,load,save,now,groupkey,must
    from transfer_metrics101 import read_prediction
    import base64,random,cv2,numpy as np
    from collections import Counter
    cv2.setNumThreads(1)
    config=load(RULES);must(__file__,config['code']);must(BASE/'code/blind101.html',config['view'])
    roots=[x.resolve() for x in [output,private]]
    for a,b in (roots,roots[::-1]):
        if a.exists() or a.is_relative_to(b) or a.is_relative_to(BASE):raise ValueError('Use two separate new folders outside the course materials')
    if NOTICE.exists():raise FileExistsError('Audit already sampled')
    rng=random.Random(config['seed']);sample=[];sizes=[];seals={};groups={}
    for phase,(arm,scenes) in config['clips'].items():
        seal=R/phase/'seal.json';record=load(seal)
        assert config['created']<record['completed'];seals[phase]=sha(seal)
        h=load(BASE/('design/distance.json' if phase=='distance' else 'design/replication.json'))['holdout']
        groups[phase]=(arm,h,record)
        changes=[];stable=[]
        for rec in record['pairs']:
            key=rec['scene'];s=rec['clip']
            if rec['arm']!=arm or key not in scenes:continue
            q,r,_,_=read_prediction(W/f'{phase}/pairs/{arm}/{s}_{key}.npz',rec)
            for side in (0,1):
                if not q[1-side]:continue
                for i,k in enumerate(q[side]):
                    refs=[]
                    for name in ['routed','motion']:
                        dest=q[1-side][r[name][side][i,0]]
                        pair=(phase,s,key,*((k,dest) if side==0 else (dest,k)))
                        refs.append(pair)
                    bucket=stable if refs[0]==refs[1] else changes
                    bucket.append((phase,*refs))
        initial=len(sample)
        for seq,n in ((changes,10),(stable,12)):sample.extend(rng.sample(seq,min(n,len(seq))))
        sizes.append(dict(phase=phase,eligible_changed=len(changes),eligible_unchanged=len(stable),
                         sampled_changed=min(len(changes),10),sampled_unchanged=min(len(stable),12)))
        assert len(sample)-initial<=22
    pairs=sorted({pair for _,left,right in sample for pair in (left,right)})
    if not pairs:raise RuntimeError('No reviewable pairs')
    rng.shuffle(pairs)
    codes={k:f'V{i+1:03d}' for i,k in enumerate(pairs)};log=[];cards=[];made={}
    token=hashlib.sha256((sha(RULES)+json.dumps(seals,sort_keys=True)).encode()).hexdigest()[:20]
    def strip(phase,s,c,k):
        if (phase,s,k) in made:return made[phase,s,k]
        arm,h,record=groups[phase]
        item=next(r for r in record['cameras'] if r['clip']==s and r['camera']==c and r.get('arm',arm)==arm)
        tracker=W/f'{phase}/frames_out/{arm}/{s}_{c}/tracks.json'
        digests=item['track'][arm] if phase=='distance' else item['track']
        must(tracker,digests['tracks.json'])
        tr=next(t for t in load(tracker)['tracklets'] if groupkey(c,t['local_track_id'])==k)
        obs=[o for o in tr['observations'] if not o.get('interpolated')]
        assert obs
        canvas=np.full((252,720,3),28,np.uint8)
        for j,i in enumerate(np.rint(np.linspace(0,len(obs)-1,5)).astype(int)):
            x=obs[i];f=int(x['source_frame'])
            assert f==h['test'][s][0]+int(x['frame_idx'])
            folder=W/phase/'frames'
            if phase=='distance':folder=folder/'s1'
            img=cv2.imdecode(np.fromfile(folder/f'cam_{c}/image_{f}.jpg',dtype=np.uint8),cv2.IMREAD_COLOR)
            if img is None or img.shape!=(1080,1920,3):raise ValueError('Frame missing')
            ll,top,rr,bot=[int(round(t)) for t in x['bbox_xyxy']]
            y0=max(0,top+int(np.ceil(.30*(bot-top))))
            a=img[y0:min(1080,bot),max(0,ll):min(1920,rr)]
            if not a.size:raise ValueError('Invalid crop')
            hh,ww=a.shape[:2];scale=min(136/ww,240/hh)
            a=cv2.resize(a,(max(1,round(ww*scale)),max(1,round(hh*scale))),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
            ht,wd=a.shape[:2];y=126-ht//2;l=144*j+72-wd//2
            canvas[y:y+ht,l:l+wd]=a
        ok,pixels=cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok:raise ValueError('Encoding failed')
        made[phase,s,k]=base64.b64encode(pixels).decode('ascii')
        return made[phase,s,k]
    for pair in pairs:
        phase,s,key,left,right=pair;cams=groups[phase][1]['pairs'][key]
        rows=[strip(phase,s,c,k) for c,k in zip(cams,[left,right])]
        if rng.randrange(2):rows.reverse()
        cards.append(dict(id=codes[pair],pictures=rows))
        print('built',len(cards),'of',len(pairs),flush=True)
    key=dict(batch=token,codes=list(codes.values()),criteria=sha(RULES),trials=[dict(phase=p,before=codes[a],after=codes[b]) for p,a,b in sample])
    key['mapping']={codes[p]:list(p) for p in pairs}
    html=(BASE/'code/blind101.html').read_text(encoding='utf8')
    assert html.count('__CARDS__')==1
    assert all(x not in html for x in ['http://','https://','cam_','image_','routed','motion','before','after'])
    html=html.replace('__CARDS__',json.dumps(dict(batch=token,cards=cards),ensure_ascii=True,separators=(',',':')))
    private.mkdir(parents=True);save(private/'key.json',key)
    output.mkdir(parents=True);page=output/'组内独立复核.html';page.write_text(html,encoding='utf8',newline='\n')
    guide='仅供获授权的团队成员独立复核。请勿转发或公开展示。\n\n双击同目录的网页。逐对核对画面，在同一人、不同人、证据不足中选一项。上方与下方均按时间先后排列。图像可能涉及路人，已去掉预测框顶部，仍需按原数据权限保管。\n\n页面不自动保存判断。可以导出未完成的 CSV，稍后重新打开原页面并导入该文件继续。独立评审完成后把导出的 CSV 留给组内实验负责人。不要查看原模型结果、案件映射或其他人的选择。\n'
    (output/'请先读.txt').write_text(guide,encoding='utf8')
    save(NOTICE,dict(created=now(),design=sha(RULES),seals=seals,cases=len(pairs),sample=sizes,status='Pending independent review. No votes are included in performance reporting.',page_hash=sha(page)))
    print('Review cases',len(pairs),'queries',len(sample))
def summarize(key,file):
    spec=json.loads(Path(key).read_bytes());answers={}
    with Path(file).open(encoding='utf-8-sig',newline='') as source:
        lines=csv.DictReader(source)
        if lines.fieldnames!=['batch','case','decision']:raise ValueError('Invalid header')
        for row in lines:
            name=row['case'];judgment=row['decision']
            if row['batch']!=spec['batch'] or name not in spec['codes'] or name in answers or judgment not in [*CHOICES,''] or None in row:raise ValueError('Invalid or repeated row')
            answers[name]=judgment
    if set(answers)!=set(spec['codes']):raise ValueError('Incomplete list of cases')
    done=sum(bool(t) for t in answers.values())
    result=dict(judged=done,cases=len(answers),uncertain=list(answers.values()).count('uncertain'))
    if done<len(answers):return dict(**result,status='pending')
    for k in sorted({a['phase'] for a in spec['trials']}):
        rows=[a for a in spec['trials'] if a['phase']==k];both=[]
        for a in rows:
            if a['before']==a['after']:continue
            x,y=[answers[a[p]] for p in ('before','after')]
            if 'uncertain' not in (x,y):both.append(int(y=='same')-int(x=='same'))
        result[k]=dict(changed=sum(a['before']!=a['after'] for a in rows),clear=len(both),favorable=both.count(1),
            unfavorable=both.count(-1),unchanged_verdict=both.count(0),control_pairs=len({a['before'] for a in rows if a['before']==a['after']}))
    return dict(**result,status='completed',note='Targeted directional queries only. Duplicated pairs share a vote. No population accuracy inferred.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('register','build','score'));p.add_argument('--review',type=Path);p.add_argument('--private',type=Path);p.add_argument('--csv',type=Path);a=p.parse_args()
    if a.action=='register':commit()
    elif a.action=='build':build(a.review,a.private)
    elif a.action=='score':print(json.dumps(summarize(a.private/'key.json',a.csv),indent=2,ensure_ascii=False))
