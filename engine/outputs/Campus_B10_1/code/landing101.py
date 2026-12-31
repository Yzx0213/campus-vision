"""Generate the project entry page from the signed result tables. Standard library only."""
from pathlib import Path
import csv,json
D=Path(__file__).resolve().parents[1];R=D/'results'
def subset(source,**want):
    with (R/(source+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in want.items())]
def one(source,**want):
    rows=subset(source,**want)
    if len(rows)!=1:raise ValueError((source,want,len(rows)))
    return rows[0]
def main():
    values={}
    for scene in ['unseen','distant','other','known','overall']:
        values[scene]={}
        for method,model in [('old','original'),('far','fine'),('adaptive','adaptive')]:
            det=one('distance/detection',scene=scene,method=model,policy='all')
            tr=one('distance/tracking',scene=scene,method=method)
            p=one('distance/pipeline',scene=scene,method='osnet',arm=method,cutoff=.3)
            v=dict(ap=float(det['AP50']),idf=float(tr['idf1']),total=int(p['gt_common']),hit=int(p['either']),mapped=int(p['mapped']),frames=int(det['frames']),continuous=int(tr['continuous']),windows=int(tr['windows']))
            values[scene][method]=v
    values['comparison']=[]
    for part,kind,prior,current in [('new','主测试','proposed','quality_multi'),('extension','补充测试','routed','motion'),('distance/far','增强后八个未训练机位','routed','motion')]:
        def score(method):
            return one(part+'/summary',scene='unseen' if '/' in part else 'overall',method=method,cutoff=.3)
        a,b,c,d=[score(m) for m in [prior,current,'still','shuffle_mean']]
        values['comparison'].append([kind,int(a['n']),*[float(r['correct']) for r in (a,b,c,d)]])
    h=json.loads((D/'design/replication.json').read_bytes())['holdout']
    values['repeat']={}
    for sc in ['road20','turn13']:
        for arm in ['old','far']:
            for cut in [.3,.5]:
                def gather(clip=None):
                    ext={'scene':sc,'cutoff':cut}
                    if clip:ext['clip']=clip
                    k='repeat/'+arm+('/by_period' if clip else '/summary')
                    x,y,u,v=[one(k,**ext,method=m) for m in ('routed','motion','still','shuffle_mean')]
                    t=one('repeat/'+('person_blocks' if clip else 'pipeline'),**ext,method='motion',arm=arm)
                    row=[clip or '合计',int(t['gt_common']),int(t['mapped']),int(x['n'])]
                    row.extend(float(z['correct']) if int(x['n']) else None for z in [x,y,u,v])
                    row.append(int(t['either']))
                    return row
                group=dict(scene=sc,cutoff=cut,arm=arm)
                rows=[gather(s) for s in h['test']]+[gather()]
                cohort=one('cohorts',phase='repeat',group='fresh_pair',**group)
                det=one('repeat/front',arm=arm,scene=sc,camera='both')
                q=one('repeat/funnel',**group)
                name='_'.join([sc,arm,str(cut)])
                values['repeat'][name]=dict(rows=rows,new=[int(cohort[k]) for k in ['n','base','gait','identities']],
                    ap=float(det['AP50']),idf=float(det['idf1']),side=[int(q[k]) for k in ['mapped_a','mapped_b']])
    receipt=R/'tiles/receipt.json'
    if receipt.exists():
        q=json.loads(receipt.read_bytes())
        methods=['base',q['method']]
        caption={'tile':'远景四分块','stock':'通用整帧','dual':'远景整帧与分块','blend':'远景与通用整帧','triple':'三者融合'}[q['method']]
        rows=[]
        for scope,c,title in [('fresh',1,'1 号'),('fresh',5,'5 号'),('fresh',22,'22 号'),('fresh','all','初次评测三路'),('pairs','all','先前评测十路')]:
            arms=[one('tiles/front',scope=scope,camera=c,arm=m) for m in methods]
            rows.append([title]+[float(t[k]) for k in ['AP50','idf1','mota'] for t in arms])
        j=[one('tiles/pipeline',scene='all',cutoff=.3,arm=m) for m in methods]
        values['last']=dict(rows=rows,name=caption,enabled=q['optional'],common=int(j[0]['common']),hits=[int(v['either']) for v in j])
    values['demo']=json.loads((R/'demo_verification.json').read_bytes())['runs']
    for mode in ['auto','selfmap']:
        sample=json.loads((D/f'demo/{mode}/summary.json').read_bytes())
        values['demo'][mode]=dict(tracks=sample['track_counts'],priority=sample['paired_candidates'])
    values['side']=json.loads((D/'design/distance_policy.json').read_bytes())['side']
    s=json.dumps(values,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template=(D/'code/landing101.html').read_text(encoding='utf-8')
    assert template.count('__DATA__')==1
    (D/'index.html').write_text(template.replace('__DATA__',s),encoding='utf-8')
    print('Updated the offline entry page')
if __name__=='__main__':main()
