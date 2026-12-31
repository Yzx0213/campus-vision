"""Dependency-free audit and publisher for the anonymous five-way demonstration."""
from pathlib import Path
import sys,hashlib,json,csv,math
D=Path(__file__).resolve().parents[1];R=D/'results'
PAGE=D/'01_步态纠错实验.html'
LAB=R/'anonymous_lab'
SPEC={'main':('new','overall','主测试 · 8 路',209),'extension':('extension','overall','补充测试 · 12 路',237),
    'distance':('distance/far','unseen','远景增强 · 8 路',345),'repeat_old':('repeat/old','road20','时段复查 · 原检测',49),
    'repeat_far':('repeat/far','road20','时段复查 · 增强',99)}
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def calc(row,j):
    b,q,ok,match=(row[n] for n in ['start','adjust','ok','match'])
    possible=[i for i,a in enumerate(ok) if a]
    active=bool(ok[0] and len(possible)>=2)
    indices=list(range(len(b)))
    if j>=0 and active:
        order=sorted(possible,key=lambda k:-b[k]-q[j][k])
        for pos,num in zip(possible,order):indices[pos]=num
    new=indices[0]
    return int(match[new]),int(match[new] and not match[0]),int(match[0] and not match[new]),int(new!=0),int(active)
def controls(groups):
    out={}
    for name,rows in groups.items():
        recovered=[r for r in rows if calc(r,0)[1]]
        still=[calc(r,1)[0] for r in recovered]
        shuffled=[sum(calc(r,j)[0] for j in range(2,7)) for r in recovered]
        out[name]=dict(wins=len(recovered),still=sum(still),any_shuffle=sum(q>0 for q in shuffled),
            all_shuffles=shuffled.count(5),exclusive=sum(not s and not q for s,q in zip(still,shuffled)))
    return out
def verify(groups):
    assert set(groups)==set(SPEC)
    summaries={}
    for k,rows in groups.items():
        folder,scene,_,count=SPEC[k];assert len(rows)==count
        with (R/f'{folder}/summary.csv').open(encoding='utf-8-sig') as f:
            ref={v['method']:v for v in csv.DictReader(f) if v['scene']==scene and float(v['cutoff'])==.3}
        for row in rows:
            assert set(row)=={'start','adjust','ok','match'}
            n=len(row['start']);assert 1<=n<=5 and sorted(row['start'],reverse=True)==row['start'] and row['start'][0]==0
            assert all(math.isfinite(z) for z in row['start'])
            assert all(len(row[a])==n and set(row[a])<={0,1} for a in ['match','ok'])
            assert len(row['adjust'])==7 and all(len(z)==n for z in row['adjust'])
            active=row['ok'][0] and sum(row['ok'])>=2
            for q in row['adjust']:
                assert all((active and row['ok'][i] and abs(v)<=.600001) or v==0 for i,v in enumerate(q))
        results=[list(map(sum,zip(*(calc(r,j) for r in rows)))) for j in range(-1,7)]
        stages=['proposed','quality_multi','still'] if k=='main' else ['routed','motion','still']
        for j,key in enumerate(stages):
            assert int(ref[key]['n'])==count and float(ref[key]['correct'])==results[j][0],(k,key,results[j])
        assert abs(sum(q[0] for q in results[3:])/5-float(ref['shuffle_mean']['correct']))<1.e-6
        summaries[k]=results
    return summaries
def build():
    import os
    src=Path(os.getenv('B101_WORK',D.parents[1]/'work/b101'))/'lab'
    groups={k:read(src/f'{k}.json') for k in SPEC}
    answers=verify(groups);LAB.mkdir(exist_ok=True)
    page=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    output=json.dumps(dict(samples=groups,names={k:t[2] for k,t in SPEC.items()}),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    assert '<' not in output
    PAGE.write_text(page.replace('__STUDY_DATA__',output),encoding='utf8',newline='\n')
    rec=dict(groups=answers,overlap=controls(groups),queries=sum(len(v) for v in groups.values()),page=sha(PAGE),
        input_script=sha(D/'code/lab_data101.py'),scope='Anonymous within-query ranks only. Columns: hit, gain, loss, changed, comparable. Rows: base, ordered, still and five shuffles.')
    (LAB/'check.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False),encoding='utf8',newline='\n')
def check_lab():
    rec=read(LAB/'check.json');assert rec['page']==sha(PAGE) and rec['input_script']==sha(D/'code/lab_data101.py')
    text=PAGE.read_text(encoding='utf8')
    payload=json.loads(text.split('<script type="application/json" id="evidence">',1)[1].split('</script>',1)[0])
    assert verify(payload['samples'])==rec['groups'] and rec['queries']==939
    x=payload['samples']
    assert controls(x)==rec['overlap'] and calc(x['main'][48],0)[1]==1 and x['main'][48]['match']==[0,0,0,0,1]
    assert calc(x['extension'][185],0)[1] and all(not calc(x['extension'][185],j)[0] for j in range(1,7))
    assert calc(x['repeat_far'][98],0)[2]
    print('Recomputed 939 anonymous queries for each of 8 variants. Verified original totals and five shuffles.')
if __name__=='__main__':
    if 'publish' in sys.argv:build()
    check_lab()
