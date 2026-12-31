"""Recompute region statistics and a two-view viewer from numeric trace exports.
Standard library only. This replays logged detections and candidate decisions.
"""
from pathlib import Path
from datetime import datetime
import argparse,csv,json,math,os,re,sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from flow101 import occupancy
from review101 import render
D=Path(__file__).resolve().parents[1]
def check(condition,description):
    if not condition:raise ValueError(description)
def read(src):
    if not src.is_file():return []
    with src.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def traces_from_export(src):
    m=json.loads((src/'summary.json').read_bytes())
    check(m['version']=='B10.1' and len(m['streams'])==2,'需要 B10.1 双机位导出')
    n=m['frames'];rate=m['sample_rate']
    check(isinstance(n,int) and 1<=n<=3000 and math.isfinite(rate) and 0<rate<=10,'时间轴无效')
    dimensions=[(int(s['width']),int(s['height'])) for s in m['streams']]
    check(all(w>0 and h>0 for w,h in dimensions),'画面尺寸无效')
    tracks={};previous={}
    for r in read(src/'trajectories.csv'):
        key=r['track']
        check(re.fullmatch('[AB][0-9]{3,9}',key) and key[0]==r['camera'],'局部编号不符合导出格式')
        side='AB'.index(key[0]);w,h=dimensions[side]
        a,b,u,v,t=(float(r[k]) for k in ['x1','y1','x2','y2','time_seconds'])
        check(0<=a<=u<=w and 0<=b<=v<=h and math.isfinite(t),'轨迹位置超出画面')
        i=round(t*rate);flag=int(r['interpolated'])
        check(previous.get(key,-1)<i<n and flag in (0,1),'时间顺序或插值标志无效')
        previous[key]=i
        track=tracks.setdefault(key,dict(id=key,side=side,points=[],searchable=False))
        track['points'].append([t,round((a+u)*.5/w,5),round(v/h,5),round((u-a)/w,5),round((v-b)/h,5),flag])
    count=[sum(t['side']==j for t in tracks.values()) for j in (0,1)]
    check(count==m['track_counts'],'轨迹数和分析摘要不一致')
    proposed=[];source=set();promoted=set()
    for r in read(src/'candidates.csv'):
        key=r['query'];ids=r['candidates'].split()
        check(key in tracks and key not in source and 0<len(ids)<=5,'查询编号、数量或候选表不符')
        check(len(ids)==len(set(ids)) and ids[0]==r['display'],'首选或前五候选不匹配')
        check(r['state'] in ['missing','single','off','same','scale','different'] and r['recommended'] in ['True','False'],'未知状态')
        for j in [*ids,r['base'],r['display'],r['gait']]:
            check(j in tracks and j[0]!=key[0],'候选应指向另一机位')
            tracks[j]['searchable']=True
        tracks[key]['searchable']=True;source.add(key)
        sim=float(r['reid_similarity'])
        check(math.isfinite(sim) and -1.001<=sim<=1.001,'外观相似度越界')
        if r['recommended']=='True':promoted.add((key,ids[0]))
        proposed.append(dict(query=key,base=r['base'],gait=r['gait'],display=ids[0],state=r['state'],
                             recommended=r['recommended']=='True',reid_similarity=sim,candidates=' '.join(ids)))
    check(all((b,a) in promoted for a,b in promoted) and 2*m['paired_candidates']==len(promoted),'双向优先复核不一致')
    if all(m['eligible']):check(len(source)==sum(m['eligible']),'查询表缺行')
    return m,proposed,list(tracks.values())
def rebuild(src,out):
    src=src.resolve();out=out.resolve()
    check(not out.exists() and src not in out.parents,'请选择一个尚不存在且独立的输出目录')
    m,p,tr=traces_from_export(src)
    zones,rows=occupancy(tr,m['frames'],m['sample_rate'])
    reference=read(src/'regions.csv')
    if reference:check(reference==[{k:str(v) for k,v in r.items()} for r in rows],'重算的区域结果与原表不同，请核对输入文件是否来自同一次运行')
    out.mkdir(exist_ok=False,parents=True)
    for f in ('summary.json','trajectories.csv','candidates.csv'):
        if (src/f).exists():shutil.copyfile(src/f,out/f)
    with (out/'regions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    render(out/'index.html',m,p,tr)
    print('匿名轨迹',len(tr),'查询',len(p),'区域统计行',len(rows))
    for row in rows:
        if row['zone']=='all':print(row['camera'],'峰值人数',row['max_occupancy'],'平均人数',row['mean_occupancy'],'累计人秒',row['track_seconds'])
    print('重新生成的回放',out/'index.html')
    return out/'index.html'
if __name__=='__main__':
    pa=argparse.ArgumentParser(description='重算区域人数和停留热力图，生成双镜复核页')
    pa.add_argument('--input',type=Path,default=D/'demo/auto')
    pa.add_argument('--output',type=Path,default=D.parents[1]/'匿名回放'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    pa.add_argument('--open',action='store_true')
    o=pa.parse_args()
    try:f=rebuild(o.input,o.output)
    except (ValueError,OSError,KeyError,TypeError) as e:raise SystemExit('无法解析导出文件。'+str(e))
    if o.open:
        import webbrowser
        webbrowser.open(f.as_uri())
