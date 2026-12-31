"""Local offline two-camera analysis. No label files, silent ID merges or external services."""
from common101 import *
from incoming101 import prepare_pair
from predict101 import auto_no_calibration
from predict101 import integrate,build_context,evidence,ordinary,ranked,gate,directions,get_scale,make_route,certainty,gait_matrix,CONFIG,check_spec,bridge
from tempfile import TemporaryDirectory
import argparse,cv2,gc,shutil
from collections import Counter
def tick(message):print(datetime.now().strftime('%H:%M:%S'),message,flush=True)
def free():
    import torch
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
def _number(x):
    return round(float(x),5) if np.isfinite(x) else None

def _separation(scores,i,j):
    """Distance from the strongest alternative on both sides; no runner-up is missing evidence."""
    if min(scores.shape)<2:return None
    return _number(scores[i,j]-max(np.max(np.delete(scores[i],j)),np.max(np.delete(scores[:,j],i))))

def _physical(a,b,ends_a,ends_b,speed):
    """Summarise measurements in a common calibrated ground plane. Never store camera matrices."""
    from portable101 import direction,journey
    gap=max(b[0,1]-a[-1,1],a[0,1]-b[-1,1])
    if gap>0:
        first,last=(ends_a[1],ends_b[0]) if b[0,1]>a[-1,1] else (ends_b[1],ends_a[0])
        _,p,u,k=first;_,q,v,h=last
        if min(k,h)<=0:return {}
        line=q-p
        return dict(route=dict(gap=_number(gap),distance=_number(np.linalg.norm(line)),
          quality=_number(min(h,k)),alignment=_number((direction(u,line)+direction(v,line))*.5),
          fit=_number(journey(first,last,speed))))
    _,ia,ib=np.intersect1d(a[:,0],b[:,0],return_indices=True)
    left=a[ia];right=b[ib]
    valid=(np.minimum(left[:,4],right[:,4])>=40)&np.isfinite(left[:,2:4]+right[:,2:4]).all(1)
    if valid.sum()<10:return {}
    x=left[valid,2:4];y=right[valid,2:4];t=left[valid,1]
    n=max(3,len(t)//4);dt=np.median(t[-n:])-np.median(t[:n])
    vx,vy=(np.median(v[-n:],0)-np.median(v[:n],0) for v in (x,y))
    d=np.linalg.norm(x-y,axis=1)
    moving=min(np.linalg.norm(vx),np.linalg.norm(vy))>=.55 and dt>=.7
    return dict(plane=dict(frames=len(t),median=_number(np.median(d)),p80=_number(np.quantile(d,.8)),
      cosine=_number(direction(vx,vy)) if moving else None,
      speed_error=_number(np.linalg.norm(vx-vy)/dt) if dt>=.7 else None))

def pair_evidence(items,pool,order,base,screen,z,calibs,mode):
    """Sidecar for the Web policy only. The original ranking, CSV and packet ID stay unchanged."""
    if not all(items) or not base.size:return {}
    f,r=order;out={}
    physical=bool(calibs) and mode in ('overlap','transit')
    if physical:
        from matrix101 import geometry_input
        from portable101 import endpoints
        paths=[geometry_input(v,c,None) for v,c in zip(items,calibs)]
        ends=[endpoints(p) for p in paths]
        speed=float(load(D/'design/travel_prior.json')['median_speed'])
    for i,j in enumerate(f[:,0]):
        if r[j,0]!=i:continue
        key=pool[0][i]+','+pool[1][j]
        entry=dict(margin=_separation(screen,i,j),rank_margin=_separation(base,i,j),
                   visual=_number(z['dino_raw'][i,j]))
        if physical:
            entry.update(_physical(paths[0][i],paths[1][j],ends[0][i],ends[1][j],speed))
        out[key]=entry
    return out

def evaluate_stream(streams,ids,rate,calibs,mode,spec,gait='compare',size=320,detector='standard',ranking='fixed'):
    import vision101 as vision
    import torch
    cv2.setNumThreads(1)
    if not torch.cuda.is_available():raise RuntimeError('本课程原型使用 NVIDIA CUDA，请先检查 GPU 与 PyTorch 环境')
    cams=(1001,1002)
    t0=time.monotonic();stages={}
    def stamp(name):
        nonlocal t0
        stages[name]=round(time.monotonic()-t0,2);t0=time.monotonic()
    tick('1/5　检测和单镜跟踪')
    from localfront101 import analyze
    groups,nbox,dispatch=analyze(cams,streams,ids,detector,free,tick)
    stamp('detection_tracking')
    tick('2/5　提取外观特征')
    app=[];items=[]
    net=vision.appearance.setup_net() if any(groups) else None
    for c,stream,source in zip(cams,streams,groups):
        v=vision.embeddings(net,source,ids,c,stream.load) if source else {}
        app.append(v)
        items.append({groupkey(c,r['local_track_id']):r for r in source if groupkey(c,r['local_track_id']) in v})
    del net;free();stamp('osnet')
    tick('3/5　多帧外观与空间一致性')
    if all(items):
        import appearance101 as transformer
        enc=transformer.model()
        visual=[transformer.extract(enc,group,c,stream.read_time)[0] for stream,c,group in zip(streams,cams,items)]
        del enc;free()
    else:visual=[{},{}]
    geometry=calibs if mode in ('overlap','transit','epipolar') else None
    if mode=='epipolar' and not calibs:raise ValueError('极线模式需要两路相机标定')
    z=evidence('unseen',cams,items,app,visual,geometry,None,'overlap' if mode=='epipolar' else mode)
    z.update(build_context(items,app,visual,geometry))
    hint=None;support=z
    if ranking=='trained':
        from metric_local101 import estimate
        base,screen,hint,head=estimate(items,app,visual,cams,geometry,mode)
        profile=('generic' if mode=='overlap' else 'uncalibrated') if geometry else 'auto'
    elif mode=='epipolar':
        from geometry101 import soft_route,consistency
        profile='generic'
        config=spec['selection']['unseen']
        vision_only=make_route(z,'unseen',dict(method='visual',dino=.4))
        orig=integrate(z,'unseen',config)
        base=soft_route(z,items,vision_only,calibs,config,'overlap',orig)
        strength,n=consistency(*items,calibs)
        support=dict(z,world=strength,sync=np.zeros_like(strength),coincident=n)
    elif mode=='overlap' and calibs:
        profile='generic'
        base=integrate(z,'unseen',spec['selection']['unseen'])
    elif mode=='auto':
        profile='auto'
        vision_only=make_route(z,'unseen',dict(method='visual',dino=.4))
        base,hint=auto_no_calibration(z,vision_only,spec['selection']['unseen'])
    elif mode=='selfmap':
        from selfmap101 import infer
        registration=load(D/'design/selfmap.json')
        must(D/'code/selfmap101.py',registration['code']['selfmap101'])
        profile='auto'
        alternatives,hint=infer(z,items,spec['selection']['unseen'])
        base=alternatives[registration['name']]
    elif mode=='transit' and calibs:
        from portable101 import rules
        profile='uncalibrated'
        must(D/'code/portable101.py',load(D/'design/extension_policy.json')['code']['portable101'])
        vision_only=make_route(z,'unseen',dict(method='visual',dino=.4))
        _,base,_=rules(z,items,vision_only,spec['selection']['unseen'],'transit',calibs,load(D/'design/travel_prior.json')['median_speed'])
    elif mode in ('overlap','transit'):
        profile='uncalibrated'
        config=spec['selection']['unseen']
        base=bridge(make_route(z,'unseen',dict(method='visual',dino=.4))+config['tm']*z['time'],z,config['bridge'])
    else:
        profile='appearance'
        base=make_route(z,'unseen',dict(method='visual',dino=.4))
    stamp('visual_geometry')
    note=[]
    if ranking=='trained':
        note.append('使用在开发序列学习的外观与时空权重。步态比较采用四段身体轮廓的分区得分，复核提示仍要求原规则支持。')
    if detector!='standard':
        sides='、'.join(f'{k} 采用{("远景" if r["selected"]=="detail" else "标准")}检测（{r["side"]} 像素）' for k,r in zip('AB',dispatch))
        note.append(sides+'。输入长边按归一化画面计算。')
    if mode=='epipolar':note.append('在同步重叠视野中，用多帧极线约束核对位置。几何相容的候选仍需人工复核。')
    if rate<9.999:note.append('输入帧率低于 10 Hz，未复制观察帧。步态已停用，跟踪参数仍按 10 Hz 设计。')
    if not all(items):note.append('至少一路没有可检索的轨迹，保留单镜输出。')
    if not geometry:note.append('本次检索不依赖相机标定文件。')
    if hint is not None:
        note.append('双向外观候选中有足够的同时出现证据，启用了时间约束。' if hint['enabled'] else '同时出现的证据不足，基础排序仅使用外观。')
        if mode=='selfmap' and hint['enabled']:
            note.append(f"共有 {hint['anchors_for_map']} 对轨迹可供估计画面映射。{hint['scored']} 个候选对获得额外空间评分，估计时未使用被比较的两条轨迹坐标。" if hint['scored'] else '共同轨迹不足或拟合不稳定，未加入画面映射得分。')
    if mode=='unspecified':note.append('未假定时钟同步或机位拓扑，仅使用外观进行基础检索。')
    if calibs and mode=='transit':note.append('已用标定估计轨迹端点和行进方向。通行速度先验来自原场景，在新环境仅作参考。')
    if calibs and not geometry:note.append('当前模式忽略已提供的相机标定。')
    enabled=gait!='off' and rate>=9.999 and all(items) and len(ids)>=24
    tick('4/5　步态窗口质量检查' if enabled else '4/5　跳过步态，保留外观和可用时空证据')
    metrics=[];g=np.full_like(base,np.nan);q=np.zeros_like(base)
    if enabled:
        import silhouette101 as sil
        import gait101 as gaitnet
        seg=sil.create();packets=[]
        for group,c,stream in zip(items,cams,streams):
            info,arrays=sil.process(seg,group,c,stream.read_time,size,True)
            metrics.append(info);packets.append(arrays)
        del seg;free()
        if all(len(x['keys']) for x in packets):
            enc=gaitnet.create();vecs=[gaitnet.encode(enc,x,False) for x in packets]
            moments,q=gait_matrix([list(v) for v in items],vecs,'multi')
            g=moments[0];del enc;free()
        else:note.append('至少一路缺乏合格的步态片段，排序保持不变。')
        del packets
    elif len(ids)<24:note.append('时段不足 24 个采样点，未提取步态。')
    stamp('gait');tick('5/5　双向检索、候选复核与匿名轨迹')
    scale=get_scale(spec,'unseen',profile,size,'multi')
    first=ordinary(base)
    if ranking=='trained' and enabled and np.isfinite(g).any():
        from metric_local101 import gait_rerank
        reranked=gait_rerank(base,[list(v) for v in items],vecs,head)
    else:reranked=ranked(base,g,q,scale) if enabled else first
    final=reranked if gait=='rerank' else first
    rec=gate(screen if ranking=='trained' else base,final,support,'unseen',profile=='generic')
    names=[{groupkey(c,row['local_track_id']):f'{letter}{i+1:03d}' for i,row in enumerate(group)}
        for c,group,letter in zip(cams,groups,'AB')]
    pool=[[names[t][k] for k in items[t]] for t in (0,1)]
    traces=[];positions=[]
    for ix,(stream,c,tracks,tag) in enumerate(zip(streams,cams,groups,'AB')):
        for track in tracks:
            name=names[ix][groupkey(c,track['local_track_id'])];traj=[]
            for r in track['observations']:
                f=int(r['frame_idx']);source=int(stream.source[f]);a,b,u,v=stream.original_box(r['bbox_xyxy'])
                t=round(f/rate,6)
                positions.append(dict(camera=tag,track=name,time_seconds=t,source_frame_index=source,
                       x1=a,y1=b,x2=u,y2=v,confidence=round(float(r['conf']),5),interpolated=int(r.get('interpolated',False))))
                traj.append([t,round((a+u)*.5/stream.width,5),round(v/stream.height,5),
                             round((u-a)/stream.width,5),round((v-b)/stream.height,5),int(r.get('interpolated',False))])
            traces.append(dict(id=name,side=ix,points=traj,searchable=name in pool[ix]))
    proposals=[];counts=Counter()
    for side in (0,1):
        base_rank=first[side];adj=reranked[side]
        validity=directions(np.isfinite(g)&(certainty(q)>0))[side]
        for i,name in enumerate(pool[side]):
            gal=pool[1-side];row=base_rank[i]
            if not len(row):continue
            best=row[0];new=adj[i,0];chosen=final[side][i,0]
            valid=validity[i]
            if not enabled:state='off'
            elif ranking!='trained' and not scale['enabled']:state='scale'
            elif not valid[best]:state='missing'
            elif int(valid[row[:5]].sum())<2:state='single'
            elif best==new:state='same'
            else:state='different'
            counts[state]+=1
            proposals.append(dict(query=name,base=gal[best],gait=gal[new],display=gal[chosen],state=state,
                recommended=bool(directions(rec)[side][i,chosen]),reid_similarity=round(float(directions(z['raw'])[side][i,chosen]),4),
                candidates=' '.join(gal[k] for k in final[side][i,:5])))
    link_support=pair_evidence(items,pool,final,base,screen if ranking=='trained' else base,z,geometry,mode)
    stamp('rank')
    return dict(version='B10.1',streams=[src.describe() for src in streams],sample_rate=rate,seconds=round(len(ids)/rate,3),
       frames=len(ids),mode=mode,profile=profile,clock_hint=hint,gait=gait,gait_enabled=bool(enabled),size=size,notes=note,boxes=nbox,
       ranking=ranking,detector=detector,detection_routes=dispatch,track_counts=list(map(len,groups)),eligible=list(map(len,items)),paired_candidates=int(rec.sum()),status=dict(counts),
       gait_summary=metrics,seconds_by_step=stages,link_support=link_support,created=now()),proposals,traces,positions
def save_demo(dest,meta,proposals,traces,positions):
    from review101 import render
    from flow101 import occupancy
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if any(dest.iterdir()):raise ValueError('输出目录已有其他文件，请另选一个新目录')
    save(dest/'summary.json',meta)
    _,rows=occupancy(traces,meta['frames'],meta['sample_rate'])
    emit(dest/'regions.csv',rows)
    if proposals:emit(dest/'candidates.csv',proposals)
    if positions:emit(dest/'trajectories.csv',positions)
    render(dest/'index.html',meta,proposals,traces)
    tick('处理完成 '+str(dest/'index.html'))
def main():
    a=argparse.ArgumentParser(description='两路本地视频或连续图片目录。只产出片段内匿名轨迹和跨镜推荐。')
    a.add_argument('a');a.add_argument('b');a.add_argument('--output',type=Path)
    a.add_argument('--fps-a',type=float);a.add_argument('--fps-b',type=float)
    a.add_argument('--start-a',type=float,default=0.);a.add_argument('--start-b',type=float,default=0.)
    a.add_argument('--seconds',type=float,default=60.)
    a.add_argument('--mode',choices=('auto','overlap','transit','unspecified','selfmap','epipolar'),default='auto')
    a.add_argument('--detector',choices=('standard','adaptive','detail'),default='standard')
    a.add_argument('--ranking',choices=('fixed','trained'),default='fixed')
    a.add_argument('--calib-a');a.add_argument('--calib-b')
    a.add_argument('--size',type=int,choices=[320,512],default=320)
    a.add_argument('--gait',choices=('compare','rerank','off'),default='compare')
    a.add_argument('--validate-only',action='store_true');a.add_argument('--open',action='store_true')
    opt=a.parse_args()
    if opt.ranking=='trained':
        if opt.mode in ('epipolar','unspecified'):a.error('学习权重适用于自动、无标定自动对齐、已标定重叠或通行机位')
        if opt.mode in ('overlap','transit') and not (opt.calib_a and opt.calib_b):a.error('有标定学习模式需要两份标定。无标定可选择自动模式。')
        if opt.size!=320:a.error('学习模式使用固定的 320 像素分割输入')
    if opt.mode=='epipolar' and not (opt.calib_a and opt.calib_b):a.error('极线模式需要同步重叠画面和两路标定文件')
    if opt.detector!='standard':
        from localfront101 import local_policy
        local_policy()
    dest=opt.output or (W/'demo'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):raise SystemExit('为保护已有结果，请指定空的输出目录')
    tick('正在检查两路输入及时间轴')
    with TemporaryDirectory(prefix='incoming_',dir=W) as tmp:
        streams,ids,rate,calibs=prepare_pair([opt.a,opt.b],tmp,opt.seconds,(opt.start_a,opt.start_b),(opt.fps_a,opt.fps_b),(opt.calib_a,opt.calib_b))
        mode=opt.mode if opt.mode!='auto' else ('overlap' if calibs else 'auto')
        tick(f'共同采样 {len(ids)} 个时刻，每秒 {rate:.3g} 帧，模式 {mode}')
        if opt.validate_only:
            for stream in streams:
                for i in (0,len(ids)-1):assert stream.load(i).shape==(1080,1920,3)
            tick('两路输入解码检查通过，没有执行模型推理')
            return
        spec=load(CONFIG);check_spec(spec)
        output=evaluate_stream(streams,ids,rate,calibs,mode,spec,gait=opt.gait,size=opt.size,detector=opt.detector,ranking=opt.ranking)
    save_demo(dest,*output)
    if opt.open:os.startfile(str((dest/'index.html').resolve()))
if __name__=='__main__':main()
