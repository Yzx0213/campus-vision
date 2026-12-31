"""Two optional detector routes for offline local files. No reference labels are needed."""
from common101 import *
def local_policy():
    from detailfront101 import get_policy
    try:
        cfg=get_policy()
        if cfg['tracker'] not in ('common','native','lenient') or cfg['side'] not in (1280,1536,1920):
            raise ValueError('invalid detector policy')
        return cfg
    except FileNotFoundError as e:
        raise ValueError('远景模式需要完整的组内运行包和对应的远景权重，请检查安装或切换到标准检测。') from e
def pick(kind,stat,threshold):
    if kind not in ('standard','adaptive','detail'):raise ValueError(kind)
    return kind=='detail' or (kind=='adaptive' and stat>=threshold)
def analyze(cams,streams,ids,kind,free,tick):
    import vision101 as vision
    import detailfront101 as detail
    policy=local_policy() if kind!='standard' else dict(cut=1.01,side=960,tracker='common')
    groups=[None]*len(cams);counts=[0]*len(cams);routes=[{} for c in cams]
    def report(i,pred,n,large):
        groups[i]=pred;counts[i]=int(n)
        routes[i].update(selected='detail' if large else 'standard',side=policy['side'] if large else 960,
                         tracker=policy['tracker'] if large else 'common')
        tick(f'机位 {"AB"[i]} 完成，输入长边 {routes[i]["side"]} 像素，共 {len(pred)} 条轨迹')
    if kind=='detail' or (kind=='adaptive' and policy['cut']<=1.):
        model=detail.network(detail.HQFILE,policy['side'])
        for i,(c,stream) in enumerate(zip(cams,streams)):
            # Use the same batched detector outputs as the locked experiment.
            raw=detail.detection(model,ids,stream.load,policy['side'])
            freq,small,sampled=detail.statistic(raw,len(ids))
            routes[i].update(fraction=round(freq,6),small=small,sampled=sampled,threshold=policy['cut'])
            if pick(kind,freq,policy['cut']):
                boxes=detail.filtered(raw)
                report(i,detail.tracking(boxes,ids,c,policy['tracker']),len(boxes),True)
            del raw
        del model;free()
    if any(group is None for group in groups):
        model=vision.create_detector()
        for i,(c,stream) in enumerate(zip(cams,streams)):
            if groups[i] is not None:continue
            boxes=vision.infer(model,ids,stream.load)
            report(i,vision.track(boxes,ids,c),len(boxes),False)
        del model;free()
    return groups,counts,routes
