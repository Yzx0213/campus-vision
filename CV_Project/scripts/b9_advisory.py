"""Advisory links. Keep matching output and human decisions separate.
Evaluate only after constructing proposals. Do not use identity labels in the UI.
"""
from b9_retrieval import *
from src.association.recovery import suggestions

def archive(scene,v):
    tr,desc=scene_data(scene,'test',v)
    bk=Bank(scene,tr,desc,load(B/'priors.json'),reference(scene))
    if v=='B9':
        result=proposals(bk,verify_search()[scene])
        assert result==load(N/f'candidates/test_{scene}_B9.json')
    else:
        path=ROOT/f'outputs/scout_{scene}_b8/phase2_association/b8_search.json'
        original=load(path)
        rule=load(B/'route_lock.json')['choices'][scene]
        result=proposals(bk,dict(weights=dict(mode='reference'),gates=rule['gates'],auto=rule['auto_merge']))
        assert [(k,[x['key'] for x in row]) for k,row in sorted(result['top5'].items())]==[(k,[x['key'] for x in row]) for k,row in sorted(original['top5'].items())]
        def accepted(p):return {(r['a'],r['b']) for r in p['mutual'] if r['accept']}
        assert accepted(result)==accepted(original)
    return result

def score(parts):
    stats=[];(N/'advice').mkdir(exist_ok=True)
    for s in parts:
        for v in ['B8','B9']:
            for scene in PAIRS:
                tr,d=scene_data(scene,s,v)
                candidates={}
                for group in tr.values():candidates.update(suggestions(group,d))
                if s=='test':
                    record=dict(search=archive(scene,v),lost=candidates)
                    dump(N/f'advice/{scene}_{v}.json',record)
                g={k:truth(int(k.split('_')[1]),s) for k in tr}
                mapped=map_tracklets_to_gt(tr,g,iou_thresh=.50,min_match_ratio=.30)
                for cam,group in tr.items():
                    # Count abstentions as misses when a mapped continuation exists within the time horizon.
                    opportunities=any_match=hit1=hit3=shown=supported=agree=marked=0
                    for t in group:
                        k=t.tracklet_key
                        found=candidates[k];label=mapped.get(k)
                        if found:shown+=1
                        if found and found[0]['evidence']=='supported':
                            supported+=1
                            other=mapped.get(found[0]['key'])
                            if label is not None and other is not None:
                                marked+=1;agree+=int(other==label)
                        eligible={u.tracklet_key for u in group if label is not None and 1<=u.start_frame-t.end_frame<=80 and mapped.get(u.tracklet_key)==label}
                        if not eligible:continue
                        opportunities+=1;any_match+=int(bool(found))
                        hit1+=int(bool(found) and found[0]['key'] in eligible)
                        hit3+=int(any(r['key'] in eligible for r in found))
                    stats.append(dict(part=s,version=v,cam=cam,tracks=len(group),shown=shown,opportunities=opportunities,offered=any_match,
                        hit1=hit1,hit3=hit3,supported=supported,comparable=marked,agree=agree))
        write_csv(N/'recovery.csv',stats)
        print('ADVISORY',s,flush=True)
    print('SUPPORT SCORED',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parts',nargs='+',default=BENCH)
    score(p.parse_args().parts)
