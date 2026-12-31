"""For the original test, reuse B7's archived production vectors, as in b7_time_search.
The offline sampler uses rounded boxes and can give a slightly different mAP.
This adapter verifies the exact key set and coordinates before importing descriptors.
"""
from b8_confirm import *

def original():
    records=[]
    for scene,cams in PAIRS.items():
        run=ROOT/f'outputs/scout_{scene}_b7'
        arch=run/'phase2_association/raw_tracklet_embeddings.npz'
        with np.load(arch,allow_pickle=False) as d:
            emb=dict(zip(d['tracklet_keys'].tolist(),d['embeddings']))
        for c in cams:
            dest=feature_path(c,'test','B7')
            ref=path_for(c,'test','B7')
            backup=dest.with_suffix('.sampled.npz')
            tracks=convert(c,load(ref)['tracklets'],ids_for(c,'test'))
            p1=load(run/f'phase1_tracking/tracks_cam_{c}.json')
            old={t['tracklet_key']:t for t in p1['tracklets']}
            keys=[t.tracklet_key for t in tracks if t.tracklet_key in emb]
            assert set(old)=={t.tracklet_key for t in tracks}
            for t in tracks:
                a=old[t.tracklet_key]['observations']
                assert len(a)==t.num_obs and all(o.source_frame==r['source_frame'] and np.allclose(o.bbox_xyxy,r['bbox_xyxy'],atol=.011) for o,r in zip(t.observations,a))
            if dest.exists() and not backup.exists():
                with np.load(dest,allow_pickle=False) as d:
                    if 'origin' not in d.files:backup.write_bytes(dest.read_bytes())
            vectors=np.stack([emb[k] for k in keys])
            tmp=dest.with_suffix('.orig.npz')
            np.savez_compressed(tmp,keys=keys,vectors=vectors,sha=sha(ref),origin=sha(arch))
            tmp.replace(dest)
            records.append(dict(camera=c,features=len(keys),source=arch.relative_to(ROOT).as_posix(),source_sha256=sha(arch)))
    dump(B/'original_test_features.json',records)
    print('Archived B7 production descriptors verified.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true')
    args=p.parse_args()
    original()
    parts=PARTS if args.all else ['test']
    decide(PAIRS,parts,['B7','B8'])
    assess(parts)
    if args.all:
        from b8_apply import evaluate
        evaluate(parts)