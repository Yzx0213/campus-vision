"""Add back the other validation block. No new training, predictions or annotations."""
from vision101 import *
def main():
    net=None
    for s,scene,cams in clips('supp'):
        for c in cams:
            path=desc_path(s,c);tp=tracks_path(s,c)
            source=load(tp)['tracklets'];ids=sample(s,c)
            assert all(ids[o['frame_idx']]==o['source_frame'] for t in source for o in t['observations'])
            if not path.exists():
                if net is None:net=appearance.setup_net()
                vec=embeddings(net,source,ids,c,lambda i:frame(s,c,ids[i]))
                npz(path,sha=sha(tp),code=sha(PRE/'scripts/b9_descriptors.py'),keys=np.array(list(vec),dtype='U64'),
                    features=np.stack(list(vec.values())) if vec else np.empty((0,2824),'float32'))
            print('SUPPLEMENT',s,c,len(source),len(selected(s,c)),flush=True)
if __name__=='__main__':main()
