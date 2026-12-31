"""Synthetic unit tests for uncertainty, recovery, splits, event counts and conservative linking."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))
from src.association.route_search import Evidence
from src.association.multiview import Bank,proposals,score_views,shared_motion
from src.association.recovery import suggestions
from src.tracking.stable import constrained_links,stable
from src.tracking.bidirectional import merge
from src.data_manager.schemas import Tracklet,TrackObservation
from b9_quick import match_stats
from b9_support import separated,sids,EXTRA
from b9_render import thumbnail
def track(c,k,start=0,duration=12,x=200):
    return Tracklet(camera_id=f'cam_{c}',local_track_id=k,observations=[TrackObservation(frame_idx=i,source_frame=500+i,timestamp_sec=i/10.,bbox_xyxy=(x+i,220,x+i+50,380),conf=.9) for i in range(start,start+duration)])
def synthetic_pair(scene='plaza',disagree=False,weak=False):
    g=[[track(i,1),track(i,2,x=900)] for i in [23,24]]
    mat=np.array([[.91,.40],[.28,.88]])
    e=Evidence(scene,g,mat,mat,np.eye(2),np.eye(2),np.eye(2)*(3 if weak else 16))
    bk=SimpleNamespace(e=e,reference=mat[:,::-1] if disagree else mat,score=lambda:mat,views=mat,palette=mat,direction=mat)
    return proposals(bk,dict(weights={},gates=dict(min_support=9,min_margin=.045,min_geometry=.48,min_affinity=.74),auto=True))
class RetrievalTests(unittest.TestCase):
    def test_two_way_non_conflict(self):
        r=synthetic_pair()
        self.assertEqual(sum(x['accept'] for x in r['mutual']),2)
        self.assertTrue(all(v[0]['level']=='prediction' and v[1]['level']=='weak' for v in r['top5'].values()))
    def test_no_corridor_merge(self):
        self.assertFalse(any(p['accept'] for p in synthetic_pair('corridor')['mutual']))
    def test_no_disagreement_merge(self):
        r=synthetic_pair(disagree=True)
        self.assertTrue(all(not p['accept'] for p in r['mutual']))
        self.assertTrue(all(p[0]['level']=='review' for p in r['top5'].values()))
    def test_low_support(self):
        self.assertFalse(any(p['accept'] for p in synthetic_pair(weak=True)['mutual']))
    def test_empty_gallery(self):
        t=track(23,1)
        bk=Bank('plaza',dict(cam_23=[t],cam_24=[]),{t.tracklet_key:np.ones(2824)},{},{})
        self.assertEqual(bk.score(mode='multi').shape,(1,0))
    def test_finite(self):
        z=score_views(np.zeros((2,2824)),np.zeros((3,2824)))
        self.assertEqual(z.shape,(2,3));self.assertTrue(np.isfinite(z).all())
    def test_motion(self):
        t=np.arange(20);a=np.c_[t/100.,t/60.]
        d=shared_motion([(t,a)],[(t,a),(t,-a),(t+50,a)])
        self.assertGreater(d[0,0],.95);self.assertLess(d[0,1],-.95);self.assertEqual(d[0,2],0.)
class RecoveryTests(unittest.TestCase):
    def test_mixed_cameras(self):
        with self.assertRaises(ValueError):suggestions([track(12,1),track(15,2,16)],{})
    def test_empty(self):
        self.assertEqual(suggestions([],{}),{})
    def test_no_past_or_overlap(self):
        a=track(12,1,10)
        r=suggestions([a,track(12,2,11),track(12,3,0),track(12,4,102)],{})
        self.assertEqual(r[a.tracklet_key],[])
    def test_one_gap_and_ranking(self):
        group=[track(12,i+1,start) for i,start in enumerate([0,14,15,17,21,23])]
        vec=np.zeros(2824);vec[0]=vec[-1]=1
        results=suggestions(group,{t.tracklet_key:vec for t in group})
        r=results[group[0].tracklet_key]
        self.assertEqual(len(r),3)
        self.assertEqual(r[0]['gap_frames'],2);self.assertAlmostEqual(r[0]['gap_seconds'],.2)
        self.assertEqual(r[0]['evidence'],'supported')
        self.assertEqual([t.local_track_id for t in group],[1,2,3,4,5,6])
    def test_no_descriptor(self):
        r=suggestions([track(12,1),track(12,2,12)],{})
        self.assertEqual(r['cam_12:T1'][0]['evidence'],'weak')
    def test_head_mask(self):
        pic=thumbnail(np.full((200,100,3),255,np.uint8),[0,0,100,200])
        self.assertEqual(pic.shape,(176,100,3));self.assertLess(int(pic[18,50].max()),90)
class PolicyTests(unittest.TestCase):
    def test_block_definition(self):
        box=[20,20,70,100]
        g={i:[dict(gt_id=1,bbox_xyxy=box)] for i in range(100)}
        items=[dict(frame_idx=i,bbox_xyxy=box,interpolated=(i==15)) for i in range(90)]
        a=match_stats(g,[dict(observations=items[:60]),dict(observations=items[60:])])
        self.assertEqual([a[k] for k in ['windows','clean','measured','IDSW','changed','FN']],[2,1,0,1,1,10])
    def test_ambiguous(self):
        mat=np.array([[0.,.90,.89],[0.,0.,0.],[0.,0.,0.]])
        self.assertEqual(constrained_links(mat,.2),[])
        mat[0,2]=.3
        self.assertEqual(constrained_links(mat,.2),[(0,1,.90)])
    def test_empty(self):
        self.assertEqual(stable([],[],np.empty((0,5)),{}),[])
    def test_time_overlap_rejected(self):
        t=[dict(observations=[dict(frame_idx=i)]) for i in (8,3)]
        with self.assertRaises(ValueError):merge(t,[(0,1,.88)],0)
    def test_windows(self):
        separated()
        self.assertEqual(4*sum(len(sids(12,k)) for k in EXTRA),3160)
if __name__=='__main__':unittest.main()
