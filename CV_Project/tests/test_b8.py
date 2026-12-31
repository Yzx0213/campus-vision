"""B8 integrity and behavior checks with synthetic trajectories only."""
from pathlib import Path
import sys,unittest,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))
from src.association.route_search import build,links,Evidence
from src.association.route_groups import group_tracks
from src.tracking.continuous import records,_smooth
from src.data_manager.schemas import Tracklet,TrackObservation
from b8_review import decisions,HEADER,read_sheet
from b8_render import thumbnail
from b8_display import align

def tr(c,tid,start=0,end=10,x=700):
    return Tracklet(camera_id=f'cam_{c}',local_track_id=tid,
        observations=[TrackObservation(frame_idx=i,source_frame=i,timestamp_sec=.1*i,bbox_xyxy=(x,300,x+50,420),conf=.8) for i in range(start,end)])
def items():
    a,b,u,v=tr(23,1),tr(23,2,x=1100),tr(24,3),tr(24,4,x=1100)
    return [a,b],[u,v]
def evidence():
    a,b=items();return Evidence('plaza',[a,b],np.array([[.88,.30],[.22,.93]]),np.eye(2),np.eye(2),np.eye(2),np.eye(2)*10)
gates=dict(min_affinity=.70,min_margin=.08,min_geometry=.5,min_support=8)

class RouteTests(unittest.TestCase):
    def test_empty_gallery(self):
        e=build('plaza',{'cam_23':[tr(23,1)],'cam_24':[]},{'cam_23:T1':np.ones(4)},{})
        self.assertEqual(e.raw.shape,(1,0));self.assertEqual(links(e,e.score(),**gates),[])
    def test_identity_homography(self):
        a,b=items()
        prior={'plaza':dict(forward=np.eye(3)),'time':dict(plaza=dict(overlap=True,median_gap_sec=-3,width_sec=2))}
        e=build('plaza',dict(cam_23=a,cam_24=b),{t.tracklet_key:np.ones(3) for t in a+b},prior)
        np.testing.assert_allclose(e.spatial.diagonal(),1.)
        self.assertLess(e.spatial[0,1],.1)
        self.assertTrue(all(x['accept'] for x in links(e,e.score(weight=.4),**gates)))
    def test_overlapping_people_in_disjoint_views(self):
        a,b=tr(12,1),tr(15,1)
        prior=dict(portal={s:dict(median=[4.4,.47,.03,.96,.34]) for s in ['out12','out15']},
                   time=dict(corridor=dict(overlap=False,median_gap_sec=4.4,width_sec=2)))
        e=build('corridor',dict(cam_12=[a],cam_15=[b]),{t.tracklet_key:np.ones(3) for t in [a,b]},prior)
        self.assertEqual(e.support[0,0],0)
    def test_include_distractors(self):
        e=evidence()
        for name in [{},dict(center=.4,weight=.3,local=.4,reciprocal=.2)]:
            self.assertEqual(e.score(**name).shape,(2,2))
        self.assertTrue(np.allclose(e.score(),e.raw))
    def test_reciprocal_margin(self):
        e=evidence();hits=links(e,np.array([[.75,.74],[.10,.75]]),**gates)
        self.assertTrue(hits);self.assertFalse(any(d['accept'] for d in hits))
    def test_no_automatic_tie(self):
        e=evidence()
        self.assertFalse(any(x['accept'] for x in links(e,np.ones((2,2)),**gates)))
    def test_no_physical_support(self):
        e=evidence();e.support[0,:]=0
        hits=links(e,e.score(),**gates)
        self.assertEqual([h['accept'] for h in hits],[False,True])
    def test_groups_no_duplicate(self):
        e=evidence();pairs=links(e,e.score(),**gates);a,b=e.tracks
        em={t.tracklet_key:np.ones(5) for t in a+b}
        groups=group_tracks(dict(cam_23=a,cam_24=b),em,pairs)
        self.assertEqual(len(groups['identities']),2)
        self.assertEqual(len(groups['tracklet_to_anon']),4)
        with self.assertRaises(ValueError):group_tracks(dict(cam_23=a,cam_24=b),em,pairs+pairs)
    def test_abstain_tracks_remain(self):
        a,b=items()
        result=group_tracks(dict(cam_23=a,cam_24=b),{},[])
        self.assertEqual(len(result['identities']),4)
        self.assertFalse(result['links'])

class ContinuityTests(unittest.TestCase):
    def test_no_support_no_interpolation(self):
        self.assertFalse(records([],list(range(10))))
        a=np.array([[i,1,1,10,10,.7] for i in [0,1,2,19,20,21]])
        data=records([a],list(range(22)),fill=14)
        self.assertEqual(len(data[0]['observations']),6)
    def test_linear_motion_unbiased(self):
        a=np.array([[i,i+1,2,i+12,22,.75] for i in range(33)])
        np.testing.assert_allclose(_smooth(a,11,.94),a[:,1:5],atol=1.e-7)
    def test_short_gap_marked_and_supported(self):
        a=np.array([[i,1,1,10,10,.7] for i in [0,1,2,4,5,6]])
        t=records([a],list(range(8)),fill=2)[0]['observations']
        self.assertEqual([r['frame_idx'] for r in t],list(range(7)))
        self.assertEqual([r['frame_idx'] for r in t if r.get('interpolated')],[3])
    def test_alt_track(self):
        t=tr(23,1).to_dict()['observations']
        self.assertEqual(align({'a':t},{'q':t}),{'a':'q'})
        self.assertFalse(align({'a':t},{'q':t[:2]}))
    def test_head_mask(self):
        im=thumbnail(np.full((180,100,3),250,np.uint8),[0,0,100,180])
        self.assertLess(im[:30].max(),100)

class ManualTests(unittest.TestCase):
    def test_conflict(self):
        pair=('plaza','B8','cam_23:T2','cam_24:T3')
        another=(*pair[:3],'cam_24:T4')
        r=[dict(zip(HEADER,['TOKEN',*p,'same'])) for p in (pair,another)]
        with self.assertRaises(ValueError):decisions(r,'TOKEN',{pair,another})
        with self.assertRaises(ValueError):decisions(r[:1],'EXPIRED',{pair})
        r[1]['decision']='unsure'
        self.assertEqual(decisions(r,'TOKEN',{pair,another})[pair],'same')
    def test_unknown_label(self):
        key=('plaza','B8','cam_23:T1','cam_24:T1')
        with self.assertRaises(ValueError):decisions([dict(zip(HEADER,['TOKEN',*key,'model']))],'TOKEN',{key})
    def test_bad_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.csv';p.write_text('a,b',encoding='utf8')
            with self.assertRaises(ValueError):read_sheet(p)

class BackgroundTests(unittest.TestCase):
    def test_background_fails_closed(self):
        from src.analytics.metrics_analytics import _redacted_background
        from unittest.mock import patch
        with patch('src.analytics.metrics_analytics.cv2.VideoCapture') as stream:
            stream.return_value.get.return_value=0
            out=_redacted_background(Path('not-a-source.mp4'),160,90)
            self.assertEqual(out.shape,(90,160,3))
            self.assertTrue(np.all(out==[34,41,56]))
            stream.return_value.release.assert_called_once()
    def test_background_removes_transient_objects(self):
        from src.analytics.metrics_analytics import _redacted_background
        from unittest.mock import patch
        with patch('src.analytics.metrics_analytics.cv2.VideoCapture') as stream:
            stream.return_value.get.return_value=3
            stream.return_value.read.side_effect=[(True,np.full((24,40,3),k,np.uint8)) for k in (20,240,20)]
            out=_redacted_background(Path('sample.mp4'),40,24)
            self.assertTrue(np.all(out==20))

if __name__=='__main__':unittest.main()