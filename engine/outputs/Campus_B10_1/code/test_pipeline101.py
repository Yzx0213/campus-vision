"""Synthetic mathematical and API checks. No SCOUT clips or identities are used."""
import unittest
from predict101 import *
from flow101 import occupancy
from partial101 import runs
from incoming101 import Stream,calibration
from tempfile import TemporaryDirectory
from score101 import quick,ordering,find_rank
from evaluate101 import counts
def dummy(n,m):
    rng=np.random.default_rng(51)
    z={k:rng.random((n,m)) for k in ['raw','os','dino','dino_raw','palette','world','spatial','support','count','coincident','visible','sync','base','time','gap','journey','implausible']}
    z['left']=np.zeros((n,n));z['right']=np.zeros((m,m))
    z['time']=1/(1+(np.maximum(z['gap'],0)/2.)**2)
    gg={};scale={};spec={'selection':{},'initial':{},'sizes':[320,512],'scales':{},'rescue':True,'travel':dict(blend=.5,weight=.1,penalty=.1)}
    for sz in spec['sizes']:
        for pol in included_policies(sz,spec):
            g=rng.normal(size=(7,n,m));q=rng.random((n,m));g[:,q<.205]=np.nan
            gg[sz,pol]=g,q
            for route in ('reference','proposed','generic','uncalibrated','auto','travel','appearance'):
                scale[f'{route}/{sz}/{pol}']=dict(enabled=True,sb=.24,sg=1.)
    for scene in (*KNOWN,'unseen'):
        spec['scales'][scene]=scale
        cfg=dict(method='blend',dino=.4,tm=.065,space=.33,sync=.22,bridge=.78)
        spec['selection'][scene]=spec['initial'][scene]=cfg
    return z,gg,spec
class Pipeline(unittest.TestCase):
    def test_full_gallery_and_zeros(self):
        for n,m in ((0,0),(0,3),(4,0),(1,1),(7,14),(31,29)):
            z,gg,spec=dummy(n,m)
            for scene in ('new34','plaza','corridor'):
                orders,gates,aux,base=predict(z,gg,scene,spec,spec['sizes'])
                for name,(a,b) in orders.items():
                    self.assertEqual(a.shape,(n,m));self.assertEqual(b.shape,(m,n))
                for gate_ in gates.values():
                    self.assertTrue((gate_.sum(0)<=1).all() and (gate_.sum(1)<=1).all())
                for method in ('quality_multi','quality_multi_hq','quality_rescue','still','shuffle1'):
                    for a,b in zip(orders[method],orders['proposed']):
                        np.testing.assert_array_equal(np.sort(a[:,:5],axis=1),np.sort(b[:,:5],axis=1))
                        np.testing.assert_array_equal(a[:,5:],b[:,5:])
    def test_weak_clock_guard(self):
        z=dict(raw=np.eye(8),gap=np.where(np.eye(8),-3.,12.))
        self.assertTrue(overlap_hint(z,z['raw'])['enabled'])
        z['gap'][:]=0.
        self.assertFalse(overlap_hint(z,z['raw'])['enabled'])
        z['gap'][:]=4.
        self.assertFalse(overlap_hint(z,z['raw'])['enabled'])
    def test_label_zero_unmapped_and_multiple(self):
        y=[np.array([0,7,-1]),np.array([0,0,-1,9])]
        orders=ordinary(np.array([[0,3,4,1],[1,2,3,4],[2,4,5,6]]))
        got=quick(y,orders)
        self.assertEqual(list(got[:3]),[3,0,3])
        expected=(1./2+2./4)/2.+1./3+1./2
        self.assertAlmostEqual(got[3],expected)
        self.assertEqual(find_rank(np.array([False,False]),np.array([0,1])),(0,0.))
    def test_lower_fps_and_region_accounting(self):
        samples=[{'side':0,'id':'A001','points':[[0,.5,.5,.1,.2,0],[.1,.3,.3,.2,.4,1],[.3,1.,1.,.1,.4,0]]}]
        zones,rows=occupancy(samples,3,7.5)
        self.assertEqual(zones[0]['occupancy'][9],[1,0,1])
        self.assertEqual(zones[1]['tracks'][9],0)
        self.assertAlmostEqual(rows[9]['track_seconds'],.267)
        self.assertEqual(rows[8]['tracklets'],1)
    def test_secondary_continuity(self):
        self.assertEqual(runs(list(range(15))),[])
        self.assertEqual(len(runs(list(range(16)))),1)
        self.assertEqual(len(runs(list(range(10))+list(range(13,27)))),0)
        with self.assertRaises(ValueError):runs([1]*21)
    def test_bad_resolution_rejected(self):
        with TemporaryDirectory() as t:
            f=Path(t)/'k.json'
            save(f,dict(K=np.eye(3).tolist(),R=np.eye(3).tolist(),T=[1,0,0],dist=[0]*5,image_size=[1920,1080]))
            with self.assertRaises(ValueError):calibration(f,Stream(Path('x'),10.,640,480,100))
    def test_live_render_does_not_read_annotations(self):
        # Model entrypoints have no benchmark label loader. Shared functions are exercised with empty inputs.
        for name in ('demo101','incoming101','silhouette101','vision101','predict101','partial101','context101','gait101','quality101','appearance101','matrix101'):
            src=(D/'code'/f'{name}.py').read_text(encoding='utf-8')
            for token in ('from score101','load_scout_mot_gt(','gt_id','/annotations/','from evaluate101'):
                self.assertNotIn(token,src)
if __name__=='__main__':unittest.main()
