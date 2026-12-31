"""Independent structural tests. All numeric fixtures are synthetic."""
import unittest
import numpy as np
from windows10 import select
from geometry10 import track_reference,fill_upper_holes
from rank10 import *

class Integrity(unittest.TestCase):
    def test_geometry(self):
        class Simple:
            def __init__(self,t):self.xyxy=self;self.t=t
            def numpy(self):return self.t
            def __len__(self):return len(self.t)
            @property
            def boxes(self):return self
        b=np.array([0,0,100,100])
        box=Simple(np.array([[20,10,80,90.]]))
        prior=np.array([.7,.9,0.,.05])
        self.assertTrue(np.allclose(track_reference([(0,b,box)]*12,prior),[.62,.82,0,.01]))
        self.assertTrue(np.allclose(track_reference([(0,b,box)]*11,prior),prior))
        two=Simple(np.repeat(box.t,2,axis=0))
        self.assertTrue(np.allclose(track_reference([(0,b,two)]*20,prior),prior))
    def test_select(self):
        t={'observations':[dict(source_frame=i,bbox_xyxy=(40+2*i,70,80+2*i,170)) for i in range(60)]}
        self.assertEqual([x['source_frame'] for x in select(t)],list(range(30)))
        for x in t['observations'][:30]:x['interpolated']=True
        self.assertEqual([x['source_frame'] for x in select(t)],list(range(30,60)))
        self.assertFalse(select({'observations':t['observations'][30:53]}))
        t['observations'][39]['interpolated']=t['observations'][40]['interpolated']=True
        self.assertFalse(select(t))
    def test_silhouette_holes(self):
        a=np.zeros((100,90),np.uint8);a[5:95,15:65]=1
        a[10:20,25:35]=0;a[65:78,25:35]=0;a[25:30,12:20]=0
        b=fill_upper_holes(a)
        self.assertTrue(b[12,26]);self.assertFalse(b[74,26]);self.assertFalse(b[26,19])
        self.assertEqual(int(b.sum()-a.sum()),100)
    def test_distance(self):
        r=np.random.default_rng(77)
        a,b=[r.standard_normal((n,256,16)).astype('float32') for n in [3,6]]
        expected=-np.linalg.norm(a[:,None].astype(float)-b[None].astype(float),axis=2).mean(axis=2)
        self.assertTrue(np.allclose(distances(a,b),expected))
        self.assertTrue(np.allclose(distances(a,b),distances(b,a).T))
        u,v=a.reshape(3,-1),b.reshape(6,-1)
        self.assertTrue(np.allclose(gei_distance(u,v),-np.sqrt(np.mean((u[:,None]-v[None])**2,axis=-1))))
    def test_scale(self):
        self.assertFalse(scales([(2,2)]*9)['enabled'])
        self.assertFalse(scales([(2,0)]*10)['enabled'])
        self.assertTrue(scales([(2,2)]*10)['enabled'])
        self.assertAlmostEqual(scales([(2,3)]*10+[(20,22)])['sg'],3.)
    def test_joint_invariants(self):
        rng=np.random.default_rng(1002)
        for cnt in range(45):
            b=rng.normal(size=cnt);g=rng.normal(size=(8,cnt));raw=np.argsort(-b,kind='stable')
            for enabled in (False,True):
                sc=scales([(1,1)]*(11 if enabled else 6));cfg={'ordered':sc,'gei':sc}
                v=rng.random(cnt)<.65;st=v & (rng.random(cnt)<.60)
                order,why=predict_row(b,g,v,st,cfg)
                self.assertTrue((np.sort(order,axis=1)==np.arange(cnt)).all())
                self.assertTrue((np.sort(order[:,:5],axis=1)==np.sort(raw[:5])).all())
                self.assertTrue((order[:,5:]==raw[5:]).all())
                self.assertTrue((order[:,~v[raw]]==raw[~v[raw]]).all())
                if why!='active':self.assertTrue((order==raw).all())
                self.assertTrue((order[-1,~st[raw]]==raw[~st[raw]]).all())
    def test_score_bound(self):
        b=np.asarray([3.,1.,0.,-.1,-.6,8.e-5]);g=np.asarray([-100.,101.,2.,1.,.5,5.])
        self.assertEqual(rerank(b,g,np.ones(len(b),bool),1.,.01)[0],0)
if __name__=='__main__':unittest.main()
