"""No images or raw person identifiers are needed for the transfer and fallback invariants."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import selfmap101 as sm
import portable101 as ph
import adaptive_metric101 as linear
from extend101 import gather,anchored
from temporal101 import adjacent,encode
from transfer_metrics101 import save_prediction,read_prediction,check_matrix
from common101 import sha
def scene(n=8):
    # Distinct trajectories and a synthetic, invertible transformation between image planes.
    a={};b={}
    for j in range(n):
        left=[];right=[]
        f=60*j
        for i in range(42):
            t=180.+45.*(j%5)+3.*i
            x=150.+(j%4)*340.+4.*i
            for row,p,v in [(left,x,t),(right,1.06*x+50.,1.06*t+40.)]:
                row.append(dict(source_frame=f+i,bbox_xyxy=[p-21,v,p+21,v+115]))
        a[j]=dict(observations=left);b[j]=dict(observations=right)
    mat=np.eye(n);aa=np.arange(n)*60.
    z={k:mat.copy() for k in ['os','dino','dino_raw','raw','palette','world','sync','visible']}
    z['left']=z['right']=np.zeros_like(mat);z['gap']=(np.abs(aa[:,None]-aa[None,:])-41.)/10.
    return z,[a,b]
class Checks(unittest.TestCase):
    def test_empty(self):
        z,items=scene(0)
        runs,h=sm.infer(z,items,dict(bridge=.78,tm=.065))
        self.assertFalse(h['enabled'])
        for score in runs.values():self.assertEqual(score.shape,(0,0))
    def test_few(self):
        z,items=scene(3);w,d=sm.infer(z,items,dict(bridge=.78,tm=.065))
        self.assertFalse(d['enabled'])
        for score in w.values():np.testing.assert_array_equal(score,w['auto'])
    def test_no_self_alignment(self):
        z,items=scene(8)
        data=sm.simultaneous(*[sm.footprints(r) for r in items])
        ix=np.round(np.linspace(0,41,9)).astype(int)
        src={k:(row[0][ix,1:3],row[1][ix,1:3]) for k,row in data.items()}
        p=sm.fit(src,(0,0));self.assertIsNotNone(p)
        src[0,0]=np.ones((9,2))*90,np.ones((9,2))*105
        q=sm.fit(src,(0,0))
        np.testing.assert_allclose(p[0],q[0])
    def test_auto_enabled(self):
        z,items=scene()
        results,d=sm.infer(z,items,dict(bridge=.78,tm=.065))
        self.assertTrue(d['enabled']);self.assertGreater(d['scored'],0)
        self.assertTrue(np.all(results['selfmap'].diagonal()>results['timed'].diagonal()))
    def test_reject_clock(self):
        z,items=scene();z['gap'][:]=-3.
        runs,d=sm.infer(z,items,dict(bridge=.78,tm=.065))
        self.assertFalse(d['enabled'])
    def test_travel(self):
        start=(0,np.array([0.,0.]),np.array([1.4,0.]),1.)
        end=(4,np.array([5.6,0.]),np.array([1.4,0.]),1.)
        self.assertGreater(ph.journey(start,end,1.4),.98)
        self.assertEqual(ph.journey(end,start,1.4),0.)
        self.assertLess(ph.journey(start,(4,*end[1:3],0.),1.4),1.e-6)
    def test_no_calibration(self):
        z,items=scene();s=ph.rules(z,items,z['raw'],dict(tm=.065,bridge=.78),'overlap',None,1.4)
        np.testing.assert_array_equal(s[0],s[1])
        np.testing.assert_array_equal(s[1],s[2])
    def test_gait_protected(self):
        base=np.arange(8.,0.,-1)[None,:]/10.;q=np.ones_like(base)
        z=np.full((1,8,8),.01);z[0,6,:]=80.;z[0,2,:]=1.
        r=linear.rerank(base,z,q,np.ones(8))
        self.assertEqual(2,int(r[0][0,0]))
        np.testing.assert_array_equal(np.sort(r[0][0,:5]),np.arange(5))
        q[0,0]=0
        np.testing.assert_array_equal(linear.rerank(base,z,q,np.ones(8))[0],np.arange(8)[None,:])
    def test_input_order(self):
        m=np.asarray([[11,24,101,155,240,.87],[12,24,101,155,240,.85],[14,24,101,155,240,.87]])
        prev,nxt,v=adjacent(m,15)
        self.assertEqual(1,nxt[0]);self.assertEqual(2,nxt[2]);self.assertEqual(2,prev[2])
        np.testing.assert_allclose(encode(m,15,12),encode(m,15,1002))
    def test_anchored_extension(self):
        det=np.asarray([[i,240+i,90,300+i,250,.84] for i in range(22)],float)
        tr=[dict(local_track_id=9,observations=[dict(frame_idx=i,source_frame=40+i,bbox_xyxy=a[1:5].tolist()) for i,a in enumerate(det) if 3<=i<19])]
        ids=list(range(40,62));p=np.full(22,.96);probes=gather(det,p,tr,ids)
        out=anchored(det,p,tr,ids,probes,'conservative')
        self.assertEqual(out[0]['local_track_id'],9)
        self.assertEqual(len(out[0]['observations']),22);self.assertEqual(len(tr[0]['observations']),16)
        self.assertTrue(all(not x.get('interpolated') for x in out[0]['observations']))
    def test_roundtrip(self):
        with TemporaryDirectory() as folder:
            f=Path(folder)/'test.npz'
            keys=[['a'],['b','c']]
            orders={'base':(np.asarray([[1,0]]),np.asarray([[0],[0]]))}
            save_prediction(f,keys,orders,{},flag=np.asarray(False))
            k,o,g,u=read_prediction(f,dict(sha256=sha(f)))
            self.assertEqual(keys,k);self.assertEqual(g,{});self.assertFalse(u['flag'])
            with self.assertRaises(ValueError):check_matrix({'x':(np.array([[1,1]]),np.array([[0],[0]]))},keys)
if __name__=='__main__':unittest.main()
