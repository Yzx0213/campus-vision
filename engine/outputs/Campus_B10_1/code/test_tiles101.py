"""Frame, seam, held-out data and empty-gallery contracts."""
import unittest,numpy as np
from types import SimpleNamespace
import tile_score101 as v
from tile_front101 import ORIGINS,ARMS,cropped,suppress,fusion
class TileTest(unittest.TestCase):
    def test_split(self):
        cfg=v.spec()
        self.assertEqual(cfg['unseen'],[1,5,22]);self.assertEqual(v.camera_groups(),(cfg['unseen'],cfg['pairs']))
        self.assertEqual(sum(len(ids) for _,_,ids in v.blocks('test')),7800)
        self.assertEqual(sum(len(ids) for _,_,ids in v.blocks('dev')),1128)
        spans=[v.load(v.SPLIT)['holdout']['bootstrap']]
        for n in ['split','extension_split','distance','replication']:
            spans.extend(v.load(v.D/f'design/{n}.json')['holdout']['test'].values())
        for a,b in cfg['test'].values():
            self.assertTrue(all(b+30<=x or a>=y+30 for x,y in spans));spans.append([a,b])
    def test_assignment(self):
        def fake(parts,conf):
            self.assertEqual(len(parts),4);self.assertEqual(conf,.001)
            self.assertTrue(all(q.shape==(640,1088,3) for q in parts))
            return [[SimpleNamespace(bbox_xyxy=(950-x,510-y,970-x,570-y),conf=.7)]
                 for x,y in ORIGINS]
        y=cropped(SimpleNamespace(detect_batch=fake),[15],lambda i:np.zeros((1080,1920,3),np.uint8))
        np.testing.assert_allclose(y,[[0,950,510,970,570,.7]])
    def test_cut(self):
        a=SimpleNamespace(bbox_xyxy=(650,30,1088,220),conf=.99)
        b=SimpleNamespace(bbox_xyxy=(0,0,15,40),conf=.81)
        x=cropped(SimpleNamespace(detect_batch=lambda *args,**kwargs:[[a,b],[],[],[]]),[2],lambda _:np.zeros((1080,1920,3),np.uint8))
        np.testing.assert_allclose(x,[[0,0,0,15,40,.81]])
    def test_suppression(self):
        a=np.array([[0,10,10,55,75,.5],[0,11,10,56,75,.5],[0,100,100,121,160,.5]])
        for k in (0,1,2):np.testing.assert_allclose(suppress(a),a[[0,2]])
        np.testing.assert_array_equal(fusion([a],1),a)
    def test_fusion(self):
        a=np.array([[0,0,0,80,115,.70],[2,40,90,80,150,.45]])
        b=np.array([[0,1,0,81,115,.67],[1,40,90,80,150,.5]])
        saved=a.copy();out=fusion([a,b],3)
        self.assertEqual(out.shape,(3,6));np.testing.assert_array_equal(out[:,0],[0,1,2])
        self.assertGreater(out[0,5],.70);self.assertAlmostEqual(out[1,5],.45)
        np.testing.assert_array_equal(a,saved)
        self.assertEqual(fusion([a[:0],a[:0]],1).shape,(0,6))
    def test_empty_candidate(self):
        self.assertEqual(v.divide(0,0),None)
        s=v.image_scores([{},{}],[{},{}],None)['raw']
        self.assertEqual(s.shape,(0,0));self.assertEqual(len(v.ordinary(s)),2)
        z=v.detectscore(np.zeros((0,6)),({0:[dict(bbox_xyxy=[0,0,50,100])]}, {}, {}),1)
        self.assertIsNone(z['small_ap']);self.assertEqual(z['fn'],1)
    def test_osnet(self):
        k=[{'x':[],'y':[]},{'z':[],'u':[]}]
        a=np.zeros(2824);a[0]=1;b=np.zeros_like(a);b[1]=1
        raw=v.image_scores(k,[dict(x=a,y=b),dict(z=b,u=a)],None)['raw']
        result=v.ordinary(raw)
        np.testing.assert_array_equal(result[0],[[1,0],[0,1]])
        np.testing.assert_array_equal(result[0],result[1])
if __name__=='__main__':unittest.main()
