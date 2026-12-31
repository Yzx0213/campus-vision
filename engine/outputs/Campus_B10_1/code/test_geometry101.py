import unittest
import numpy as np
from geometry101 import consistency,learned_route
class GeometryAudit(unittest.TestCase):
    def scene(self):
        def camera(t):
            return dict(K=[[900,0,960],[0,900,540],[0,0,1]],R=np.eye(3).tolist(),T=[-t,0,0],dist=[0]*5)
        def target(x,y):
            return dict(observations=[dict(source_frame=f,bbox_xyxy=[x-15,y-53,x+15,y+47]) for f in range(20)])
        return {'one':target(970,480)},{'same':target(790,480),'wrong':target(790,710),'behind':target(1190,480)},[camera(0),camera(2)]
    def test_rays(self):
        a,b,cal=self.scene()
        score,n=consistency(a,b,cal)
        self.assertGreater(score[0,0],.98);self.assertLess(score[0,1],.1);self.assertEqual(score[0,2],0)
        self.assertTrue((n==20).all())
        rev=consistency(b,a,cal[::-1])[0];np.testing.assert_allclose(score,rev.T)
    def test_no_depth_or_sync(self):
        a,b,cal=self.scene()
        self.assertFalse(consistency(a,b,[cal[0],cal[0]])[0].any())
        for r in a['one']['observations']:r['source_frame']+=80
        self.assertFalse(consistency(a,b,cal)[0].any())
        self.assertEqual(consistency({},b,cal)[0].shape,(0,3))
    def test_plane_projection_optional(self):
        z={k:np.full((2,1),1.) for k in ['raw','os','dino_raw','dino','palette']}
        x=learned_route(z,np.ones((2,1)),None,None,{'portable':{'image':{'beta':[1.,2.,3.,4.,5.,6.]}}},'portable')
        np.testing.assert_array_equal(x,[[21],[21]])
if __name__=='__main__':unittest.main()
