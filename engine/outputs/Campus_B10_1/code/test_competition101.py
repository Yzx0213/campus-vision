"""Synthetic invariants of the clock and rivalry controls."""
import unittest
import numpy as np
from competition101 import *
def group(t):
    return {str(i):dict(observations=[dict(source_frame=j,bbox_xyxy=(0,0,10,100)) for j in times]) for i,times in enumerate(t)}
class Check(unittest.TestCase):
    def setUp(self):
        self.a=group([range(10),range(5,15)]);self.b=group([range(10),range(12,22)])
        self.x=np.array([[.95,.58],[.84,.81]])
    def test_overlapping_rival(self):
        self.assertTrue(co_presence(self.a)[0,1])
        z=resolve(self.x,[self.a,self.b],.8)
        self.assertAlmostEqual(z[0,0],self.x[0,0])
        self.assertEqual(z.argmax(1).tolist(),[0,1])
    def test_fragment_is_not_a_rival(self):
        self.assertFalse(co_presence(self.b)[0,1])
        np.testing.assert_array_equal(resolve(self.x,[self.b,self.b],.8),self.x)
        self.assertLess(resolve(self.x,[self.b,self.b],.8,True)[1,0],self.x[1,0])
    def test_no_interpolated_evidence(self):
        self.a['1']['observations'][0]['interpolated']=True
        self.assertFalse(co_presence(self.a)[0,1])
    def test_symmetric_and_empty(self):
        np.testing.assert_allclose(penalty(self.x,[self.a,self.b]),penalty(self.x.T,[self.b,self.a]).T)
        self.assertEqual(resolve(np.empty((2,0)),[self.a,{}],.8).shape,(2,0))
        with self.assertRaises(ValueError):penalty(np.empty((2,1)),[self.a,{}])
    def test_clock_shift(self):
        y=shift_stream(self.a,-30)
        self.assertEqual(y['1']['observations'][0]['source_frame'],-25)
        self.assertEqual(self.a['1']['observations'][0]['source_frame'],5)
        np.testing.assert_array_equal(co_presence(self.a),co_presence(y))
if __name__=='__main__':unittest.main()
