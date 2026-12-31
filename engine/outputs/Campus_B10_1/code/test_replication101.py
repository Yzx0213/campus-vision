"""Additional tests for offline operation, new camera pairs and independent periods."""
import sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import demo101 as live
import runtime101 as ui
import repeat101 as rep
import repeat_score101 as score
import funnel101 as fn
from metric_local101 import gait_rerank,estimate
from adaptive_metric101 import part_features,rerank,guard
class RepeatTests(unittest.TestCase):
    def test_splits(self):
        obj=rep.spec()
        records=list(rep.blocks(obj))
        self.assertEqual(sum(len(l) for s,c,l in records),9760)
        self.assertEqual(len({(c,t) for _,c,frames in records for t in frames}),9760)
        s1=rep.load(rep.SPLIT)['holdout']
        windows=[s1['bootstrap'],*s1['test'].values()]
        for name in ('extension_split','distance'):
            windows+=list(rep.load(rep.D/f'design/{name}.json')['holdout']['test'].values())
        self.assertTrue(all(l[0]>=b or l[-1]<a for _,c,l in records for a,b in windows))
        train=rep.load(rep.D/'design/distance.json')['training']
        self.assertEqual(set(c for _,c,_ in records)&set(train['original']+train['small']),{14})
    def test_inputs_forwarded(self):
        args=['demo101','left.mp4','right.mp4','--mode','auto','--gait','rerank','--ranking','trained','--detector','detail']
        with tempfile.TemporaryDirectory() as directory,patch.object(sys,'argv',args),patch.object(live,'W',Path(directory)),patch.object(live,'tick'),patch('localfront101.local_policy'),patch.object(live,'save_demo'):
            for params,mode in [(None,'auto'),([{},{}],'overlap')]:
                with patch.object(live,'prepare_pair',return_value=([],[1],10,params)),patch.object(live,'evaluate_stream',return_value=()) as fn_:
                    live.main()
                    self.assertEqual(fn_.call_args.args[4],mode)
                    self.assertEqual(fn_.call_args.kwargs,dict(size=320,detector='detail',gait='rerank',ranking='trained'))
    def test_launcher_arguments(self):
        for name in ['sample','auto']:
            args=['runtime101',name,'--ranking','trained','--headless','--detector','detail','--gait','rerank']
            with patch.object(sys,'argv',args),patch.object(ui,'sample',return_value=['a','b']),patch.object(ui,'inspect'),patch('subprocess.call',return_value=0) as f:
                with self.assertRaises(SystemExit) as signal:ui.main()
                self.assertEqual(signal.exception.code,0)
                actual=f.call_args.args[0]
                self.assertEqual(actual[-6:],['--detector','detail','--ranking','trained','--gait','rerank'])
    def test_zero_joint(self):
        a,b=[1,3,15,100],[50,80,61,97]
        truth={i:[dict(gt_id=1,bbox_xyxy=a),dict(gt_id=2,bbox_xyxy=b)] for i in range(20)}
        def one(c,box):return {rep.groupkey(c,1):dict(observations=[dict(frame_idx=i,bbox_xyxy=box) for i in range(20)])}
        tr=[one(13,a),one(14,b)]
        occ=fn.attributes(truth,np.array([[i,*a,.5] for i in range(20)]))
        _,joint,tall,details=fn.observe([13,14],[truth,truth],[occ,occ],tr,tr,.3)
        self.assertEqual((joint,tall),({1,2},{1}))
        self.assertEqual([details[k] for k in ('ten_joint','tall_joint','boxes10_joint','track_a','mapped_b','mapped_joint')],[2,1,1,1,1,0])
        empty=fn.attributes({},np.empty((0,6)));self.assertEqual(len(empty[0]),0)
    def test_empty_view_rank(self):
        k=[[],[]];g=[dict(keys=np.array([],dtype=str),tags=np.array([],dtype=str),q=np.array([]),z=np.zeros((0,1,256,16)),frames=np.array([])) for i in range(2)]
        for mode in ('portable','calibrated'):
            result=gait_rerank(np.empty((0,0)),k,g,mode)
            self.assertEqual([a.shape for a in result],[(0,0),(0,0)])
        s,raw,h,mode=estimate([{},{}],[{},{}],[{},{}],[1001,1002],None,'auto')
        self.assertEqual(s.shape,(0,0))
        self.assertEqual(mode,'portable')
    def test_ranking_parity(self):
        rng=np.random.default_rng(888)
        keys=[['x1','x2','x3'],[f'y{n}' for n in range(6)]]
        vec=[dict(keys=np.asarray(k),tags=np.asarray(['multi']*len(k)),q=np.full(len(k),.9),z=rng.normal(size=(len(k),7,32,16)),frames=np.ones((len(k),30))) for k in keys]
        # Exercise deployment with a single ordered sequence and check the 7-order evaluator.
        for v in vec:v['tags'][:]='multi'
        a=rng.normal(size=(3,6));g,q=part_features(keys,vec)
        self.assertGreater(float(q.sum()),0.)
        for mode in ['portable','calibrated']:
            beta=guard()['model'][mode]['gait']['beta']
            actual=gait_rerank(a,keys,[dict(v,z=v['z'][:,:1]) for v in vec],mode)
            expected=rerank(a,g[0],q,beta)
            for x,y in zip(actual,expected):np.testing.assert_array_equal(x,y)
if __name__=='__main__':unittest.main()
