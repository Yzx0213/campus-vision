"""Label-free contracts and a synthetic test of the end-to-end denominator."""
import tempfile,unittest,contextlib,io
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import numpy as np
import distance_score101 as q
from localfront101 import pick
from detailfront101 import statistic,filtered
class DistanceContracts(unittest.TestCase):
    def test_planned_frames(self):
        z=q.load(q.PLAN);plan=q.requested(z)
        counts=Counter(tag for (s,_),x in plan.items() if s==2 for tag in x.values())
        self.assertEqual(counts,{'train':1790,'val':488,'calibration':640})
        self.assertEqual(sum(len(v) for (s,c),v in plan.items() if s==1),12960)
        self.assertEqual({c for (s,c) in plan if s==1}&{c for (s,c) in plan if s==2},{12,15,23,24})
        self.assertTrue(all(b<=i or j<=a for a,b in z['holdout']['test'].values() for i,j in q.SLICES.values()))
    def test_routes(self):
        raw=np.asarray([[0,1,1,20,75,.2],[0,1,1,12,81,.6],[1,1,1,2,7,.05],[1,3,2,20,20,.04]])
        self.assertEqual(statistic(raw,2),(1/3,1,2))
        self.assertEqual(len(filtered(raw)),2)
        self.assertTrue(pick('detail',0,1.01))
        self.assertFalse(pick('standard',1,0))
        self.assertTrue(pick('adaptive',.2,.2))
        self.assertFalse(pick('adaptive',.19,.2))
        self.assertFalse(pick('adaptive',statistic(np.zeros((0,6)),2)[0],.2))
    def test_height_mask(self):
        a=[2,5,30,100];b=[60,10,70,47]
        tall={0:[dict(bbox_xyxy=a)]};small={0:[dict(bbox_xyxy=b)]}
        matrix=np.array([[0,*a,.9],[0,*b,.8]])
        for g,ig in [(tall,small),(small,tall)]:
            r=q.exact(matrix,g,ig,1,.35)
            self.assertEqual((r['AP50'],r['gt'],r['tp'],r['fp'],r['ignored']),(1,1,1,0,1))
    def test_complete_denominator(self):
        # Two people jointly present, two track fragments for one person, one undetected.
        geom=[0,4,30,100]
        gt={i:[dict(gt_id=4,bbox_xyxy=geom),dict(gt_id=6,bbox_xyxy=[60,5,90,85])] for i in range(10)}
        def tr(p,c):
            t={q.groupkey(c,u):dict(observations=[dict(frame_idx=i,bbox_xyxy=geom) for i in range(10)]) for u in (1,2)}
            return t,{}
        methods=['osnet','appearance','auto','portable','routed','epipolar','learned','learned_free','motion','auto_motion','trained_motion','free_motion','still']+[f'shuffle{i}' for i in range(1,6)]
        m=np.array([[0,1],[1,0]])
        def read(*_):
            return [list(tr('',c)[0]) for c in (0,1)],{k:(m,m) for k in methods},{'auto':np.eye(2,dtype=bool)},dict(available=np.ones((2,2),bool),enabled=True)
        def signed():
            return dict(pairs=[dict(clip=s,arm=a,scene='test',used=[a,a]) for a in q.ARMS for s in ('D1','D2','D3')])
        with tempfile.TemporaryDirectory() as tmp,patch.object(q,'spec',lambda:{'holdout':{'pairs':{'test':[0,1]}}}),patch.multiple(q,RESULT=Path(tmp),verified=signed,
                scopes=lambda:{'overall':['test']},
                filtered_items=tr,read_prediction=read,truth=lambda s,c:(gt,range(10))),contextlib.redirect_stdout(io.StringIO()):
            q.retrieval()
            r=q.table(Path(tmp)/'pipeline.csv')[0]
            self.assertEqual([int(r[i]) for i in ['gt_common','mapped','either','both','tall_hit']],[6,3,3,3,3])
            self.assertEqual(float(r['hit_rate']),.5)
            x=q.table(Path(tmp)/'old/summary.csv')[0]
            self.assertEqual(int(x['n']),12)
            self.assertEqual(int(float(x['correct'])),12)
if __name__=='__main__':unittest.main()
