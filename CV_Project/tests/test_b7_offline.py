"""Check the offline path independently of GPU inference."""
import csv,json,unittest
from pathlib import Path
import numpy as np
from src.tracking.offline_refine import temporal_features,refine,score_features
E=Path(__file__).resolve().parents[1]/'experiments/b7/offline'

def track(tid,frames,left):
    return dict(local_track_id=tid,observations=[dict(frame_idx=i,source_frame=i+7200,bbox_xyxy=[left,2,left+30,80],conf=.72) for i in frames])

class OfflineTests(unittest.TestCase):
    def test_features_ignore_labels(self):
        a=np.array([[0,0,0,30,90,.6],[0,0,0,29,90,.55],[1,2,0,31,90,.52]],float)
        x,y=temporal_features(a,2,12)
        xx,yy=temporal_features(a,2,12,{0:[dict(bbox_xyxy=[0,0,30,90])]})
        np.testing.assert_array_equal(x,xx)
        self.assertIsNone(y)
        self.assertEqual(yy.tolist(),[1,0,0])
        self.assertTrue(np.isfinite(x).all())
    def test_pair_gate_and_fill(self):
        records,info=refine([track(1,[1,2],15),track(2,[5,6],15),track(3,[9,10],430)])
        self.assertEqual(info,{'links':1,'insertions':2})
        self.assertEqual(len(records),2)
        self.assertEqual([o['source_frame'] for o in records[0]['observations']],list(range(7201,7207)))
        self.assertEqual([o['frame_idx'] for o in records[0]['observations'] if o.get('interpolated')],[3,4])
    def test_reject_competing_occupants(self):
        records,info=refine([track(1,[1,2,4,5],10),track(2,[2,3,4],10)])
        self.assertEqual(info,{'links':0,'insertions':0})
    def test_no_link_across_long_gap(self):
        records,info=refine([track(1,[2,3],5),track(2,[36,37],6)])
        self.assertEqual(info['links'],0)
        self.assertEqual(len(records),2)
    def test_exported_calibration_uses_no_executable_pickle(self):
        m=json.loads((E/'calibration.json').read_bytes())
        out=score_features(np.zeros((3,m['features'])),m)
        self.assertTrue(np.all((out>=0)&(out<=1)))
    def test_selection_criterion(self):
        with (E/'val_summary.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        ref=next(x for x in rows if x['choice']=='main')
        allowed=[x for x in rows if int(x['IDSW'])<=1.1*int(ref['IDSW']) and all(float(x[k])>=float(ref[k])-.005 for k in ['MOTA','IDF1'])]
        floor=max(float(x['score']) for x in allowed)-.003
        chosen=min([x for x in allowed if float(x['score'])>=floor],key=lambda r:(int(r['IDSW']),-float(r['score'])))
        self.assertEqual(chosen['choice'],json.loads((E/'selection.json').read_bytes())['selected']['choice'])
