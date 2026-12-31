"""B6 controls and invariants. No CUDA, weights or image files needed."""
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from src.data_manager.schemas import Detection
from src.detection.box_calibration import CalibratedDetector, correct, fit_boxes, scoped_detectors
from web.b6_metrics import DIGESTS, fixed_results

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments/b6"

class FakeDetector:
    imgsz = 960
    second_size = 0
    weights_path = "yolov8m.pt"

    def detect_frame(self, frame_bgr, conf=None):
        return [Detection((100,200,180,380), .81, 0)] if conf == .05 else []

    def detect_batch(self, frames_bgr, conf=None):
        return [self.detect_frame(f, conf) for f in frames_bgr]

class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.coeff=np.zeros((5,4))
        self.coeff[0,2]=math.log(1.5)
        self.raw=FakeDetector()
        self.det=CalibratedDetector(self.raw,self.coeff)
        self.frame=np.zeros((1080,1920,3),dtype=np.uint8)
        self.root=ROOT/'Datasets/SCOUT/scout'
        self.meta=dict(root=str(self.root),sequence="sequence_2",resolution=[1920,1080])
        self.spec=SimpleNamespace(camera_id='cam_12',source_path=self.root/'images/sequence_2/cam_12')

    def test_api_equivalence(self):
        a=self.det.detect_frame(frame_bgr=self.frame,conf=.05)
        self.assertEqual(a,self.det.detect(frame_bgr=self.frame,conf=.05))
        self.assertEqual([a,a],self.det.detect_batch(frames_bgr=[self.frame]*2,conf=.05))
        self.assertEqual((a[0].conf,a[0].cls_id),(.81,0))
        np.testing.assert_allclose(a[0].bbox_xyxy,[80,200,200,380])
        self.assertEqual([],self.det.detect_batch([]))
        self.assertEqual([],self.det.detect(self.frame,conf=.90))

    def test_invalid_shape_or_value(self):
        for co in (np.zeros((4,5)),np.full((5,4),np.inf),np.full((5,4),np.nan)):
            with self.assertRaises(ValueError): CalibratedDetector(self.raw,co)
            with self.assertRaises(ValueError): correct([],co)
        with self.assertRaises(ValueError): correct([[0,0,np.nan,2]],self.coeff)
        with self.assertRaises(ValueError): self.det.detect(self.frame[:360])
        with self.assertRaises(ValueError): self.det.detect_batch([self.frame,self.frame[:640]])
        with self.assertRaises(ValueError): fit_boxes([],[])
        with self.assertRaises(ValueError): fit_boxes([[1,2,3,4]]*31,[[1,2,3,4]]*31)

    def test_clipping_and_nonempty(self):
        b=correct([[-60,-1,50,30],[1900,1000,2099,1221],[50,50,50,50]],self.coeff)
        self.assertTrue((b[:,:2]>=0).all())
        self.assertTrue((b[:,2:]<=[1920,1080]).all())
        self.assertTrue((b[:,2:]-b[:,:2]>=1).all())
        self.assertEqual((0,4),correct([],self.coeff).shape)

    def test_whole_group_scope(self):
        co={'cam_12':self.coeff}
        match,reason=scoped_detectors(self.raw,co,[self.spec],self.meta)
        self.assertIsInstance(match['cam_12'],CalibratedDetector)
        self.assertEqual(reason,'')
        foreign=SimpleNamespace(camera_id='cam_19',source_path=self.root/'images/sequence_2/cam_19')
        for specs,meta in (([self.spec,foreign],self.meta),([self.spec],{**self.meta,'sequence':'sequence_1'}),([SimpleNamespace(camera_id='cam_12',source_path=ROOT/'custom.mp4')],self.meta)):
            detectors,reason=scoped_detectors(self.raw,co,specs,meta)
            self.assertEqual({},detectors)
            self.assertTrue(reason)
        with self.assertRaises(ValueError): scoped_detectors(self.raw,co,[self.spec],self.meta,geometry=True)
        for prop,val in [('second_size',1280),('weights_path','yolov8s.pt'),('imgsz',640)]:
            alt=FakeDetector()
            setattr(alt,prop,val)
            with self.assertRaises(ValueError): scoped_detectors(alt,co,[self.spec],self.meta)

    def test_incomplete_batch_fails(self):
        self.raw.detect_batch=lambda frames,conf=None: []
        with self.assertRaises(RuntimeError): self.det.detect_batch([self.frame])

@unittest.skipUnless((EXP/'test_scenarios.csv').exists(),'Aggregate B6 experiment not distributed')
class ResultsTests(unittest.TestCase):
    def test_aggregation_and_denominators(self):
        d=fixed_results()
        self.assertTrue(d['available'])
        self.assertEqual(len(d['rows']),12)
        with (EXP/'test_metrics.csv').open(encoding='utf-8-sig') as f:
            cameras=list(csv.DictReader(f))
        for r in d['rows']:
            aa=[t for t in cameras if t['stage']==r['stage'] and r['scene'] in ('all',t['scene'])]
            for k in ['AP50','IDF1','MOTA','det_R','track_R']:
                self.assertAlmostEqual(r[k],np.mean([float(t[k]) for t in aa]),places=6)
            for k in ['FN','FP','IDSW','FM']:
                self.assertEqual(r[k],sum(int(t[k]) for t in aa))
            self.assertEqual(bool(r['reid']),r['stage'] in ('B5','B6') and r['scene']!='all')
        with (EXP/'supplement.csv').open(encoding='utf-8-sig') as f:
            supplement=list(csv.DictReader(f))
        for r in d['rows']:
            s=next(a for a in supplement if a['scene']==r['scene'] and a['stage']==r['stage'])
            self.assertAlmostEqual(float(s['MOTA_all_micro']),1-(r['FN']+r['FP']+r['IDSW'])/int(s['GT_all']),places=7)

    def test_integrity_and_absent_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            self.assertFalse(fixed_results(root)['available'])
            d=root/'experiments/b6'
            d.mkdir(parents=True)
            (root/'configs').mkdir()
            cfg=root/'configs/b6_selected.yaml'
            shutil.copyfile(ROOT/'configs/b6_selected.yaml',cfg)
            for name in DIGESTS:shutil.copyfile(EXP/name,d/name)
            self.assertTrue(fixed_results(root)['available'])
            cfg.write_text('changed',encoding='utf8')
            with self.assertRaises(ValueError): fixed_results(root)
            shutil.copyfile(ROOT/'configs/b6_selected.yaml',cfg)
            (d/'reid.csv').write_text('changed',encoding='utf8')
            with self.assertRaises(ValueError): fixed_results(root)

    def test_paired_counts(self):
        counts=np.array(json.loads((EXP/'paired_counts.json').read_bytes()))
        self.assertEqual(counts.shape,(4,12,2,3))
        np.testing.assert_array_equal(counts[:,:,0,0]+counts[:,:,0,2],counts[:,:,1,0]+counts[:,:,1,2])
        checked=json.loads((EXP/'bootstrap.json').read_bytes())
        tp,fp,fn=counts.sum(axis=1).transpose(2,0,1)
        for metric,x in [('precision',tp/(tp+fp)),('recall',tp/(tp+fn)),('f1',2*tp/(2*tp+fp+fn))]:
            vals=checked['all'][metric]
            self.assertAlmostEqual((x[:,1]-x[:,0]).mean(),vals['delta'],places=7)
            self.assertLess(vals['lo'],vals['delta'])
            self.assertGreater(vals['hi'],vals['delta'])

if __name__=='__main__':unittest.main()
