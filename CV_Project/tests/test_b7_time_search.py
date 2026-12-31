"""Tests of optional time-aware retrieval. No raw video required."""
import csv
import json
import unittest
from pathlib import Path
import numpy as np
from src.reid.temporal_retrieval import interval_gap, time_scores, rerank

E=Path(__file__).resolve().parents[1]/'experiments/b7'
def rows(name):
    with (E/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

class TemporalSearchTests(unittest.TestCase):
    def setUp(self):
        self.a=[[0,8],[10,14]]
        self.b=[[6,8],[12,14],[70,76]]
        self.prior=dict(overlap=False,median_gap_sec=4,width_sec=2)
    def test_signed_gaps_and_direction(self):
        expected=[[-2,4,62],[2,-2,56]]
        np.testing.assert_array_equal(interval_gap(self.a,self.b),expected)
        np.testing.assert_array_equal(interval_gap(self.b,self.a).T,expected)
    def test_prior_tracks_topology(self):
        self.assertEqual(time_scores(self.a,self.b,**self.prior)[0].argmax(),1)
        self.prior['overlap']=True
        self.assertEqual(time_scores(self.a,self.b,**self.prior)[0].argmax(),0)
    def test_full_gallery_and_zero_weight(self):
        x=np.array([[.62,.61,.65],[.66,.68,.70]],dtype='float32')
        np.testing.assert_array_equal(rerank(x,self.a,self.b,weight=0.,prior=self.prior),x)
        y=rerank(x,self.a,self.b,weight=.2,prior=self.prior)
        self.assertEqual(x.shape,y.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertTrue(np.all((y>=x)&(y<=x.astype(float)+.2)))
        self.assertEqual(y[0].argmax(),1)
    def test_invalid_input(self):
        with self.assertRaises(ValueError):interval_gap([[1.,0.]],self.a)
        with self.assertRaises(ValueError):time_scores(self.a,self.b,overlap=True,median_gap_sec=0,width_sec=0)
        with self.assertRaises(ValueError):rerank(np.zeros((1,2)),self.a,self.b,weight=.2,prior=self.prior)

@unittest.skipUnless((E/'time_search.csv').exists(),'Waiting for both retrieval cohorts')
class PairingTests(unittest.TestCase):
    def test_same_queries_same_galleries(self):
        chosen=json.loads((E/'time_lock.json').read_bytes())['weight']
        study=rows('time_search.csv')
        for split in ('test','fresh'):
            for scene in ('corridor','plaza'):
                for v in ('B6','B7'):
                    matched=[x for x in study if (x['split'],x['scene'],x['version'])==(split,scene,v)]
                    self.assertEqual({float(r['weight']) for r in matched},{0.,chosen})
                    self.assertEqual(len(matched),len({0.,chosen}))
                    self.assertEqual(len({tuple(r[k] for k in ('shared','queries_ab','queries_ba','gallery_ab','gallery_ba')) for r in matched}),1)
                    for r in matched:
                        self.assertEqual(int(r['queries']),int(r['queries_ab'])+int(r['queries_ba']))
                        self.assertTrue(0<=float(r['rank1'])<=float(r['rank5'])<=1)
                    if split=='test':
                        ref=next(x for x in rows('reid.csv') if x['version']==v and x['scene']==scene)
                        self.assertEqual(float(matched[0]['rank1']),float(ref['rank1']))
    def test_weight_frozen_by_validation(self):
        record=json.loads((E/'time_lock.json').read_bytes())
        val=rows('time_val.csv')
        scores={float(w):float(v) for w,v in record['objectives'].items()}
        for w,s in scores.items():
            allowed=[.5*(float(x['rank1'])+float(x['reid_map'])) for x in val if float(x['weight'])==w and int(x['shared'])>=3 and int(x['queries'])>=8]
            self.assertAlmostEqual(s,sum(allowed)/len(allowed) if allowed else 0)
        self.assertEqual(record['weight'],min(w for w,s in scores.items() if s>=max(scores.values())-.005))
