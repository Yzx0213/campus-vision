"""B7 integrity, protocol and presentation regression tests, no training required."""
import json,hashlib,unittest,sys,shutil,tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'experiments/b7'
sys.path.insert(0,str(ROOT/'scripts'))
from b7_data import frame_ids
from web.b7_metrics import fixed_results
from web.services import RunStore

class SplitTests(unittest.TestCase):
    def test_source_time_disjoint_across_all_cameras(self):
        u=set()
        for c in (12,15,23,24):
            train=frame_ids(c,'train')
            self.assertEqual(len(set(train)),398)
            self.assertEqual(len(frame_ids(c,'val')),80)
            self.assertEqual(len(frame_ids(c,'test')),1200)
            self.assertEqual(len(frame_ids(c,'fresh')),1200)
            u.update(train)
        for a,b in [(1200,2400),(3000,4200),(7200,9600),(10000,11200)]:
            self.assertFalse(u.intersection(range(a,b)))
    def test_counts_and_frozen_frame_ids(self):
        info=json.loads((E/'split.json').read_bytes())
        for k,source in info['ids'].items():
            for part,ids in source.items():self.assertEqual(ids,frame_ids(int(k),part))
        self.assertEqual(sum(r['boxes'] for r in info['counts'] if r['part']=='train'),9663)
    def test_missing_data_are_not_substituted(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(fixed_results(Path(tmp))['available'])
    def test_bad_camera_preset(self):
        store=RunStore(ROOT)
        for camera in ['demo_cameras.yaml','scout_3cam_19_23_24.yaml','../scout_plaza_cam23_24.yaml','']:
            with self.assertRaises(ValueError):store.resolve_preset_path('b7_selected',camera)

@unittest.skipUnless((E/'lock.json').is_file(),'Awaiting B7 fit')
class PresetTests(unittest.TestCase):
    def test_presets_agree_with_frozen_selection(self):
        import yaml
        lock=json.loads((E/'lock.json').read_bytes())
        store=RunStore(ROOT)
        for scene,pair in [('corridor','12_15'),('plaza','23_24')]:
            cfg=store.resolve_preset_path('b7_selected',f'scout_{scene}_cam{pair}.yaml')
            data=yaml.safe_load(cfg.read_bytes())
            self.assertFalse(data['detector'].get('box_calibration'))
            self.assertEqual(data['detector']['model'],lock['model'])
            self.assertTrue(data['privacy']['blur_head'])
            self.assertFalse(data['privacy']['retain_raw_crops'])
            self.assertEqual(bool(data.get('geometry',{}).get('enabled')),scene=='plaza')
        for path,digest in lock['sha'].items():
            with (ROOT/path).open('rb') as f:self.assertEqual(hashlib.file_digest(f,'sha256').hexdigest(),digest)
        self.assertTrue(next(x['available'] for x in store.list_param_presets() if x['id']=='b7_selected'))

@unittest.skipUnless((E/'published.json').is_file(),'Awaiting B7 results')
class PublishedTests(unittest.TestCase):
    def test_report_consistency(self):
        d=fixed_results()
        self.assertEqual(len(d['rows']),15)
        for split in ('test','fresh'):
            for v in ('B6','B7'):
                subset={x['scene']:x for x in d['rows'] if x['split']==split and x['version']==v}
                a,c,p=[subset[t] for t in ['all','corridor','plaza']]
                for metric in ['AP50','AP50_95','IDF1','MOTA','recall']:
                    self.assertAlmostEqual(a[metric],(c[metric]+p[metric])/2,places=7)
                for k in ('GT','FN','FP','IDSW'):self.assertEqual(a[k],c[k]+p[k])
                self.assertAlmostEqual(a['MOTA_pooled'],1-(a['FN']+a['FP']+a['IDSW'])/a['GT'],places=7)
        self.assertEqual(len(d['retrieval']),4)
    def test_reject_changed_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'experiments/b7';base.mkdir(parents=True)
            for f in ('published.json','lock.json','summary.csv','reid.csv','supplement.csv','time_search.csv','plaza_ablation.csv'):shutil.copyfile(E/f,base/f)
            (root/'configs').mkdir()
            for scene in ('corridor','plaza'):
                name=f'configs/b7_{scene}.yaml'
                shutil.copyfile(ROOT/name,root/name)
            self.assertTrue(fixed_results(root)['available'])
            (base/'reid.csv').write_text('changed')
            with self.assertRaises(ValueError):fixed_results(root)

if __name__=='__main__':unittest.main()
