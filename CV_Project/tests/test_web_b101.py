"""B10.1 integration checks on offline fixtures. No GPU job is started."""
import csv
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from web import app as dashboard
from web import b101

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "web/static"
RUN = ROOT / "outputs/b101_demo10"


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        for mock in [
            patch("web.b101.runtime_available", return_value=True),
            patch("web.services.get_system_health", return_value={"gpu":{"cuda_available":True}}),
        ]:
            mock.start()
            self.addCleanup(mock.stop)
        app = FastAPI(exception_handlers=dict(dashboard.app.exception_handlers))
        store = SimpleNamespace(project_root=self.base, outputs_dir=self.base/"outputs")
        (store.outputs_dir/"b101_demo10").mkdir(parents=True)
        b101.attach(app, store, dashboard.task_manager)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def submit(self, settings=None, files=None, name="qa_b101_sandbox", **kw):
        return self.client.post("/api/tasks/b101",data={
            "run_name":name, "settings":json.dumps(settings or {"source":"upload"})
        }, files=files, **kw)

    def test_origin_duplicate_and_invalid_settings(self):
        self.assertEqual(self.submit(headers={"origin":"https://example.invalid"}).status_code,403)
        self.assertEqual(self.submit(name="b101_demo10").status_code,409)
        for opts in ({"source":"path"}, {"seconds":301}, {"seconds":0}, {"start_b":-1},
                     {"source":"upload","directory":"outputs"}, {"gait":"auto_merge"}):
            self.assertEqual(self.submit(opts).status_code,400)
        self.assertEqual(self.submit(name="CON").status_code,400)

    def test_reject_identical_and_malformed_uploads_and_remove_temporaries(self):
        ab = {"a":("a.mp4",b"video a"), "b":("b.mov",b"video b")}
        with patch.object(dashboard.task_manager, "submit_b101") as fn:
            for data in ({"a":ab["a"]}, {**ab,"b":("b.mp4",b"video a")},
                         {**ab,"a":("a.mp4",b"")}, {**ab,"a":("a.txt",b"test")},
                         {**ab,"calib_a":("a.json",b"{}")},
                         {**ab,"calib_a":("a.json",b"{}"),"calib_b":("b.json",b"{}")}):
                response=self.submit(files=data)
                self.assertEqual(response.status_code,400,response.text)
                self.assertFalse(list((self.base/".cache/pair_inputs").iterdir()))
            fn.assert_not_called()

    def test_submitted_paths_are_generated_locally(self):
        def receive(name,job,temp):
            with temp:
                folder=Path(temp.name)
                self.assertTrue(folder.is_relative_to(self.base))
                self.assertEqual(job["inputs"],[str(folder/"A.mov"),str(folder/"B.mp4")])
                self.assertEqual((folder/"B.mp4").read_bytes(),b"456")
                self.assertEqual(job["settings"]["gait"],"compare")
                self.assertEqual(job["calibration"],[None,None])
            return {"run_id":name,"status":"queued"}
        with patch.object(dashboard.task_manager, "submit_b101", side_effect=receive):
            r=self.submit(files={"a":("original-a.mov",b"123"), "b":("original-b.mp4",b"456")})
            self.assertEqual(r.status_code,200,r.text)
            self.assertNotIn("original-",r.text)
            self.assertFalse(list((self.base/".cache/pair_inputs").iterdir()))

    def test_mode_constraints(self):
        b101.Settings(mode="auto").check_pair(False)
        b101.Settings(mode="overlap").check_pair(True)
        b101.Settings(mode="epipolar",ranking="fixed").check_pair(True)
        for mode,rank,calib in (("epipolar","fixed",False),("selfmap","fixed",True),
                                ("overlap","trained",False),("unspecified","trained",False)):
            with self.assertRaises(ValueError):
                b101.Settings(mode=mode,ranking=rank).check_pair(calib)


class PublishedResultsTests(unittest.TestCase):
    def test_precomputed_packet_and_local_ids(self):
        summary=json.loads((RUN/"run_summary.json").read_bytes())
        d=b101.detail_for(RUN,RUN.name,summary)
        self.assertFalse(d["links"])
        self.assertEqual(d["summary"]["total_links"],0)
        self.assertEqual(d["b101"]["meta"]["paired_candidates"],4)
        self.assertEqual(len(d["tracklet_to_anon"]),38)
        self.assertEqual(d["tracklet_to_anon"]["cam_A:T3"],"A003")
        self.assertEqual(d["tracklet_to_anon"]["cam_B:T4"],"B004")
        self.assertEqual(len(d["b101"]["proposals"]),38)
        self.assertEqual(d["b101"]["zones"][0]["occupancy"][9],
                         d["occupancy_timeseries"]["cameras"]["cam_A"])
        with self.assertRaises(ValueError):
            b101.detail_for(RUN,RUN.name,dict(summary,sample_id="different"))

    def test_zip_includes_only_anonymous_tables_and_metadata(self):
        raw=b"".join(dashboard.store.build_export_zip_iter(RUN.name))
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            self.assertEqual(archive.testzip(),None)
            self.assertTrue(all(f.endswith((".csv",".json")) for f in archive.namelist()))
            self.assertIn("b101_demo10/b101/occupancy.csv",archive.namelist())
            self.assertIn("b101_demo10/b101/candidates.csv",archive.namelist())

    def test_occupancy_sums_to_real_observations(self):
        data=json.loads((RUN/"analytics/analytics_summary.json").read_bytes())
        with (RUN/"b101/occupancy.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),2*data["meta"]["frames"])
        for r in rows:
            self.assertEqual(int(r["all"]),sum(int(r["zone_"+str(i)]) for i in range(1,10)))
        measured=sum(1 for t in data["tracks"] for v in t["points"] if not v[-1])
        self.assertEqual(measured,sum(int(r["all"]) for r in rows))

    def test_separate_sealed_audit(self):
        frozen=json.loads((STATIC/"b101-audit.json").read_bytes())
        votes=(STATIC/"b101-votes.csv").read_bytes()
        self.assertEqual(hashlib.sha256(votes).hexdigest(),frozen["sha256"])
        self.assertEqual(frozen["batch"],"d6085a47978e9b4eff6f")
        self.assertEqual(len(frozen["cases"])-1,62)
        self.assertEqual(len(frozen["directions"])-1,44)
        self.assertEqual(sum(x[6]=="改善" for x in frozen["directions"][1:]),3)

    def test_reference_is_read_only_and_limited_to_course_material(self):
        client=TestClient(dashboard.app)
        self.addCleanup(client.close)
        for page in ("gait","validation","transfer","detection","experiments"):
            self.assertEqual(client.get("/b101/reference/"+page).status_code,200)
        for page in ("code/common101.py","MANIFEST.json","runtime/job.json"):
            self.assertEqual(client.get("/b101/reference/"+page).status_code,404)
