import json
from pathlib import Path
import tempfile
import unittest

from brainsnn_video.competitive import Shot, Reference
from brainsnn_video.longlive_backend import configuration, shot_inputs, story_inputs,run_smoke
from brainsnn_video.story_quality import stage,tally,stage_vbench,DIMENSIONS
from brainsnn_video.v2_lab import read_json,sha256,write_json


class FakeBackend:
    identity={"model":"fixture-only"}
    def generate(self,shot,seed,folder,ref):
        p=folder/"video.mp4"
        p.write_text(shot.prompt+str(seed)+(ref.digest if ref else ""))
        r=folder/"last.png";r.write_bytes(p.read_bytes())
        return r,{"video_sha256":sha256(p),"diagnostics":{"width":1280,"height":704,"fps":"24","frames":61}}
    def generate_story(self,shots,seed,folder):
        return self.generate(shots[0],seed,folder,None)


class Tests(unittest.TestCase):
    def test_official_config_and_dataset_layout(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            c=configuration(root,root/"output",root/"weights.pt",1,i2v=True,latents=16)
            self.assertEqual(c["data"]["image_or_video_shape"],[1,16,48,44,80])
            self.assertTrue(c["inference"]["independent_first_frame"])
            self.assertFalse(c["torch_compile"])
            with self.assertRaises(ValueError): configuration(root,root,root,1,latents=17)
            shot=Shot("A robot","A","robot")
            png=root/"original.png";png.write_bytes(b"fixture")
            ref=Reference(0,"A","robot",png,sha256(png))
            d=shot_inputs(root,shot,ref)
            self.assertEqual((d/"reference.png").read_bytes(),b"fixture")
            self.assertEqual((d/"reference.txt").read_text(),"A robot\n")
            native=story_inputs(root,[shot,shot],2)
            self.assertEqual(read_json(native/"caption"/"story"/"0.json")["caption"],shot.prompt)
            self.assertEqual((native/"caption"/"story"/"shot_durations.txt").read_text(),"2 2")

    def test_mock_online_story_review_and_vbench(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            report=run_smoke(FakeBackend(),root/"run","online")
            self.assertEqual(report["planned_shots"],16)
            self.assertEqual(report["counts"]["crumb"]["generated"],4)
            review=stage(root/"run",root/"review")
            self.assertEqual(review["reviewable_pairs"],1)
            key=read_json(root/"review"/"private-key.json")
            mapping=key["pairs"][0]["mapping"]
            winner=next(k for k,v in mapping.items() if v=="crumb")
            ballots=[]
            for i in range(3):
                b=read_json(root/"review"/"ballot.json");b["reviewer_id"]=str(i)
                for row in b["pairs"]:row["ratings"]={d:winner for d in DIMENSIONS}
                path=root/f"b{i}.json";write_json(path,b);ballots.append(path)
            result=tally(root/"review"/"private-key.json",ballots)
            self.assertEqual(result["metrics"]["overall"]["complete_pair_preference"],1.)
            self.assertFalse(result["promotion"])
            with self.assertRaises(ValueError):tally(root/"review"/"private-key.json",ballots[:2])
            vb=stage_vbench(root/"run",root/"vbench")
            self.assertEqual(len(vb["included"]),4)
            native=run_smoke(FakeBackend(),root/"native","native")
            self.assertEqual(native["planned_shots"],1)
            with self.assertRaises(ValueError):stage(root/"native",root/"bad")

    def test_failure_penalty_without_votes(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"key.json"
            write_json(p,{"baseline":"old","candidate":"new","pairs":[
                {"id":"a","story":"a","seed":0,"complete":{"old":True,"new":False}},
                {"id":"b","story":"b","seed":0,"complete":{"old":False,"new":False}}]})
            r=tally(p,[])
            self.assertEqual(r["complete_pairs"],0)
            self.assertEqual(r["metrics"]["overall"]["failure_penalized_story_cluster_preference"],0.)
            self.assertIsNone(r["metrics"]["overall"]["complete_pair_preference"])


if __name__=="__main__":
    unittest.main()
