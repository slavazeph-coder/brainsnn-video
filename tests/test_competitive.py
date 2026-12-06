from pathlib import Path
import tempfile
import unittest

from brainsnn_video.competitive import (ARMS,CrumbMemory,Shot,fixture_benchmark,
    plan,run_online,wan_arguments,paired_bootstrap)


class MockBackend:
    identity={"model":"mock-not-Wan","scope":"runner contract only"}
    def __init__(self,fail=False):
        self.fail=fail
    def generate(self,shot,seed,folder,ref):
        if self.fail and seed==1:
            raise ValueError("injected failure")
        path=folder/"generated.ppm"
        path.write_bytes(f"{shot.scene}:{shot.focus}:{seed}:{ref.digest if ref else 'none'}".encode())
        return path,{"mock":True}


class CompetitiveTests(unittest.TestCase):
    def test_freshness_reference_policy_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            m=CrumbMemory()
            target=Shot("target","A","target")
            for i,s in enumerate([target,Shot("other","A","other"),Shot("room B","B","other")]):
                p=root/str(i);p.write_text(str(i));m.observe(i,s,p)
            self.assertEqual(m.retrieve(3,target,"previous").index,2)
            self.assertEqual(m.retrieve(3,target,"scene_only").index,1)
            self.assertEqual(m.retrieve(3,target,"crumb").index,0)
            (root/"0").write_text("tampered")
            with self.assertRaises(ValueError):
                m.retrieve(3,target,"crumb")
            with self.assertRaises(ValueError):
                m.retrieve(1,target,"crumb")

    def test_complete_fixture_benchmark(self):
        with tempfile.TemporaryDirectory() as td:
            result=fixture_benchmark(Path(td)/"out")
            self.assertEqual(result["stories"],24)
            self.assertEqual(result["seed_story_runs"],72)
            self.assertEqual(result["recall"]["crumb"],1.)
            self.assertLess(result["recall"]["scene_only"],1.)
            self.assertEqual(result["erased_recall"],0.)
            self.assertEqual(result["donor_recall"],0.)
            self.assertFalse(result["promotion"])
            print("RETRIEVAL_FIXTURE_RESULT",result)

    def test_online_failure_denominator_and_no_future_input(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            doc=plan("smoke")
            good=run_online(doc,MockBackend(),root/"good")
            self.assertEqual(good["planned_shots"],16)
            self.assertTrue(all(v["generated"]==4 for v in good["counts"].values()))
            bad=run_online(doc,MockBackend(True),root/"bad")
            self.assertTrue(all(v=={"generated":1,"failed":1,"blocked_after_failure":2}
                                for v in bad["counts"].values()))
            doc["stories"][0]["shots"][0]["prompt"]="changed"
            with self.assertRaises(ValueError):
                run_online(doc,MockBackend(),root/"changed")

    def test_official_wan_args_and_bootstrap(self):
        cfg=plan("smoke")["backbone"]
        a=wan_arguments(cfg,"/weights",Shot("a","A","target"),7,"/video.mp4",None)
        self.assertEqual(a[a.index("--size")+1],"1280*704")
        self.assertEqual(a[a.index("--task")+1],"ti2v-5B")
        self.assertNotIn("--use_prompt_extend",a)
        self.assertEqual(paired_bootstrap([1.,1.,1.])["ci95"],[1.,1.])


if __name__=="__main__":
    unittest.main()
