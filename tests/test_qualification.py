from pathlib import Path
import tempfile
import unittest
from brainsnn_video.qualification import audit
from brainsnn_video.v2_lab import write_json,sha256


class AuditTests(unittest.TestCase):
    def test_failure_counts_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            write_json(root/"plan.json",{"arms":["baseline","candidate"],"seeds":[0],
                "stories":[{"id":"s","shots":[{"prompt":"p"},{"prompt":"q"}]}],"planned_shots":4})
            counts={}
            for arm in ("baseline","candidate"):
                for i in range(2):
                    folder=root/"s"/"0"/arm/f"{i:02d}";folder.mkdir(parents=True)
                    status="generated" if arm=="baseline" or i==0 else "failed"
                    row={"story":"s","arm":arm,"seed":0,"shot":i,"status":status,"end_to_end_seconds":2.}
                    if status=="generated":
                        video=folder/"video.mp4";video.write_bytes(b"fixture")
                        row["receipt"]={"video_sha256":sha256(video),"diagnostics":{"width":1280,"height":704,"fps":"24","frames":49}}
                    write_json(folder/"receipt.json",row)
                counts[arm]={"generated":2 if arm=="baseline" else 1,"failed":0 if arm=="baseline" else 1,"blocked_after_failure":0}
            write_json(root/"result.json",{"planned_shots":4,"counts":counts})
            r=audit(root)
            self.assertFalse(r["all_complete"])
            self.assertEqual(r["arms"]["candidate"]["completion_rate"],.5)
            self.assertTrue(r["native_shape_comparable"])
            (root/"s"/"0"/"baseline"/"00"/"video.mp4").write_bytes(b"changed")
            with self.assertRaises(ValueError):audit(root)


if __name__=="__main__":
    unittest.main()
