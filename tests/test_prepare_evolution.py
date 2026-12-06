from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import torch
from brainsnn_video.prepare_evolution import causal_pack,window,validate_sources
from brainsnn_video.v2_lab import sha256


class FakeCausal:
    t_stride=2
    def encode(self,x):
        return x[:,::2]


class FakeLeaky(FakeCausal):
    def encode(self,x):
        return x[:,::2]+x.mean(dim=1,keepdim=True)


class PreparationTests(unittest.TestCase):
    def test_causal_prefix_and_poisoning(self):
        frames=torch.rand(11,3,4,4,generator=torch.Generator().manual_seed(9))
        ctx,target,receipt=causal_pack(FakeCausal(),frames,3,3)
        self.assertTrue(torch.equal(ctx,frames[:5:2].half().float()))
        self.assertEqual(tuple(target.shape),(3,3,4,4))
        self.assertEqual(receipt["raw_context_frames"],5)
        self.assertEqual(receipt["raw_future_frames"],6)
        self.assertEqual(set(receipt["prefix_max_abs_differences"].values()),{0.})
        with self.assertRaisesRegex(ValueError,"future leakage"):
            causal_pack(FakeLeaky(),frames,3,3)

    def test_source_overlap_and_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            rows=[]
            for i in range(9):
                path=root/f"{i}.mp4"
                path.write_bytes(str(i).encode())
                rows.append({"id":str(i),"split":("train","calibration","holdout")[i//3],
                             "path":path.name,"sha256":sha256(path)})
            doc={"authorized":True,"independent_sources_attested":True,
                 "training_source_sha256":["f"*64],"sources":rows}
            self.assertEqual(len(validate_sources(doc,root,set())[0]),9)
            with self.assertRaises(ValueError):
                validate_sources(doc,root,{rows[0]["sha256"]})
            rows[-1]["sha256"]=rows[0]["sha256"]
            with self.assertRaises(ValueError):
                validate_sources(doc,root,set())

    @unittest.skipUnless(shutil.which("ffmpeg"),"requires ffmpeg")
    def test_actual_video_uses_original_resize_and_cadence(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"clip.mp4"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                "testsrc2=size=96x64:rate=12","-t","1","-c:v","libx264",
                "-pix_fmt","yuv420p",str(path)],check=True,timeout=60)
            frames,start,fps=window(path,12,16,24,4,1)
            self.assertEqual(tuple(frames.shape),(4,3,16,24))
            self.assertEqual((start,fps),(4,12.))
            with self.assertRaises(ValueError):
                window(path,24,16,24,4,0)


if __name__=="__main__":
    unittest.main()
