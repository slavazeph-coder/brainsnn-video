"""Actual tiny WaveField training and native benchmark; not original GPU weights."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import torch
from brainsnn_video import VideoPredictor
from brainsnn_video.evolution import train_arm
from brainsnn_video.native_competitive import evaluate
from brainsnn_video.competitive import extract_last
from brainsnn_video.v2_lab import sha256


class NativeTests(unittest.TestCase):
    def test_train_checkpoint_and_measure_actual_forecasts(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)
        model=VideoPredictor(8,2,2,2,4,4,"wave",causal=True,residual=True,
                             kernel_version="dispersion",linear_pad=True,time_pos="none",in_ch=3)
        cfg=dict(dim=8,layers=2,heads=2,frames=2,grid=4,grid_w=4,in_ch=3,kind="wave",
                 causal=True,residual=True,kernel_version="dispersion",linear_pad=True,
                 time_pos="none",data_source="balls",pole_param="softplus")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            rows=[];training=[]
            for i in range(9):
                g=torch.Generator().manual_seed(700+i)
                first=torch.rand(3,4,4,generator=g)*.5
                delta=torch.rand(3,4,4,generator=g)*.025+.01
                context=torch.stack([first,first+delta])
                future=torch.stack([first+(j+2)*delta for j in range(4)])
                case={"context":context,"future":future}
                p=root/f"{i}.pt";torch.save(case,p)
                rows.append({"id":f"source-{i}","split":("train","calibration","holdout")[i//3],
                             "source_sha256":f"{i+1:064x}","path":p.name,"sha256":sha256(p)})
                if i<3:
                    training.append(case)
            trained,stats=train_arm(model,training,"head_lora",2,17,8,2,.005,True)
            path=root/"model.pt"
            torch.save({"state":trained.state_dict(),"config":cfg},path)
            doc={"authorized":True,"prefix_causality_attested":True,"space":"rgb",
                 "training_source_sha256":["f"*64],"cases":rows}
            manifest=root/"cases.json";manifest.write_text(json.dumps(doc))
            result=evaluate(SimpleNamespace(checkpoint=path,sha256=sha256(path),config=None,
                              manifest=manifest,out=root/"benchmark",horizon=4,device="cpu"))
            self.assertEqual(stats["completed_updates"],8)
            self.assertEqual(result["heldout_sources"],3)
            self.assertEqual(set(result["mean_rollout_mse"]),{"wavefield","copy_last","linear"})
            self.assertLess(result["mean_rollout_mse"]["linear"],1e-10)
            self.assertGreater(result["mean_rollout_mse"]["copy_last"],0.)
            self.assertFalse(result["promotion"])
            print("NATIVE_TINY_FIXTURE",json.dumps(result,sort_keys=True))

    @unittest.skipUnless(shutil.which("ffmpeg"),"requires ffmpeg")
    def test_extract_actual_final_frame(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            video=root/"clip.mp4";png=root/"last.png"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","color=red:s=32x32:r=4:d=1",
                "-f","lavfi","-i","color=blue:s=32x32:r=4:d=1",
                "-filter_complex","[0:v][1:v]concat=n=2:v=1:a=0","-c:v","libx264","-pix_fmt","yuv420p",str(video)],
                check=True,timeout=60)
            extract_last(video,png)
            rgb=subprocess.check_output(["ffmpeg","-nostdin","-v","error","-i",str(png),
                "-f","rawvideo","-pix_fmt","rgb24","pipe:1"],timeout=30)
            self.assertEqual(len(rgb),32*32*3)
            self.assertGreater(rgb[2],200)
            self.assertLess(rgb[0],30)


if __name__=="__main__":
    unittest.main()
