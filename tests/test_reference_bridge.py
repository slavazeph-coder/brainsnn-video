from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from brainsnn_video import VideoPredictor
from brainsnn_video.checkpoint_lab import state_hash
from brainsnn_video.reference_bridge import forecast_refs,project_observed,probe
from brainsnn_video.competitive import Shot
from brainsnn_video.v2_lab import write_json,sha256


class MockBackend:
    identity={"model":"fixture-only"}
    def generate(self,shot,seed,folder,ref):
        dest=folder/"video.mp4"
        dest.write_bytes(ref.path.read_bytes())
        last=folder/"last.png";last.write_bytes(dest.read_bytes())
        return last,{"video_sha256":sha256(dest)}


class BridgeTests(unittest.TestCase):
    def test_actual_wavefield_prediction_uses_context(self):
        torch.set_num_threads(1)
        torch.manual_seed(16)
        model=VideoPredictor(8,2,2,2,4,4,"wave",causal=True,residual=True,
                             kernel_version="dispersion",linear_pad=True,time_pos="none",in_ch=3)
        with torch.no_grad():
            model.head.weight.normal_(0,.04)
        model.eval().requires_grad_(False)
        state=state_hash(model)
        frames=torch.rand(2,3,4,4)
        refs=forecast_refs(model,frames)
        self.assertTrue(torch.equal(refs["observed"],refs["codec_hold"]))
        self.assertFalse(torch.equal(refs["wavefield"],refs["codec_hold"]))
        self.assertEqual(state_hash(model),state)

    def test_geometry_depth_occlusion_and_no_future(self):
        xyz=np.array([[0,0,2.],[0,0,1.],[1,0,1.],[0,1,1.]])
        rgb=np.array([[0,0,1.],[1,0,0.],[0,1,0.],[1,1,1.]])
        args=(xyz,rgb,np.ones(4),np.array([0,0,0,0]),0,np.eye(4),[1,1,2,2],5,5)
        frame,mask,depth=project_observed(*args,radius=0)
        self.assertTrue(mask[2,2]);self.assertEqual(depth[2,2],1)
        self.assertEqual(frame[:,2,2].tolist(),[1.,0.,0.])
        self.assertFalse(mask[0,0])
        bad=list(args);bad[3]=np.ones(4)
        with self.assertRaises(ValueError):project_observed(*bad,radius=0)

    def test_same_prompt_and_reference_hash_binding(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);rows=[]
            for arm in ("observed","codec_hold","wavefield"):
                file=root/f"{arm}.png";file.write_text(arm)
                rows.append({"arm":arm,"path":file.name,"sha256":sha256(file)})
            write_json(root/"references.json",{"references":rows})
            r=probe(root,MockBackend(),Shot("same","A","target"),5,root/"out")
            self.assertEqual(r["planned_shots"],3)
            self.assertEqual(set(r["outcomes"].values()),{"generated"})
            self.assertFalse(r["promotion"])
            (root/"wavefield.png").write_text("changed")
            with self.assertRaises(ValueError):probe(root,MockBackend(),Shot("same","A","target"),5,root/"bad")


if __name__=="__main__":
    unittest.main()
