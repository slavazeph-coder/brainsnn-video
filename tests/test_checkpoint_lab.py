"""Tiny actual WaveField model tests; no historical GPU weights or downloads."""
import json
from pathlib import Path
import tempfile
import unittest

import torch

from brainsnn_video import VideoPredictor
from brainsnn_video.checkpoint_lab import (load_checkpoint, load_cases, state_hash, modify,
    basis_from_contrasts, rollout, scores, eligible, verified, run)
from brainsnn_video.v2_lab import sha256
from types import SimpleNamespace


class CheckpointLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def model(self):
        torch.manual_seed(71)
        m=VideoPredictor(8,2,2,2,3,4,"wave",causal=True,residual=True,
                         kernel_version="dispersion",linear_pad=True,time_pos="none",in_ch=3)
        with torch.no_grad():
            m.head.weight.normal_(0,.03)
        return m.eval()

    def config(self):
        return dict(dim=8,layers=2,heads=2,frames=2,grid=3,grid_w=4,in_ch=3,kind="wave",
                    causal=True,residual=True,kernel_version="dispersion",linear_pad=True,
                    time_pos="none",data_source="balls",pole_param="softplus")

    def test_strict_rectangular_checkpoint_and_hash(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"model.pt"
            m=self.model()
            torch.save({"state":m.state_dict(),"config":self.config()},path)
            new,cfg=load_checkpoint(path,sha256(path))
            self.assertEqual(state_hash(m),state_hash(new))
            self.assertEqual((new.H,new.W),(3,4))
            with self.assertRaises(ValueError):
                load_checkpoint(path,"0"*64)
            bad=Path(td)/"bad.json"
            bad.write_text(json.dumps(self.config()|{"grid_w":5}))
            with self.assertRaises(ValueError):
                load_checkpoint(path,sha256(path),bad)

    def test_modifiers_change_restore_and_exception(self):
        m=self.model()
        before=state_hash(m)
        x=torch.rand(2,3,3,4)
        base,_=rollout(m,x,4,True)
        for p in ({"kind":"residual_gain","factor":1.25},
                  {"kind":"mix_gain","band":"late","factor":.85},
                  {"kind":"pole_shift","band":"early","shift":.15},
                  {"kind":"contrast_projection","rank":1,"strength":.5}):
            u=basis_from_contrasts([torch.randn(8) for _ in range(3)],3)
            with self.assertRaisesRegex(RuntimeError,"injected"):
                with modify(m,p,u):
                    self.assertNotEqual(state_hash(m),before)
                    raise RuntimeError("injected")
            self.assertEqual(state_hash(m),before)
        again,_=rollout(m,x,4,True)
        self.assertTrue(torch.equal(base,again))

    def test_scores_reject_frozen_motion_and_nonfinite(self):
        last=torch.zeros(3,3,4)
        target=torch.stack([torch.full_like(last,i*.1) for i in range(1,5)])
        good=scores(target,target,last)
        bad=scores(last.expand_as(target),target,last)
        self.assertEqual(good["motion_error"],0)
        self.assertGreater(bad["motion_error"],0)
        self.assertTrue(eligible(good,bad))
        with self.assertRaises(FloatingPointError):
            scores(target*float("nan"),target,last)

    def test_end_to_end_tiny_actual_checkpoint_search(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            path=root/"model.pt"
            m=self.model()
            torch.save({"state":m.state_dict(),"config":self.config()},path)
            rows=[]
            for i in range(6):
                gen=torch.Generator().manual_seed(900+i)
                context=torch.rand(2,3,3,4,generator=gen)
                future=torch.rand(4,3,3,4,generator=gen)
                case=root/f"case-{i}.pt"
                torch.save({"context":context,"future":future},case)
                rows.append(dict(id=f"case-{i}",split="calibration" if i<3 else "holdout",
                                 source_sha256=f"{i+1:064x}",path=case.name,sha256=sha256(case)))
            manifest=root/"manifest.json"
            doc={"authorized":True,"prefix_causality_attested":True,"space":"rgb",
                 "training_source_sha256":["f"*64],"cases":rows}
            manifest.write_text(json.dumps(doc))
            result=run(SimpleNamespace(checkpoint=path,sha256=sha256(path),config=None,
                          manifest=manifest,out=root/"out",horizon=4,device="cpu"))
            self.assertTrue(result["original_restored"])
            self.assertFalse(result["promotion"])
            self.assertFalse(result["decoded_video_gate_pass"])
            self.assertTrue((root/"out"/"selection.json").exists())
            rows[-1]["source_sha256"]=rows[0]["source_sha256"]
            manifest.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):
                load_cases(manifest,self.config(),4)


if __name__=="__main__":
    unittest.main()
