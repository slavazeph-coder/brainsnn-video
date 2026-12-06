"""Actual small WaveField training and checkpoint lineage tests, not GPU results."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from brainsnn_video import VideoPredictor
from brainsnn_video.checkpoint_lab import state_hash,load_cases
from brainsnn_video.evolution import (inventory,train_arm,run,prior_exclusions,choose_group,
    gate,SEEDS,ARMS)
from brainsnn_video.v2_lab import sha256


def model_config():
    return dict(dim=8,layers=2,heads=2,frames=2,grid=4,grid_w=4,in_ch=3,kind="wave",
                causal=True,residual=True,kernel_version="dispersion",linear_pad=True,
                time_pos="none",data_source="balls",pole_param="softplus")


def model():
    torch.manual_seed(21)
    m=VideoPredictor(8,2,2,2,4,4,"wave",causal=True,residual=True,kernel_version="dispersion",
                     linear_pad=True,time_pos="none",in_ch=3)
    with torch.no_grad():
        m.head.weight.normal_(0,.03)
    return m.eval().requires_grad_(False)


def corpus(root):
    cases=[]
    for i in range(9):
        gen=torch.Generator().manual_seed(500+i)
        context=torch.rand(2,3,4,4,generator=gen)*.5
        future=torch.stack([context[-1]+.03*(j+1) for j in range(4)])
        file=root/f"case-{i}.pt"
        torch.save({"context":context,"future":future},file)
        cases.append(dict(id=f"case-{i}",split=("train","calibration","holdout")[i//3],
                          source_sha256=f"{i+1:064x}",path=file.name,sha256=sha256(file)))
    doc={"authorized":True,"prefix_causality_attested":True,"space":"rgb",
         "training_source_sha256":["f"*64],"cases":cases}
    manifest=root/"cases.json"
    manifest.write_text(json.dumps(doc))
    return manifest


class EvolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_real_adapter_training_restores_parent_and_merges(self):
        m=model()
        before=state_hash(m)
        ctx=torch.rand(2,3,4,4)*.5
        cases=[{"context":ctx,"future":torch.stack([ctx[-1]+.02*(j+1) for j in range(4)])}]
        for arm in ARMS:
            changed,stats=train_arm(m,cases,arm,2,17,2,3,.003,True)
            self.assertGreater(stats["changed_parameter_tensors"],0)
            self.assertEqual(stats["completed_updates"],2)
            self.assertNotEqual(state_hash(changed),before)
            self.assertEqual(state_hash(m),before)
            self.assertEqual(set(changed.state_dict()),set(m.state_dict()))
            self.assertLess(stats["trainable_parameters"],sum(p.numel() for p in m.parameters()))

    def test_inventory_and_lineage_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            file=root/"model_wave_v4.pt"
            torch.save({"state":model().state_dict(),"config":model_config()},file)
            file.with_name("result_wave_v4.json").write_text(json.dumps(model_config()))
            r=inventory(root,root/"inventory.json")
            self.assertEqual(r["count"],1)
            self.assertEqual(r["checkpoints"][0]["sha256"],sha256(file))
            self.assertEqual(r["checkpoints"][0]["status"],"weights_not_loaded")
            manifest=corpus(root)
            cfg=model_config()|{"evolution_lineage":[{"parent_checkpoint_sha256":"a"*64,
                                                       "consumed_source_sha256":[f"{1:064x}"]}]}
            _,excluded=prior_exclusions(cfg)
            with self.assertRaises(ValueError):
                load_cases(manifest,cfg,4,splits=("train","calibration","holdout"),excluded_sources=excluded)

    def test_group_requires_three_seeds_and_two_improvements(self):
        base=dict(rollout_mse=1.,motion_error=1.,late_mse=1.,detail_error=1.)
        rows=[{"arm":ARMS[0],"seed":s,"metrics":{k:.9 for k in base}} for s in SEEDS]
        self.assertIsNone(choose_group(rows[:2],base))
        self.assertEqual(choose_group(rows,base)["seed"],SEEDS[1])
        self.assertFalse(gate(base|{"frozen_mse":.5},base,[],[]))

    def test_end_to_end_training_calibration_holdout(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            file=root/"model_wave.pt"
            torch.save({"state":model().state_dict(),"config":model_config()},file)
            digest=sha256(file)
            manifest=corpus(root)
            args=SimpleNamespace(checkpoint=file,sha256=digest,config=None,manifest=manifest,
                out=root/"run",steps=2,horizon=4,rollout_steps=2,rank=2,lr=.003,
                device="cpu",export_passing=False)
            result=run(args)
            self.assertEqual(sha256(file),digest)
            self.assertTrue(result["parent_preserved"])
            self.assertFalse(result["promotion"])
            self.assertFalse(result["visual_quality_pass"])
            sel=json.loads((root/"run"/"selection.json").read_text())
            self.assertEqual(len(sel["trials"]),6)
            self.assertTrue(all(t["training"]["completed_updates"]==2 for t in sel["trials"]))
            self.assertTrue((root/"run"/"holdout-baseline.json").is_file())
            self.assertIsNone(result["research_export"])


if __name__=="__main__":
    unittest.main()
