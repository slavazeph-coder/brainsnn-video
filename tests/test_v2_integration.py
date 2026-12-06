"""Real incumbent CPU fixture and FFmpeg video pipeline integration; no model downloads."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import torch

from brainsnn_video.v2_lab import (configs, evaluate, summarize, prepare_arena,
                                  read_json, tally, DIMENSIONS, sha256)


class IntegrationTests(unittest.TestCase):
    def test_real_incumbent_observed_memory_and_frozen_control(self):
        torch.set_num_threads(1)
        name, cfg = next(configs())
        self.assertEqual(name, "baseline")
        rows = evaluate(cfg, (741101,), name)
        frozen = evaluate(cfg, (741101,), "frozen_last")
        self.assertEqual(len(rows), 14)
        self.assertEqual(len(frozen), 14)
        self.assertEqual(summarize(frozen)["recall_loss"], 1.)
        self.assertEqual(summarize(frozen)["false_presence"], 0.)
        for arm in (rows, frozen):
            report = summarize(arm)
            self.assertGreater(report["n_positive"], 0)
            self.assertGreater(report["n_negative"], 0)
            self.assertGreaterEqual(report["full_mse"], 0.)
        print("V2 incumbent one-seed smoke (NOT a holdout win):", json.dumps(summarize(rows), sort_keys=True))
        print("V2 frozen one-seed smoke:", json.dumps(summarize(frozen), sort_keys=True))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg tools required")
    def test_native_pair_pipeline_and_tally(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for arm, src in (("baseline", "testsrc2"), ("candidate", "color=c=red")):
                if arm == "baseline":
                    src += "=size=128x72:rate=12"
                else:
                    src += ":size=128x72:rate=12"
                subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",src,
                                "-t","1","-c:v","libx264","-pix_fmt","yuv420p",
                                str(root/f"{arm}.mp4")], check=True, timeout=60)
            pair = {"id":"smoke","source_id":"synthetic-source","prompt":"diagnostic test",
                    "seed":1}
            for arm in ("baseline","candidate"):
                pair[arm] = {"path":arm+".mp4","model":"synthetic-generator",
                             "revision":"fixture-only","wall_seconds":1,"peak_vram_mib":1}
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps({"pairs":[pair]}))
            out = root/"arena"
            self.assertEqual(prepare_arena(manifest,out)["pairs"],1)
            receipt = read_json(out/"receipts.private.json")[0]
            self.assertEqual(receipt["arms"]["candidate"]["frames"],12)
            self.assertGreater(receipt["arms"]["baseline"]["mean_luma_change"],
                               receipt["arms"]["candidate"]["mean_luma_change"])
            key = read_json(out/"role-key.private.json")
            ballot = read_json(out/"ballot.json")
            ballot["reviewer"] = "synthetic-ballot-not-human"
            for side, arm in key["smoke"].items():
                self.assertEqual(sha256(out/ballot["pairs"][0]["clips"][side]),
                                 receipt["arms"][arm]["sha256"])
            ballot["pairs"][0]["votes"] = {d:"tie" for d in DIMENSIONS}
            self.assertEqual(tally(key,[ballot])["dimensions"]["overall"]["candidate_preference"],.5)
            with self.assertRaises(FileExistsError):
                prepare_arena(manifest,out)
            pair["candidate"]["path"] = "baseline.mp4"
            manifest.write_text(json.dumps({"pairs":[pair]}))
            with self.assertRaises(ValueError):
                prepare_arena(manifest,root/"duplicate")


if __name__ == "__main__":
    unittest.main()
