import unittest
from brainsnn_video.v2_lab import pareto, choose, tally, DIMENSIONS, CALIBRATION, HOLDOUT, summarize
from brainsnn_video.world_conditioning import WorldMemory, Anchor


def trial(name, recall, false, mse):
    return dict(name=name, recall_loss=recall, false_presence=false, full_mse=mse)


class LabTests(unittest.TestCase):
    def test_tradeoff_and_no_regression(self):
        base = trial("baseline", .4, .2, .01)
        better = trial("better", .2, .1, .0101)
        worse = trial("worse", .1, .8, .01)
        self.assertEqual(choose([base, better, worse], base), better)
        self.assertEqual(choose([base, worse], base), base)
        self.assertIn(worse, pareto([base, better, worse]))
        self.assertNotIn(trial("bad", .9, .9, .1), pareto([base, trial("bad", .9, .9, .1)]))

    def test_disjoint_seeds(self):
        self.assertEqual(len(CALIBRATION), 3)
        self.assertEqual(len(HOLDOUT), 3)
        self.assertFalse(set(CALIBRATION) & set(HOLDOUT))

    def test_summary_keeps_false_presence_separate(self):
        p = dict(event_scored=True, event_present=True, joint_hit=1, full_mse=.01, wall_seconds=1)
        n = dict(event_scored=False, event_present=False, false_presence=True, full_mse=.02, wall_seconds=1)
        r = summarize([p, n])
        self.assertEqual(r["recall_loss"], 0)
        self.assertEqual(r["false_presence"], 1)

    def test_tally_blind_mapping_and_ties(self):
        key = {"case": {"A": "candidate", "B": "baseline"}}
        votes = {d: "A" for d in DIMENSIONS}
        votes["geometry"] = "tie"
        ballot = {"reviewer": "r1", "pairs": [{"id": "case", "votes": votes}]}
        result = tally(key, [ballot])
        self.assertEqual(result["dimensions"]["overall"]["candidate_preference"], 1)
        self.assertEqual(result["dimensions"]["geometry"]["candidate_preference"], .5)
        self.assertFalse(result["promotion"])
        with self.assertRaises(ValueError):
            tally(key, [ballot, ballot])
        with self.assertRaises(ValueError):
            tally(key, [{"reviewer":"r2","pairs":[]}])
        with self.assertRaises(ValueError):
            tally({"case":{"A":"candidate","B":"candidate"}}, [ballot])

    def test_spatial_memory_updates_and_unknown_visibility(self):
        m = WorldMemory("site", max_entities=1)
        m.observe(0, [Anchor("robot", (1, 2, 3), .95, 0, "image1")])
        self.assertEqual(m.conditioning("site", 0)["anchors"][0]["status"], "observed")
        m.observe(1, [])
        self.assertEqual(m.conditioning("site", 1)["anchors"][0]["status"], "historical_unverified")
        m.observe(2, [Anchor("robot", (2, 2, 3), .95, 2, "image2")])
        self.assertEqual(m.conditioning("site", 2)["anchors"][0]["position_m"], [2,2,3])
        with self.assertRaises(ValueError):
            m.observe(3, [Anchor("extra", (0,0,0), .99, 3, "image3")])
        self.assertEqual(m.last_frame, 2)
        with self.assertRaises(ValueError):
            m.conditioning("other", 2)
        with self.assertRaises(ValueError):
            m.conditioning("site", 1)

    def test_low_confidence_and_duplicate(self):
        m = WorldMemory("site")
        m.observe(0, [Anchor("a", (0,0,0), .1, 0, "a")])
        self.assertEqual(m.conditioning("site",0)["anchors"], [])
        a = Anchor("a", (0,0,0), 1, 1, "a")
        with self.assertRaises(ValueError):
            m.observe(1, [a,a])
        self.assertEqual(m.last_frame, 0)


if __name__ == "__main__":
    unittest.main()
