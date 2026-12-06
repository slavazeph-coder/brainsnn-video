import unittest
from brainsnn_video.adaptive_search import AdaptiveSearch


class AdaptiveTests(unittest.TestCase):
    def test_deterministic_bounded_trials(self):
        a=AdaptiveSearch(8,None)
        b=AdaptiveSearch(8,None)
        for i in range(8):
            t,p=a.ask();u,q=b.ask()
            self.assertEqual(p,q)
            self.assertIn(p["kind"],("residual_gain","mix_gain","pole_shift"))
            metrics=[float(i+1)]*4
            a.tell(t,metrics);b.tell(u,metrics)
        self.assertEqual(len(a.study.trials),8)
        with self.assertRaises(ValueError):a.ask()

    def test_failed_trial(self):
        a=AdaptiveSearch(8,None)
        t,_=a.ask();a.fail(t)
        self.assertEqual(a.study.trials[0].state.name,"FAIL")


if __name__=="__main__":
    unittest.main()
