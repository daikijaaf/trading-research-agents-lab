import unittest
from pathlib import Path

from trading_agents_lab.config import load_config
from trading_agents_lab.evaluate import _correctness, run_evaluation

ROOT = Path(__file__).resolve().parent.parent


class TestCorrectnessRule(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None)

    def test_buy(self):
        self.assertTrue(_correctness("BUY", 0.01, self.cfg))
        self.assertFalse(_correctness("BUY", -0.01, self.cfg))
        self.assertFalse(_correctness("BUY", 0.0, self.cfg))

    def test_sell(self):
        self.assertTrue(_correctness("SELL", -0.01, self.cfg))
        self.assertFalse(_correctness("SELL", 0.01, self.cfg))

    def test_hold_band(self):
        band = self.cfg["thresholds"]["hold_band"]
        self.assertTrue(_correctness("HOLD", band, self.cfg))
        self.assertTrue(_correctness("HOLD", -band, self.cfg))
        self.assertFalse(_correctness("HOLD", band + 0.01, self.cfg))


class TestEvaluationReproducibility(unittest.TestCase):
    def test_evaluation_reproduces_exactly(self):
        cfg = load_config(ROOT / "config.json")
        first = run_evaluation(ROOT, cfg)
        second = run_evaluation(ROOT, cfg)
        self.assertEqual(first["outcome"], second["outcome"])
        self.assertEqual(first["strategies"], second["strategies"])
        self.assertEqual(first["decisions"], second["decisions"])

    def test_evaluation_shape(self):
        cfg = load_config(ROOT / "config.json")
        result = run_evaluation(ROOT, cfg)
        oc = result["outcome"]
        self.assertEqual(
            oc["judged"] + oc["excluded_horizon"], oc["total_decisions"])
        self.assertEqual(
            oc["verified"],
            sum(b["correct"] for b in oc["by_decision"].values()))
        for name in ("committee", "buy_and_hold", "single_rule"):
            block = result["strategies"][name]
            self.assertGreater(block["final_equity"], 0)
            self.assertLessEqual(block["max_drawdown"], 0)


if __name__ == "__main__":
    unittest.main()
