import unittest
from pathlib import Path

from trading_agents_lab.config import load_config
from trading_agents_lab.evaluate import _correctness, run_evaluation
from trading_agents_lab.portfolio import PaperPortfolio

ROOT = Path(__file__).resolve().parent.parent

STRATEGIES = ("committee", "buy_and_hold", "single_rule", "random_forest")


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


class TestPortfolioCosts(unittest.TestCase):
    def test_zero_rate_is_the_original_accounting(self):
        pf = PaperPortfolio(1000.0)
        pf.buy_to_fraction("X", 100.0, 0.5, 1000.0, "d1", "test")
        self.assertEqual(pf.cash, 500.0)
        self.assertEqual(pf.total_costs, 0.0)
        pf.sell_all("X", 110.0, "d2", "test")
        self.assertEqual(pf.cash, 1050.0)

    def test_costs_come_out_of_cash(self):
        pf = PaperPortfolio(1000.0, cost_rate=0.01)
        trade = pf.buy_to_fraction("X", 100.0, 0.5, 1000.0, "d1", "t")
        self.assertAlmostEqual(trade["cost"], 5.0)
        self.assertAlmostEqual(pf.cash, 495.0)
        self.assertAlmostEqual(pf.total_costs, 5.0)
        sell = pf.sell_all("X", 100.0, "d2", "t")
        self.assertAlmostEqual(sell["cost"], 5.0)
        self.assertAlmostEqual(pf.cash, 990.0)
        self.assertAlmostEqual(pf.total_costs, 10.0)


class TestFourStrategiesCostsAndDSR(unittest.TestCase):
    """One shared evaluation run for the four-strategy assertions."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / "config.json")
        cls.result = run_evaluation(ROOT, cls.cfg)

    def test_all_four_strategies_present(self):
        for variant in ("strategies", "strategies_with_costs"):
            for name in STRATEGIES:
                self.assertIn(name, self.result[variant])

    def test_zero_cost_blocks_reproduce_published(self):
        st = self.result["strategies"]
        self.assertEqual(st["committee"]["final_equity"], 1131903.65)
        self.assertEqual(st["committee"]["trades"], 25)
        self.assertEqual(st["buy_and_hold"]["final_equity"], 1302081.01)
        self.assertEqual(st["single_rule"]["final_equity"], 1208678.94)

    def test_costs_never_help(self):
        free = self.result["strategies"]
        cost = self.result["strategies_with_costs"]
        for name in STRATEGIES:
            self.assertLessEqual(cost[name]["total_return"],
                                 free[name]["total_return"] + 1e-12)
            self.assertEqual(cost[name]["trades"], free[name]["trades"])
            if free[name]["trades"] > 0:
                self.assertGreater(cost[name]["total_costs"], 0.0)

    def test_random_forest_outcome_accounting(self):
        rfo = self.result["random_forest"]["outcome"]
        total = self.result["outcome"]["total_decisions"]
        self.assertEqual(rfo["judged"] + rfo["excluded_horizon"]
                         + rfo["no_prediction"], total)
        self.assertEqual(
            rfo["verified"],
            sum(b["correct"] for b in rfo["by_decision"].values()))
        self.assertGreater(rfo["judged"], 0)

    def test_multiple_testing_block(self):
        mt = self.result["multiple_testing"]
        self.assertEqual(mt["trials_declared"], 4)
        self.assertIn(mt["best_strategy"], STRATEGIES)
        self.assertGreaterEqual(mt["deflated_sharpe_ratio"], 0.0)
        self.assertLessEqual(mt["deflated_sharpe_ratio"], 1.0)
        tc = self.result["transaction_costs"]
        self.assertEqual(tc["ranking_changed"],
                         tc["order_zero_cost"] != tc["order_with_costs"])

    def test_zero_cost_rate_makes_variants_equal(self):
        cfg = load_config(ROOT / "config.json",
                          {"costs": {"rate_per_trade": 0.0}})
        result = run_evaluation(ROOT, cfg)
        for name in STRATEGIES:
            self.assertEqual(result["strategies"][name]["final_equity"],
                             result["strategies_with_costs"][name]
                             ["final_equity"])


if __name__ == "__main__":
    unittest.main()
