import unittest

from trading_agents_lab.committee import run_committee
from trading_agents_lab.config import load_config


def uptrend(days=320):
    return [100.0 + 0.35 * i for i in range(days)]


def downtrend(days=320):
    return [220.0 - 0.35 * i for i in range(days)]


def flat(days=320):
    return [100.0] * days


class TestCommittee(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None)

    def test_uptrend_buys(self):
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], self.cfg)
        self.assertEqual(rec["decision"], "BUY")
        self.assertGreater(rec["position_fraction"], 0)
        self.assertGreaterEqual(rec["net_score"], self.cfg["thresholds"]["buy"])

    def test_downtrend_sells(self):
        rec = run_committee("TEST", "2025-01-01", downtrend(), [], self.cfg)
        self.assertEqual(rec["decision"], "SELL")
        self.assertLessEqual(rec["net_score"], self.cfg["thresholds"]["sell"])

    def test_flat_holds(self):
        rec = run_committee("TEST", "2025-01-01", flat(), [], self.cfg)
        self.assertEqual(rec["decision"], "HOLD")
        self.assertEqual(rec["net_score"], 0.0)

    def test_decision_record_shape(self):
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], self.cfg)
        for key in ("quant", "news", "bull_claims", "bear_claims",
                    "debate", "risk", "reasons"):
            self.assertIn(key, rec)
        self.assertTrue(rec["reasons"])

    def test_debate_rebuttal_reduces_weight(self):
        # Monotonic rise: RSI is 100 (bear overbought claim) and the
        # 60d return is far above +10%, so the bull rebuttal rule
        # fires and the bear claim keeps 75% of its weight.
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], self.cfg)
        factors = [d["factor"] for d in rec["debate"]]
        self.assertIn(0.75, factors)
        bear = {c["claim_id"]: c for c in rec["bear_claims"]}
        self.assertAlmostEqual(bear["bear_rsi_overbought"]["weight"],
                               round(1.25 * 0.75, 3))

    def test_one_round_means_no_debate(self):
        cfg = load_config(None, {"committee": {"debate_rounds": 1}})
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], cfg)
        self.assertEqual(rec["debate"], [])

    def test_bull_disabled(self):
        cfg = load_config(
            None, {"committee": {"agents": {"bull": False}}})
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], cfg)
        self.assertEqual(rec["bull_claims"], [])
        self.assertNotEqual(rec["decision"], "BUY")

    def test_quant_disabled_holds(self):
        cfg = load_config(
            None, {"committee": {"agents": {"quant": False}}})
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], cfg)
        self.assertEqual(rec["decision"], "HOLD")

    def test_thresholds_are_configurable(self):
        cfg = load_config(None, {"thresholds": {"buy": 99.0}})
        rec = run_committee("TEST", "2025-01-01", uptrend(), [], cfg)
        self.assertEqual(rec["decision"], "HOLD")


if __name__ == "__main__":
    unittest.main()
