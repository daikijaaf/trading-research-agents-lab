import unittest

from trading_agents_lab.agents import bear_case, bull_case, risk_assessment
from trading_agents_lab.config import load_config


def quant_stub(**kw):
    base = {
        "price": 100.0, "return_20d": 0.0, "return_60d": 0.0,
        "return_252d": 0.0, "volatility_20d": 0.20, "sma_fast": 100.0,
        "sma_slow": 100.0, "price_vs_sma_fast": 0.0,
        "price_vs_sma_slow": 0.0, "rsi": 50.0,
        "max_drawdown_252d": -0.05, "drawdown_from_high": -0.02,
        "history_days": 300,
    }
    base.update(kw)
    return base


NEWS_FLAT = {"count": 0, "mean_score": 0.0, "positive": 0,
             "negative": 0, "neutral": 0}


class TestAgents(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None)

    def test_every_claim_carries_evidence(self):
        q = quant_stub(price=120.0, sma_fast=110.0, sma_slow=100.0,
                       return_60d=0.25, rsi=60.0)
        news = {"count": 4, "mean_score": 0.5, "positive": 3,
                "negative": 1, "neutral": 0}
        for claim in bull_case(q, news, self.cfg) + bear_case(q, news, self.cfg):
            self.assertTrue(claim.evidence, claim.claim_id)
            self.assertGreater(claim.weight, 0)

    def test_bull_uptrend_claim(self):
        q = quant_stub(price=120.0, sma_fast=110.0, sma_slow=100.0)
        ids = [c.claim_id for c in bull_case(q, NEWS_FLAT, self.cfg)]
        self.assertIn("bull_uptrend", ids)

    def test_bear_overbought_claim(self):
        q = quant_stub(rsi=85.0)
        ids = [c.claim_id for c in bear_case(q, NEWS_FLAT, self.cfg)]
        self.assertIn("bear_rsi_overbought", ids)

    def test_risk_levels(self):
        self.assertEqual(
            risk_assessment(quant_stub(volatility_20d=0.10), self.cfg)
            ["risk_level"], "low")
        self.assertEqual(
            risk_assessment(quant_stub(volatility_20d=0.25), self.cfg)
            ["risk_level"], "moderate")
        self.assertEqual(
            risk_assessment(quant_stub(volatility_20d=0.40), self.cfg)
            ["risk_level"], "high")
        extreme = risk_assessment(quant_stub(volatility_20d=0.80), self.cfg)
        self.assertEqual(extreme["risk_level"], "extreme")
        self.assertTrue(extreme["veto"])

    def test_risk_cap_clamped(self):
        low_vol = risk_assessment(quant_stub(volatility_20d=0.02), self.cfg)
        self.assertLessEqual(low_vol["position_fraction_cap"],
                             self.cfg["risk"]["max_position_fraction"])
        high_vol = risk_assessment(quant_stub(volatility_20d=0.45), self.cfg)
        self.assertGreaterEqual(high_vol["position_fraction_cap"],
                                self.cfg["risk"]["min_position_fraction"])

    def test_risk_zero_volatility_no_crash(self):
        out = risk_assessment(quant_stub(volatility_20d=0.0), self.cfg)
        self.assertEqual(out["risk_level"], "low")
        self.assertEqual(out["position_fraction_cap"],
                         self.cfg["risk"]["max_position_fraction"])

    def test_risk_deep_drawdown_escalates(self):
        out = risk_assessment(
            quant_stub(volatility_20d=0.10, max_drawdown_252d=-0.45),
            self.cfg)
        self.assertEqual(out["risk_level"], "high")


if __name__ == "__main__":
    unittest.main()
