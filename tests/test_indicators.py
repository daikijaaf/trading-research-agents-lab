import math
import unittest

from trading_agents_lab import indicators as ind


class TestIndicators(unittest.TestCase):
    def test_sma_known_value(self):
        self.assertAlmostEqual(ind.sma([1, 2, 3, 4, 5], 3), 4.0)
        self.assertIsNone(ind.sma([1, 2], 3))

    def test_total_return(self):
        closes = [100.0] * 20 + [110.0]
        self.assertAlmostEqual(ind.total_return(closes, 20), 0.10)
        self.assertIsNone(ind.total_return([100.0], 20))

    def test_volatility_of_constant_series_is_zero(self):
        self.assertEqual(ind.annualized_volatility([100.0] * 30, 20), 0.0)

    def test_volatility_known_value(self):
        # Alternating +1% / -1% returns: std is 0.01 (population of the
        # two values around their 0 mean, sample std = sqrt(2)*0.01/sqrt(2))
        closes = [100.0]
        for i in range(20):
            closes.append(closes[-1] * (1.01 if i % 2 == 0 else 0.99))
        vol = ind.annualized_volatility(closes, 20)
        rets = ind.daily_returns(closes)
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        self.assertAlmostEqual(vol, math.sqrt(var) * math.sqrt(252))

    def test_max_drawdown(self):
        closes = [100.0, 120.0, 60.0, 90.0]
        self.assertAlmostEqual(ind.max_drawdown(closes), -0.5)
        self.assertAlmostEqual(ind.drawdown_from_high(closes, 4), -0.25)

    def test_rsi_all_gains_is_100(self):
        closes = [float(i) for i in range(1, 40)]
        self.assertAlmostEqual(ind.rsi(closes, 14), 100.0)

    def test_rsi_flat_is_50(self):
        self.assertAlmostEqual(ind.rsi([100.0] * 30, 14), 50.0)

    def test_rsi_needs_history(self):
        self.assertIsNone(ind.rsi([1.0, 2.0], 14))

    def test_compute_indicators_shape(self):
        from trading_agents_lab.config import load_config
        cfg = load_config(None)
        closes = [100.0 + i * 0.1 for i in range(300)]
        snap = ind.compute_indicators(closes, cfg)
        self.assertEqual(snap["history_days"], 300)
        self.assertIsNotNone(snap["sma_slow"])
        self.assertGreater(snap["price"], snap["sma_fast"])


if __name__ == "__main__":
    unittest.main()
