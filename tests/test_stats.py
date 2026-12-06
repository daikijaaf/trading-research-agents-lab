import math
import unittest

from trading_agents_lab.stats import (
    annualized_sharpe, daily_returns, deflated_sharpe_ratio,
    expected_max_sharpe, kurtosis, sharpe_ratio, skewness)


class TestSharpe(unittest.TestCase):
    def test_known_value(self):
        # mean 0.02, sample stdev 0.01 -> Sharpe 2.0
        self.assertAlmostEqual(sharpe_ratio([0.01, 0.02, 0.03]), 2.0)

    def test_none_on_constant_series(self):
        self.assertIsNone(sharpe_ratio([0.01, 0.01, 0.01]))
        self.assertIsNone(sharpe_ratio([0.01]))

    def test_annualized_scales_by_sqrt_252(self):
        rets = [0.01, 0.02, 0.03, 0.0, 0.02]
        self.assertAlmostEqual(annualized_sharpe(rets),
                               sharpe_ratio(rets) * math.sqrt(252))

    def test_daily_returns(self):
        out = daily_returns([100.0, 110.0, 99.0])
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0], 0.1)
        self.assertAlmostEqual(out[1], -0.1)


class TestMoments(unittest.TestCase):
    def test_symmetric_series_has_zero_skew(self):
        self.assertAlmostEqual(
            skewness([-0.02, -0.01, 0.0, 0.01, 0.02]), 0.0)

    def test_kurtosis_bounds(self):
        self.assertGreaterEqual(
            kurtosis([0.01, -0.02, 0.03, 0.0, -0.01, 0.02]), 1.0)


class TestExpectedMaxSharpe(unittest.TestCase):
    def test_zero_below_two_trials(self):
        self.assertEqual(expected_max_sharpe([0.1, 0.2], 1), 0.0)

    def test_grows_with_trials(self):
        sharpes = [0.02, 0.05, 0.08, 0.03]
        self.assertGreater(expected_max_sharpe(sharpes, 100),
                           expected_max_sharpe(sharpes, 4))
        self.assertGreater(expected_max_sharpe(sharpes, 4), 0.0)


class TestDeflatedSharpe(unittest.TestCase):
    def setUp(self):
        # A clearly positive daily series and a flat-ish one.
        self.good = [0.004] * 200 + [-0.002] * 50
        self.trials = [sharpe_ratio(self.good), 0.01, -0.01, 0.0]

    def test_probability_bounds(self):
        out = deflated_sharpe_ratio(self.good, self.trials, 4)
        self.assertIsNotNone(out["dsr"])
        self.assertGreaterEqual(out["dsr"], 0.0)
        self.assertLessEqual(out["dsr"], 1.0)

    def test_more_trials_deflate(self):
        few = deflated_sharpe_ratio(self.good, self.trials, 4)["dsr"]
        many = deflated_sharpe_ratio(self.good, self.trials, 500)["dsr"]
        self.assertLess(many, few)

    def test_weak_series_scores_low(self):
        weak = [0.0005, -0.0004] * 125
        out = deflated_sharpe_ratio(weak, self.trials, 4)
        self.assertLess(out["dsr"], 0.95)


if __name__ == "__main__":
    unittest.main()
