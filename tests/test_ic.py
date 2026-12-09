import math
import unittest

from trading_agents_lab.stats import (information_coefficient,
                                      spearman_rank_correlation)


class TestSpearman(unittest.TestCase):
    def test_perfect_correlation(self):
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4],
                                      [10.0, 20.0, 30.0, 40.0]), 1.0)

    def test_perfect_negative_correlation(self):
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3, 4],
                                      [40.0, 30.0, 20.0, 10.0]), -1.0)

    def test_known_value(self):
        # Ranks agree except one swapped pair: rho = 0.5.
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 3], [0.01, 0.03, 0.02]),
            0.5)

    def test_ties_take_average_ranks(self):
        # x ranks: 1, 2.5, 2.5, 4 against y ranks 1, 2, 3, 4.
        # Pearson on those ranks: 4.5 / sqrt(4.5 * 5.0).
        self.assertAlmostEqual(
            spearman_rank_correlation([1, 2, 2, 3], [1, 2, 3, 4]),
            4.5 / math.sqrt(22.5))

    def test_too_few_pairs_returns_none(self):
        self.assertIsNone(spearman_rank_correlation([1, 2], [1, 2]))
        self.assertIsNone(spearman_rank_correlation([], []))
        self.assertIsNone(spearman_rank_correlation([1], [1]))

    def test_zero_variance_returns_none(self):
        self.assertIsNone(
            spearman_rank_correlation([5, 5, 5], [0.01, 0.02, 0.03]))
        self.assertIsNone(
            spearman_rank_correlation([1, 2, 3], [0.02, 0.02, 0.02]))

    def test_length_mismatch_returns_none(self):
        self.assertIsNone(
            spearman_rank_correlation([1, 2, 3], [1, 2, 3, 4]))

    def test_scale_and_shift_invariant(self):
        xs = [0.2, 0.9, 0.4, 0.7, 0.1]
        ys = [0.01, 0.05, -0.02, 0.03, -0.04]
        base = spearman_rank_correlation(xs, ys)
        scaled = spearman_rank_correlation(
            [100.0 * x + 7.0 for x in xs], ys)
        self.assertAlmostEqual(base, scaled)


class TestInformationCoefficient(unittest.TestCase):
    def setUp(self):
        # Hand-computable fixture. Per-date ICs: +1.0, -1.0, +0.5.
        # Two further dates are excluded: one has only 2 pairs, one
        # has constant scores (zero variance).
        self.pairs = [
            [(1.0, 0.01), (2.0, 0.02), (3.0, 0.03)],
            [(1.0, 0.03), (2.0, 0.02), (3.0, 0.01)],
            [(1.0, 0.01), (2.0, 0.03), (3.0, 0.02)],
            [(1.0, 0.01), (2.0, 0.02)],
            [(5.0, 0.01), (5.0, 0.02), (5.0, 0.03)],
        ]
        self.out = information_coefficient(self.pairs)

    def test_per_date_ics(self):
        self.assertEqual(len(self.out["ic_by_date"]), 3)
        for got, want in zip(self.out["ic_by_date"], [1.0, -1.0, 0.5]):
            self.assertAlmostEqual(got, want)

    def test_excluded_dates_counted(self):
        self.assertEqual(self.out["n_dates"], 3)
        self.assertEqual(self.out["n_dates_excluded"], 2)

    def test_mean_std_icir_tstat(self):
        # Mean of [1, -1, 0.5] is 1/6; sample variance is 13/12.
        mean = 1.0 / 6.0
        sd = math.sqrt(13.0 / 12.0)
        self.assertAlmostEqual(self.out["mean_ic"], mean)
        self.assertAlmostEqual(self.out["ic_std"], sd)
        self.assertAlmostEqual(self.out["icir"], mean / sd)
        self.assertAlmostEqual(self.out["t_stat"],
                               mean / (sd / math.sqrt(3)))

    def test_positive_rate(self):
        self.assertAlmostEqual(self.out["positive_rate"], 2.0 / 3.0)

    def test_pooled_uses_all_pairs(self):
        flat_scores = [p[0] for day in self.pairs for p in day]
        flat_returns = [p[1] for day in self.pairs for p in day]
        self.assertEqual(self.out["n_pairs"], 14)
        self.assertAlmostEqual(
            self.out["pooled_spearman"],
            spearman_rank_correlation(flat_scores, flat_returns))

    def test_empty_input(self):
        out = information_coefficient([])
        self.assertIsNone(out["mean_ic"])
        self.assertIsNone(out["ic_std"])
        self.assertIsNone(out["icir"])
        self.assertIsNone(out["t_stat"])
        self.assertIsNone(out["positive_rate"])
        self.assertIsNone(out["pooled_spearman"])
        self.assertEqual(out["n_dates"], 0)
        self.assertEqual(out["n_dates_excluded"], 0)
        self.assertEqual(out["n_pairs"], 0)

    def test_single_date_has_no_std(self):
        out = information_coefficient(
            [[(1.0, 0.01), (2.0, 0.02), (3.0, 0.03)]])
        self.assertAlmostEqual(out["mean_ic"], 1.0)
        self.assertIsNone(out["ic_std"])
        self.assertIsNone(out["icir"])
        self.assertIsNone(out["t_stat"])
        self.assertAlmostEqual(out["positive_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
