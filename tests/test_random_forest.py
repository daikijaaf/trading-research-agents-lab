import random
import unittest
from pathlib import Path

from trading_agents_lab.config import load_config
from trading_agents_lab.data import load_prices
from trading_agents_lab.indicators import compute_indicators
from trading_agents_lab.random_forest import (
    FEATURE_NAMES, RandomForest, build_samples, eligible_samples,
    features_from_closes, forward_label, train_forest)

ROOT = Path(__file__).resolve().parent.parent


def _rows(closes):
    return [{"date": f"2021-01-{i + 1:02d}", "close": c}
            for i, c in enumerate(closes)]


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(None)

    def test_features_none_on_short_history(self):
        closes = [100.0 + i * 0.1 for i in range(100)]
        self.assertIsNone(features_from_closes(closes, self.cfg))

    def test_features_match_quant_snapshot(self):
        closes = [100.0 + 8.0 * ((i * 37) % 23) / 23.0 + i * 0.05
                  for i in range(400)]
        feats = features_from_closes(closes, self.cfg)
        snap = compute_indicators(closes, self.cfg)
        self.assertIsNotNone(feats)
        self.assertEqual(len(feats), len(FEATURE_NAMES))
        for name, value in zip(FEATURE_NAMES, feats):
            self.assertAlmostEqual(value, snap[name])

    def test_features_do_not_depend_on_future_prices(self):
        base = [100.0 + ((i * 53) % 29) - 14.0 + i * 0.03
                for i in range(400)]
        altered = base[:300] + [c * 3.0 for c in base[300:]]
        f_base = features_from_closes(base[:300], self.cfg)
        f_altered = features_from_closes(altered[:300], self.cfg)
        self.assertEqual(f_base, f_altered)


class TestForwardLabel(unittest.TestCase):
    def test_up_down_and_missing(self):
        rows = _rows([100.0, 101.0, 102.0, 103.0])
        self.assertEqual(forward_label(rows, 0, 2), 1)
        rows_down = _rows([100.0, 99.0, 98.0, 97.0])
        self.assertEqual(forward_label(rows_down, 0, 2), 0)
        self.assertIsNone(forward_label(rows, 2, 2))


class TestLeakageGuard(unittest.TestCase):
    """The embargo: a training sample's label must be fully known
    before the decision it trains for."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT / "config.json")
        cls.prices = load_prices(ROOT, cls.cfg)
        n = len(cls.prices["ACME"])
        cls.start = n - cls.cfg["evaluation"]["eval_days"]
        cls.samples = build_samples(cls.prices, cls.cfg, cls.start)

    def test_samples_exist(self):
        self.assertGreater(len(self.samples), 100)

    def test_eligible_samples_have_known_labels(self):
        horizon = self.cfg["evaluation"]["horizon_days"]
        for idx in (self.start, self.start + 100, self.start + 300):
            eligible = eligible_samples(self.samples, idx)
            self.assertTrue(eligible)
            for s in eligible:
                # The label uses closes up to index + 1 + horizon;
                # eligibility requires that index to be <= idx.
                self.assertLessEqual(s["label_known_idx"], idx)
                self.assertEqual(
                    s["label_known_idx"], s["index"] + 1 + horizon)
                self.assertLess(s["index"], idx)

    def test_ineligible_samples_are_excluded(self):
        idx = self.start
        eligible_ids = {(s["symbol"], s["index"])
                        for s in eligible_samples(self.samples, idx)}
        for s in self.samples:
            if s["label_known_idx"] > idx:
                self.assertNotIn((s["symbol"], s["index"]), eligible_ids)

    def test_train_forest_none_below_min_samples(self):
        early = eligible_samples(self.samples, 0)
        self.assertEqual(early, [])
        self.assertIsNone(train_forest(self.samples, 0, self.cfg))

    def test_train_forest_trains_in_window(self):
        forest = train_forest(self.samples, self.start, self.cfg)
        self.assertIsNotNone(forest)
        self.assertEqual(len(forest.trees),
                         self.cfg["random_forest"]["n_trees"])


class TestForestBehaviour(unittest.TestCase):
    def _separable(self, n=120, seed=7):
        rng = random.Random(seed)
        X, y = [], []
        for _ in range(n):
            x = [rng.uniform(-1, 1) for _ in range(4)]
            X.append(x)
            y.append(1 if x[0] + x[1] > 0 else 0)
        return X, y

    def test_determinism_same_seed(self):
        X, y = self._separable()
        f1 = RandomForest(15, 4, 5, 3, seed=42).fit(X, y)
        f2 = RandomForest(15, 4, 5, 3, seed=42).fit(X, y)
        for x in X[:20]:
            self.assertEqual(f1.predict_one(x), f2.predict_one(x))

    def test_learns_a_separable_pattern(self):
        X, y = self._separable()
        forest = RandomForest(15, 4, 5, 3, seed=42).fit(X, y)
        correct = sum(1 for x, t in zip(X, y)
                      if forest.predict_one(x) == t)
        self.assertGreater(correct / len(y), 0.8)

    def test_tie_predicts_zero(self):
        class Stub:
            def __init__(self, v):
                self.v = v

            def predict_one(self, x):
                return self.v

        forest = RandomForest(2, 4, 5, 3, seed=1)
        forest.trees = [Stub(0), Stub(1)]
        self.assertEqual(forest.predict_proba_up([0.0]), 0.5)
        self.assertEqual(forest.predict_one([0.0]), 0)


if __name__ == "__main__":
    unittest.main()
