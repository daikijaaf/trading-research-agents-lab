"""Random forest benchmark: a single ML model as a comparison point.

Why this exists: the committee is a hand-built deliberation process.
A fair question is whether one plain machine-learning model, fed
the same Quant indicators, does better or worse. Gradient boosting
is the usual strongest answer for tabular data, but it is not in the
standard library; a random forest is the closest classical model
that can be implemented here with zero dependencies, and it is the
benchmark this module provides. (The lab's single-rule benchmark
covers the other end of the argument: the simplest interpretable
baseline.)

Method, fixed before the first run (changing it is an
evaluation-side change and belongs in changes.json):

- Features are the Quant agent's snapshot at the decision date:
  the values of `compute_indicators` listed in FEATURE_NAMES,
  computed from closes up to that date only.
- The target is the direction of the forward return over the
  evaluation horizon, measured exactly the way the committee's
  correctness rule measures it: from the execution close (t+1) over
  `evaluation.horizon_days` days. Label 1 when the forward return
  is > 0, else 0. The strategy's implied decision is BUY when the
  forest predicts 1 and SELL when it predicts 0, so the same
  pre-registered correctness rule judges it.
- Training is walk-forward with an embargo. A sample dated i has a
  label that is only known at close i + 1 + horizon. The forest
  that decides at date t is trained only on samples whose
  label_known_idx <= t, i.e. only on outcomes that had fully
  happened before the decision. Samples are pooled across the
  universe (the features are scale-free: returns, ratios, RSI).
- Hyperparameters are deliberately small (few, shallow trees):
  the judged sample is about a hundred decisions, and a large
  forest would mostly memorise one synthetic history. The seed is
  fixed, so the benchmark reproduces exactly.

Everything is deterministic: same data, config and seed give the
same predictions on every run.
"""

from __future__ import annotations

import math
import random

from .indicators import compute_indicators

FEATURE_NAMES = [
    "return_20d",
    "return_60d",
    "return_252d",
    "volatility_20d",
    "price_vs_sma_fast",
    "price_vs_sma_slow",
    "rsi",
    "max_drawdown_252d",
    "drawdown_from_high",
]

_MAX_THRESHOLDS = 32


def features_from_closes(closes: list[float], cfg: dict) -> list[float] | None:
    """Feature vector for one symbol at one date, or None.

    `closes` must end at the decision date. Returns None when any
    feature cannot be computed from the available history (the
    indicators module reports None rather than inventing a value,
    and this benchmark does not impute).
    """
    snap = compute_indicators(closes, cfg)
    values = [snap[name] for name in FEATURE_NAMES]
    if any(v is None for v in values):
        return None
    return [float(v) for v in values]


def forward_label(rows: list[dict], exec_idx: int,
                  horizon: int) -> int | None:
    """Direction label for a decision executed at exec_idx.

    1 when the close `horizon` days after the execution close is
    higher, else 0. None when the horizon runs past the data, so
    the label does not exist yet and the sample cannot be used.
    """
    fwd_idx = exec_idx + horizon
    if fwd_idx >= len(rows):
        return None
    fwd = rows[fwd_idx]["close"] / rows[exec_idx]["close"] - 1.0
    return 1 if fwd > 0 else 0


def build_samples(prices: dict, cfg: dict, start: int) -> list[dict]:
    """All labelled samples on the evaluation's decision grid.

    Grid points are the indices congruent to `start` modulo the
    decision interval (the same grid the evaluation decides on,
    extended backwards over the full history). Each sample records
    `label_known_idx`: the first date at which its label could be
    known. A sample may only train a decision dated on or after
    that index; `eligible_samples` enforces it.
    """
    interval = cfg["portfolio"]["decision_interval_days"]
    horizon = cfg["evaluation"]["horizon_days"]
    samples: list[dict] = []
    for symbol, rows in prices.items():
        n = len(rows)
        closes = [r["close"] for r in rows]
        first = start % interval
        for idx in range(first, n - 1, interval):
            feats = features_from_closes(closes[:idx + 1], cfg)
            if feats is None:
                continue
            label = forward_label(rows, idx + 1, horizon)
            if label is None:
                continue
            samples.append({
                "symbol": symbol,
                "index": idx,
                "date": rows[idx]["date"],
                "features": feats,
                "label": label,
                "label_known_idx": idx + 1 + horizon,
            })
    samples.sort(key=lambda s: (s["index"], s["symbol"]))
    return samples


def eligible_samples(samples: list[dict], decision_idx: int) -> list[dict]:
    """Samples whose labels were fully known by `decision_idx`.

    This is the leak guard: a sample is eligible only when its
    forward window had closed on or before the decision date.
    """
    return [s for s in samples if s["label_known_idx"] <= decision_idx]


def _gini(labels: list[int]) -> float:
    if not labels:
        return 0.0
    p1 = sum(labels) / len(labels)
    p0 = 1.0 - p1
    return 1.0 - p0 * p0 - p1 * p1


class _Node:
    __slots__ = ("prediction", "feature", "threshold", "left", "right")

    def __init__(self, prediction: int):
        self.prediction = prediction
        self.feature = -1
        self.threshold = 0.0
        self.left: _Node | None = None
        self.right: _Node | None = None


class DecisionTree:
    """A small CART classifier (Gini), standard library only."""

    def __init__(self, max_depth: int, min_samples_leaf: int,
                 features_per_split: int, rng: random.Random):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.features_per_split = features_per_split
        self.rng = rng
        self.root: _Node | None = None

    def fit(self, X: list[list[float]], y: list[int]) -> "DecisionTree":
        self.root = self._build(X, y, depth=0)
        return self

    def _majority(self, y: list[int]) -> int:
        return 1 if sum(y) * 2 > len(y) else 0

    def _build(self, X: list[list[float]], y: list[int],
               depth: int) -> _Node:
        node = _Node(self._majority(y))
        n = len(y)
        if (depth >= self.max_depth or n < 2 * self.min_samples_leaf
                or all(v == y[0] for v in y)):
            return node
        p = len(X[0])
        k = min(self.features_per_split, p)
        features = self.rng.sample(range(p), k)
        parent_gini = _gini(y)
        best: tuple[float, int, float] | None = None
        for f in features:
            values = sorted({row[f] for row in X})
            if len(values) < 2:
                continue
            thresholds = [(values[i] + values[i + 1]) / 2.0
                          for i in range(len(values) - 1)]
            if len(thresholds) > _MAX_THRESHOLDS:
                step = len(thresholds) / _MAX_THRESHOLDS
                thresholds = [thresholds[int(i * step)]
                              for i in range(_MAX_THRESHOLDS)]
            for thr in thresholds:
                left_y = [y[i] for i in range(n) if X[i][f] <= thr]
                right_y = [y[i] for i in range(n) if X[i][f] > thr]
                if (len(left_y) < self.min_samples_leaf
                        or len(right_y) < self.min_samples_leaf):
                    continue
                gain = (parent_gini
                        - (len(left_y) * _gini(left_y)
                           + len(right_y) * _gini(right_y)) / n)
                if best is None or gain > best[0]:
                    best = (gain, f, thr)
        if best is None or best[0] <= 0.0:
            return node
        _, bf, bthr = best
        left_idx = [i for i in range(n) if X[i][bf] <= bthr]
        right_idx = [i for i in range(n) if X[i][bf] > bthr]
        node.feature = bf
        node.threshold = bthr
        node.left = self._build([X[i] for i in left_idx],
                                [y[i] for i in left_idx], depth + 1)
        node.right = self._build([X[i] for i in right_idx],
                                 [y[i] for i in right_idx], depth + 1)
        return node

    def predict_one(self, x: list[float]) -> int:
        node = self.root
        assert node is not None
        while node.feature >= 0:
            node = node.left if x[node.feature] <= node.threshold \
                else node.right
            assert node is not None
        return node.prediction


class RandomForest:
    """Bootstrap-aggregated small trees with a fixed seed."""

    def __init__(self, n_trees: int, max_depth: int,
                 min_samples_leaf: int, features_per_split: int,
                 seed: int):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.features_per_split = features_per_split
        self.seed = seed
        self.trees: list[DecisionTree] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "RandomForest":
        rng = random.Random(self.seed)
        n = len(X)
        self.trees = []
        for _ in range(self.n_trees):
            idx = [rng.randrange(n) for _ in range(n)]
            tree = DecisionTree(self.max_depth, self.min_samples_leaf,
                                self.features_per_split, rng)
            tree.fit([X[i] for i in idx], [y[i] for i in idx])
            self.trees.append(tree)
        return self

    def predict_proba_up(self, x: list[float]) -> float:
        votes = sum(t.predict_one(x) for t in self.trees)
        return votes / len(self.trees) if self.trees else 0.0

    def predict_one(self, x: list[float]) -> int:
        """Majority vote; a tie predicts 0 (stay out), never a coin flip."""
        return 1 if self.predict_proba_up(x) > 0.5 else 0


def train_forest(samples: list[dict], decision_idx: int,
                 cfg: dict) -> RandomForest | None:
    """Train the forest for one decision date, or None.

    Returns None when fewer than `random_forest.min_train_samples`
    samples are eligible; the caller then makes no prediction for
    that date (and records that it did not).
    """
    rf_cfg = cfg["random_forest"]
    train = eligible_samples(samples, decision_idx)
    if len(train) < rf_cfg["min_train_samples"]:
        return None
    forest = RandomForest(
        n_trees=rf_cfg["n_trees"],
        max_depth=rf_cfg["max_depth"],
        min_samples_leaf=rf_cfg["min_samples_leaf"],
        features_per_split=rf_cfg["features_per_split"],
        seed=rf_cfg["seed"])
    forest.fit([s["features"] for s in train],
               [s["label"] for s in train])
    return forest


def sqrt_features(n_features: int) -> int:
    """The classical features-per-split count, for reference in docs."""
    return max(1, int(math.sqrt(n_features)))
