"""Return statistics: Sharpe ratio, the Deflated Sharpe Ratio, and
the Information Coefficient.

The Deflated Sharpe Ratio (DSR) follows Bailey and López de Prado,
"The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest
Overfitting and Non-Normality", Journal of Portfolio Management
40(5), 2014. The problem it addresses is directly relevant here:
when several strategies are compared on one history, the *best* of
them has a Sharpe ratio that is inflated by selection alone, even
if every strategy's true Sharpe were zero. The DSR asks: given the
number of trials, the spread of the trial Sharpe ratios, and the
length and shape (skewness, kurtosis) of the selected strategy's
return series, what is the probability that the selected strategy's
true Sharpe exceeds the Sharpe one would expect from the luckiest
of `trials` unskilled strategies?

Definitions used (all per-period, i.e. daily, unless stated):

- SR0, the expected maximum Sharpe under the null, is
    SR0 = sqrt(V) * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N*e)))
  where V is the variance of the trials' Sharpe ratios, N the
  number of trials, g the Euler-Mascheroni constant (0.5772...),
  e Euler's number, and Z the inverse standard normal CDF.
- DSR = Phi( (SR - SR0) * sqrt(T - 1)
             / sqrt(1 - skew * SR + ((kurt - 1) / 4) * SR^2) )
  where SR is the selected strategy's Sharpe, T its number of
  return observations, skew its returns' skewness and kurt their
  (non-excess) kurtosis. DSR is a probability in [0, 1]; values
  above 0.95 are the conventional "significant" reading.

The trial count is a declaration, not a measurement: it must count
every strategy configuration whose results were looked at before
selecting the best one. The evaluation declares its count in the
results (see evaluate.py); a count that is too small makes the DSR
too kind, which is why the declaration is published next to it.

The Information Coefficient (IC) measures something different from
the return statistics above: not what a strategy earned, but
whether its *scores* ranked the universe in the order the symbols
then actually performed. At each decision date the IC is the
Spearman rank correlation between the strategy's continuous score
for each symbol and that symbol's realised forward return. A
strategy can be right about direction more often than not and
still rank badly (its strongest scores landing on the smallest
moves), and the hit rate alone would not show that; the IC does.
The summary statistics are the mean IC across dates, its sample
standard deviation, the ICIR (mean / standard deviation, the
consistency of the signal), the t-statistic of the mean, and the
share of dates with a positive IC. In practitioner use a stable
IC of roughly 0.05 to 0.10 is read as a real, if modest, signal;
a mean near zero, or one carried by a few dates, is not.
"""

from __future__ import annotations

import math
from statistics import NormalDist

EULER_MASCHERONI = 0.5772156649015329
TRADING_DAYS = 252

_NORM = NormalDist()


def daily_returns(equity_curve: list[float]) -> list[float]:
    return [equity_curve[i] / equity_curve[i - 1] - 1.0
            for i in range(1, len(equity_curve))
            if equity_curve[i - 1] != 0.0]


def sharpe_ratio(returns: list[float]) -> float | None:
    """Per-period Sharpe ratio (mean / sample stdev), or None."""
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    sd = math.sqrt(var)
    if sd == 0.0:
        return None
    return mean / sd


def annualized_sharpe(returns: list[float]) -> float | None:
    sr = sharpe_ratio(returns)
    return None if sr is None else sr * math.sqrt(TRADING_DAYS)


def skewness(returns: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / len(returns)
    if var == 0.0:
        return 0.0
    m3 = sum((r - mean) ** 3 for r in returns) / len(returns)
    return m3 / var ** 1.5


def kurtosis(returns: list[float]) -> float:
    """Non-excess kurtosis (a normal series scores 3)."""
    if len(returns) < 2:
        return 3.0
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / len(returns)
    if var == 0.0:
        return 3.0
    m4 = sum((r - mean) ** 4 for r in returns) / len(returns)
    return m4 / (var * var)


def expected_max_sharpe(trial_sharpes: list[float], trials: int) -> float:
    """SR0: expected maximum per-period Sharpe under the null.

    `trial_sharpes` supplies the variance across trials; `trials`
    is the declared number of trials (which may exceed the number
    of Sharpe ratios listed, when more configurations were tried
    than are reported).
    """
    if trials < 2 or len(trial_sharpes) < 2:
        return 0.0
    mean = sum(trial_sharpes) / len(trial_sharpes)
    var = sum((s - mean) ** 2 for s in trial_sharpes) \
        / (len(trial_sharpes) - 1)
    if var <= 0.0:
        return 0.0
    z1 = _NORM.inv_cdf(1.0 - 1.0 / trials)
    z2 = _NORM.inv_cdf(1.0 - 1.0 / (trials * math.e))
    return math.sqrt(var) * ((1.0 - EULER_MASCHERONI) * z1
                             + EULER_MASCHERONI * z2)


def deflated_sharpe_ratio(selected_returns: list[float],
                          trial_sharpes: list[float],
                          trials: int) -> dict:
    """DSR of the selected (best) strategy, with its inputs.

    Returns a dict so the caller can publish the inputs next to the
    probability; a bare probability with an undeclared trial count
    would be exactly the kind of number this statistic exists to
    distrust.
    """
    sr = sharpe_ratio(selected_returns)
    if sr is None:
        return {"dsr": None, "sharpe": None, "sr0": None,
                "trials": trials, "observations": len(selected_returns)}
    sr0 = expected_max_sharpe(trial_sharpes, trials)
    skew = skewness(selected_returns)
    kurt = kurtosis(selected_returns)
    t = len(selected_returns)
    denom = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr * sr
    if denom <= 0.0 or t < 2:
        dsr = None
    else:
        z = (sr - sr0) * math.sqrt(t - 1) / math.sqrt(denom)
        dsr = _NORM.cdf(z)
    return {
        "dsr": dsr,
        "sharpe": sr,
        "sr0": sr0,
        "trials": trials,
        "observations": t,
        "skewness": skew,
        "kurtosis": kurt,
    }


# ---------------------------------------------------------------------------
# Information Coefficient
# ---------------------------------------------------------------------------

def _average_ranks(values: list[float]) -> list[float]:
    """1-based ranks; tied values share the average of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) \
                and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    if sxx == 0.0 or syy == 0.0:
        return None
    return sxy / math.sqrt(sxx * syy)


def spearman_rank_correlation(xs: list[float],
                              ys: list[float]) -> float | None:
    """Spearman rank correlation of two equal-length series.

    Returns None when there are fewer than 3 pairs or when either
    series has zero variance (all values equal, so the ranks carry
    no information). Ties take average ranks.
    """
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    return _pearson(_average_ranks(xs), _average_ranks(ys))


def information_coefficient(
        pairs_by_date: list[list[tuple[float, float]]]) -> dict:
    """Summarise the IC of one strategy's scores.

    `pairs_by_date` holds, per decision date, the (score, forward
    return) pairs across the universe. A date contributes its
    Spearman IC only when it has at least 3 pairs and neither side
    is constant; excluded dates are counted, not dropped silently.

    The pooled Spearman flattens every pair (including pairs from
    excluded dates) into one correlation. It is a secondary figure:
    it mixes dates, so it is not a cross-sectional IC, and it is
    published next to the per-date summary rather than instead of
    it.
    """
    ics: list[float] = []
    excluded = 0
    flat_scores: list[float] = []
    flat_returns: list[float] = []
    for pairs in pairs_by_date:
        flat_scores += [p[0] for p in pairs]
        flat_returns += [p[1] for p in pairs]
        if len(pairs) < 3:
            excluded += 1
            continue
        ic = spearman_rank_correlation([p[0] for p in pairs],
                                       [p[1] for p in pairs])
        if ic is None:
            excluded += 1
        else:
            ics.append(ic)
    n = len(ics)
    mean_ic = sum(ics) / n if n else None
    if n >= 2 and mean_ic is not None:
        var = sum((v - mean_ic) ** 2 for v in ics) / (n - 1)
        sd: float | None = math.sqrt(var)
    else:
        sd = None
    icir = (mean_ic / sd
            if mean_ic is not None and sd is not None and sd > 0.0
            else None)
    t_stat = (mean_ic / (sd / math.sqrt(n))
              if icir is not None and sd is not None else None)
    positive_rate = (sum(1 for v in ics if v > 0.0) / n
                     if n else None)
    return {
        "ic_by_date": ics,
        "mean_ic": mean_ic,
        "ic_std": sd,
        "icir": icir,
        "t_stat": t_stat,
        "positive_rate": positive_rate,
        "n_dates": n,
        "n_dates_excluded": excluded,
        "pooled_spearman": spearman_rank_correlation(flat_scores,
                                                     flat_returns),
        "n_pairs": len(flat_scores),
    }
