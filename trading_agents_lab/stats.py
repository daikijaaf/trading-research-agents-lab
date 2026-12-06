"""Return statistics: Sharpe ratio and the Deflated Sharpe Ratio.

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
