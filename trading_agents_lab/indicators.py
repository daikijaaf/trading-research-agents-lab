"""Quant agent's arithmetic: price indicators, computed for real.

Every function here is a plain calculation over a list of closing
prices (oldest first). No function reads anything past the end of the
list it is given, which is what makes the walk-forward evaluation
honest: the committee at date t receives closes[:t+1] and physically
cannot see the future.

Conventions:
- Returns are simple returns (p[i] / p[i-1] - 1).
- Volatility is the standard deviation of daily returns over the
  window, annualised with sqrt(252).
- RSI is Wilder's RSI over the configured period.
- A value that cannot be computed from the available history is
  returned as None, never as a made-up number; agents must say so.
"""

from __future__ import annotations

import math

TRADING_DAYS = 252


def daily_returns(closes: list[float]) -> list[float]:
    return [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]


def total_return(closes: list[float], days: int) -> float | None:
    if len(closes) <= days or days < 1:
        return None
    return closes[-1] / closes[-1 - days] - 1.0


def annualized_volatility(closes: list[float], window: int) -> float | None:
    if len(closes) <= window or window < 2:
        return None
    rets = daily_returns(closes[-(window + 1):])
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var) * math.sqrt(TRADING_DAYS)


def max_drawdown(closes: list[float], window: int | None = None) -> float | None:
    """Worst peak-to-trough decline in the window, as a negative number."""
    series = closes if window is None else closes[-window:]
    if len(series) < 2:
        return None
    peak = series[0]
    worst = 0.0
    for price in series:
        if price > peak:
            peak = price
        dd = price / peak - 1.0
        if dd < worst:
            worst = dd
    return worst


def drawdown_from_high(closes: list[float], window: int) -> float | None:
    """Current price versus the highest close in the window (<= 0)."""
    series = closes[-window:]
    if not series:
        return None
    return closes[-1] / max(series) - 1.0


def sma(closes: list[float], period: int) -> float | None:
    if len(closes) < period or period < 1:
        return None
    return sum(closes[-period:]) / period


def ema_series(closes: list[float], period: int) -> list[float]:
    if not closes:
        return []
    k = 2.0 / (period + 1)
    out = [closes[0]]
    for price in closes[1:]:
        out.append(price * k + out[-1] * (1.0 - k))
    return out


def rsi(closes: list[float], period: int = 14) -> float | None:
    """Wilder's RSI. Needs at least period+1 closes."""
    if len(closes) < period + 1 or period < 1:
        return None
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, len(closes)):
        change = closes[i] - closes[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def compute_indicators(closes: list[float], cfg: dict) -> dict:
    """The Quant agent's snapshot for one symbol at one date.

    `closes` must end at the decision date. All values are computed
    from this list only.
    """
    ind = cfg["indicators"]
    price = closes[-1]
    sma_fast = sma(closes, ind["sma_fast"])
    sma_slow = sma(closes, ind["sma_slow"])
    return {
        "price": price,
        "return_20d": total_return(closes, 20),
        "return_60d": total_return(closes, ind["momentum_days"]),
        "return_252d": total_return(closes, 252),
        "volatility_20d": annualized_volatility(closes, ind["vol_window"]),
        "sma_fast": sma_fast,
        "sma_slow": sma_slow,
        "price_vs_sma_fast": (price / sma_fast - 1.0) if sma_fast else None,
        "price_vs_sma_slow": (price / sma_slow - 1.0) if sma_slow else None,
        "rsi": rsi(closes, ind["rsi_period"]),
        "max_drawdown_252d": max_drawdown(closes, ind["drawdown_days"]),
        "drawdown_from_high": drawdown_from_high(closes, ind["drawdown_days"]),
        "history_days": len(closes),
    }
