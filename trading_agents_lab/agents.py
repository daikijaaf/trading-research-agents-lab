"""The Bull, Bear and Risk agents.

Each agent reads the Quant snapshot (indicators.compute_indicators)
and the News snapshot (sentiment.aggregate_headlines) and returns
claims. A claim is a statement with a weight and the numbers it rests
on; a claim without numbers is not allowed to exist here, because
every claim constructor below formats its evidence into the text.

The agents are deterministic functions. The optional real-model path
(real_model.py) can replace the *wording* of the Bull and Bear cases,
never the numbers: the facts block it receives is built from the same
snapshots, and its stated stance score is parsed and recorded next to
the deterministic score, not substituted for it in the evaluation.

Weights are the committee's currency. The Judge (committee.py) sums
each side's claim weights after the debate and compares the net
against the configured thresholds. The weight table is part of the
pre-registered decision rule: it lives here, in code, and changing it
is an evaluation-side change that must be recorded in changes.json.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Claim:
    side: str            # "bull" or "bear"
    claim_id: str
    text: str
    weight: float
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "side": self.side, "claim_id": self.claim_id,
            "text": self.text, "weight": round(self.weight, 3),
            "evidence": self.evidence,
        }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f}%"


def bull_case(quant: dict, news: dict, cfg: dict) -> list[Claim]:
    th = cfg["thresholds"]
    claims: list[Claim] = []
    price, sf, ss = quant["price"], quant["sma_fast"], quant["sma_slow"]
    if sf is not None and ss is not None:
        if price > sf > ss:
            claims.append(Claim(
                "bull", "bull_uptrend",
                f"Uptrend intact: price {price:.2f} is above the fast "
                f"average {sf:.2f}, which is above the slow average {ss:.2f}.",
                2.0, {"price": price, "sma_fast": sf, "sma_slow": ss}))
        elif price > sf:
            claims.append(Claim(
                "bull", "bull_above_fast",
                f"Price {price:.2f} is above the fast average {sf:.2f} "
                f"({_pct(quant['price_vs_sma_fast'])}).",
                1.0, {"price": price, "sma_fast": sf}))
    mom = quant["return_60d"]
    if mom is not None:
        if mom > 0.10:
            claims.append(Claim(
                "bull", "bull_momentum_strong",
                f"Momentum is strong: {_pct(mom)} over the last "
                f"{cfg['indicators']['momentum_days']} trading days.",
                1.5, {"return_60d": mom}))
        elif mom > 0:
            claims.append(Claim(
                "bull", "bull_momentum_positive",
                f"Momentum is positive: {_pct(mom)} over the last "
                f"{cfg['indicators']['momentum_days']} trading days.",
                0.75, {"return_60d": mom}))
    rsi_v = quant["rsi"]
    if rsi_v is not None:
        if 50.0 < rsi_v <= th["rsi_overbought"]:
            claims.append(Claim(
                "bull", "bull_rsi_healthy",
                f"RSI is {rsi_v:.1f}, in the healthy zone above 50 and "
                f"at or below {th['rsi_overbought']:.0f}: rising, not "
                f"overbought.",
                0.75, {"rsi": rsi_v}))
        elif rsi_v < th["rsi_oversold"]:
            claims.append(Claim(
                "bull", "bull_rsi_oversold",
                f"RSI is {rsi_v:.1f}, below the oversold line "
                f"{th['rsi_oversold']:.0f}: selling looks exhausted.",
                1.0, {"rsi": rsi_v}))
    if news["count"] > 0 and news["mean_score"] > 0.15:
        claims.append(Claim(
            "bull", "bull_news",
            f"News flow is positive: mean sentiment {news['mean_score']:+.2f} "
            f"over {news['count']} recent headlines "
            f"({news['positive']} positive, {news['negative']} negative).",
            round(1.5 * news["mean_score"], 3),
            {"mean_score": news["mean_score"], "count": news["count"]}))
    dd = quant["drawdown_from_high"]
    if dd is not None and dd > -0.05 and sf is not None and price > sf:
        claims.append(Claim(
            "bull", "bull_near_high",
            f"Price is within 5% of its recent high "
            f"(drawdown from high {_pct(dd)}) and above its fast average.",
            0.5, {"drawdown_from_high": dd}))
    return claims


def bear_case(quant: dict, news: dict, cfg: dict) -> list[Claim]:
    th = cfg["thresholds"]
    claims: list[Claim] = []
    price, sf, ss = quant["price"], quant["sma_fast"], quant["sma_slow"]
    if sf is not None and ss is not None:
        if price < sf < ss:
            claims.append(Claim(
                "bear", "bear_downtrend",
                f"Downtrend intact: price {price:.2f} is below the fast "
                f"average {sf:.2f}, which is below the slow average {ss:.2f}.",
                2.0, {"price": price, "sma_fast": sf, "sma_slow": ss}))
        elif price < sf:
            claims.append(Claim(
                "bear", "bear_below_fast",
                f"Price {price:.2f} is below the fast average {sf:.2f} "
                f"({_pct(quant['price_vs_sma_fast'])}).",
                1.0, {"price": price, "sma_fast": sf}))
    mom = quant["return_60d"]
    if mom is not None:
        if mom < -0.10:
            claims.append(Claim(
                "bear", "bear_momentum_strong",
                f"Momentum is strongly negative: {_pct(mom)} over the last "
                f"{cfg['indicators']['momentum_days']} trading days.",
                1.5, {"return_60d": mom}))
        elif mom < 0:
            claims.append(Claim(
                "bear", "bear_momentum_negative",
                f"Momentum is negative: {_pct(mom)} over the last "
                f"{cfg['indicators']['momentum_days']} trading days.",
                0.75, {"return_60d": mom}))
    rsi_v = quant["rsi"]
    if rsi_v is not None and rsi_v > th["rsi_overbought"]:
        claims.append(Claim(
            "bear", "bear_rsi_overbought",
            f"RSI is {rsi_v:.1f}, above the overbought line "
            f"{th['rsi_overbought']:.0f}: the rise is stretched.",
            1.25, {"rsi": rsi_v}))
    vol = quant["volatility_20d"]
    if vol is not None:
        if vol > 0.50:
            claims.append(Claim(
                "bear", "bear_vol_extreme",
                f"Volatility is extreme: {vol * 100:.1f}% annualised over "
                f"the last {cfg['indicators']['vol_window']} days.",
                1.5, {"volatility_20d": vol}))
        elif vol > 0.35:
            claims.append(Claim(
                "bear", "bear_vol_high",
                f"Volatility is high: {vol * 100:.1f}% annualised over "
                f"the last {cfg['indicators']['vol_window']} days.",
                1.0, {"volatility_20d": vol}))
    mdd = quant["max_drawdown_252d"]
    if mdd is not None and mdd < -0.20:
        claims.append(Claim(
            "bear", "bear_drawdown_deep",
            f"The last year contains a drawdown of {_pct(mdd)}: this "
            f"symbol has shown it can fall far.",
            1.0, {"max_drawdown_252d": mdd}))
    if news["count"] > 0 and news["mean_score"] < -0.15:
        claims.append(Claim(
            "bear", "bear_news",
            f"News flow is negative: mean sentiment {news['mean_score']:+.2f} "
            f"over {news['count']} recent headlines "
            f"({news['negative']} negative, {news['positive']} positive).",
            round(-1.5 * news["mean_score"], 3),
            {"mean_score": news["mean_score"], "count": news["count"]}))
    return claims


def risk_assessment(quant: dict, cfg: dict) -> dict:
    """Position cap and exit conditions from volatility and drawdown."""
    risk = cfg["risk"]
    vol = quant["volatility_20d"]
    mdd = quant["max_drawdown_252d"]
    if vol is None:
        level = "unknown"
        fraction = risk["base_position_fraction"]
    else:
        if vol < 0.15:
            level = "low"
        elif vol < 0.30:
            level = "moderate"
        elif vol < risk["extreme_vol"]:
            level = "high"
        else:
            level = "extreme"
        if vol > 0:
            fraction = (risk["base_position_fraction"]
                        * (risk["vol_target"] / vol))
            fraction = max(risk["min_position_fraction"],
                           min(risk["max_position_fraction"], fraction))
        else:
            # A perfectly flat series has no measured volatility; the
            # cap is the configured maximum, and the note says why.
            fraction = risk["max_position_fraction"]
    if mdd is not None and mdd < risk["deep_drawdown"] and level in ("low", "moderate"):
        level = "high"  # escalate: the history shows deep falls
    veto = level == "extreme"
    return {
        "risk_level": level,
        "volatility_20d": vol,
        "max_drawdown_252d": mdd,
        "position_fraction_cap": round(fraction, 4),
        "veto": veto,
        "exit_conditions": [
            f"exit if the position falls {risk['stop_drawdown'] * 100:.0f}% "
            f"from its entry price (stop rule, checked at decision dates)",
            "exit if the Judge's net score falls to or below the sell "
            "threshold at a decision date",
        ],
        "note": (
            f"Annualised volatility {vol * 100:.1f}% and a worst drawdown "
            f"of {_pct(mdd)} in the look-back window give risk level "
            f"'{level}'; position cap is the base fraction scaled by "
            f"vol_target / volatility, clamped to "
            f"[{risk['min_position_fraction']}, {risk['max_position_fraction']}]."
            if vol is not None else
            "Not enough history to measure volatility; base fraction used."
        ),
    }
