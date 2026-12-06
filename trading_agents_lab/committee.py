"""The committee: debate between Bull and Bear, then the Judge decides.

Flow for one symbol at one decision date:

1. Quant snapshot (indicators) and News snapshot (sentiment) are
   computed from data ending at the decision date. Nothing later is
   visible; the caller passes closes[:t+1] and headlines up to t.
2. Bull and Bear each present claims (agents.py). Every claim carries
   its numbers.
3. Debate: for rounds 2..N, each side may rebut the other side's
   strongest claim, but only when a concrete counter-fact holds in
   the snapshots (the rebuttal rules below name the fact and the
   numbers). A rebuttal multiplies the target claim's weight by a
   fixed factor and is recorded. A side with no counter-fact stays
   silent that round; silence is recorded too, as an empty round.
4. Risk states its level, position cap and exit conditions, and can
   veto a buy when risk is extreme.
5. The Judge applies the pre-registered rule: net = bull weight -
   bear weight after the debate; BUY when net >= thresholds.buy and
   no veto, SELL when net <= thresholds.sell, otherwise HOLD. The
   decision record keeps every claim, rebuttal, the risk note and
   the reasons, so any decision can be re-read and re-checked later.

Disabling an agent in the config removes its voice: no Bull means
the bull total is 0 and the record says the agent was disabled.
"""

from __future__ import annotations

from . import agents as agent_mod
from .indicators import compute_indicators
from .sentiment import aggregate_headlines

REBUTTAL_FACTOR = 0.70        # a rebutted claim keeps 70% of its weight
REBUTTAL_FACTOR_RSI = 0.75
NEWS_THIN_COUNT = 3


def _top_claim(claims: list[agent_mod.Claim]) -> agent_mod.Claim | None:
    return max(claims, key=lambda c: c.weight) if claims else None


def _rebuttals(attacker_side: str, target: agent_mod.Claim,
               quant: dict, news: dict, cfg: dict) -> dict | None:
    """One rebuttal of `target`, if a counter-fact holds; else None."""
    vol = quant["volatility_20d"]
    price, sf = quant["price"], quant["sma_fast"]
    if attacker_side == "bear" and target.claim_id.startswith("bull_"):
        if (target.claim_id in ("bull_uptrend", "bull_momentum_strong",
                                "bull_momentum_positive")
                and vol is not None and vol > cfg["risk"]["vol_target"] * 1.5):
            return {
                "by": "bear", "target_claim": target.claim_id,
                "factor": REBUTTAL_FACTOR,
                "text": (
                    f"The bull case leans on trend and momentum but ignores "
                    f"volatility: {vol * 100:.1f}% annualised, more than "
                    f"1.5x the risk target of "
                    f"{cfg['risk']['vol_target'] * 100:.0f}%. The same moves "
                    f"that built the trend can reverse at this volatility."),
            }
        if target.claim_id == "bull_news" and news["count"] < NEWS_THIN_COUNT:
            return {
                "by": "bear", "target_claim": target.claim_id,
                "factor": REBUTTAL_FACTOR,
                "text": (
                    f"The positive news claim rests on only {news['count']} "
                    f"headline(s) in the window; a sample that thin cannot "
                    f"carry a trend claim."),
            }
    if attacker_side == "bull" and target.claim_id.startswith("bear_"):
        if (target.claim_id == "bear_drawdown_deep" and sf is not None
                and price > sf):
            return {
                "by": "bull", "target_claim": target.claim_id,
                "factor": REBUTTAL_FACTOR,
                "text": (
                    f"The deep drawdown the bear cites is in the past: "
                    f"price {price:.2f} has recovered above the fast "
                    f"average {sf:.2f}, so the fall is history, not the "
                    f"current state."),
            }
        if (target.claim_id == "bear_rsi_overbought"
                and quant["return_60d"] is not None
                and quant["return_60d"] > 0.10):
            return {
                "by": "bull", "target_claim": target.claim_id,
                "factor": REBUTTAL_FACTOR_RSI,
                "text": (
                    f"RSI is high, but momentum over "
                    f"{cfg['indicators']['momentum_days']} days is "
                    f"{quant['return_60d'] * 100:+.1f}%: strong trends can "
                    f"stay overbought, and the trend is still being paid."),
            }
    return None


def run_committee(symbol: str, date: str, closes: list[float],
                  headlines_window: list[dict], cfg: dict) -> dict:
    """One full committee session. `closes` ends at the decision date."""
    enabled = cfg["committee"]["agents"]
    quant = compute_indicators(closes, cfg) if enabled.get("quant") else {}
    if not enabled.get("quant"):
        # Without the Quant agent there are no numbers to argue from;
        # the committee records that and holds.
        return {
            "symbol": symbol, "date": date, "decision": "HOLD",
            "net_score": 0.0, "position_fraction": 0.0,
            "quant": {}, "news": {}, "bull_claims": [], "bear_claims": [],
            "debate": [], "risk": {},
            "reasons": ["Quant agent disabled: no indicator snapshot, "
                        "so no claim can carry evidence. Decision: HOLD."],
        }
    news = (aggregate_headlines(headlines_window)
            if enabled.get("news") else
            {"count": 0, "mean_score": 0.0, "positive": 0,
             "negative": 0, "neutral": 0})

    bull_claims = (agent_mod.bull_case(quant, news, cfg)
                   if enabled.get("bull") else [])
    bear_claims = (agent_mod.bear_case(quant, news, cfg)
                   if enabled.get("bear") else [])

    debate: list[dict] = []
    rounds = cfg["committee"]["debate_rounds"]
    for round_no in range(2, rounds + 1):
        for attacker, targets in (("bear", bull_claims), ("bull", bear_claims)):
            side_enabled = enabled.get(attacker)
            if not side_enabled or not targets:
                continue
            target = _top_claim(targets)
            if target is None:
                continue
            rebuttal = _rebuttals(attacker, target, quant, news, cfg)
            if rebuttal is None:
                debate.append({"round": round_no, "by": attacker,
                               "target_claim": target.claim_id,
                               "factor": 1.0,
                               "text": "No counter-fact in the snapshots; "
                                       "no rebuttal this round."})
            else:
                target.weight = round(target.weight * rebuttal["factor"], 3)
                rebuttal["round"] = round_no
                debate.append(rebuttal)

    risk = (agent_mod.risk_assessment(quant, cfg)
            if enabled.get("risk") else
            {"risk_level": "not assessed", "veto": False,
             "position_fraction_cap": cfg["risk"]["base_position_fraction"],
             "exit_conditions": [], "note": "Risk agent disabled."})

    bull_total = round(sum(c.weight for c in bull_claims), 3)
    bear_total = round(sum(c.weight for c in bear_claims), 3)
    net = round(bull_total - bear_total, 3)
    th = cfg["thresholds"]

    reasons: list[str] = []
    if risk.get("veto") and net >= th["buy"]:
        decision = "HOLD"
        reasons.append(
            f"Net score {net:+.2f} reaches the buy threshold "
            f"{th['buy']:+.2f}, but the Risk agent vetoes: risk level is "
            f"extreme. Decision: HOLD.")
    elif net >= th["buy"]:
        decision = "BUY"
        reasons.append(
            f"Net score {net:+.2f} (bull {bull_total:.2f} - bear "
            f"{bear_total:.2f}) reaches the buy threshold {th['buy']:+.2f}.")
    elif net <= th["sell"]:
        decision = "SELL"
        reasons.append(
            f"Net score {net:+.2f} (bull {bull_total:.2f} - bear "
            f"{bear_total:.2f}) falls to the sell threshold {th['sell']:+.2f}.")
    else:
        decision = "HOLD"
        reasons.append(
            f"Net score {net:+.2f} (bull {bull_total:.2f} - bear "
            f"{bear_total:.2f}) is inside the no-action band "
            f"({th['sell']:+.2f}, {th['buy']:+.2f}).")
    for claim in sorted(bull_claims, key=lambda c: -c.weight)[:2]:
        reasons.append(f"Top bull claim: {claim.text}")
    for claim in sorted(bear_claims, key=lambda c: -c.weight)[:2]:
        reasons.append(f"Top bear claim: {claim.text}")
    reasons.append(f"Risk: {risk['note']}")

    return {
        "symbol": symbol, "date": date, "decision": decision,
        "net_score": net, "bull_total": bull_total, "bear_total": bear_total,
        "position_fraction": (risk["position_fraction_cap"]
                              if decision == "BUY" else 0.0),
        "quant": {k: (round(v, 6) if isinstance(v, float) else v)
                  for k, v in quant.items()},
        "news": news,
        "bull_claims": [c.to_dict() for c in bull_claims],
        "bear_claims": [c.to_dict() for c in bear_claims],
        "debate": debate,
        "risk": risk,
        "reasons": reasons,
    }
