"""Walk-forward evaluation of the committee against two benchmarks.

Design (fixed before the first run; changing any of it is an
evaluation-side change and belongs in changes.json):

- The evaluation window is the last `evaluation.eval_days` trading
  days of the bundled data. Decision dates are every
  `portfolio.decision_interval_days` days inside that window.
- At a decision date t the committee sees closes up to t and
  headlines up to t only. Trades execute at the close of t+1, never
  at t, so a decision is never filled at a price it was computed
  from.
- The Risk agent's stop rule is checked at decision dates: a held
  position whose price has fallen `risk.stop_drawdown` or more from
  its entry is exited at t+1 regardless of the debate.
- Decision correctness (the C12 outcome unit) is judged on the
  forward return from the execution close (t+1) over
  `evaluation.horizon_days` trading days:
    BUY  is correct when the forward return is > 0
    SELL is correct when the forward return is < 0
    HOLD is correct when |forward return| <= thresholds.hold_band
  Decisions whose horizon runs past the end of the data are excluded
  from the correctness count and the exclusion is reported.
- Benchmarks, same window, same starting capital:
    Buy and hold: equal split across the universe at the first
      window close, never traded again.
    Single rule: at the same decision dates, be invested at
      risk.base_position_fraction when the close is above its
      fast simple moving average, be out otherwise. One rule, no
      debate, no news, no risk scaling.

Everything is deterministic: same data and config give the same
numbers on every run. The sample is small (a handful of symbols, one
synthetic history), so the outcome rate is descriptive only; the
README says so.
"""

from __future__ import annotations

import json
from pathlib import Path

from .committee import run_committee
from .data import headlines_in_window, load_headlines, load_prices
from .indicators import sma
from .portfolio import PaperPortfolio, max_drawdown_of_equity
from .sentiment import classifier_accuracy

NEWS_WINDOW_DAYS = 30


def _price_map(prices: dict, idx: int) -> dict[str, float]:
    return {s: rows[idx]["close"] for s, rows in prices.items()}


def _correctness(decision: str, forward_return: float, cfg: dict) -> bool:
    band = cfg["thresholds"]["hold_band"]
    if decision == "BUY":
        return forward_return > 0
    if decision == "SELL":
        return forward_return < 0
    return abs(forward_return) <= band


def run_evaluation(root: Path, cfg: dict) -> dict:
    prices = load_prices(root, cfg)
    headlines = load_headlines(root, cfg)
    symbols = cfg["universe"]
    n = len(prices[symbols[0]])
    eval_days = cfg["evaluation"]["eval_days"]
    horizon = cfg["evaluation"]["horizon_days"]
    interval = cfg["portfolio"]["decision_interval_days"]
    start = n - eval_days
    capital = cfg["portfolio"]["initial_capital"]
    stop = cfg["risk"]["stop_drawdown"]

    decision_idx = list(range(start, n - 1, interval))
    dates = [r["date"] for r in prices[symbols[0]]]

    committee_pf = PaperPortfolio(capital)
    rule_pf = PaperPortfolio(capital)
    bh_pf = PaperPortfolio(capital)
    # Buy and hold: equal split at the first window close.
    first_prices = _price_map(prices, start)
    for s in symbols:
        bh_pf.buy_to_fraction(s, first_prices[s], 1.0 / len(symbols),
                              capital, dates[start], "buy and hold")

    decisions: list[dict] = []
    correctness = {"BUY": [0, 0], "SELL": [0, 0], "HOLD": [0, 0]}
    excluded_horizon = 0
    committee_curve: list[float] = []
    rule_curve: list[float] = []
    bh_curve: list[float] = []

    rule_invested: dict[str, bool] = {s: False for s in symbols}

    for idx in range(start, n):
        day_prices = _price_map(prices, idx)
        committee_curve.append(committee_pf.equity(day_prices))
        rule_curve.append(rule_pf.equity(day_prices))
        bh_curve.append(bh_pf.equity(day_prices))

        if idx not in decision_idx:
            continue
        exec_idx = idx + 1
        exec_prices = _price_map(prices, exec_idx)
        exec_date = dates[exec_idx]

        # --- single-rule benchmark -----------------------------------
        for s in symbols:
            closes = [r["close"] for r in prices[s][:idx + 1]]
            fast = sma(closes, cfg["indicators"]["sma_fast"])
            want_in = fast is not None and closes[-1] > fast
            if want_in and not rule_invested[s]:
                eq = rule_pf.equity(exec_prices)
                rule_pf.buy_to_fraction(
                    s, exec_prices[s], cfg["risk"]["base_position_fraction"],
                    eq, exec_date, "rule: close above fast average")
                rule_invested[s] = True
            elif not want_in and rule_invested[s]:
                rule_pf.sell_all(s, exec_prices[s], exec_date,
                                 "rule: close below fast average")
                rule_invested[s] = False

        # --- committee: stop rule first, then the debate -------------
        for s in symbols:
            entry = committee_pf.entry_price.get(s)
            if entry is not None and day_prices[s] < entry * (1.0 - stop):
                committee_pf.sell_all(
                    s, exec_prices[s], exec_date,
                    f"stop rule: price fell {stop * 100:.0f}% or more "
                    f"from entry {entry:.2f}")

        for s in symbols:
            rows = prices[s]
            closes = [r["close"] for r in rows[:idx + 1]]
            sym_dates = [r["date"] for r in rows]
            window = headlines_in_window(
                headlines, s, dates[idx], NEWS_WINDOW_DAYS, sym_dates)
            record = run_committee(s, dates[idx], closes, window, cfg)
            decisions.append(record)

            if record["decision"] == "BUY":
                eq = committee_pf.equity(exec_prices)
                committee_pf.buy_to_fraction(
                    s, exec_prices[s], record["position_fraction"], eq,
                    exec_date,
                    f"committee BUY (net {record['net_score']:+.2f})")
            elif record["decision"] == "SELL":
                committee_pf.sell_all(
                    s, exec_prices[s], exec_date,
                    f"committee SELL (net {record['net_score']:+.2f})")

            # correctness against the pre-registered rule
            fwd_idx = exec_idx + horizon
            if fwd_idx < n:
                fwd = (prices[s][fwd_idx]["close"] / exec_prices[s] - 1.0)
                bucket = correctness[record["decision"]]
                bucket[1] += 1
                if _correctness(record["decision"], fwd, cfg):
                    bucket[0] += 1
            else:
                excluded_horizon += 1

    def strategy_block(pf: PaperPortfolio, curve: list[float]) -> dict:
        final = curve[-1]
        return {
            "final_equity": round(final, 2),
            "total_return": round(final / capital - 1.0, 6),
            "max_drawdown": round(max_drawdown_of_equity(curve), 6),
            "trades": len(pf.trades),
        }

    total_correct = sum(v[0] for v in correctness.values())
    total_judged = sum(v[1] for v in correctness.values())
    sentiment = classifier_accuracy(headlines)

    result = {
        "config_summary": {
            "universe": symbols,
            "eval_window": [dates[start], dates[-1]],
            "eval_days": eval_days,
            "decision_interval_days": interval,
            "horizon_days": horizon,
            "debate_rounds": cfg["committee"]["debate_rounds"],
            "buy_threshold": cfg["thresholds"]["buy"],
            "sell_threshold": cfg["thresholds"]["sell"],
            "hold_band": cfg["thresholds"]["hold_band"],
            "initial_capital": capital,
        },
        "outcome": {
            "unit": "a committee decision verified under the "
                    "pre-registered correctness rule",
            "verified": total_correct,
            "judged": total_judged,
            "rate": (round(total_correct / total_judged, 6)
                     if total_judged else None),
            "by_decision": {
                k: {"correct": v[0], "judged": v[1],
                    "rate": (round(v[0] / v[1], 6) if v[1] else None)}
                for k, v in correctness.items()
            },
            "excluded_horizon": excluded_horizon,
            "total_decisions": len(decisions),
        },
        "strategies": {
            "committee": strategy_block(committee_pf, committee_curve),
            "buy_and_hold": strategy_block(bh_pf, bh_curve),
            "single_rule": strategy_block(rule_pf, rule_curve),
        },
        "intermediate": {
            "sentiment_classifier": sentiment,
            "committee_trades": committee_pf.trades,
            "decision_counts": {
                d: sum(1 for r in decisions if r["decision"] == d)
                for d in ("BUY", "SELL", "HOLD")
            },
        },
        "decisions": decisions,
    }
    return result


def render_evaluation_md(result: dict) -> str:
    cs = result["config_summary"]
    oc = result["outcome"]
    st = result["strategies"]
    lines = [
        "# Walk-forward evaluation (auto-generated by `evaluate`)",
        "",
        f"Window: {cs['eval_window'][0]} to {cs['eval_window'][1]} "
        f"({cs['eval_days']} trading days), decisions every "
        f"{cs['decision_interval_days']} days, horizon "
        f"{cs['horizon_days']} days, debate rounds "
        f"{cs['debate_rounds']}, paper capital {cs['initial_capital']:.0f}.",
        "",
        "## Outcome (layer 1)",
        "",
        f"Verified decisions: {oc['verified']} of {oc['judged']} judged "
        f"(rate {oc['rate']}); {oc['excluded_horizon']} decision(s) "
        f"excluded because their horizon runs past the data end, of "
        f"{oc['total_decisions']} decisions in total.",
        "",
        "| Decision | Correct | Judged | Rate |",
        "| --- | --- | --- | --- |",
    ]
    for kind in ("BUY", "SELL", "HOLD"):
        b = oc["by_decision"][kind]
        lines.append(f"| {kind} | {b['correct']} | {b['judged']} | {b['rate']} |")
    lines += [
        "",
        "## Strategies (paper, same window and capital)",
        "",
        "| Strategy | Final equity | Total return | Max drawdown | Trades |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in ("committee", "buy_and_hold", "single_rule"):
        s = st[name]
        lines.append(
            f"| {name} | {s['final_equity']:.2f} | "
            f"{s['total_return'] * 100:+.2f}% | "
            f"{s['max_drawdown'] * 100:.2f}% | {s['trades']} |")
    inter = result["intermediate"]
    sent = inter["sentiment_classifier"]
    lines += [
        "",
        "## Intermediate (layer 3 material)",
        "",
        f"Sentiment classifier accuracy against the bundled ground-truth "
        f"labels: {sent['correct']} of {sent['n']} "
        f"({sent['accuracy']}). Decision counts: "
        f"{inter['decision_counts']}.",
        "",
        "Small-sample warning: one synthetic history, a handful of "
        "symbols. These numbers describe this construction on this "
        "data; they are not evidence about real markets.",
        "",
    ]
    return "\n".join(lines)


def render_sample_decision(result: dict) -> str:
    decisions = result["decisions"]
    if not decisions:
        return "# Sample decision\n\nNo decisions in the window.\n"
    sample = max(decisions, key=lambda r: abs(r.get("net_score", 0.0)))
    lines = [
        "# Sample committee decision (auto-generated by `evaluate`)",
        "",
        f"The decision with the largest absolute net score in the "
        f"evaluation window: {sample['symbol']} on {sample['date']}.",
        "",
        f"## Decision: {sample['decision']} "
        f"(net score {sample['net_score']:+.2f})",
        "",
        "## Reasons",
        "",
    ]
    lines += [f"- {r}" for r in sample["reasons"]]
    lines += ["", "## Bull claims", ""]
    lines += [f"- ({c['weight']:.2f}) {c['text']}"
              for c in sample["bull_claims"]] or ["- none"]
    lines += ["", "## Bear claims", ""]
    lines += [f"- ({c['weight']:.2f}) {c['text']}"
              for c in sample["bear_claims"]] or ["- none"]
    lines += ["", "## Debate", ""]
    if sample["debate"]:
        lines += [f"- Round {d['round']}, {d['by']} on "
                  f"{d['target_claim']} (factor {d['factor']}): {d['text']}"
                  for d in sample["debate"]]
    else:
        lines.append("- One debate round configured; no rebuttal round ran.")
    lines += ["", "## Risk", "", f"- {sample['risk'].get('note', '')}", ""]
    return "\n".join(lines)


def write_results(root: Path, result: dict) -> None:
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    (out / "evaluation.md").write_text(
        render_evaluation_md(result), encoding="utf-8")
    (out / "sample-decision.md").write_text(
        render_sample_decision(result), encoding="utf-8")
