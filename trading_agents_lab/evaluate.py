"""Walk-forward evaluation of the committee against three benchmarks.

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
    Random forest: a single ML model (see random_forest.py),
      retrained at each decision date on past samples only, with
      an embargo so no training label uses prices from after the
      decision date. Invested at risk.base_position_fraction when
      it predicts an up move, out otherwise. Its implied decisions
      (BUY when it predicts up, SELL when down) are judged by the
      same correctness rule as the committee's.
- Transaction costs: the whole simulation runs twice, once at a
  zero cost rate (the original accounting) and once at
  `costs.rate_per_trade`, charged on every trade's value for every
  strategy alike. Both results are reported; if the ranking of the
  strategies changes between the two, that is reported too.
- Multiple testing: with four strategies compared on one history,
  the best strategy's Sharpe ratio is inflated by selection. The
  results therefore include a Deflated Sharpe Ratio (Bailey and
  López de Prado, 2014; see stats.py) for the best strategy, with
  the declared trial count published next to it.
- Signal quality: for the two strategies that produce a continuous
  score at decision time (the forest's probability of an up move
  and the committee's net score), the results also include an
  Information Coefficient summary (see stats.py): the per-date
  Spearman rank correlation between the score and the same forward
  return the correctness rule judges, collected from exactly the
  pairs the correctness check judges. IC is additive reporting
  only: it changes no decision, no trade and no other number.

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
from .random_forest import (FEATURE_NAMES, build_samples,
                            eligible_samples, features_from_closes,
                            train_forest)
from .sentiment import classifier_accuracy
from .stats import (annualized_sharpe, daily_returns,
                    deflated_sharpe_ratio, information_coefficient)

NEWS_WINDOW_DAYS = 30

STRATEGY_NAMES = ("committee", "buy_and_hold", "single_rule",
                  "random_forest")


def _price_map(prices: dict, idx: int) -> dict[str, float]:
    return {s: rows[idx]["close"] for s, rows in prices.items()}


def _correctness(decision: str, forward_return: float, cfg: dict) -> bool:
    band = cfg["thresholds"]["hold_band"]
    if decision == "BUY":
        return forward_return > 0
    if decision == "SELL":
        return forward_return < 0
    return abs(forward_return) <= band


def _simulate(root: Path, cfg: dict, prices: dict, headlines: list,
              samples: list, cost_rate: float) -> dict:
    """One full pass over the window at one transaction-cost rate."""
    symbols = cfg["universe"]
    n = len(prices[symbols[0]])
    eval_days = cfg["evaluation"]["eval_days"]
    horizon = cfg["evaluation"]["horizon_days"]
    interval = cfg["portfolio"]["decision_interval_days"]
    start = n - eval_days
    capital = cfg["portfolio"]["initial_capital"]
    stop = cfg["risk"]["stop_drawdown"]
    base_fraction = cfg["risk"]["base_position_fraction"]

    decision_idx = list(range(start, n - 1, interval))
    dates = [r["date"] for r in prices[symbols[0]]]

    committee_pf = PaperPortfolio(capital, cost_rate)
    rule_pf = PaperPortfolio(capital, cost_rate)
    bh_pf = PaperPortfolio(capital, cost_rate)
    rf_pf = PaperPortfolio(capital, cost_rate)
    # Buy and hold: equal split at the first window close. Each buy
    # targets an equal share of the cash that remains, which at a
    # zero cost rate is exactly 1/len(symbols) of the capital each
    # (the published setup), and with costs still buys every symbol
    # instead of dropping the last one when earlier buys' costs
    # have eaten into the cash.
    first_prices = _price_map(prices, start)
    for i, s in enumerate(symbols):
        eq = bh_pf.equity(first_prices)
        target_value = bh_pf.cash / (len(symbols) - i)
        if eq > 0:
            bh_pf.buy_to_fraction(s, first_prices[s], target_value / eq,
                                  eq, dates[start], "buy and hold")

    decisions: list[dict] = []
    correctness = {"BUY": [0, 0], "SELL": [0, 0], "HOLD": [0, 0]}
    excluded_horizon = 0
    rf_correctness = {"BUY": [0, 0], "SELL": [0, 0]}
    rf_excluded = 0
    rf_no_prediction = 0
    rf_train_sizes: list[int] = []
    # IC collection: per decision date, the (score, forward return)
    # pairs for the two scored strategies. A pair is recorded in
    # exactly the branch that judges correctness, with the same
    # forward return, so the IC and the hit rate describe the same
    # judged set.
    rf_pairs_by_date: list[list[tuple[float, float]]] = []
    committee_pairs_by_date: list[list[tuple[float, float]]] = []
    committee_curve: list[float] = []
    rule_curve: list[float] = []
    bh_curve: list[float] = []
    rf_curve: list[float] = []

    rule_invested: dict[str, bool] = {s: False for s in symbols}
    rf_invested: dict[str, bool] = {s: False for s in symbols}

    for idx in range(start, n):
        day_prices = _price_map(prices, idx)
        committee_curve.append(committee_pf.equity(day_prices))
        rule_curve.append(rule_pf.equity(day_prices))
        bh_curve.append(bh_pf.equity(day_prices))
        rf_curve.append(rf_pf.equity(day_prices))

        if idx not in decision_idx:
            continue
        exec_idx = idx + 1
        exec_prices = _price_map(prices, exec_idx)
        exec_date = dates[exec_idx]
        rf_day_pairs: list[tuple[float, float]] = []
        committee_day_pairs: list[tuple[float, float]] = []

        # --- single-rule benchmark -----------------------------------
        for s in symbols:
            closes = [r["close"] for r in prices[s][:idx + 1]]
            fast = sma(closes, cfg["indicators"]["sma_fast"])
            want_in = fast is not None and closes[-1] > fast
            if want_in and not rule_invested[s]:
                eq = rule_pf.equity(exec_prices)
                rule_pf.buy_to_fraction(
                    s, exec_prices[s], base_fraction,
                    eq, exec_date, "rule: close above fast average")
                rule_invested[s] = True
            elif not want_in and rule_invested[s]:
                rule_pf.sell_all(s, exec_prices[s], exec_date,
                                 "rule: close below fast average")
                rule_invested[s] = False

        # --- random forest benchmark ---------------------------------
        forest = train_forest(samples, idx, cfg)
        if forest is not None:
            rf_train_sizes.append(
                len(eligible_samples(samples, idx)))
        for s in symbols:
            rows = prices[s]
            closes = [r["close"] for r in rows[:idx + 1]]
            feats = features_from_closes(closes, cfg)
            if forest is None or feats is None:
                rf_no_prediction += 1
                continue
            prediction = forest.predict_one(feats)
            implied = "BUY" if prediction == 1 else "SELL"
            if prediction == 1 and not rf_invested[s]:
                eq = rf_pf.equity(exec_prices)
                rf_pf.buy_to_fraction(
                    s, exec_prices[s], base_fraction, eq, exec_date,
                    "random forest: predicts up")
                rf_invested[s] = True
            elif prediction == 0 and rf_invested[s]:
                rf_pf.sell_all(s, exec_prices[s], exec_date,
                               "random forest: predicts down")
                rf_invested[s] = False
            fwd_idx = exec_idx + horizon
            if fwd_idx < n:
                fwd = (rows[fwd_idx]["close"] / exec_prices[s] - 1.0)
                rf_day_pairs.append(
                    (forest.predict_proba_up(feats), fwd))
                bucket = rf_correctness[implied]
                bucket[1] += 1
                if _correctness(implied, fwd, cfg):
                    bucket[0] += 1
            else:
                rf_excluded += 1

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
                committee_day_pairs.append((record["net_score"], fwd))
                bucket = correctness[record["decision"]]
                bucket[1] += 1
                if _correctness(record["decision"], fwd, cfg):
                    bucket[0] += 1
            else:
                excluded_horizon += 1

        rf_pairs_by_date.append(rf_day_pairs)
        committee_pairs_by_date.append(committee_day_pairs)

    portfolios = {
        "committee": committee_pf,
        "buy_and_hold": bh_pf,
        "single_rule": rule_pf,
        "random_forest": rf_pf,
    }
    curves = {
        "committee": committee_curve,
        "buy_and_hold": bh_curve,
        "single_rule": rule_curve,
        "random_forest": rf_curve,
    }

    def strategy_block(name: str) -> dict:
        pf = portfolios[name]
        curve = curves[name]
        final = curve[-1]
        sharpe = annualized_sharpe(daily_returns(curve))
        return {
            "final_equity": round(final, 2),
            "total_return": round(final / capital - 1.0, 6),
            "max_drawdown": round(max_drawdown_of_equity(curve), 6),
            "trades": len(pf.trades),
            "total_costs": round(pf.total_costs, 2),
            "sharpe_annualized": (round(sharpe, 6)
                                  if sharpe is not None else None),
        }

    return {
        "decisions": decisions,
        "correctness": correctness,
        "excluded_horizon": excluded_horizon,
        "rf_correctness": rf_correctness,
        "rf_excluded": rf_excluded,
        "rf_no_prediction": rf_no_prediction,
        "rf_train_sizes": rf_train_sizes,
        "ic": {
            "random_forest": information_coefficient(rf_pairs_by_date),
            "committee": information_coefficient(
                committee_pairs_by_date),
        },
        "strategies": {name: strategy_block(name)
                       for name in STRATEGY_NAMES},
        "curves": curves,
        "committee_trades": committee_pf.trades,
    }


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
    cost_rate = cfg["costs"]["rate_per_trade"]
    dates = [r["date"] for r in prices[symbols[0]]]

    samples = build_samples(prices, cfg, start)
    free = _simulate(root, cfg, prices, headlines, samples, 0.0)
    with_costs = _simulate(root, cfg, prices, headlines, samples,
                           cost_rate)

    correctness = free["correctness"]
    total_correct = sum(v[0] for v in correctness.values())
    total_judged = sum(v[1] for v in correctness.values())
    sentiment = classifier_accuracy(headlines)
    decisions = free["decisions"]

    rf_c = free["rf_correctness"]
    rf_correct = sum(v[0] for v in rf_c.values())
    rf_judged = sum(v[1] for v in rf_c.values())
    rf_cfg = cfg["random_forest"]

    # --- multiple testing: Deflated Sharpe Ratio ---------------------
    # Basis: the with-costs daily equity curves (the realistic
    # comparison). The selected strategy is the one with the highest
    # Sharpe; the declared trial count is the number of strategies
    # compared here. See stats.py for the method and its source.
    curves = with_costs["curves"]
    returns = {name: daily_returns(curves[name])
               for name in STRATEGY_NAMES}
    from .stats import sharpe_ratio
    per_period = {name: sharpe_ratio(returns[name])
                  for name in STRATEGY_NAMES}
    trial_sharpes = [v for v in per_period.values() if v is not None]
    trials = len(STRATEGY_NAMES)
    best_name = max(STRATEGY_NAMES,
                    key=lambda nm: (per_period[nm]
                                    if per_period[nm] is not None
                                    else float("-inf")))
    dsr_block = deflated_sharpe_ratio(returns[best_name], trial_sharpes,
                                      trials)
    multiple_testing = {
        "method": "Deflated Sharpe Ratio (Bailey & López de Prado, "
                  "Journal of Portfolio Management 40(5), 2014)",
        "basis": "daily returns of the with-costs equity curves",
        "trials_declared": trials,
        "trials_note": "The declared trial count is the number of "
                       "strategies compared in this evaluation. No "
                       "parameter search was run over any strategy "
                       "for this evaluation: the committee "
                       "configuration and the forest hyperparameters "
                       "were fixed before the run. Design choices "
                       "made while building the lab also select, so "
                       "this count is a lower bound on the effective "
                       "number of trials and the DSR is, if "
                       "anything, too kind.",
        "per_period_sharpe": {
            k: (round(v, 6) if v is not None else None)
            for k, v in per_period.items()},
        "annualized_sharpe": {
            name: with_costs["strategies"][name]["sharpe_annualized"]
            for name in STRATEGY_NAMES},
        "expected_max_sharpe_per_period": (
            round(dsr_block["sr0"], 6)
            if dsr_block["sr0"] is not None else None),
        "best_strategy": best_name,
        "best_sharpe_annualized":
            with_costs["strategies"][best_name]["sharpe_annualized"],
        "deflated_sharpe_ratio": (
            round(dsr_block["dsr"], 6)
            if dsr_block["dsr"] is not None else None),
        "observations": dsr_block["observations"],
        "best_returns_skewness": (
            round(dsr_block["skewness"], 6)
            if dsr_block.get("skewness") is not None else None),
        "best_returns_kurtosis": (
            round(dsr_block["kurtosis"], 6)
            if dsr_block.get("kurtosis") is not None else None),
    }

    order_free = sorted(STRATEGY_NAMES,
                        key=lambda nm: -free["strategies"][nm]
                        ["total_return"])
    order_costs = sorted(STRATEGY_NAMES,
                         key=lambda nm: -with_costs["strategies"][nm]
                         ["total_return"])

    # --- signal quality: Information Coefficient ---------------------
    # Scores and forward returns do not depend on the cost rate, so
    # the zero-cost pass supplies the pairs (the same pass that
    # supplies the correctness counts).
    def _ic_block(name: str, score_description: str) -> dict:
        block = free["ic"][name]

        def r(v):
            return round(v, 6) if v is not None else None

        return {
            "score": score_description,
            "mean_ic": r(block["mean_ic"]),
            "ic_std": r(block["ic_std"]),
            "icir": r(block["icir"]),
            "t_stat": r(block["t_stat"]),
            "positive_rate": r(block["positive_rate"]),
            "n_dates": block["n_dates"],
            "n_dates_excluded": block["n_dates_excluded"],
            "pooled_spearman": r(block["pooled_spearman"]),
            "n_pairs": block["n_pairs"],
            "ic_by_date": [round(v, 6) for v in block["ic_by_date"]],
        }

    ic_block = {
        "method": "Per decision date, the Spearman rank correlation "
                  "between the strategy's continuous score across "
                  "the universe and the forward return each symbol "
                  "then realised over the evaluation horizon, "
                  "measured from the execution close — the same "
                  "forward return the correctness rule judges, over "
                  "the same judged pairs. IC is additive reporting: "
                  "it changes no decision and no other number.",
        "limitation": "The universe has four symbols, so each "
                      "date's IC rests on four ranks: a single "
                      "date's IC can take only a few values and "
                      "the mean over dates is a coarse summary. "
                      "The pooled Spearman flattens all (date, "
                      "symbol) pairs; it mixes dates and is not a "
                      "cross-sectional IC.",
        "random_forest": _ic_block(
            "random_forest",
            "predict_proba_up: the forest's estimated probability "
            "that the forward return over the horizon is positive"),
        "committee": _ic_block(
            "committee",
            "net_score: bull claim total minus bear claim total "
            "for the symbol at the decision date"),
    }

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
            "cost_rate_per_trade": cost_rate,
            "random_forest": {
                "n_trees": rf_cfg["n_trees"],
                "max_depth": rf_cfg["max_depth"],
                "min_samples_leaf": rf_cfg["min_samples_leaf"],
                "features_per_split": rf_cfg["features_per_split"],
                "min_train_samples": rf_cfg["min_train_samples"],
                "seed": rf_cfg["seed"],
            },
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
            "excluded_horizon": free["excluded_horizon"],
            "total_decisions": len(decisions),
        },
        "random_forest": {
            "features": FEATURE_NAMES,
            "outcome": {
                "unit": "a random-forest implied decision (BUY when "
                        "it predicts up, SELL when down) verified "
                        "under the same pre-registered correctness "
                        "rule as the committee",
                "verified": rf_correct,
                "judged": rf_judged,
                "rate": (round(rf_correct / rf_judged, 6)
                         if rf_judged else None),
                "by_decision": {
                    k: {"correct": v[0], "judged": v[1],
                        "rate": (round(v[0] / v[1], 6) if v[1] else None)}
                    for k, v in rf_c.items()
                },
                "excluded_horizon": free["rf_excluded"],
                "no_prediction": free["rf_no_prediction"],
            },
            "training_samples": {
                "total_labelled_samples": len(samples),
                "per_decision_min": (min(free["rf_train_sizes"])
                                     if free["rf_train_sizes"] else None),
                "per_decision_max": (max(free["rf_train_sizes"])
                                     if free["rf_train_sizes"] else None),
            },
        },
        "strategies": free["strategies"],
        "strategies_with_costs": with_costs["strategies"],
        "transaction_costs": {
            "rate_per_trade": cost_rate,
            "basis": "charged on the value of every trade (buys and "
                     "sells) for every strategy alike; 0.1% per side "
                     "is a round proxy for commission plus "
                     "spread/slippage on liquid listed equities",
            "total_costs": {
                name: with_costs["strategies"][name]["total_costs"]
                for name in STRATEGY_NAMES},
            "order_zero_cost": order_free,
            "order_with_costs": order_costs,
            "ranking_changed": order_free != order_costs,
        },
        "multiple_testing": multiple_testing,
        "ic": ic_block,
        "intermediate": {
            "sentiment_classifier": sentiment,
            "committee_trades": free["committee_trades"],
            "decision_counts": {
                d: sum(1 for r in decisions if r["decision"] == d)
                for d in ("BUY", "SELL", "HOLD")
            },
        },
        "decisions": decisions,
    }
    return result


def _strategy_table(strategies: dict) -> list[str]:
    lines = [
        "| Strategy | Final equity | Total return | Max drawdown | "
        "Trades | Total costs | Sharpe (ann.) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in STRATEGY_NAMES:
        s = strategies[name]
        sharpe = s["sharpe_annualized"]
        lines.append(
            f"| {name} | {s['final_equity']:.2f} | "
            f"{s['total_return'] * 100:+.2f}% | "
            f"{s['max_drawdown'] * 100:.2f}% | {s['trades']} | "
            f"{s['total_costs']:.2f} | "
            f"{sharpe if sharpe is not None else 'n/a'} |")
    return lines


def render_evaluation_md(result: dict) -> str:
    cs = result["config_summary"]
    oc = result["outcome"]
    rf = result["random_forest"]
    tc = result["transaction_costs"]
    mt = result["multiple_testing"]
    lines = [
        "# Walk-forward evaluation (auto-generated by `evaluate`)",
        "",
        f"Window: {cs['eval_window'][0]} to {cs['eval_window'][1]} "
        f"({cs['eval_days']} trading days), decisions every "
        f"{cs['decision_interval_days']} days, horizon "
        f"{cs['horizon_days']} days, debate rounds "
        f"{cs['debate_rounds']}, paper capital {cs['initial_capital']:.0f}.",
        "",
        "## Outcome (layer 1): the committee",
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
    rfo = rf["outcome"]
    lines += [
        "",
        "## Random forest benchmark: implied-decision correctness",
        "",
        f"The forest (config: {cs['random_forest']}) predicts the "
        f"direction of the forward return from the Quant indicators. "
        f"Its implied decisions are judged by the same rule: "
        f"{rfo['verified']} of {rfo['judged']} correct "
        f"(rate {rfo['rate']}); {rfo['excluded_horizon']} excluded "
        f"(horizon past data end), {rfo['no_prediction']} without a "
        f"prediction (not enough eligible training samples). "
        f"Training samples per decision date: "
        f"{rf['training_samples']['per_decision_min']} to "
        f"{rf['training_samples']['per_decision_max']} of "
        f"{rf['training_samples']['total_labelled_samples']} labelled "
        f"samples in total, all with labels fully known before the "
        f"decision date (embargo enforced in code).",
        "",
        "| Implied decision | Correct | Judged | Rate |",
        "| --- | --- | --- | --- |",
    ]
    for kind in ("BUY", "SELL"):
        b = rfo["by_decision"][kind]
        lines.append(f"| {kind} | {b['correct']} | {b['judged']} | {b['rate']} |")
    lines += [
        "",
        "## Strategies, no transaction costs (paper, same window "
        "and capital)",
        "",
    ]
    lines += _strategy_table(result["strategies"])
    lines += [
        "",
        f"## Strategies, with transaction costs "
        f"({tc['rate_per_trade'] * 100:.2f}% of trade value per trade)",
        "",
    ]
    lines += _strategy_table(result["strategies_with_costs"])
    lines += [
        "",
        f"Ranking by total return without costs: "
        f"{', '.join(tc['order_zero_cost'])}. With costs: "
        f"{', '.join(tc['order_with_costs'])}. "
        f"Ranking changed by costs: "
        f"{'yes' if tc['ranking_changed'] else 'no'}.",
        "",
        "## Sharpe ratios and the Deflated Sharpe Ratio",
        "",
        f"Method: {mt['method']}. Basis: {mt['basis']}. "
        f"Declared trials: {mt['trials_declared']}. "
        f"{mt['trials_note']}",
        "",
        f"Expected maximum Sharpe under the null (per period): "
        f"{mt['expected_max_sharpe_per_period']}. Best strategy by "
        f"Sharpe: {mt['best_strategy']} (annualised Sharpe "
        f"{mt['best_sharpe_annualized']}). Deflated Sharpe Ratio: "
        f"{mt['deflated_sharpe_ratio']} over "
        f"{mt['observations']} daily observations.",
        "",
        "A DSR below 0.95 does not establish that the best strategy "
        "has any true skill; on one short synthetic history that is "
        "the expected reading, and it is reported so the raw Sharpe "
        "ratios are not mistaken for evidence.",
        "",
        "## Signal quality: Information Coefficient (IC)",
        "",
        f"Method: {result['ic']['method']}",
        "",
        "| Strategy | Mean IC | IC std | ICIR | t-stat | Positive "
        "rate | IC dates | Excluded dates | Pooled Spearman |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    def _fmt(v) -> str:
        return f"{v:.4f}" if v is not None else "n/a"

    for label, key in (("Random forest", "random_forest"),
                       ("Committee", "committee")):
        b = result["ic"][key]
        lines.append(
            f"| {label} | {_fmt(b['mean_ic'])} | {_fmt(b['ic_std'])} "
            f"| {_fmt(b['icir'])} | {_fmt(b['t_stat'])} | "
            f"{_fmt(b['positive_rate'])} | {b['n_dates']} | "
            f"{b['n_dates_excluded']} | {_fmt(b['pooled_spearman'])} "
            f"|")
    lines += [
        "",
        f"Pooled Spearman is computed over "
        f"{result['ic']['random_forest']['n_pairs']} (date, symbol) "
        f"pairs for the forest and "
        f"{result['ic']['committee']['n_pairs']} for the committee. "
        f"Limitation: {result['ic']['limitation']}",
        "",
        "In practitioner use a stable IC of roughly 0.05 to 0.10 is "
        "read as a real, if modest, signal. Read these numbers with "
        "that scale and with the limitation above; on four symbols "
        "they describe how the scores ranked this one history, "
        "nothing more.",
        "",
        "## Intermediate (layer 3 material)",
        "",
    ]
    inter = result["intermediate"]
    sent = inter["sentiment_classifier"]
    lines += [
        f"Sentiment classifier accuracy against the bundled ground-truth "
        f"labels: {sent['correct']} of {sent['n']} "
        f"({sent['accuracy']}). Decision counts: "
        f"{inter['decision_counts']}.",
        "",
        "Small-sample warning: one synthetic history, a handful of "
        "symbols, about a hundred judged decisions. The forest's "
        "hyperparameters are deliberately small for the same reason. "
        "These numbers describe this construction on this data; they "
        "are not evidence about real markets.",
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
