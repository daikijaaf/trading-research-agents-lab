"""Command line for trading-research-agents-lab.

Subcommands:
  run           one committee session per symbol, at the latest date
                (or --date), printed and optionally written as JSON
  evaluate      the walk-forward evaluation; writes results/
  run-real      opt-in real-model Bull/Bear demonstration
                (needs real_model.enabled or --real-model)
  gen-data      regenerate the bundled synthetic dataset
  docs          regenerate docs/generated/

Overrides: --config PATH, --symbols A,B, --rounds N, --capital X,
--buy-threshold X, --sell-threshold X, and for `evaluate` also
--cost-rate X. Anything not overridden comes from the config file,
then from the built-in defaults.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.json"


def _overrides(args: argparse.Namespace) -> dict:
    out: dict = {}
    if getattr(args, "symbols", None):
        out["universe"] = [s.strip() for s in args.symbols.split(",")
                           if s.strip()]
    committee: dict = {}
    if getattr(args, "rounds", None) is not None:
        committee["debate_rounds"] = args.rounds
    if committee:
        out["committee"] = committee
    thresholds: dict = {}
    if getattr(args, "buy_threshold", None) is not None:
        thresholds["buy"] = args.buy_threshold
    if getattr(args, "sell_threshold", None) is not None:
        thresholds["sell"] = args.sell_threshold
    if thresholds:
        out["thresholds"] = thresholds
    if getattr(args, "capital", None) is not None:
        out["portfolio"] = {"initial_capital": args.capital}
    if getattr(args, "cost_rate", None) is not None:
        out["costs"] = {"rate_per_trade": args.cost_rate}
    if getattr(args, "real_model", False):
        out["real_model"] = {"enabled": True}
    return out


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--symbols")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--capital", type=float)
    parser.add_argument("--buy-threshold", type=float)
    parser.add_argument("--sell-threshold", type=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trading_agents_lab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run")
    _add_common(p_run)
    p_run.add_argument("--date")
    p_run.add_argument("--out")

    p_eval = sub.add_parser("evaluate")
    _add_common(p_eval)
    p_eval.add_argument("--cost-rate", type=float)

    p_real = sub.add_parser("run-real")
    _add_common(p_real)
    p_real.add_argument("--real-model", action="store_true")

    p_gen = sub.add_parser("gen-data")
    p_gen.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))

    p_docs = sub.add_parser("docs")

    args = parser.parse_args(argv)

    if args.command == "docs":
        import subprocess
        proc = subprocess.run(
            [sys.executable, str(ROOT / "generate_docs.py")],
            capture_output=True, text=True)
        print(proc.stdout, end="")
        print(proc.stderr, end="", file=sys.stderr)
        return proc.returncode

    from .config import load_config
    cfg = load_config(args.config, _overrides(args))

    if args.command == "gen-data":
        from .data import generate_dataset
        summary = generate_dataset(ROOT, seed=cfg["data"]["seed"])
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return 0

    if args.command == "evaluate":
        from .evaluate import run_evaluation, write_results
        result = run_evaluation(ROOT, cfg)
        write_results(ROOT, result)
        oc = result["outcome"]
        print(f"Outcome: {oc['verified']} of {oc['judged']} decisions "
              f"verified (rate {oc['rate']}); "
              f"{oc['excluded_horizon']} excluded (horizon past data end).")
        rfo = result["random_forest"]["outcome"]
        print(f"Random forest implied decisions: {rfo['verified']} of "
              f"{rfo['judged']} verified (rate {rfo['rate']}).")
        for label, st in (("no costs", result["strategies"]),
                          ("with costs",
                           result["strategies_with_costs"])):
            for name, block in st.items():
                print(f"{name} ({label}): final equity "
                      f"{block['final_equity']:.2f} "
                      f"(return {block['total_return'] * 100:+.2f}%, "
                      f"max drawdown {block['max_drawdown'] * 100:.2f}%, "
                      f"trades {block['trades']}, "
                      f"costs {block['total_costs']:.2f})")
        mt = result["multiple_testing"]
        print(f"Deflated Sharpe Ratio: {mt['deflated_sharpe_ratio']} "
              f"(best: {mt['best_strategy']}, declared trials "
              f"{mt['trials_declared']})")
        print("Wrote results/evaluation.json, results/evaluation.md, "
              "results/sample-decision.md")
        return 0

    if args.command == "run-real":
        if not cfg["real_model"]["enabled"]:
            print("real_model is disabled. Enable it in the config "
                  "(real_model.enabled) or pass --real-model.",
                  file=sys.stderr)
            return 2
        from .real_model import run_real
        summary = run_real(ROOT, cfg)
        print(f"Real-model run: {summary['calls']} calls, estimated "
              f"cost ${summary['total_estimated_cost_usd']:.4f}. "
              f"Records in results/real_model/.")
        return 0

    if args.command == "run":
        from .committee import run_committee
        from .data import headlines_in_window, load_headlines, load_prices
        from .evaluate import NEWS_WINDOW_DAYS
        prices = load_prices(ROOT, cfg)
        headlines = load_headlines(ROOT, cfg)
        records = []
        for symbol in cfg["universe"]:
            rows = prices[symbol]
            dates = [r["date"] for r in rows]
            if args.date:
                if args.date not in dates:
                    print(f"{symbol}: no data on {args.date}",
                          file=sys.stderr)
                    return 2
                idx = dates.index(args.date)
            else:
                idx = len(rows) - 1
            closes = [r["close"] for r in rows[:idx + 1]]
            window = headlines_in_window(
                headlines, symbol, dates[idx], NEWS_WINDOW_DAYS, dates)
            record = run_committee(symbol, dates[idx], closes, window, cfg)
            records.append(record)
            print(f"{symbol} {dates[idx]}: {record['decision']} "
                  f"(net {record['net_score']:+.2f}, bull "
                  f"{record.get('bull_total', 0.0):.2f}, bear "
                  f"{record.get('bear_total', 0.0):.2f})")
            for reason in record["reasons"]:
                print(f"  - {reason}")
        if args.out:
            Path(args.out).write_text(
                json.dumps(records, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8")
        return 0

    return 0
