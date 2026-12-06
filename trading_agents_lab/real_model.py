"""Real-model path (opt-in): a real language model argues Bull and Bear.

This is the C1 real-model route for this lab. It is never invoked by
the deterministic committee or the walk-forward evaluation: it runs
only through the explicit CLI subcommand `run-real`, and only when
`real_model.enabled` is set in the config or `--real-model` is passed.

For the most recent date in the bundled data, per symbol, the model
receives exactly the facts block the deterministic agents work from
(the Quant snapshot and the News snapshot, rendered as text) and
writes the bull case and the bear case under the prompts in
prompts/real_model/. Each answer must end with a STANCE_SCORE line;
the score is parsed and recorded. An answer without a parseable
score is recorded as unparseable and no score is invented for it.

The model output is reported separately from the walk-forward
evaluation and never feeds it: the evaluation's numbers come from
the deterministic path alone. What this path demonstrates is the
extension point — the Bull/Bear wording can be a model's while the
numbers, the debate rules, the Risk agent and the Judge stay in
code.

Calls go through the registered Anthropic connector helper
(anthropic_api.py), which handles the credential; this module never
sees an API key. Every call's rendered prompt, raw output, token
usage and estimated cost are written to results/real_model/. Cost is
an estimate: token usage returned by the API, priced at the
published claude-haiku-4-5 rates used when this was written
(input $1.00 per million tokens, output $5.00 per million tokens).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .committee import run_committee
from .data import headlines_in_window, load_headlines, load_prices
from .evaluate import NEWS_WINDOW_DAYS
from .indicators import compute_indicators
from .sentiment import aggregate_headlines

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts" / "real_model"
RESULTS_DIR = ROOT / "results" / "real_model"
HELPER = (Path.home()
          / "workspace/custom-connectors/custom.anthropic/bin/anthropic_api.py")

PRICE_INPUT_PER_MTOK = 1.00
PRICE_OUTPUT_PER_MTOK = 5.00

_SCORE_RE = re.compile(r"STANCE_SCORE:\s*(-?\d+(?:\.\d+)?)")


def facts_block(symbol: str, date: str, quant: dict, news: dict,
                headlines: list[dict]) -> str:
    def fmt(x, digits=4):
        return "n/a" if x is None else f"{x:.{digits}f}"

    lines = [
        f"Symbol: {symbol} (fictional company, synthetic data)",
        f"Date: {date}",
        f"Close price: {quant['price']:.2f}",
        f"Return 20d: {fmt(quant['return_20d'])}",
        f"Return 60d: {fmt(quant['return_60d'])}",
        f"Return 252d: {fmt(quant['return_252d'])}",
        f"Annualised volatility (20d): {fmt(quant['volatility_20d'])}",
        f"Fast SMA: {fmt(quant['sma_fast'], 2)}; slow SMA: "
        f"{fmt(quant['sma_slow'], 2)}",
        f"Price vs fast SMA: {fmt(quant['price_vs_sma_fast'])}",
        f"RSI: {fmt(quant['rsi'], 1)}",
        f"Max drawdown in the last 252d: {fmt(quant['max_drawdown_252d'])}",
        f"Drawdown from the 252d high: {fmt(quant['drawdown_from_high'])}",
        f"News in the last {NEWS_WINDOW_DAYS} trading days: "
        f"{news['count']} headlines, mean sentiment "
        f"{news['mean_score']:+.2f} ({news['positive']} positive, "
        f"{news['negative']} negative, {news['neutral']} neutral)",
        "Recent headlines:",
    ]
    for h in headlines[-5:]:
        lines.append(f"- ({h['date']}) {h['headline']}")
    if not headlines:
        lines.append("- none in the window")
    return "\n".join(lines)


def parse_stance_score(text: str) -> float | None:
    matches = _SCORE_RE.findall(text)
    if not matches:
        return None
    value = float(matches[-1])
    return max(-5.0, min(5.0, value))


def estimate_cost(usage: dict) -> float:
    return (usage.get("input_tokens", 0) * PRICE_INPUT_PER_MTOK
            + usage.get("output_tokens", 0) * PRICE_OUTPUT_PER_MTOK) / 1e6


def make_default_caller(artifact_dir: Path, model: str):
    """One helper subprocess per call; prompts/responses saved to disk."""
    prompts_dir = artifact_dir / "prompts"
    prompts_dir.mkdir(parents=True, exist_ok=True)

    def caller(prompt: str, max_tokens: int, label: str) -> dict:
        prompt_file = prompts_dir / f"{label}.prompt.md"
        out_file = prompts_dir / f"{label}.response.txt"
        prompt_file.write_text(prompt, encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(HELPER), "call", "--model", model,
             "--max-tokens", str(max_tokens), "--prompt-file",
             str(prompt_file), "--out", str(out_file)],
            capture_output=True, text=True, timeout=300)
        usage: dict = {}
        seen_model = model
        status = None
        for line in proc.stdout.splitlines():
            if line.startswith("usage: "):
                usage = json.loads(line[len("usage: "):])
            elif line.startswith("model: "):
                seen_model = line[len("model: "):].strip()
            elif line.startswith("http_status: "):
                status = int(line[len("http_status: "):].strip())
        if proc.returncode != 0 or status != 200:
            raise RuntimeError(
                f"Anthropic helper call '{label}' failed "
                f"(returncode {proc.returncode}, http_status {status}): "
                f"{proc.stdout[-500:]} {proc.stderr[-500:]}")
        return {"text": out_file.read_text(encoding="utf-8"),
                "usage": usage, "model": seen_model, "http_status": status}

    return caller


def run_real(root: Path, cfg: dict, caller=None) -> dict:
    """Run the real-model Bull/Bear for the latest date, all symbols."""
    model = cfg["real_model"]["model"]
    max_tokens = cfg["real_model"]["max_tokens"]
    artifact_dir = root / "results" / "real_model"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if caller is None:
        caller = make_default_caller(artifact_dir, model)

    prices = load_prices(root, cfg)
    headlines = load_headlines(root, cfg)
    templates = {
        side: (PROMPTS_DIR / f"{side}.md").read_text(encoding="utf-8")
        for side in ("bull", "bear")
    }

    records: list[dict] = []
    total_cost = 0.0
    for symbol in cfg["universe"]:
        rows = prices[symbol]
        closes = [r["close"] for r in rows]
        dates = [r["date"] for r in rows]
        date = dates[-1]
        window = headlines_in_window(headlines, symbol, date,
                                     NEWS_WINDOW_DAYS, dates)
        quant = compute_indicators(closes, cfg)
        news = aggregate_headlines(window)
        facts = facts_block(symbol, date, quant, news, window)
        deterministic = run_committee(symbol, date, closes, window, cfg)

        record: dict = {
            "symbol": symbol, "date": date, "model": model,
            "facts": facts,
            "deterministic_committee": {
                "decision": deterministic["decision"],
                "net_score": deterministic["net_score"],
            },
            "sides": {},
        }
        for side in ("bull", "bear"):
            prompt = templates[side].format(
                symbol=symbol, date=date, facts=facts)
            label = f"{symbol.lower()}-{side}"
            reply = caller(prompt, max_tokens, label)
            cost = estimate_cost(reply["usage"])
            total_cost += cost
            record["sides"][side] = {
                "text": reply["text"],
                "stance_score": parse_stance_score(reply["text"]),
                "usage": reply["usage"],
                "model_returned": reply["model"],
                "estimated_cost_usd": round(cost, 6),
            }
        records.append(record)

    summary = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "symbols": cfg["universe"],
        "calls": sum(len(r["sides"]) for r in records),
        "total_estimated_cost_usd": round(total_cost, 6),
        "note": "Demonstration path only: these outputs are recorded "
                "for inspection and never feed the walk-forward "
                "evaluation, whose numbers come from the "
                "deterministic path alone.",
        "records": records,
    }
    (artifact_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    lines = [
        "# Real-model Bull / Bear run (opt-in path)",
        "",
        f"Model: {model}. Calls: {summary['calls']}. Total estimated "
        f"cost: ${summary['total_estimated_cost_usd']:.4f} (token usage "
        f"at published claude-haiku-4-5 rates; an estimate).",
        "",
        "These outputs are a demonstration of the extension point and "
        "never feed the walk-forward evaluation.",
        "",
    ]
    for record in records:
        lines.append(f"## {record['symbol']} on {record['date']}")
        lines.append("")
        det = record["deterministic_committee"]
        lines.append(
            f"Deterministic committee on the same facts: "
            f"{det['decision']} (net {det['net_score']:+.2f}).")
        lines.append("")
        for side in ("bull", "bear"):
            s = record["sides"][side]
            lines.append(f"### {side.capitalize()} (model), stance "
                         f"score: {s['stance_score']}")
            lines.append("")
            lines.append(s["text"].strip())
            lines.append("")
    (artifact_dir / "summary.md").write_text(
        "\n".join(lines), encoding="utf-8")
    return summary
