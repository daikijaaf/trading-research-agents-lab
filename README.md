# trading-research-agents-lab

> **Paper research only. This project does not trade.** There is no
> broker connection, no securities account, and no code that could
> place a real order, anywhere in this repository. Everything runs
> on bundled synthetic data with paper money. Nothing here is
> investment advice; it is a research and education artefact about
> how a multi-agent decision process can be built, recorded and
> evaluated.

A small committee of specialist agents deliberates over a stock the
way a trading firm is organised: a Quant computes the numbers, a
News agent reads the headlines, a Bull and a Bear argue opposite
cases and rebut each other, a Risk agent caps the position and can
veto, and a Judge applies a decision rule that was fixed in advance.
The core is deterministic and runs with no API key and no network,
so anyone can clone the repository and reproduce the results below
exactly.

## Origin and credit

The structure and the idea — specialist agents dividing the work,
bull and bear researchers debating, a risk function, and a final
decision maker — are taken from **TradingAgents** by Tauric
Research:

- Repository: https://github.com/TauricResearch/TradingAgents
  (Apache License 2.0)
- Paper: Xiao, Sun, Luo and Wang, "TradingAgents: Multi-Agents LLM
  Financial Trading Framework", arXiv:2412.20138

What was borrowed is the *structure and the thinking*. Every line of
code here is an original implementation written for this lab:
TradingAgents is an LLM framework over live market data; this lab is
a deterministic, standard-library-only committee over bundled
synthetic data, with a pre-registered evaluation. No code was copied.

## What it does

For one symbol on one date, the committee produces a decision record:

```
closes up to t ──> Quant ──> indicators snapshot ──┐
headlines to t ──> News ───> sentiment snapshot ───┤
                                                   ├─> Bull case ──┐
                                                   ├─> Bear case ──┤ debate (rounds)
                                                   ├─> Risk ───────┤ (cap, veto, exits)
                                                   └───────────────┴─> Judge ──> BUY / SELL / HOLD
```

- **Quant**: returns (20/60/252 days), annualised volatility, max
  drawdown, fast/slow simple moving averages, RSI. All really
  computed from the closes it is given; a value that cannot be
  computed is reported as missing, never invented.
- **News**: a fixed lexicon scores the recent headlines. The bundled
  headlines carry ground-truth labels, so the evaluation measures
  this classifier's accuracy (0.823 on the 406 bundled headlines)
  instead of assuming it.
- **Bull / Bear**: each builds claims from the two snapshots. A
  claim is a statement, a weight, and the numbers it rests on; the
  constructors format the evidence into the text, so a claim without
  numbers does not exist here.
- **Debate**: in rounds after the first, a side may rebut the other
  side's strongest claim — but only when a named counter-fact holds
  in the snapshots (for example: the bull's trend claim meets
  volatility above 1.5× the risk target). A rebuttal scales the
  claim's weight by a fixed factor and is written into the record.
  In the published evaluation, 45 of 185 debate entries were actual
  rebuttals; the rest record that no counter-fact held.
- **Risk**: volatility and drawdown set a risk level, a position cap
  (base fraction scaled by target/measured volatility, clamped), and
  exit conditions. Extreme risk vetoes a buy outright.
- **Judge / PM**: net = bull weight − bear weight after the debate.
  BUY at or above the buy threshold (+1.5 by default), SELL at or
  below the sell threshold (−1.5), otherwise HOLD — subject to the
  Risk veto. The full record of every decision is kept.

## Configuration

Everything that defines a run is configuration (`config.json`, with
CLI overrides), so the same machinery runs under different
conditions without code changes:

- `universe`: the symbols deliberated over.
- `committee.agents`: each of quant / news / bull / bear / risk can
  be switched off (the record then says the voice was absent; with
  Quant off the committee holds, because no claim can carry
  evidence).
- `committee.debate_rounds`: how many rounds the debate runs.
- `thresholds`: the buy/sell net-score thresholds, the RSI lines,
  and the HOLD correctness band.
- `risk`: base/max/min position fractions, volatility target, the
  stop-rule drawdown, the extreme-volatility line.
- `portfolio.initial_capital`: the paper capital; decisions are
  taken every `portfolio.decision_interval_days` days.
- `evaluation`: the window length and the verification horizon.
- `indicators`: the look-back windows for every indicator.

```
python3 -m trading_agents_lab run                      # latest date, default config
python3 -m trading_agents_lab run --symbols ACME,DRFT --rounds 3
python3 -m trading_agents_lab evaluate --capital 500000 --buy-threshold 2.0
```

Invalid configurations (both researchers off, a buy threshold below
zero, fractions out of order, …) are rejected with the reason.

## How to run

Python 3.12, standard library only. There is nothing to install.

```
python3 -m trading_agents_lab run          # one session per symbol, latest date
python3 -m trading_agents_lab evaluate     # walk-forward evaluation -> results/
python3 -m trading_agents_lab gen-data     # regenerate the bundled dataset (fixed seed)
python3 -m trading_agents_lab docs         # regenerate docs/generated/
python3 -m unittest discover -s tests      # 47 tests
```

`evaluate` writes `results/evaluation.json`, `results/evaluation.md`
and `results/sample-decision.md`. See `results/INDEX.md` for what
was run and what each file is.

## Data

Bundled, synthetic, and labelled as such everywhere it matters:
four fictional companies (ACME, BLZE, CRBN, DRFT), 1,304 business
days each (2021-01-04 to 2026-01-01), generated as regime-switching
geometric Brownian motion with a fixed seed, plus 406 synthetic
headlines with ground-truth sentiment labels. `data/DATA.md` gives
the generator, the shape notes, and what this data cannot do — in
short: it cannot validate a trading strategy, because the regimes
the committee "finds" were drawn from a menu the author wrote.

## Evaluation results (reproducible)

The walk-forward evaluation over the last 504 trading days
(2024-01-29 to 2026-01-01): decisions every 20 days, executed at the
next day's close, paper capital 1,000,000, correctness judged over a
20-trading-day horizon under the rule below. Results are reported in
three layers.

### Layer 1: outcome

Outcome unit: a committee decision verified under the
pre-registered correctness rule.

| Item | Content |
| --- | --- |
| Unit name | A committee decision verified under the pre-registered correctness rule |
| How one unit is counted | One decision (one symbol at one decision date) counts when its forward return over the horizon matches the rule fixed in `evaluate.py` before the run: BUY is correct when the forward return is > 0, SELL when it is < 0, HOLD when its absolute value is within the ±3% band |
| Pass condition | The forward return, measured from the execution close (decision date + 1) over 20 trading days, satisfies the decision's condition above |
| Who judges | The deterministic checker in `evaluate.py`, applying the rule as written; no model and no human re-judgment is involved |
| Denominator | The 100 decisions whose horizon fits inside the data |
| Excluded from the count | 4 decisions (of 104 total) whose 20-day horizon runs past the end of the data; the exclusion is counted and reported, not silent |
| Prerequisite work | The correctness rule, the claim weights and the rebuttal factors were fixed in code before the evaluation was first run; changing any of them is an evaluation-side change and is recorded in `changes.json` |
| Current value | Measured on 2026-12-06: 45 of 100 judged decisions verified correct, rate 0.450. By decision: BUY 18 of 35 (0.514), SELL 16 of 35 (0.457), HOLD 11 of 30 (0.367). With 100 decisions on one synthetic history this rate is descriptive, not a basis for comparing approaches: a single decision moves it by 1 point, and the data was generated from regimes written by the author |

### Layer 2: material for cost per outcome

The deterministic path makes no model calls and spends nothing, so
there is no monetary cost per outcome to compute for the evaluation
itself; the counts that would feed one are the 104 committee
sessions and 47 tests' worth of local compute, which are not priced.

The opt-in real-model path (below) spent an estimated $0.01705 for
its 8 demonstration calls. Its outputs are a single-date
demonstration and are not judged against the outcome rule, so no
cost per outcome is computed for it either; the figure is recorded
so the path's price is visible.

### Layer 3: breakdown (intermediate metrics)

Paper results of the three strategies on the same window and
capital (full record in `results/evaluation.json`):

| Strategy | Final equity | Total return | Max drawdown | Trades |
| --- | --- | --- | --- | --- |
| Committee | 1,131,903.65 | +13.19% | −14.48% | 25 |
| Buy and hold | 1,302,081.01 | +30.21% | −9.67% | 4 |
| Single rule (SMA crossover) | 1,208,678.94 | +20.87% | −8.59% | 35 |

Other intermediate metrics: decision counts BUY 38 / SELL 36 /
HOLD 30; sentiment classifier accuracy 334 of 406 (0.823) against
the bundled ground-truth labels, with the mixed headlines accounting
for most misses, as designed; 45 actual rebuttals in 185 debate
entries; no Risk veto fired in the window (the veto path is covered
by unit tests, not by this run).

Honest reading of these numbers:

- On this synthetic history the committee made paper money and
  still finished behind both benchmarks, with the deepest drawdown
  of the three. Position sizing by inverse volatility kept it
  partly in cash through a window the generator filled with strong
  trends, and buy-and-hold simply rode them.
- The decision accuracy, 0.450 overall, is below a coin flip. The
  HOLD verdict is the weakest (0.367): in a series with this much
  volatility, a ±3% band over 20 trading days is a narrow target,
  and most "nothing will happen" calls were wrong because something
  did.
- None of this is evidence about real markets. The generator's
  regime menu was written by the author; a committee tuned to it
  would be fitting the menu, not the world. What the evaluation
  does establish is narrower and, for this lab, the point: every
  decision the committee made can be re-read with its evidence,
  its debate and its risk note, and re-checked against a rule that
  was fixed before the run.

## Real-model path (opt-in)

```
python3 -m trading_agents_lab run-real --real-model
```

This is the C1 real-model route, and the only command in this
repository that makes network calls. It runs only when invoked
explicitly. For the most recent date, per symbol, a real model
(claude-haiku-4-5, through the registered Anthropic connector
helper, which handles the credential) receives exactly the facts
block the deterministic agents work from and writes the bull case
and the bear case under the prompts in `prompts/real_model/`. Each
answer must end with a STANCE_SCORE line, which is parsed and
recorded next to the deterministic committee's decision on the same
facts.

The 2026-12-06 run is recorded in full (prompts, raw outputs, token
usage, estimated cost) in `results/real_model/`: 8 calls, estimated
cost $0.01705. The model's stance scores were positive on the bull
side (+2 to +3) and −3 on the bear side for all four symbols; the
deterministic committee decided BUY, BUY, BUY, SELL on the same
date. The model prose is recorded verbatim and is not fact-checked
by the lab — in the ACME bull case it calls the 50-day fast average
a "20-day moving average", which is the kind of slip the
deterministic claims cannot make, because they format their numbers
from the snapshot. The model outputs never feed the evaluation.

## Sample output

Real output from runs on 2026-12-06 is staged in `results/`:

- [results/INDEX.md](results/INDEX.md): what was run, and what each
  file is.
- [results/sample-decision.md](results/sample-decision.md): the full
  record of one decision (ACME, 2024-07-15, BUY at net +5.50), with
  every claim, the debate and the risk note.
- [results/evaluation.md](results/evaluation.md): the evaluation
  summary tables.
- [results/real_model/summary.md](results/real_model/summary.md):
  the real-model Bull/Bear cases next to the deterministic
  decisions.

## Documentation (auto-generated)

This project generates its own documentation set from its actual
code, config and results:

```
python3 generate_docs.py        # or: python3 -m trading_agents_lab docs
```

Generated files, in `docs/generated/` (do not edit them by hand):

- `BRD.md`: business objectives (BO-1 to BO-6) and scope.
- `PRD.md`: functional requirements (FR-01 to FR-13),
  non-functional requirements, and the configuration surface.
- `SDD.md`: modules as parsed from the code, and design decisions
  D1 to D5.
- `TSD.md`: the test specification, mapped to the real tests in
  `tests/`, with its gaps stated.
- `TRACEABILITY.md`: the BO -> FR -> module -> test matrix.

## Limitations

- The data is synthetic and the symbols are fictional. The
  evaluation measures this construction on this data; it says
  nothing about any real security or market.
- The claim weights, rebuttal factors and thresholds are the
  author's choices, fixed in code. They are a decision rule, not a
  discovered law, and the published accuracy is what those choices
  earn on this data.
- The debate is structured, not free-form: a rebuttal exists only
  where a rule names a counter-fact. Richer argument would need the
  real-model path, whose prose is unverified by design.
- Decisions are taken every 20 trading days and the stop rule is
  checked only at decision dates; nothing here reacts inside the
  interval.
- Fractional shares and zero transaction costs are assumed, which
  flatters all three strategies equally.

## License

MIT. See LICENSE. The reference work, TradingAgents, is under the
Apache License 2.0; no code from it is included here.
