# Results index

What was run, and what each file is. The evaluation was first
produced on 2026-12-06 and re-run on 2026-12-07 with the random
forest benchmark, transaction costs and the Deflated Sharpe Ratio
added; the committee's previously published numbers reproduce
exactly in the zero-cost run. All runs use the commands in the
README, from the bundled data and `config.json` as committed.

- `evaluation.json` / `evaluation.md`: the walk-forward evaluation —
  the committee's decisions, their verified-correctness count (the
  layer 1 outcome), the random forest's implied-decision
  correctness under the same rule, the paper results of the four
  strategies with zero transaction costs and with the configured
  per-trade rate, and the Deflated Sharpe Ratio with its declared
  trial count. Written by
  `python -m trading_agents_lab evaluate`.
- `sample-decision.md`: one full committee record (the decision with
  the largest absolute net score in the window), with every claim,
  the debate and the risk note, so the deliberation can be read
  without running anything.
- `real_model/`: the opt-in real-model run of 2026-12-06
  (claude-haiku-4-5, 8 calls, estimated cost $0.01705):
  `summary.json` and `summary.md` hold every record, and `prompts/`
  holds the exact rendered prompts and raw responses. This path is a
  demonstration and never feeds the evaluation.
