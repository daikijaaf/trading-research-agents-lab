# Change log

Human-readable list of changes. The machine-readable record is
[changes.json](changes.json), which carries the full fields for each
change: datetime, requirement IDs, purpose, change type, author,
outcome metrics before and after, regression result, reviewer,
approver, and the decision with its reason.

Rules for this log:

- One entry per change, appended in chronological order.
- A field whose value is not known is written as 記録なし (no
  record). It is never filled in by guesswork.
- Changes to the evaluation side (claim weights, rebuttal factors,
  the Judge's thresholds, the correctness rule, the dataset) are
  recorded separately from implementation changes and require human
  approval.
- A change is adopted only after the regression check passes.
  Outcome metrics are the layer 1 outcome of the README (C12);
  intermediate metrics belong in the breakdown, not here.

## Entries

| Date | Requirements | Purpose | Decision |
| --- | --- | --- | --- |
| 2026-12-06 | FR-01 to FR-13 | Initial build: configurable deterministic committee (Quant, News, Bull, Bear, Risk, Judge) over a bundled synthetic dataset, walk-forward evaluation against two benchmarks (outcome 45 of 100 verified, rate 0.450; committee +13.19% paper vs buy-and-hold +30.21% and single rule +20.87%), auto-generated docs, 47 tests. Structure credited to TradingAgents (Apache-2.0, arXiv 2412.20138); implementation original. | adopted |
| 2026-12-06 | FR-05, FR-06 | Bug fixes during the initial build, found by the test suite before any number was published: zero-volatility guard in the Risk position cap, and the bull RSI-healthy claim now requires RSI strictly above 50. Evaluation re-run; numbers unchanged. Tests pass (47). | adopted |
| 2026-12-06 | FR-12, C1, C12 | Add the opt-in real-model path (run-real; claude-haiku-4-5 via the Anthropic connector helper): model-written Bull/Bear cases from the same facts block, STANCE_SCORE parsed and recorded, fenced off from the evaluation. Recorded run: 8 calls, estimated cost $0.01705, in results/real_model/. Tests pass (47). | adopted |
| 2026-12-07 | FR-10, FR-14, FR-15 | Evaluation update (per Jeff's 2026-12-07 instruction, from the shared ML-models ranking reel and its follow-up): (1) random forest benchmark, standard library only, Quant indicators as features, horizon direction as target, walk-forward retraining with a label-knowledge embargo — implied decisions 54 of 100 verified (0.540) against the committee's 0.450, paper +29.36% against +13.19% (no costs), so a single ML model beat the committee; (2) transaction costs (default 0.1% per trade, configurable) applied to all four strategies — every return fell, ranking unchanged; (3) Sharpe ratios plus a Deflated Sharpe Ratio (Bailey & López de Prado, 2014) for the best strategy: 0.917 at a declared 4 trials, below the 0.95 line. Committee outcome unchanged (45 of 100, 0.450); zero-cost figures reproduce the published ones exactly. Tests pass (78). | adopted |
| 2026-12-10 | FR-10, FR-16 | Add Information Coefficient (IC) signal-quality reporting (per Jeff's 2026-12-10 instruction, from the shared quant reel on how quants measure alpha): per decision date, the Spearman rank correlation between each scored strategy's continuous score (forest predict_proba_up; committee net_score) and the forward return the correctness rule judges, over the same 100 judged pairs. Measured over 25 IC dates (1 excluded): forest mean IC −0.055 (ICIR −0.097, t −0.48, positive on 40% of dates, pooled Spearman +0.039); committee mean IC −0.096 (ICIR −0.139, t −0.69, positive 48%, pooled −0.009) — neither score ranked this history usefully, stated in the README next to the four-symbol limitation (each date's IC rests on four ranks). IC is additive reporting only: the regenerated evaluation differs from the published one solely by the added ic block; outcome (45 of 100, 0.450), all returns and the DSR (0.917) reproduce exactly. Tests pass (93). | adopted |
