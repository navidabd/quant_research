# Quant Research: BTC Microstructure on Hyperliquid

A self-contained research project building a short-horizon price-direction model
for BTC perpetuals on Hyperliquid, from raw order book / trade data collection
through linear regression fundamentals to tree-based ensembles. Built as a
hands-on companion to Peng Ding's *Linear Model and Extensions* (Berkeley),
applying each chapter's concepts to real exchange data rather than textbook
examples.

## Data

~3 hours of BTC perpetual order book (top 20 levels) and trade data collected
via the Hyperliquid WebSocket API (`collector.py`), merged into a single
chronological event stream (`merge_events.py`) and converted into a feature
table with causal, time-based forward-return targets at 1-10 second horizons
(`features.py`).

Two data types are interleaved: `book` snapshots (L2 order book updates) and
`trade` events (executed trades with side and size).

## Features engineered

- `weighted_mid_dev` — microprice minus midprice; size-weighted measure of
  order book pressure at the best bid/ask
- `ofi` — order flow imbalance; change in bid size minus change in ask size
  between consecutive book updates
- `trade_imbalance` — rolling buy volume minus sell volume, normalized, over
  the last 50 events
- `rolling_volatility` — rolling standard deviation of midprice returns
- Several additional candidate features (`imbalance_l1`, `imbalance_l5`,
  `recent_signed_volume`) were engineered, tested, and deliberately excluded
  from the final model — see Key Findings below.

## Key findings

**Multicollinearity.** `imbalance_l1`, `imbalance_l5`, and `weighted_mid_dev`
are highly collinear (correlation up to 0.97, VIF > 14). `weighted_mid_dev`
was kept as the representative; the other two were dropped.

**Signal decay with horizon.** Feature-target correlation decays smoothly
from ~0.43 (1s) to ~0.11 (39s). Walk-forward cross-validation confirms the
model is stable (zero failed folds) through roughly 10 seconds, and becomes
unreliable (failed folds appear) by 15 seconds — informing a practical
1-10s trading horizon given realistic execution latency.

**Momentum-to-reversion regime shift.** `trade_imbalance`'s correlation with
forward returns is positive at 1-5s (momentum/impact) and flips negative by
15s+ (mean reversion). Confirmed via bootstrap resampling (the sign flip is
statistically real, not noise) and survives in a multivariate OLS after
controlling for other features.

**Nonlinearity check.** Decile-bucket analysis and quadratic-term tests show
`weighted_mid_dev`'s relationship with forward returns is close to perfectly
linear. `rolling_volatility` showed a real but weak non-linear (U-shaped)
relationship and was excluded from the directional model on that basis
(flagged for a possible future volatility-prediction task instead).

**Cross-validated feature selection.** `recent_signed_volume` was dropped
after leverage/influence analysis showed its coefficient was unstable
(changed ~40% after removing the 20 most influential observations) and
walk-forward CV confirmed it added ~0 out-of-sample R².

**Ridge/Lasso.** Regularization barely improved on plain OLS for the final
3-feature model — expected, since manual feature elimination had already
removed the redundancy regularization exists to fix. Lasso did identify
`trade_imbalance` as the first feature to drop under a stronger penalty at
the 5s horizon, consistent with it being the weakest of the three at that
specific point in its momentum-to-reversion transition.

**Interaction effects (volatility regime).** A formal interaction-term
regression (feature × high/low volatility split) found a jointly significant
interaction effect at every tested horizon (1s, 3s, 5s), growing stronger
with horizon. `weighted_mid_dev` weakens in high volatility; `ofi` and
`trade_imbalance` strengthen. Effect sizes are small in absolute R² terms
but statistically robust.

**Tree-based models beat linear OLS.** A single shallow decision tree and a
random forest (200 trees) both outperformed the 3-feature linear model
out-of-sample at every horizon (e.g. 1s: linear R²=0.198, random forest
R²=0.251), primarily by capturing the volatility-regime structure more
flexibly. XGBoost was also tested; it required more careful tuning of
feature-subsampling parameters to perform reliably with only 4 candidate
features, illustrating a practical limitation of boosting on small,
low-dimensional feature sets.

## Final model

Three standardized features predicting forward midprice return over 1-10
second horizons: `weighted_mid_dev`, `ofi`, `trade_imbalance`. Validated via
VIF, leverage/Cook's distance, walk-forward cross-validation, and Ridge/Lasso.
Random forest using the same features plus `rolling_volatility` is the
best-performing model tested.

## Scripts

| Script | Purpose |
|---|---|
| `collector.py` | WebSocket data collection from Hyperliquid |
| `merge_events.py` | Merge book + trade CSVs into one chronological event stream |
| `features.py` | Feature engineering and time-based target generation |
| `feature_correlation.py` | VIF and feature-to-feature correlation / multicollinearity check |
| `horizon_scan.py` | Feature-target correlation across many horizons, with bootstrap significance |
| `regression_practice.py` | Multiple OLS, robust standard errors, residual diagnostics |
| `leverage_outliers.py` | Leverage scores, Cook's distance, influential-point analysis |
| `nonlinearity_check.py` | Decile bucket analysis and quadratic-term tests for misspecification |
| `train_test_cv.py` | Chronological train/test split and walk-forward cross-validation |
| `horizon_cv_scan.py` | Walk-forward CV swept across every horizon, 1-10s |
| `ridge_lasso.py` | Ridge and Lasso regularization with CV-selected penalty strength |
| `interactions.py` | Volatility-regime interaction terms with joint F-test |
| `decision_tree.py` | Single shallow decision tree, structure inspection |
| `random_forest.py` | Random forest, stability and feature-importance comparison |
| `gradient_boosting.py` | XGBoost with early stopping, walk-forward CV |

## Known limitations

- All results are from a single ~3-hour data collection session. Findings
  (stability windows, interaction effects, model rankings) have not been
  validated across different times of day, days of the week, or market
  regimes (e.g. high-volatility news events).
- Hyperliquid's BTC perpetual has a minimum tick size of $1, which is
  effectively constant relative to BTC's price (~94.5% of book snapshots
  show spread = $1). This limited the usefulness of spread as a feature or
  conditioning variable.
- No backtest accounting for fees, slippage, or execution latency has been
  performed; the R² values reported reflect statistical predictability, not
  realized trading performance.

## Next steps (separate follow-up project)

- Multi-day data collection across varied market conditions
- A simple backtest connecting predicted returns to realistic execution
  assumptions (fees, slippage, latency)
- Expanded feature set (deeper order book levels, queue/time-based features)
- Switch raw data storage from CSV to Parquet for scalability at
  multi-day data volumes