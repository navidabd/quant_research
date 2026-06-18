"""
regression_practice.py
========================
Main regression workbench.

Background (from feature_correlation.py):
  - imbalance_l1 / imbalance_l5 / weighted_mid_dev are highly
    collinear (VIF > 10). weighted_mid_dev was kept as the
    representative (highest corr with target_ret_1s).
  - Final shortlist (all VIF ~1-1.4, safe together):
        weighted_mid_dev, ofi, trade_imbalance,
        recent_signed_volume, rolling_volatility

Background (from horizon_scan.py + bootstrap):
  - trade_imbalance correlation with forward return is positive
    at short horizons (1s, 5s) and flips negative by 15s+.
    Bootstrap confirmed this is real, not noise.
  - weighted_mid_dev stays positive across all horizons, but
    weaker at longer horizons.

This script:
  SECTION 1 - OLS at 1s  (short horizon / momentum regime)
  SECTION 2 - OLS at 15s (longer horizon / possible reversion regime)
  SECTION 3 - side-by-side coefficient comparison
  SECTION 4 - residual diagnostics for both models
  SECTION 5 - robust standard errors (HC3)
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

FEATURES_PATH = "data/features.csv"

SHORTLIST = [
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
]
# rolling_volatility excluded: nonlinearity_check.py found a weak,
# non-linear (U-shaped) relationship with forward returns - not a
# clean directional signal. Set aside for a future volatility-
# prediction task (different target), not deleted from the data.

HORIZON_SHORT = 1    # seconds
HORIZON_LONG  = 15   # seconds

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(FEATURES_PATH)
reg = df[df["event_type"] == "book"].copy()
print("Book rows:", len(reg))


def fit_ols(reg_df, horizon, features, standardize=True):
    """Fit OLS for target_ret_{horizon}s using the given features.

    If standardize=True, z-score each feature first (x - mean) / std.
    This does NOT change R-squared, p-values, or t-stats - it's a
    linear rescaling. What changes: coefficients become "effect per
    1 standard deviation of x", directly comparable across features,
    and the condition number drops (fixes the multicollinearity
    warning caused by features living on very different scales).

    Returns the fitted model and the data used (for residual plots).
    """
    target_col = f"target_ret_{horizon}s"
    sub = reg_df.dropna(subset=features + [target_col]).reset_index(drop=True)

    y = sub[target_col]
    X_raw = sub[features]

    if standardize:
        X_use = (X_raw - X_raw.mean()) / X_raw.std()
    else:
        X_use = X_raw

    X = sm.add_constant(X_use)

    model = sm.OLS(y, X).fit()
    return model, sub


# ==================================================
# SECTION 1 - SHORT HORIZON (1s)
# ==================================================

print(f"\n{'='*60}")
print(f"SECTION 1: OLS at {HORIZON_SHORT}s horizon")
print(f"{'='*60}")

model_short, data_short = fit_ols(reg, HORIZON_SHORT, SHORTLIST)
print(model_short.summary())


# ==================================================
# SECTION 2 - LONG HORIZON (15s)
# ==================================================

print(f"\n{'='*60}")
print(f"SECTION 2: OLS at {HORIZON_LONG}s horizon")
print(f"{'='*60}")

model_long, data_long = fit_ols(reg, HORIZON_LONG, SHORTLIST)
print(model_long.summary())


# ==================================================
# SECTION 3 - SIDE-BY-SIDE COMPARISON
# ==================================================

print(f"\n{'='*60}")
print("SECTION 3: Coefficient comparison")
print(f"{'='*60}")

comparison = pd.DataFrame({
    f"coef_{HORIZON_SHORT}s": model_short.params,
    f"pval_{HORIZON_SHORT}s": model_short.pvalues,
    f"coef_{HORIZON_LONG}s": model_long.params,
    f"pval_{HORIZON_LONG}s": model_long.pvalues,
})

print(comparison.round(6).to_string())

print(f"\nR-squared {HORIZON_SHORT}s: {model_short.rsquared:.4f}")
print(f"R-squared {HORIZON_LONG}s: {model_long.rsquared:.4f}")

print("""
Note: features are now standardized (z-scored), so coefficients
represent "effect per 1 standard deviation of x" and are directly
comparable across features. R-squared and p-values are unchanged
from the raw-scale version - only interpretability and the
condition number improve.
""")

print("""
What to look for:
  - trade_imbalance coefficient: does it flip sign between the
    two horizons, matching the bootstrap finding? A positive
    coefficient at 1s and negative at 15s would confirm the
    momentum -> reversion pattern at the multivariate level too
    (i.e. even after controlling for weighted_mid_dev, ofi, etc.)

  - weighted_mid_dev coefficient: should stay positive in both,
    but likely smaller (in magnitude) at 15s - consistent with
    the decaying correlation seen in horizon_scan.py.

  - p-values: are all features still statistically significant
    at both horizons, or does something become insignificant
    at 15s? With ~20,000 rows, even small effects can be
    'significant' - so also look at the size of the coefficient,
    not just the p-value (statistical vs practical significance).
""")


# ==================================================
# SECTION 4 - RESIDUAL DIAGNOSTICS
# ==================================================

print(f"\n{'='*60}")
print("SECTION 4: Residual diagnostics")
print(f"{'='*60}")

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

for col, (model, data, h) in enumerate([
    (model_short, data_short, HORIZON_SHORT),
    (model_long, data_long, HORIZON_LONG),
]):
    residuals = model.resid
    fitted = model.fittedvalues

    axes[0, col].scatter(fitted, residuals, s=2, alpha=0.3)
    axes[0, col].axhline(0, color="red", lw=1)
    axes[0, col].set_xlabel("Fitted values")
    axes[0, col].set_ylabel("Residuals")
    axes[0, col].set_title(f"Residuals vs Fitted ({h}s)")

    axes[1, col].hist(residuals, bins=60)
    axes[1, col].set_title(f"Residual distribution ({h}s)")

plt.tight_layout()
plt.savefig("regression_diagnostics.png", dpi=120)
plt.close()
print("Saved regression_diagnostics.png")

print("""
What to look for:
  - Funnel/cone shape in residuals vs fitted -> heteroskedasticity.
    Very common in financial returns (volatility clusters).
    OLS coefficients are still unbiased, but standard errors
    (and thus p-values) may be wrong. Fix: use
    model.fit(cov_type='HC3') for robust standard errors.

  - Heavy tails in the histogram -> non-normal errors.
    Also common - crypto returns are fat-tailed. Doesn't break
    OLS point estimates, but affects confidence interval
    accuracy for small samples (less of an issue with 20k rows).
""")


# ==================================================
# SECTION 5 - ROBUST STANDARD ERRORS (re-check significance)
# ==================================================

print(f"\n{'='*60}")
print("SECTION 5: Robust standard errors (HC3)")
print(f"{'='*60}")

def standardize(X_raw):
    return (X_raw - X_raw.mean()) / X_raw.std()

model_short_robust = sm.OLS(
    data_short[f"target_ret_{HORIZON_SHORT}s"],
    sm.add_constant(standardize(data_short[SHORTLIST]))
).fit(cov_type="HC3")

model_long_robust = sm.OLS(
    data_long[f"target_ret_{HORIZON_LONG}s"],
    sm.add_constant(standardize(data_long[SHORTLIST]))
).fit(cov_type="HC3")

robust_comparison = pd.DataFrame({
    f"coef_{HORIZON_SHORT}s": model_short_robust.params,
    f"pval_{HORIZON_SHORT}s (robust)": model_short_robust.pvalues,
    f"coef_{HORIZON_LONG}s": model_long_robust.params,
    f"pval_{HORIZON_LONG}s (robust)": model_long_robust.pvalues,
})

print(robust_comparison.round(6).to_string())

print("""
Compare these p-values to Section 3's p-values. If they're similar,
heteroskedasticity wasn't distorting your inference much. If robust
p-values are notably larger (less significant), the plain OLS
standard errors were too optimistic.
""")

print("\nDone.")