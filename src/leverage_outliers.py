"""
leverage_outliers.py
=====================
Chapter 11 practice: Leverage scores and leave-one-out formulas.

Concepts covered:
  - Standardizing features (z-score) before regression
  - Leverage scores (h_ii): how "unusual" is observation i's
    X values compared to the rest of the data?
  - Studentized residuals: residuals scaled to account for
    leverage, so they're comparable across observations
  - Cook's distance: combines leverage AND residual size into
    a single "influence" measure - how much would the
    coefficients change if we removed this one observation?

We use the 1s horizon model (highest R-squared = 0.199) since
that's where the model has the most genuine signal to disturb.

Workflow:
  1. Standardize features, refit OLS (now interpretable: coefficients
     are "per 1 std dev of x")
  2. Compute leverage, studentized residuals, Cook's distance
  3. Identify the most influential observations
  4. Look at WHAT those observations actually are (big trades?
     sudden book changes?)
  5. Refit the model WITHOUT the top-K most influential points and
     compare coefficients - if they change a lot, your model is
     being driven by a handful of extreme events, not a general
     pattern
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import OLSInfluence
import matplotlib.pyplot as plt

FEATURES_PATH = "data/features.csv"

SHORTLIST = [
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
    "recent_signed_volume",
    "rolling_volatility",
]

HORIZON = 1  # seconds - using the model with highest R-squared

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(FEATURES_PATH)
reg = df[df["event_type"] == "book"].copy()

target_col = f"target_ret_{HORIZON}s"
sub = reg.dropna(subset=SHORTLIST + [target_col]).reset_index(drop=True)
print("Rows used:", len(sub))

# ==================================================
# SECTION 1 - STANDARDIZE FEATURES
#
# z-score each feature: (x - mean) / std
# Now every coefficient is "change in y per 1 standard
# deviation change in x" - directly comparable across features.
# ==================================================

X_raw = sub[SHORTLIST]
X_mean = X_raw.mean()
X_std = X_raw.std()

X_standardized = (X_raw - X_mean) / X_std

y = sub[target_col]
X = sm.add_constant(X_standardized)

model = sm.OLS(y, X).fit()

print(f"\n{'='*60}")
print(f"SECTION 1: OLS at {HORIZON}s with STANDARDIZED features")
print(f"{'='*60}")
print(model.summary())

print("""
Compare to the non-standardized model:
  - R-squared and p-values should be IDENTICAL (standardizing is
    just a linear rescaling, doesn't change the fit)
  - Coefficient MAGNITUDES are now comparable: the feature with
    the largest |coefficient| here has the largest effect per
    "typical" (1 std dev) move, regardless of its original units.
  - Condition number should be much smaller now.
""")


# ==================================================
# SECTION 2 - LEVERAGE SCORES
#
# h_ii = diagonal of the "hat matrix" H = X(X'X)^-1 X'
# Measures how far observation i's X values are from the
# "center" of the X data. High leverage = unusual combination
# of feature values (an outlier in X-space, regardless of y).
#
# Average leverage = p/n (p = number of params, n = observations)
# Points with h_ii >> p/n are worth investigating.
# ==================================================

influence = OLSInfluence(model)
leverage = influence.hat_matrix_diag

p = X.shape[1]
n = X.shape[0]
avg_leverage = p / n

print(f"\n{'='*60}")
print("SECTION 2: Leverage scores")
print(f"{'='*60}")
print(f"Number of parameters (p): {p}")
print(f"Number of observations (n): {n}")
print(f"Average leverage (p/n): {avg_leverage:.6f}")
print(f"Max leverage: {leverage.max():.6f}")
print(f"Rule of thumb threshold (2-3x average): {2*avg_leverage:.6f} to {3*avg_leverage:.6f}")

high_leverage_mask = leverage > 3 * avg_leverage
print(f"\nObservations with leverage > 3x average: {high_leverage_mask.sum()} ({100*high_leverage_mask.sum()/n:.2f}%)")


# ==================================================
# SECTION 3 - STUDENTIZED RESIDUALS
#
# Regular residuals don't account for leverage - a high-leverage
# point can "pull" the regression line toward itself, making its
# OWN residual look small even though it's an outlier.
# Studentized residuals correct for this.
#
# Rule of thumb: |studentized residual| > 3 is a likely outlier.
# ==================================================

student_resid = influence.resid_studentized_internal

print(f"\n{'='*60}")
print("SECTION 3: Studentized residuals")
print(f"{'='*60}")
print(f"Min: {student_resid.min():.3f}, Max: {student_resid.max():.3f}")

outlier_mask = np.abs(student_resid) > 3
print(f"Observations with |studentized residual| > 3: {outlier_mask.sum()} ({100*outlier_mask.sum()/n:.2f}%)")


# ==================================================
# SECTION 4 - COOK'S DISTANCE
#
# Combines leverage AND residual size into one number:
# "if I delete observation i and refit, how much do the
# predicted values change overall?"
#
# Rule of thumb: Cook's D > 4/n is worth a look.
# Cook's D > 1 is a serious outlier by any standard.
# ==================================================

cooks_d, cooks_pvals = influence.cooks_distance

threshold = 4 / n

print(f"\n{'='*60}")
print("SECTION 4: Cook's distance")
print(f"{'='*60}")
print(f"Threshold (4/n): {threshold:.6f}")
print(f"Max Cook's D: {cooks_d.max():.6f}")

flagged = cooks_d > threshold
print(f"Observations flagged (Cook's D > 4/n): {flagged.sum()} ({100*flagged.sum()/n:.2f}%)")
print(f"Observations with Cook's D > 1 (severe): {(cooks_d > 1).sum()}")


# ==================================================
# SECTION 5 - WHAT ARE THE TOP INFLUENTIAL POINTS?
#
# Look at the actual rows with the highest Cook's distance.
# Are they big trades? Sudden spread changes? This connects
# the statistical diagnostic back to market events.
# ==================================================

print(f"\n{'='*60}")
print("SECTION 5: Top 10 most influential observations")
print(f"{'='*60}")

top_idx = np.argsort(cooks_d)[::-1][:10]

inspect_cols = ["exchange_time", "midprice", "spread", "size", "side"] + SHORTLIST + [target_col]
inspect_cols = [c for c in inspect_cols if c in sub.columns]

top_obs = sub.iloc[top_idx][inspect_cols].copy()
top_obs["cooks_d"] = cooks_d[top_idx]
top_obs["leverage"] = leverage[top_idx]
top_obs["student_resid"] = student_resid[top_idx]

print(top_obs.to_string())


# ==================================================
# SECTION 6 - REFIT WITHOUT TOP-K INFLUENTIAL POINTS
#
# If coefficients change A LOT, your model is being driven by
# a handful of extreme events, not a general pattern - this
# would be a red flag for robustness.
# If coefficients barely change, the model is stable.
# ==================================================

print(f"\n{'='*60}")
print("SECTION 6: Refit without top-20 influential points")
print(f"{'='*60}")

drop_idx = np.argsort(cooks_d)[::-1][:20]
keep_mask = np.ones(n, dtype=bool)
keep_mask[drop_idx] = False

X_clean = X[keep_mask]
y_clean = y[keep_mask]

model_clean = sm.OLS(y_clean, X_clean).fit()

comparison = pd.DataFrame({
    "coef_full": model.params,
    "coef_without_top20": model_clean.params,
    "pct_change": 100 * (model_clean.params - model.params) / model.params.abs(),
})

print(comparison.round(6).to_string())
print(f"\nR-squared full data:        {model.rsquared:.4f}")
print(f"R-squared without top 20:   {model_clean.rsquared:.4f}")

print("""
How to read this:
  - If coefficients are stable (pct_change small, say < 10-20%),
    your model reflects a broad pattern in the data, not a few
    extreme events. Good sign.
  - If a coefficient changes sign or magnitude drastically after
    removing just 20 out of ~20,000 points, that coefficient was
    being driven by rare events - worth investigating those events
    specifically (were they data errors? real but rare market
    conditions?).
""")


# ==================================================
# SECTION 7 - PLOTS
# ==================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].scatter(range(n), leverage, s=3, alpha=0.4)
axes[0].axhline(3 * avg_leverage, color="red", linestyle="--", label="3x avg")
axes[0].set_title("Leverage scores")
axes[0].set_xlabel("Observation index")
axes[0].legend()

axes[1].scatter(range(n), student_resid, s=3, alpha=0.4)
axes[1].axhline(3, color="red", linestyle="--")
axes[1].axhline(-3, color="red", linestyle="--")
axes[1].set_title("Studentized residuals")
axes[1].set_xlabel("Observation index")

axes[2].scatter(range(n), cooks_d, s=3, alpha=0.4)
axes[2].axhline(threshold, color="red", linestyle="--", label="4/n")
axes[2].set_title("Cook's distance")
axes[2].set_xlabel("Observation index")
axes[2].legend()

plt.tight_layout()
plt.savefig("leverage_outliers.png", dpi=120)
plt.close()
print("\nSaved leverage_outliers.png")

print("\nDone.")