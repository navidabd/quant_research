"""
feature_correlation.py
=======================
Step before picking a regression target/feature set.

Two questions:
1. Which features are redundant with each other (multicollinearity)?
   -> correlation matrix + VIF among the FEATURES themselves
      (not features vs target - that's horizon_scan.py)

2. Is the trade_imbalance sign flip (positive at 1s, negative after
   ~10s, seen in horizon_scan.py) a real pattern or just noise?
   -> bootstrap confidence interval on the correlation at a few
      horizons, so we can see if the flip is statistically meaningful
      or within noise.
"""

import pandas as pd
import numpy as np

FEATURES_PATH = "data/features.csv"

CANDIDATE_FEATURES = [
    "imbalance_l1",
    "imbalance_l5",
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
    "recent_signed_volume",
    "rolling_volatility",
]

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(FEATURES_PATH)
reg = df[df["event_type"] == "book"].copy()
print("Book rows:", len(reg))

# ==================================================
# PART 1 - FEATURE x FEATURE CORRELATION MATRIX
# ==================================================

feat_df = reg[CANDIDATE_FEATURES].dropna()
print(f"\nRows with all features present: {len(feat_df)}")

corr_matrix = feat_df.corr()

print("\n=== Feature-to-feature correlation matrix ===")
print(corr_matrix.round(3).to_string())

# -------------------------
# VIF
# -------------------------

from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

X = sm.add_constant(feat_df)
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]

print("\n=== VIF (Variance Inflation Factor) ===")
print(vif_data.to_string(index=False))
print("""
Rule of thumb:
  VIF < 5   -> fine
  VIF 5-10  -> moderate concern
  VIF > 10  -> high multicollinearity, consider dropping one of the
               correlated pair
""")

# ==================================================
# PART 2 - IS THE TRADE_IMBALANCE SIGN FLIP REAL?
#
# Bootstrap: resample rows with replacement many times,
# recompute correlation(trade_imbalance, target_ret_Hs) each time,
# and see how much it varies. If the confidence interval at h=39s
# does not include 0, the negative correlation is likely real
# (not just noise from a few outliers).
# ==================================================

HORIZONS_TO_CHECK = [1, 5, 9, 15, 25, 39]
N_BOOTSTRAP = 1000

print("\n=== Bootstrap CI for correlation(trade_imbalance, target_ret_Hs) ===")
print(f"{'horizon':>8} {'point_corr':>12} {'ci_low':>10} {'ci_high':>10} {'sign_consistent':>16}")

rng = np.random.default_rng(42)

for h in HORIZONS_TO_CHECK:
    target_col = f"target_ret_{h}s"
    sub = reg.dropna(subset=["trade_imbalance", target_col])

    point_corr = sub["trade_imbalance"].corr(sub[target_col])

    n = len(sub)
    boot_corrs = np.empty(N_BOOTSTRAP)
    x = sub["trade_imbalance"].values
    y = sub[target_col].values

    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        boot_corrs[i] = np.corrcoef(x[idx], y[idx])[0, 1]

    ci_low, ci_high = np.percentile(boot_corrs, [2.5, 97.5])
    sign_consistent = (ci_low > 0) or (ci_high < 0)  # CI doesn't cross zero

    print(f"{h:>7}s {point_corr:>12.4f} {ci_low:>10.4f} {ci_high:>10.4f} {str(sign_consistent):>16}")

print("""
How to read this:
  - 'sign_consistent' = True means the 95% confidence interval does
    NOT cross zero -> the correlation (positive or negative) is
    likely a real effect, not noise.
  - 'sign_consistent' = False means zero is inside the interval ->
    we cannot rule out that the true correlation is zero. The sign
    flip you saw could just be sampling noise.
""")

# ==================================================
# PART 3 - PRACTICAL FEATURE SHORTLIST
#
# Given the multicollinearity in Part 1, recommend a non-redundant
# subset: from the imbalance_l1/imbalance_l5/weighted_mid_dev group,
# keep the one with highest |correlation| to target_ret_1s.
# ==================================================

print("\n=== Suggested non-redundant feature set ===")

imbalance_group = ["imbalance_l1", "imbalance_l5", "weighted_mid_dev"]
target_1s = "target_ret_1s"

group_corrs = {}
for f in imbalance_group:
    sub = reg.dropna(subset=[f, target_1s])
    group_corrs[f] = sub[f].corr(sub[target_1s])

best_in_group = max(group_corrs, key=lambda k: abs(group_corrs[k]))
print(f"From {imbalance_group}:")
for f, c in group_corrs.items():
    marker = " <- keep" if f == best_in_group else ""
    print(f"  {f:20s} corr_with_target_1s = {c:+.4f}{marker}")

shortlist = [best_in_group, "ofi", "trade_imbalance", "recent_signed_volume", "rolling_volatility"]
print(f"\nShortlist for regression: {shortlist}")

# quick VIF check on the shortlist
shortlist_df = reg[shortlist].dropna()
X2 = sm.add_constant(shortlist_df)
vif2 = pd.DataFrame()
vif2["feature"] = X2.columns
vif2["VIF"] = [variance_inflation_factor(X2.values, i) for i in range(X2.shape[1])]
print("\nVIF on shortlist:")
print(vif2.to_string(index=False))