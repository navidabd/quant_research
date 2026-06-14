"""
train_test_cv.py
==================
Chapter 13 practice: Overfitting, train/test splits, cross-validation,
and model selection.

Key idea: R-squared on the SAME data you fit on is always optimistic.
The real question is: does the model still work on data it hasn't
seen? That's the only honest test of whether a "pattern" is real.

IMPORTANT - this is TIME SERIES data:
  - We do NOT use random train/test splits or random K-fold CV.
    Random splits would let the model "peek" at data from a few
    rows away from a training point (overlapping windows, market
    regime continuity) - this leaks information and overstates
    performance.
  - Instead we use CHRONOLOGICAL splits: train on an earlier block
    of time, test on a later block. This mimics how the model would
    actually be used (trained on past data, applied to future data).

This script:
  SECTION 1 - Simple chronological train/test split (80/20)
              Compare in-sample vs out-of-sample R-squared
  SECTION 2 - Walk-forward (blocked) cross-validation
              Multiple train/test splits across time, averaged
  SECTION 3 - Model comparison: full 5-feature shortlist vs
              dropping recent_signed_volume (flagged as weak in
              leverage_outliers.py)
  SECTION 4 - Repeat for both 1s and 15s horizons
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm

FEATURES_PATH = "data/features.csv"

FULL_SHORTLIST = [
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
    "recent_signed_volume",
    "rolling_volatility",
]

REDUCED_SHORTLIST = [
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
    "rolling_volatility",
]

HORIZONS = [1, 15]

N_CV_FOLDS = 5

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(FEATURES_PATH)
reg = df[df["event_type"] == "book"].copy()
reg = reg.sort_values("exchange_ts").reset_index(drop=True)
print("Book rows:", len(reg))


def standardize(train_X, test_X):
    """Standardize using TRAIN statistics only (no leakage from test)."""
    mean = train_X.mean()
    std = train_X.std()
    return (train_X - mean) / std, (test_X - mean) / std


def fit_and_score(train, test, features, target_col):
    """Fit OLS on train, return in-sample and out-of-sample R-squared."""
    train_sub = train.dropna(subset=features + [target_col])
    test_sub = test.dropna(subset=features + [target_col])

    if len(train_sub) < 50 or len(test_sub) < 50:
        return np.nan, np.nan, len(train_sub), len(test_sub)

    X_train_raw = train_sub[features]
    X_test_raw = test_sub[features]
    X_train, X_test = standardize(X_train_raw, X_test_raw)

    y_train = train_sub[target_col]
    y_test = test_sub[target_col]

    model = sm.OLS(y_train, sm.add_constant(X_train)).fit()

    # in-sample R^2
    r2_in = model.rsquared

    # out-of-sample R^2: 1 - SS_res / SS_tot
    # using TEST data's own mean for SS_tot (standard OOS R^2 definition)
    X_test_const = sm.add_constant(X_test, has_constant="add")
    # ensure same columns/order as training
    X_test_const = X_test_const[sm.add_constant(X_train).columns]

    y_pred = model.predict(X_test_const)
    ss_res = ((y_test - y_pred) ** 2).sum()
    ss_tot = ((y_test - y_test.mean()) ** 2).sum()
    r2_out = 1 - ss_res / ss_tot

    return r2_in, r2_out, len(train_sub), len(test_sub)


# ==================================================
# SECTION 1 - SIMPLE 80/20 CHRONOLOGICAL SPLIT
# ==================================================

print(f"\n{'='*60}")
print("SECTION 1: Simple chronological 80/20 split")
print(f"{'='*60}")

split_point = int(len(reg) * 0.8)
train_simple = reg.iloc[:split_point]
test_simple = reg.iloc[split_point:]

print(f"Train: rows 0 to {split_point} ({train_simple['exchange_time'].min()} to {train_simple['exchange_time'].max()})")
print(f"Test:  rows {split_point} to {len(reg)} ({test_simple['exchange_time'].min()} to {test_simple['exchange_time'].max()})")

for h in HORIZONS:
    target_col = f"target_ret_{h}s"
    r2_in, r2_out, n_train, n_test = fit_and_score(train_simple, test_simple, FULL_SHORTLIST, target_col)
    print(f"\n  Horizon {h}s (n_train={n_train}, n_test={n_test}):")
    print(f"    In-sample  R-squared: {r2_in:.4f}")
    print(f"    Out-sample R-squared: {r2_out:.4f}")
    print(f"    Gap (overfitting indicator): {r2_in - r2_out:.4f}")


# ==================================================
# SECTION 2 - WALK-FORWARD (BLOCKED) CROSS-VALIDATION
#
# Split the data into N_CV_FOLDS+1 chronological blocks.
# For fold k: train on blocks [0..k], test on block [k+1].
# This is "expanding window" CV - more realistic for time
# series than shuffled K-fold.
# ==================================================

print(f"\n{'='*60}")
print(f"SECTION 2: Walk-forward CV ({N_CV_FOLDS} folds)")
print(f"{'='*60}")

n = len(reg)
block_size = n // (N_CV_FOLDS + 1)

for h in HORIZONS:
    target_col = f"target_ret_{h}s"
    print(f"\n--- Horizon {h}s ---")
    print(f"{'fold':>4} {'train_end':>10} {'test_end':>10} {'r2_in':>10} {'r2_out':>10}")

    r2_outs = []
    for k in range(1, N_CV_FOLDS + 1):
        train_end = k * block_size
        test_end = min((k + 1) * block_size, n)

        train_fold = reg.iloc[:train_end]
        test_fold = reg.iloc[train_end:test_end]

        r2_in, r2_out, n_train, n_test = fit_and_score(train_fold, test_fold, FULL_SHORTLIST, target_col)
        r2_outs.append(r2_out)
        print(f"{k:>4} {train_end:>10} {test_end:>10} {r2_in:>10.4f} {r2_out:>10.4f}")

    valid_r2 = [r for r in r2_outs if not np.isnan(r)]
    print(f"\n  Mean out-of-sample R-squared across folds: {np.mean(valid_r2):.4f}")
    print(f"  Std  out-of-sample R-squared across folds: {np.std(valid_r2):.4f}")
    print(f"  Folds with negative R-squared (worse than predicting the mean): {sum(r < 0 for r in valid_r2)} / {len(valid_r2)}")


# ==================================================
# SECTION 3 - MODEL COMPARISON: FULL vs REDUCED FEATURE SET
#
# leverage_outliers.py flagged recent_signed_volume as the least
# robust feature (coefficient changed -40% after removing 20
# influential points). Does dropping it help, hurt, or not
# matter out-of-sample?
# ==================================================

print(f"\n{'='*60}")
print("SECTION 3: Full shortlist vs dropping recent_signed_volume")
print(f"{'='*60}")

for h in HORIZONS:
    target_col = f"target_ret_{h}s"
    print(f"\n--- Horizon {h}s ---")

    r2_in_full, r2_out_full, _, _ = fit_and_score(train_simple, test_simple, FULL_SHORTLIST, target_col)
    r2_in_red, r2_out_red, _, _ = fit_and_score(train_simple, test_simple, REDUCED_SHORTLIST, target_col)

    print(f"  Full (5 features):    in={r2_in_full:.4f}  out={r2_out_full:.4f}")
    print(f"  Reduced (4 features): in={r2_in_red:.4f}  out={r2_out_red:.4f}")
    print(f"  Out-of-sample difference (full - reduced): {r2_out_full - r2_out_red:+.5f}")

print("""
How to read this:
  - If the reduced model's out-of-sample R-squared is close to (or
    better than) the full model's, recent_signed_volume isn't
    adding real predictive value out-of-sample - it may have been
    fitting noise specific to the training period.
  - If the full model is clearly better out-of-sample, keep it -
    the in-sample instability we saw in leverage_outliers.py
    doesn't necessarily mean the feature is useless.
""")

print("\nDone.")