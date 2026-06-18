"""
horizon_cv_scan.py
====================
Runs walk-forward cross-validation (same method as train_test_cv.py
Section 2) across every horizon from 1s to 10s, to find where the
model's out-of-sample predictive power is both meaningful AND stable.

Recall from train_test_cv.py:
  - 1s:  mean out-of-sample R^2 = 0.198, std = 0.018  -> strong & stable
  - 15s: mean out-of-sample R^2 = 0.009, std = 0.018, 2/5 folds negative
         -> weak & unstable

Somewhere between 1s and 15s, stability breaks down. This script
finds where, using the REDUCED feature set (recent_signed_volume
dropped, per the Section 3 finding that it adds nothing OOS).
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

FEATURES_PATH = "data/features.csv"

FEATURES = [
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
]
# rolling_volatility excluded - see nonlinearity_check.py findings
# (weak, non-linear/U-shaped relationship; set aside for a future
# volatility-prediction task rather than return prediction)

HORIZONS = list(range(1, 11))  # 1..10 seconds
N_CV_FOLDS = 5

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(FEATURES_PATH)
reg = df[df["event_type"] == "book"].copy()
reg = reg.sort_values("exchange_ts").reset_index(drop=True)
print("Book rows:", len(reg))


def standardize(train_X, test_X):
    mean = train_X.mean()
    std = train_X.std()
    return (train_X - mean) / std, (test_X - mean) / std


def fit_and_score(train, test, features, target_col):
    train_sub = train.dropna(subset=features + [target_col])
    test_sub = test.dropna(subset=features + [target_col])

    if len(train_sub) < 50 or len(test_sub) < 50:
        return np.nan, np.nan

    X_train_raw = train_sub[features]
    X_test_raw = test_sub[features]
    X_train, X_test = standardize(X_train_raw, X_test_raw)

    y_train = train_sub[target_col]
    y_test = test_sub[target_col]

    model = sm.OLS(y_train, sm.add_constant(X_train)).fit()

    r2_in = model.rsquared

    X_test_const = sm.add_constant(X_test, has_constant="add")
    X_test_const = X_test_const[sm.add_constant(X_train).columns]

    y_pred = model.predict(X_test_const)
    ss_res = ((y_test - y_pred) ** 2).sum()
    ss_tot = ((y_test - y_test.mean()) ** 2).sum()
    r2_out = 1 - ss_res / ss_tot

    return r2_in, r2_out


# ==================================================
# WALK-FORWARD CV FOR EACH HORIZON
# ==================================================

n = len(reg)
block_size = n // (N_CV_FOLDS + 1)

results = []

for h in HORIZONS:
    target_col = f"target_ret_{h}s"

    fold_r2_in = []
    fold_r2_out = []

    for k in range(1, N_CV_FOLDS + 1):
        train_end = k * block_size
        test_end = min((k + 1) * block_size, n)

        train_fold = reg.iloc[:train_end]
        test_fold = reg.iloc[train_end:test_end]

        r2_in, r2_out = fit_and_score(train_fold, test_fold, FEATURES, target_col)

        if not np.isnan(r2_in):
            fold_r2_in.append(r2_in)
        if not np.isnan(r2_out):
            fold_r2_out.append(r2_out)

    mean_in = np.mean(fold_r2_in)
    mean_out = np.mean(fold_r2_out)
    std_out = np.std(fold_r2_out)
    n_negative = sum(r < 0 for r in fold_r2_out)

    results.append({
        "horizon_s": h,
        "mean_r2_in": mean_in,
        "mean_r2_out": mean_out,
        "std_r2_out": std_out,
        "folds_negative": n_negative,
    })

results_df = pd.DataFrame(results)

print(f"\n{'='*70}")
print(f"Walk-forward CV results, horizons 1-10s, {N_CV_FOLDS} folds")
print(f"Features: {FEATURES}")
print(f"{'='*70}")
print(results_df.round(4).to_string(index=False))


# ==================================================
# PLOT
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].errorbar(
    results_df["horizon_s"], results_df["mean_r2_out"],
    yerr=results_df["std_r2_out"], marker="o", capsize=4, label="out-of-sample"
)
axes[0].plot(results_df["horizon_s"], results_df["mean_r2_in"], marker="x", linestyle="--", label="in-sample")
axes[0].axhline(0, color="gray", lw=0.8)
axes[0].set_xlabel("Horizon (seconds)")
axes[0].set_ylabel("R-squared")
axes[0].set_title("Mean R-squared vs horizon (error bars = std across folds)")
axes[0].legend()

axes[1].bar(results_df["horizon_s"], results_df["folds_negative"])
axes[1].set_xlabel("Horizon (seconds)")
axes[1].set_ylabel(f"Folds with negative OOS R-squared (out of {N_CV_FOLDS})")
axes[1].set_title("Stability: how often does the model fail?")

plt.tight_layout()
plt.savefig("horizon_cv_scan.png", dpi=120)
plt.close()
print("\nSaved horizon_cv_scan.png")

print("""
How to read this:
  - mean_r2_out: average out-of-sample predictive power at this
    horizon. Higher = more signal.
  - std_r2_out: how much that estimate varies across the 5 folds.
    Lower = more stable/reliable.
  - folds_negative: how many of the 5 folds did WORSE than just
    predicting the average return. 0 is ideal; higher means the
    model sometimes actively hurts you at this horizon.

Look for the LARGEST horizon where mean_r2_out is still clearly
positive AND folds_negative is still 0 (or low). That's your
"sweet spot" - the longest horizon where the signal is both
real and dependable, which matters for the latency/execution
discussion (longer horizon = more time to act on the signal).
""")

print("\nDone.")