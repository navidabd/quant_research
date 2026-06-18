"""
ridge_lasso.py
===============
Chapter 14+ practice: Ridge and Lasso regularization.

Both methods add a penalty for large coefficients to plain OLS,
which helps prevent overfitting:
  - Ridge (L2 penalty): shrinks all coefficients smoothly toward
    zero, but never exactly to zero. Good when you believe all
    your features are at least somewhat useful.
  - Lasso (L1 penalty): can shrink coefficients all the way to
    EXACTLY zero - effectively doing automatic feature selection.
    Good for finding out which features are truly load-bearing.

Model: weighted_mid_dev, ofi, trade_imbalance
(rolling_volatility and recent_signed_volume excluded - see
nonlinearity_check.py and train_test_cv.py findings)

Horizons: 1s, 3s, 5s (per your latency-aware preference - 1-2s
range is where this model is most realistically tradeable)

We use walk-forward CV (same method as train_test_cv.py /
horizon_cv_scan.py) to pick the penalty strength (alpha) honestly,
then compare Ridge vs Lasso vs plain OLS out-of-sample.
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.linear_model import Ridge, Lasso, LinearRegression
import matplotlib.pyplot as plt

FEATURES_PATH = "data/features.csv"

FEATURES = [
    "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
]

HORIZONS = [1, 3, 5]
N_CV_FOLDS = 5

# candidate penalty strengths to scan (log-spaced)
# y is now standardized (std=1) before fitting, so alpha values
# in the same rough range as before (0.0001 to 100) are appropriate -
# the earlier "all zeros" bug was caused by NOT standardizing y,
# making the loss tiny relative to even small alphas.
ALPHAS = np.logspace(-5, 1, 30)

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


def standardize_y(train_y, test_y):
    mean = train_y.mean()
    std = train_y.std()
    return (train_y - mean) / std, (test_y - mean) / std, mean, std


def oos_r2(y_test, y_pred):
    ss_res = ((y_test - y_pred) ** 2).sum()
    ss_tot = ((y_test - y_test.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


def walk_forward_cv(reg_df, target_col, features, model_fn, **model_kwargs):
    """Generic walk-forward CV. model_fn(alpha=..., **kwargs) must
    return a fresh sklearn-style estimator with .fit() and .predict()."""
    n = len(reg_df)
    block_size = n // (N_CV_FOLDS + 1)

    fold_r2 = []
    for k in range(1, N_CV_FOLDS + 1):
        train_end = k * block_size
        test_end = min((k + 1) * block_size, n)

        train = reg_df.iloc[:train_end]
        test = reg_df.iloc[train_end:test_end]

        train_sub = train.dropna(subset=features + [target_col])
        test_sub = test.dropna(subset=features + [target_col])

        if len(train_sub) < 50 or len(test_sub) < 50:
            continue

        X_train_raw, X_test_raw = train_sub[features], test_sub[features]
        X_train, X_test = standardize(X_train_raw, X_test_raw)
        y_train_raw, y_test_raw = train_sub[target_col], test_sub[target_col]
        y_train, y_test_std, y_mean, y_std = standardize_y(y_train_raw, y_test_raw)
        # scale test y using TRAIN mean/std (no leakage), for r2 on
        # the standardized scale (r2 is scale-invariant so this is
        # equivalent to computing it on the raw scale, but the
        # standardized y is what the penalized model was fit on)
        y_test = (y_test_raw - y_mean) / y_std

        model = model_fn(**model_kwargs)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        fold_r2.append(oos_r2(y_test, y_pred))

    return np.mean(fold_r2), np.std(fold_r2)


# ==================================================
# SECTION 1 - ALPHA SCAN (pick penalty strength honestly via CV)
# ==================================================

print(f"\n{'='*70}")
print("SECTION 1: Alpha scan (out-of-sample R^2 vs penalty strength)")
print(f"{'='*70}")

scan_results = {h: {"ridge": [], "lasso": []} for h in HORIZONS}

for h in HORIZONS:
    target_col = f"target_ret_{h}s"
    print(f"\n--- Horizon {h}s ---")
    print(f"{'alpha':>12} {'ridge_r2':>12} {'lasso_r2':>12}")

    for alpha in ALPHAS:
        ridge_mean, _ = walk_forward_cv(reg, target_col, FEATURES, Ridge, alpha=alpha)
        lasso_mean, _ = walk_forward_cv(reg, target_col, FEATURES, Lasso, alpha=alpha, max_iter=5000)

        scan_results[h]["ridge"].append(ridge_mean)
        scan_results[h]["lasso"].append(lasso_mean)

        print(f"{alpha:>12.5f} {ridge_mean:>12.4f} {lasso_mean:>12.4f}")


# ==================================================
# SECTION 2 - BEST ALPHA PER HORIZON + COMPARISON TO PLAIN OLS
# ==================================================

print(f"\n{'='*70}")
print("SECTION 2: Best alpha vs plain OLS (out-of-sample R^2)")
print(f"{'='*70}")
print(f"{'horizon':>8} {'ols_r2':>10} {'ridge_best_r2':>14} {'ridge_alpha':>12} "
      f"{'lasso_best_r2':>14} {'lasso_alpha':>12}")

summary_rows = []

for h in HORIZONS:
    target_col = f"target_ret_{h}s"

    ols_mean, _ = walk_forward_cv(reg, target_col, FEATURES, LinearRegression)

    ridge_r2s = scan_results[h]["ridge"]
    lasso_r2s = scan_results[h]["lasso"]

    best_ridge_idx = int(np.argmax(ridge_r2s))
    best_lasso_idx = int(np.argmax(lasso_r2s))

    best_ridge_alpha = ALPHAS[best_ridge_idx]
    best_lasso_alpha = ALPHAS[best_lasso_idx]

    print(f"{h:>7}s {ols_mean:>10.4f} {ridge_r2s[best_ridge_idx]:>14.4f} "
          f"{best_ridge_alpha:>12.5f} {lasso_r2s[best_lasso_idx]:>14.4f} {best_lasso_alpha:>12.5f}")

    summary_rows.append({
        "horizon": h, "ols_r2": ols_mean,
        "ridge_r2": ridge_r2s[best_ridge_idx], "ridge_alpha": best_ridge_alpha,
        "lasso_r2": lasso_r2s[best_lasso_idx], "lasso_alpha": best_lasso_alpha,
    })

summary_df = pd.DataFrame(summary_rows)


# ==================================================
# SECTION 3 - COEFFICIENTS AT BEST ALPHA (which features survive?)
# ==================================================

print(f"\n{'='*70}")
print("SECTION 3: Coefficients at best alpha (fit on full standardized data)")
print(f"{'='*70}")

for h in HORIZONS:
    target_col = f"target_ret_{h}s"
    sub = reg.dropna(subset=FEATURES + [target_col])

    X_raw = sub[FEATURES]
    X_std = (X_raw - X_raw.mean()) / X_raw.std()
    y_raw = sub[target_col]
    y_std = (y_raw - y_raw.mean()) / y_raw.std()

    row = summary_df[summary_df["horizon"] == h].iloc[0]

    ols_model = sm.OLS(y_raw, sm.add_constant(X_std)).fit()
    ridge_model = Ridge(alpha=row["ridge_alpha"]).fit(X_std, y_std)
    lasso_model = Lasso(alpha=row["lasso_alpha"], max_iter=5000).fit(X_std, y_std)

    print(f"\n--- Horizon {h}s ---")
    print("(Ridge/Lasso coefficients are on the standardized-y scale;")
    print(" OLS coefficient is on the raw-y scale - compare RELATIVE")
    print(" magnitudes within each column, not directly across columns)")
    coef_table = pd.DataFrame({
        "OLS": ols_model.params.drop("const"),
        "Ridge": ridge_model.coef_,
        "Lasso": lasso_model.coef_,
    }, index=FEATURES)
    print(coef_table.round(6).to_string())


# ==================================================
# SECTION 4 - PLOT
# ==================================================

fig, axes = plt.subplots(1, len(HORIZONS), figsize=(5 * len(HORIZONS), 4), sharey=True)

for i, h in enumerate(HORIZONS):
    ax = axes[i] if len(HORIZONS) > 1 else axes
    ax.plot(ALPHAS, scan_results[h]["ridge"], marker="o", label="Ridge")
    ax.plot(ALPHAS, scan_results[h]["lasso"], marker="s", label="Lasso")
    ax.axhline(summary_df[summary_df["horizon"] == h]["ols_r2"].values[0],
               color="gray", linestyle="--", label="Plain OLS")
    ax.set_xscale("log")
    ax.set_xlabel("alpha (penalty strength)")
    ax.set_title(f"{h}s horizon")
    if i == 0:
        ax.set_ylabel("Out-of-sample R-squared")
        ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("ridge_lasso.png", dpi=120)
plt.close()
print("\nSaved ridge_lasso.png")

print("""
How to read all of this:
  - If ridge_r2 / lasso_r2 are barely better than ols_r2, your
    plain OLS wasn't overfitting much - makes sense, you only have
    3 features and ~16-20k training rows, a low-dimensional,
    well-powered setting where regularization has less to fix.
  - If Lasso sets a coefficient to EXACTLY 0.000000 at the best
    alpha, that feature was not pulling its weight even by Lasso's
    more lenient standard - but recall ofi and trade_imbalance both
    passed CV/leverage checks already, so don't be surprised if all
    3 survive.
  - Watch how alpha behaves as horizon increases: weaker signals
    (longer horizons) typically need LESS penalty to do well (less
    to overfit when there's less true signal to begin with) - or
    sometimes the opposite, depending on noise structure. Worth
    just observing rather than assuming.
""")

print("Done.")