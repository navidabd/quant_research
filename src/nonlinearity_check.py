"""
nonlinearity_check.py
=======================
Chapter 12 practice: Model misspecification - is the relationship
between our features and the target actually LINEAR, or is OLS
missing curvature?

Method (revives the bucket idea from the old analyze_signal.py,
adapted to our current schema):
  1. Split each feature into 10 deciles (equal-count bins, via
     pd.qcut)
  2. Compute the MEAN target return within each decile
  3. Plot decile vs mean target return

If the true relationship is linear, this plot should look like a
roughly straight line - deciles should increase by similar steps
across the whole range.

If it's NOT linear, you'll see one of these patterns instead:
  - Flat in the middle, only moving at the extremes (saturating/
    threshold effect - e.g. imbalance only matters when it's
    "extreme enough")
  - Curved/accelerating (quadratic-like effect)
  - U-shaped or inverted-U (something OLS can't capture as a
    straight line at all - this would show up as a low R-squared
    even if the bucket means show a clear pattern)

We test this for the two clearest features: weighted_mid_dev
(strong, monotonic decay across horizons) and trade_imbalance
(the one that flips sign with horizon).
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt

FEATURES_PATH = "data/features.csv"

FEATURES_TO_CHECK = ["weighted_mid_dev", "trade_imbalance", "ofi", "rolling_volatility"]
HORIZONS_TO_CHECK = [1, 5]
N_BUCKETS = 10

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(FEATURES_PATH)
reg = df[df["event_type"] == "book"].copy()
print("Book rows:", len(reg))


# ==================================================
# SECTION 1 - DECILE BUCKET ANALYSIS
# ==================================================

print(f"\n{'='*70}")
print("SECTION 1: Decile bucket means (mean target return per bucket)")
print(f"{'='*70}")

bucket_results = {}  # (feature, horizon) -> DataFrame of bucket means

for feat in FEATURES_TO_CHECK:
    for h in HORIZONS_TO_CHECK:
        target_col = f"target_ret_{h}s"
        sub = reg.dropna(subset=[feat, target_col]).copy()

        # qcut needs unique bin edges; duplicates='drop' handles features
        # with many repeated values (e.g. trade_imbalance often hits
        # exactly -1 or 1)
        sub["bucket"] = pd.qcut(sub[feat], N_BUCKETS, labels=False, duplicates="drop")

        bucket_stats = sub.groupby("bucket").agg(
            feature_mean=(feat, "mean"),
            target_mean=(target_col, "mean"),
            n=(target_col, "count"),
        )

        bucket_results[(feat, h)] = bucket_stats

        print(f"\n--- {feat} vs target_ret_{h}s ---")
        print(bucket_stats.round(6).to_string())


# ==================================================
# SECTION 2 - MONOTONICITY CHECK
#
# A purely linear relationship implies the bucket means should
# be monotonically increasing (or decreasing) - no reversals.
# Count how many times consecutive buckets go the "wrong" direction.
# ==================================================

print(f"\n{'='*70}")
print("SECTION 2: Monotonicity check")
print(f"{'='*70}")

for (feat, h), stats in bucket_results.items():
    target_means = stats["target_mean"].values
    diffs = np.diff(target_means)

    # overall direction: does the feature mostly increase or decrease the target?
    overall_sign = np.sign(target_means[-1] - target_means[0])

    # count reversals: steps that go against the overall direction
    reversals = np.sum(np.sign(diffs) != overall_sign) if overall_sign != 0 else np.nan

    print(f"{feat:20s} h={h:2d}s : {len(diffs)} steps, {reversals} reversals "
          f"(0 = perfectly monotonic)")


# ==================================================
# SECTION 3 - LINEAR FIT vs BUCKET MEANS (visual comparison)
#
# Overlay: (a) the actual OLS fitted line, (b) the decile means.
# If they track closely, OLS is a good description. If the decile
# means curve away from the straight line, that's your nonlinearity.
# ==================================================

print(f"\n{'='*70}")
print("SECTION 3: Plotting linear fit vs bucket means")
print(f"{'='*70}")

fig, axes = plt.subplots(len(FEATURES_TO_CHECK), len(HORIZONS_TO_CHECK),
                          figsize=(6 * len(HORIZONS_TO_CHECK), 4 * len(FEATURES_TO_CHECK)))

for i, feat in enumerate(FEATURES_TO_CHECK):
    for j, h in enumerate(HORIZONS_TO_CHECK):
        ax = axes[i, j] if len(FEATURES_TO_CHECK) > 1 else axes[j]

        target_col = f"target_ret_{h}s"
        sub = reg.dropna(subset=[feat, target_col])

        # simple OLS fit (raw scale, just for this single feature)
        X = sm.add_constant(sub[feat])
        model = sm.OLS(sub[target_col], X).fit()

        x_range = np.linspace(sub[feat].min(), sub[feat].max(), 100)
        y_fit = model.params["const"] + model.params[feat] * x_range

        stats = bucket_results[(feat, h)]

        ax.plot(x_range, y_fit, color="red", lw=1.5, label="OLS linear fit")
        ax.scatter(stats["feature_mean"], stats["target_mean"],
                   color="black", s=40, zorder=5, label="decile means")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(f"{feat} vs target_ret_{h}s (R2={model.rsquared:.3f})")
        ax.set_xlabel(feat)
        ax.set_ylabel("mean target return")
        if i == 0 and j == 0:
            ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("nonlinearity_check.png", dpi=120)
plt.close()
print("Saved nonlinearity_check.png")


# ==================================================
# SECTION 4 - QUADRATIC TERM TEST
#
# Formal test: add x^2 to the regression. If its coefficient is
# statistically significant, there's curvature OLS (linear-only)
# is missing.
# ==================================================

print(f"\n{'='*70}")
print("SECTION 4: Quadratic term significance test")
print(f"{'='*70}")
print(f"{'feature':20s} {'horizon':>8} {'linear_R2':>10} {'quad_R2':>10} {'x2_coef':>12} {'x2_pval':>10}")

for feat in FEATURES_TO_CHECK:
    for h in HORIZONS_TO_CHECK:
        target_col = f"target_ret_{h}s"
        sub = reg.dropna(subset=[feat, target_col]).copy()

        x = sub[feat]
        x_centered = x - x.mean()  # center to reduce collinearity between x and x^2
        x2 = x_centered ** 2

        X_linear = sm.add_constant(x_centered)
        X_quad = sm.add_constant(pd.DataFrame({feat: x_centered, f"{feat}_sq": x2}))

        model_linear = sm.OLS(sub[target_col], X_linear).fit()
        model_quad = sm.OLS(sub[target_col], X_quad).fit()

        x2_coef = model_quad.params[f"{feat}_sq"]
        x2_pval = model_quad.pvalues[f"{feat}_sq"]

        print(f"{feat:20s} {h:>7}s {model_linear.rsquared:>10.4f} "
              f"{model_quad.rsquared:>10.4f} {x2_coef:>12.6f} {x2_pval:>10.4f}")

print("""
How to read this:
  - x2_pval < 0.05: the squared term is statistically significant -
    there IS real curvature in this relationship that a purely
    linear model misses. Look at whether quad_R2 is meaningfully
    higher than linear_R2 to judge if it matters practically.
  - x2_pval >= 0.05: no evidence of curvature - a linear model is
    an adequate description for this feature/horizon. Good news,
    means OLS isn't missing anything important here.
""")

print("\nDone.")