"""
horizon_scan.py
================
First analysis step: for each candidate feature, measure how strongly
it correlates with the forward return target across different time
horizons (1s, 3s, 5s, ..., 39s).

Goal: find out
  - does signal decay with horizon (fastest = best)?
  - does signal peak somewhere in the middle (a "sweet spot")?
  - is there no signal at all (flat near zero)?

Output: a table + plot of correlation vs horizon, per feature.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

FEATURES_PATH = "data/features.csv"

# Horizons must match what features.py generated
HORIZONS_SEC = list(range(1, 41, 2))  # 1,3,5,...,39

# Candidate features to test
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

# Only book rows have meaningful, non-redundant midprice changes
reg = df[df["event_type"] == "book"].copy()
print("Book rows available:", len(reg))

# -------------------------
# CORRELATION SCAN
# -------------------------

results = {feat: [] for feat in CANDIDATE_FEATURES}
n_valid = []

for h in HORIZONS_SEC:
    target_col = f"target_ret_{h}s"

    for feat in CANDIDATE_FEATURES:
        sub = reg.dropna(subset=[feat, target_col])
        if len(sub) > 10:
            corr = sub[feat].corr(sub[target_col])
        else:
            corr = np.nan
        results[feat].append(corr)

    n_valid.append(reg[target_col].notna().sum())

scan_df = pd.DataFrame(results, index=HORIZONS_SEC)
scan_df.index.name = "horizon_sec"

print("\n=== Correlation vs horizon ===")
print(scan_df.round(4).to_string())

print("\n=== Valid target rows per horizon ===")
for h, n in zip(HORIZONS_SEC, n_valid):
    print(f"  {h:3d}s : {n}")

# -------------------------
# FIND BEST HORIZON PER FEATURE
# (by absolute correlation)
# -------------------------

print("\n=== Best horizon per feature (by |correlation|) ===")
for feat in CANDIDATE_FEATURES:
    series = scan_df[feat]
    best_h = series.abs().idxmax()
    best_corr = series.loc[best_h]
    print(f"  {feat:25s} best at {best_h:2d}s  corr = {best_corr:+.4f}")

# -------------------------
# PLOT
# -------------------------

plt.figure(figsize=(9, 6))
for feat in CANDIDATE_FEATURES:
    plt.plot(scan_df.index, scan_df[feat], marker="o", label=feat)

plt.axhline(0, color="gray", lw=0.8)
plt.xlabel("Horizon (seconds)")
plt.ylabel("Correlation with forward return")
plt.title("Feature correlation vs prediction horizon")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("horizon_scan.png", dpi=120)
plt.close()
print("\nSaved horizon_scan.png")

# -------------------------
# HOW TO READ THIS
# -------------------------
print("""
How to read the results:
-------------------------
- A correlation that is LARGEST at small horizons (1-5s) and decays
  toward zero as horizon grows -> the feature has short-lived
  predictive power. Good for very short-term models, decays fast.

- A correlation that PEAKS somewhere in the middle (e.g. 15-25s) ->
  there's a "sweet spot" horizon for that feature. This is the most
  interesting case - it tells you the natural timescale over which
  this signal plays out.

- A correlation that is small and flat/noisy across all horizons ->
  little to no linear signal from this feature alone. Doesn't mean
  it's useless (could interact with other features non-linearly),
  but on its own it's weak.

- Watch the sign too: does it flip from positive to negative at some
  horizon? That could indicate mean-reversion kicking in after an
  initial move.

Next step: pick the 2-3 features with the strongest |correlation| at
their best horizon, and use THAT horizon's target as y in your first
multiple regression model (regression_practice.py).
""")