import pandas as pd

PATH = "data/features.csv"

df = pd.read_csv(PATH)

# --------------------------------
# CORRELATIONS
# --------------------------------

print("\nCORRELATIONS WITH FUTURE RETURN:\n")

cols = [
    "imbalance_l1",
    "imbalance_l5",
    "spread",
    "microprice"
]

for c in cols:

    corr = df[c].corr(df["future_return"])

    print(f"{c}: {corr:.6f}")

# --------------------------------
# CONDITIONAL RETURNS
# --------------------------------

print("\nIMBALANCE BUCKET ANALYSIS:\n")

df["bucket"] = pd.qcut(
    df["imbalance_l1"],
    10,
    labels=False
)

grouped = df.groupby("bucket")["future_return"].mean()

print(grouped)

# --------------------------------
# TARGET DISTRIBUTION
# --------------------------------

print("\nTARGET DISTRIBUTION:\n")

print(df["target"].value_counts(normalize=True))