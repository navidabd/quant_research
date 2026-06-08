import pandas as pd
import numpy as np

BOOK_PATH = "data/raw/books/book_20260605_060556.csv"

df = pd.read_csv(BOOK_PATH)

print("Loaded:", len(df))

# -------------------------
# BEST BID / ASK
# -------------------------

df["best_bid"] = df["bid_px_1"]
df["best_ask"] = df["ask_px_1"]

# -------------------------
# MIDPRICE
# -------------------------

df["midprice"] = (
    df["best_bid"] + df["best_ask"]
) / 2

# -------------------------
# SPREAD
# -------------------------

df["spread"] = (
    df["best_ask"] - df["best_bid"]
)

# -------------------------
# TOP LEVEL IMBALANCE
# -------------------------

df["imbalance_l1"] = (
    df["bid_sz_1"] - df["ask_sz_1"]
) / (
    df["bid_sz_1"] + df["ask_sz_1"]
)

# -------------------------
# TOP 5 IMBALANCE
# -------------------------

bid_5 = (
    df["bid_sz_1"] +
    df["bid_sz_2"] +
    df["bid_sz_3"] +
    df["bid_sz_4"] +
    df["bid_sz_5"]
)

ask_5 = (
    df["ask_sz_1"] +
    df["ask_sz_2"] +
    df["ask_sz_3"] +
    df["ask_sz_4"] +
    df["ask_sz_5"]
)

df["imbalance_l5"] = (
    bid_5 - ask_5
) / (
    bid_5 + ask_5
)

# -------------------------
# MICROPRICE
# -------------------------

df["microprice"] = (
    df["best_ask"] * df["bid_sz_1"] +
    df["best_bid"] * df["ask_sz_1"]
) / (
    df["bid_sz_1"] + df["ask_sz_1"]
)

# -------------------------
# FUTURE MIDPRICE
# -------------------------

HORIZON = 10

df["future_midprice"] = df["midprice"].shift(-HORIZON)

# -------------------------
# FUTURE RETURN
# -------------------------

df["future_return"] = (
    df["future_midprice"] - df["midprice"]
) / df["midprice"]

# -------------------------
# DIRECTION LABEL
# -------------------------

THRESHOLD = 0.00001

df["target"] = 0

df.loc[df["future_return"] > THRESHOLD, "target"] = 1
df.loc[df["future_return"] < -THRESHOLD, "target"] = -1

# -------------------------
# CLEAN
# -------------------------

df = df.dropna()

print(df[[
    "midprice",
    "spread",
    "imbalance_l1",
    "imbalance_l5",
    "microprice",
    "future_return",
    "target"
]].head())

# -------------------------
# SAVE
# -------------------------

OUTPUT = "data/features.csv"

df.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)