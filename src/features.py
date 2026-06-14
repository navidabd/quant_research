import pandas as pd
import numpy as np

# -------------------------
# SETTINGS
# -------------------------

EVENTS_PATH    = "data/events.csv"
OUTPUT_PATH    = "data/features.csv"

ROLLING_WINDOW = 50   # rows, for rolling order-flow / volatility features

# Time-based target horizons, in SECONDS.
# For each horizon h, target = midprice at (t+h) - midprice at (t)
# where "midprice at (t+h)" = last known book midprice at or before t+h.
TARGET_HORIZONS_SEC = list(range(1, 41, 2))   # 1,3,5,...,39

# -------------------------
# LOAD
# -------------------------

df = pd.read_csv(EVENTS_PATH)
print("Loaded:", len(df))

print("\nEvent type counts:")
print(df["event_type"].value_counts())

# -------------------------
# TIMESTAMPS
# -------------------------

df["exchange_time"] = pd.to_datetime(df["exchange_ts"], unit="ms")
df["local_time"]    = pd.to_datetime(df["local_ts"],    unit="ms")

# -------------------------
# SORT + DEFRAGMENT
# -------------------------

df = df.sort_values("exchange_ts").reset_index(drop=True).copy()

# -------------------------
# BOOK COLUMNS — forward fill across trade rows
# -------------------------

book_cols = []
for i in range(1, 21):
    book_cols.extend([
        f"bid_px_{i}", f"bid_sz_{i}",
        f"ask_px_{i}", f"ask_sz_{i}"
    ])
book_cols = [c for c in book_cols if c in df.columns]
df[book_cols] = df[book_cols].ffill()

# numeric coercion (Hyperliquid sends strings)
for col in book_cols + ["price", "size"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# -------------------------
# BASIC BOOK FEATURES
# -------------------------

df["best_bid"] = df["bid_px_1"]
df["best_ask"] = df["ask_px_1"]

df["midprice"] = (df["best_bid"] + df["best_ask"]) / 2
df["spread"]   =  df["best_ask"] - df["best_bid"]

df["imbalance_l1"] = (
    (df["bid_sz_1"] - df["ask_sz_1"]) /
    (df["bid_sz_1"] + df["ask_sz_1"])
)

bid_5 = df[[f"bid_sz_{i}" for i in range(1, 6)]].sum(axis=1)
ask_5 = df[[f"ask_sz_{i}" for i in range(1, 6)]].sum(axis=1)
df["imbalance_l5"] = (bid_5 - ask_5) / (bid_5 + ask_5)

df["microprice"] = (
    df["best_ask"] * df["bid_sz_1"] +
    df["best_bid"] * df["ask_sz_1"]
) / (df["bid_sz_1"] + df["ask_sz_1"])

df["weighted_mid_dev"] = df["microprice"] - df["midprice"]

# -------------------------
# OFI — book rows only, assigned by index
# -------------------------

book_idx = df[df["event_type"] == "book"].index
book_view = df.loc[book_idx, ["bid_sz_1", "ask_sz_1"]]

bid_prev = book_view["bid_sz_1"].shift(1)
ask_prev = book_view["ask_sz_1"].shift(1)

ofi_vals = (book_view["bid_sz_1"] - bid_prev) - (book_view["ask_sz_1"] - ask_prev)

df["ofi"] = np.nan
df.loc[book_idx, "ofi"] = ofi_vals.values

# -------------------------
# TRADE SIGN (Hyperliquid: "B"=buy, "A"=sell)
# -------------------------

df["trade_sign"] = 0
df.loc[df["side"].isin(["B", "buy"]),  "trade_sign"] =  1
df.loc[df["side"].isin(["A", "sell"]), "trade_sign"] = -1

df["signed_volume"] = df["trade_sign"] * df["size"].fillna(0)

# -------------------------
# ROLLING TRADE FEATURES (row-based rolling window)
# -------------------------

df["recent_signed_volume"] = df["signed_volume"].rolling(ROLLING_WINDOW).sum()

buy_vol  = np.where(df["trade_sign"] ==  1, df["size"].fillna(0), 0)
sell_vol = np.where(df["trade_sign"] == -1, df["size"].fillna(0), 0)

rolling_buy  = pd.Series(buy_vol,  index=df.index).rolling(ROLLING_WINDOW).sum()
rolling_sell = pd.Series(sell_vol, index=df.index).rolling(ROLLING_WINDOW).sum()

total = rolling_buy + rolling_sell
df["trade_imbalance"] = np.where(total > 0, (rolling_buy - rolling_sell) / total, np.nan)

# -------------------------
# RETURNS & VOLATILITY (row-based)
# -------------------------

df["mid_return"]         = df["midprice"].pct_change()
df["rolling_volatility"] = df["mid_return"].rolling(ROLLING_WINDOW).std()

# ===================================================
# TIME-BASED TARGETS
#
# For each row at time t, and each horizon h (seconds):
#   target_price(t+h) = midprice of the LAST book update
#                        at or before time (t + h*1000) ms.
#   target_return_h   = (target_price(t+h) - midprice(t)) / midprice(t)
#
# This is causal (uses only info available by t+h) and
# directly comparable across horizons since it's wall-clock time.
# ===================================================

# Build a sorted lookup of (timestamp_ms, midprice) from BOOK rows only
book_times = df.loc[book_idx, "exchange_ts"].values
book_mids  = df.loc[book_idx, "midprice"].values

# searchsorted requires sorted times - book rows are already in
# chronological order since df is sorted, but ensure strictly:
order = np.argsort(book_times, kind="stable")
book_times_sorted = book_times[order]
book_mids_sorted  = book_mids[order]

current_times = df["exchange_ts"].values
current_mid   = df["midprice"].values

print(f"\nGenerating {len(TARGET_HORIZONS_SEC)} time-based targets: {TARGET_HORIZONS_SEC} sec")

for h in TARGET_HORIZONS_SEC:
    target_time = current_times + h * 1000  # ms

    # index of the last book_time <= target_time
    # searchsorted side='right' gives insertion point after equal values,
    # so subtract 1 to get the last index that is <= target_time
    idx = np.searchsorted(book_times_sorted, target_time, side="right") - 1

    valid = idx >= 0
    target_price = np.full(len(df), np.nan)
    target_price[valid] = book_mids_sorted[idx[valid]]

    # also require the lookup is not "stale" beyond reason:
    # if the last available book time is far before target_time
    # (i.e. we ran off the end of the data), mark as NaN.
    # "far" = more than 2x the horizon, a simple safety check.
    lookup_time = np.full(len(df), np.nan)
    lookup_time[valid] = book_times_sorted[idx[valid]]
    too_stale = valid & (np.abs(target_time - lookup_time) > 2 * h * 1000)
    target_price[too_stale] = np.nan

    ret_col = f"target_ret_{h}s"
    dir_col = f"target_dir_{h}s"

    df[ret_col] = (target_price - current_mid) / current_mid
    df[dir_col] = np.sign(df[ret_col])

# -------------------------
# CLEAN — drop only rows missing core book features
# -------------------------

core_cols = [
    "midprice", "spread",
    "imbalance_l1", "imbalance_l5",
    "microprice", "weighted_mid_dev",
]

before = len(df)
df = df.dropna(subset=core_cols)
print(f"\nDropped {before - len(df)} rows missing core book features. Remaining: {len(df)}")

# -------------------------
# OUTPUT COLUMNS
# -------------------------

target_ret_cols = [f"target_ret_{h}s" for h in TARGET_HORIZONS_SEC]
target_dir_cols = [f"target_dir_{h}s" for h in TARGET_HORIZONS_SEC]

output_cols = [
    "exchange_ts", "exchange_time",
    "local_ts",    "local_time",
    "event_type",
    "best_bid", "best_ask",
    "bid_sz_1", "ask_sz_1",
    "price", "size", "side",
    # features
    "midprice", "spread",
    "imbalance_l1", "imbalance_l5",
    "microprice", "weighted_mid_dev",
    "ofi",
    "trade_imbalance",
    "rolling_volatility",
    "recent_signed_volume",
] + target_ret_cols + target_dir_cols

df = df[[c for c in output_cols if c in df.columns]]

# -------------------------
# SUMMARY
# -------------------------

print("\n--- Event counts ---")
print(df["event_type"].value_counts())

print("\n--- Target coverage (non-NaN counts) ---")
for h in TARGET_HORIZONS_SEC:
    col = f"target_ret_{h}s"
    n = df[col].notna().sum()
    print(f"  {h:3d}s : {n} / {len(df)} rows have a valid target")

print("\n--- Sample target stats (1s, 11s, 39s) ---")
for h in [1, 11, 39]:
    col = f"target_ret_{h}s"
    print(f"\n{col}:")
    print(df[col].describe())

# -------------------------
# SAVE
# -------------------------

df.to_csv(OUTPUT_PATH, index=False)
print(f"\nSaved: {OUTPUT_PATH}")