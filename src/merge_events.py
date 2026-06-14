import pandas as pd

# -------------------------
# PATHS
# -------------------------

BOOK_PATH = "data/raw/books/book_20260605_060556.csv"
TRADE_PATH = "data/raw/trades/trades_20260605_060556.csv"

OUTPUT_PATH = "data/events.csv"

# -------------------------
# LOAD
# -------------------------

books = pd.read_csv(BOOK_PATH)
trades = pd.read_csv(TRADE_PATH)

print("Books loaded:", len(books))
print("Trades loaded:", len(trades))

# -------------------------
# EVENT TYPE
# -------------------------

books["event_type"] = "book"
trades["event_type"] = "trade"

# -------------------------
# CONCAT
# -------------------------

events = pd.concat(
    [books, trades],
    ignore_index=True,
    sort=False
)

# -------------------------
# SORT
# -------------------------

events = events.sort_values(
    "exchange_ts"
).reset_index(drop=True)

# -------------------------
# SAVE
# -------------------------

events.to_csv(OUTPUT_PATH, index=False)

print("Saved:", OUTPUT_PATH)

# -------------------------
# CHECK
# -------------------------

print(events[[
    "exchange_ts",
    "event_type"
]].head(20))