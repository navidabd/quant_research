import asyncio
import json
import websockets
import pandas as pd
import time
import os
from datetime import datetime

WS_URL = "wss://api.hyperliquid.xyz/ws"

COIN = "BTC"

RUN_SECONDS = 10800          # 3 hours
SAVE_INTERVAL = 5            # save every 5 sec
PING_INTERVAL = 30           # heartbeat

BOOK_BUFFER = []
TRADE_BUFFER = []

os.makedirs("data/raw/books", exist_ok=True)
os.makedirs("data/raw/trades", exist_ok=True)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

BOOK_PATH = f"data/raw/books/book_{timestamp}.csv"
TRADE_PATH = f"data/raw/trades/trades_{timestamp}.csv"


# -----------------------------------
# SAVE FUNCTIONS
# -----------------------------------

def save_books():

    global BOOK_BUFFER

    if len(BOOK_BUFFER) == 0:
        return

    df = pd.DataFrame(BOOK_BUFFER)

    file_exists = os.path.exists(BOOK_PATH)

    df.to_csv(
        BOOK_PATH,
        mode="a",
        header=not file_exists,
        index=False
    )

    print(f"Saved {len(df)} book rows")

    BOOK_BUFFER.clear()


def save_trades():

    global TRADE_BUFFER

    if len(TRADE_BUFFER) == 0:
        return

    df = pd.DataFrame(TRADE_BUFFER)

    file_exists = os.path.exists(TRADE_PATH)

    df.to_csv(
        TRADE_PATH,
        mode="a",
        header=not file_exists,
        index=False
    )

    print(f"Saved {len(df)} trade rows")

    TRADE_BUFFER.clear()


# -----------------------------------
# PERIODIC SAVE TASK
# -----------------------------------

async def periodic_save():

    while True:

        await asyncio.sleep(SAVE_INTERVAL)

        save_books()
        save_trades()


# -----------------------------------
# HEARTBEAT
# -----------------------------------

async def heartbeat(ws):

    while True:

        await asyncio.sleep(PING_INTERVAL)

        try:
            await ws.send(json.dumps({"method": "ping"}))
        except:
            break


# -----------------------------------
# MAIN COLLECTOR
# -----------------------------------

async def collect():

    global BOOK_BUFFER, TRADE_BUFFER

    start_time = time.time()

    while time.time() - start_time < RUN_SECONDS:

        try:

            async with websockets.connect(
                WS_URL,
                ping_interval=None,
                max_size=None
            ) as ws:

                # subscribe book
                await ws.send(json.dumps({
                    "method": "subscribe",
                    "subscription": {
                        "type": "l2Book",
                        "coin": COIN
                    }
                }))

                # subscribe trades
                await ws.send(json.dumps({
                    "method": "subscribe",
                    "subscription": {
                        "type": "trades",
                        "coin": COIN
                    }
                }))

                print("Connected")

                asyncio.create_task(heartbeat(ws))

                while time.time() - start_time < RUN_SECONDS:

                    msg = await ws.recv()

                    local_ts = int(time.time() * 1000)

                    data = json.loads(msg)

                    channel = data.get("channel")

                    # ------------------------
                    # ORDER BOOK
                    # ------------------------

                    if channel == "l2Book":

                        book = data["data"]

                        bids = book["levels"][0]
                        asks = book["levels"][1]

                        row = {
                            "exchange_ts": book["time"],
                            "local_ts": local_ts
                        }

                        # top 20 bids
                        for i, level in enumerate(bids[:20], start=1):

                            row[f"bid_px_{i}"] = level["px"]
                            row[f"bid_sz_{i}"] = level["sz"]

                        # top 20 asks
                        for i, level in enumerate(asks[:20], start=1):

                            row[f"ask_px_{i}"] = level["px"]
                            row[f"ask_sz_{i}"] = level["sz"]

                        BOOK_BUFFER.append(row)

                    # ------------------------
                    # TRADES
                    # ------------------------

                    elif channel == "trades":

                        trades = data["data"]

                        for trade in trades:

                            row = {
                                "exchange_ts": trade["time"],
                                "local_ts": local_ts,
                                "price": trade["px"],
                                "size": trade["sz"],
                                "side": trade["side"],
                                "trade_id": trade["tid"]
                            }

                            TRADE_BUFFER.append(row)

        except Exception as e:

            print(f"Disconnected: {e}")

            save_books()
            save_trades()

            print("Reconnecting in 5 sec...")

            await asyncio.sleep(5)

    # final save
    save_books()
    save_trades()

    print("Finished collecting")


# -----------------------------------
# RUN
# -----------------------------------

async def main():

    save_task = asyncio.create_task(periodic_save())

    await collect()

    save_task.cancel()


asyncio.run(main())