#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
44_collect_orderbook_snapshots.py

Collect Binance Spot order book snapshots for future imbalance research.

Default mode uses REST at a low cadence to avoid adding a heavyweight async
WebSocket dependency.  The output schema is compatible with future WebSocket
collection because it preserves exchange and local timestamps when available.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from cross_market_intraday_utils import ensure_dir, parse_csv, setup_logging


DEFAULT_OB_SYMBOLS = ["BTCUSDC", "ETHUSDC", "XRPUSDC", "ADAUSDC", "SOLUSDC", "BNBUSDC", "DOGEUSDC"]


def compute_snapshot(symbol: str, payload: dict) -> dict:
    bids = [(float(p), float(q)) for p, q in payload.get("bids", [])[:10]]
    asks = [(float(p), float(q)) for p, q in payload.get("asks", [])[:10]]
    if not bids or not asks:
        raise ValueError(f"Empty depth for {symbol}")
    best_bid, bid1 = bids[0]
    best_ask, ask1 = asks[0]
    mid = (best_bid + best_ask) / 2.0

    def vol(levels: list[tuple[float, float]], n: int) -> float:
        return float(sum(q for _, q in levels[:n]))

    def obi(n: int) -> float:
        bv, av = vol(bids, n), vol(asks, n)
        return float((bv - av) / (bv + av)) if (bv + av) > 0 else np.nan

    def microprice(n: int) -> float:
        bv, av = vol(bids, n), vol(asks, n)
        return float((best_ask * bv + best_bid * av) / (bv + av)) if (bv + av) > 0 else np.nan

    mp1 = microprice(1)
    mp5 = microprice(5)
    local_ts = datetime.now(timezone.utc)
    return {
        "symbol": symbol,
        "last_update_id": payload.get("lastUpdateId"),
        "best_bid": best_bid,
        "best_ask": best_ask,
        "mid_price": mid,
        "spread": best_ask - best_bid,
        "spread_bps": (best_ask - best_bid) / mid * 10000.0 if mid > 0 else np.nan,
        "bid_volume_top1": bid1,
        "ask_volume_top1": ask1,
        "bid_volume_top5": vol(bids, 5),
        "ask_volume_top5": vol(asks, 5),
        "bid_volume_top10": vol(bids, 10),
        "ask_volume_top10": vol(asks, 10),
        "obi_top1": obi(1),
        "obi_top5": obi(5),
        "obi_top10": obi(10),
        "microprice_top1": mp1,
        "microprice_top5": mp5,
        "microprice_deviation": (mp5 - mid) / mid if mid > 0 else np.nan,
        "orderbook_timestamp": local_ts,
        "local_timestamp": local_ts,
    }


def flush(rows: list[dict], output_dir: Path) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["local_timestamp"] = pd.to_datetime(df["local_timestamp"], utc=True)
    df["orderbook_timestamp"] = pd.to_datetime(df["orderbook_timestamp"], utc=True)
    for (symbol, date), grp in df.groupby(["symbol", df["local_timestamp"].dt.strftime("%Y-%m-%d")]):
        out_dir = output_dir / symbol / f"date={date}"
        ensure_dir(out_dir)
        out_path = out_dir / f"snapshots_{int(time.time())}.parquet"
        grp.drop(columns=["symbol"]).to_parquet(out_path, index=False)
        logging.info("Saved %d snapshots to %s", len(grp), out_path)
    rows.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Binance orderbook snapshots.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_OB_SYMBOLS))
    parser.add_argument("--output-dir", type=Path, default=Path("data/orderbook_snapshots"))
    parser.add_argument("--interval-seconds", type=float, default=5.0)
    parser.add_argument("--duration-seconds", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=10, choices=[5, 10, 20, 50, 100])
    parser.add_argument("--flush-every", type=int, default=100)
    parser.add_argument("--base-url", type=str, default="https://api.binance.com")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    symbols = parse_csv(args.symbols)
    rows: list[dict] = []
    end_time = time.time() + args.duration_seconds
    session = requests.Session()
    while time.time() < end_time:
        for symbol in symbols:
            try:
                resp = session.get(f"{args.base_url}/api/v3/depth", params={"symbol": symbol, "limit": args.limit}, timeout=10)
                resp.raise_for_status()
                rows.append(compute_snapshot(symbol, resp.json()))
            except Exception as exc:
                logging.warning("Depth snapshot failed for %s: %s", symbol, exc)
        if len(rows) >= args.flush_every:
            flush(rows, args.output_dir)
        time.sleep(args.interval_seconds)
    flush(rows, args.output_dir)


if __name__ == "__main__":
    main()
