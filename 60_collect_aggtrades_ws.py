#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Collect Binance Spot aggTrade websocket data for forward/paper research.

The collector writes raw parquet partitions under:
    data/aggtrades/raw/symbol=SOLUSDC/date=YYYY-MM-DD/aggtrades.parquet

It deduplicates by aggregate_trade_id on every flush and writes a gap report
based on missing aggregate trade IDs. The script needs the optional
`websockets` package:
    pip install websockets
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import time
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd

from edge_research_utils import ensure_dir, setup_logging


DEFAULT_SYMBOLS = ["SOLUSDC", "BTCUSDC"]
DEFAULT_WS_BASE = "wss://data-stream.binance.vision:443/stream"


def parse_csv(raw: str) -> List[str]:
    return [x.strip().upper() for x in raw.split(",") if x.strip()]


def raw_partition_path(out_dir: Path, symbol: str, date: str) -> Path:
    return out_dir / "raw" / f"symbol={symbol}" / f"date={date}" / "aggtrades.parquet"


def gap_report_path(out_dir: Path, symbol: str) -> Path:
    return out_dir / "reports" / f"{symbol}_ws_gap_report.csv"


def normalize_payload(payload: dict) -> dict:
    data = payload.get("data", payload)
    symbol = str(data["s"]).upper()
    return {
        "symbol": symbol,
        "event_time": pd.to_datetime(int(data["E"]), unit="ms", utc=True),
        "aggregate_trade_id": int(data["a"]),
        "price": float(data["p"]),
        "quantity": float(data["q"]),
        "first_trade_id": int(data["f"]),
        "last_trade_id": int(data["l"]),
        "timestamp": pd.to_datetime(int(data["T"]), unit="ms", utc=True),
        "is_buyer_maker": bool(data["m"]),
        "is_best_match": bool(data.get("M", True)),
        "source": "websocket",
        "received_at": pd.Timestamp.utcnow(),
    }


def find_id_gaps(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["symbol", "gap_after_id", "next_id", "missing_ids", "timestamp"])
    ids = pd.to_numeric(df["aggregate_trade_id"], errors="coerce").dropna().astype("int64").sort_values()
    diffs = ids.diff()
    gaps = ids[diffs > 1]
    rows = []
    for next_id in gaps:
        prev_id = int(next_id - int(diffs.loc[ids[ids == next_id].index[0]]) )
        missing = int(next_id - prev_id - 1)
        rows.append(
            {
                "symbol": symbol,
                "gap_after_id": prev_id,
                "next_id": int(next_id),
                "missing_ids": missing,
                "timestamp": pd.Timestamp.utcnow().isoformat(),
            }
        )
    return pd.DataFrame(rows)


def save_symbol_rows(rows: List[dict], out_dir: Path, symbol: str) -> int:
    if not rows:
        return 0
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    written = 0
    all_gap_rows = []

    for date, part in df.groupby("date", sort=True):
        path = raw_partition_path(out_dir, symbol, date)
        ensure_dir(path.parent)
        part = part.drop(columns=["date"]).copy()
        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, part], ignore_index=True)
        else:
            combined = part
        combined = combined.sort_values(["timestamp", "aggregate_trade_id"])
        combined = combined.drop_duplicates("aggregate_trade_id", keep="last")
        combined.to_parquet(path, index=False)
        written += len(part)
        all_gap_rows.append(find_id_gaps(combined, symbol))
        logging.info("Flushed %s rows=%d total_partition_rows=%d", path, len(part), len(combined))

    gaps = pd.concat([g for g in all_gap_rows if not g.empty], ignore_index=True) if all_gap_rows else pd.DataFrame()
    if not gaps.empty:
        report_path = gap_report_path(out_dir, symbol)
        ensure_dir(report_path.parent)
        if report_path.exists():
            old = pd.read_csv(report_path)
            gaps = pd.concat([old, gaps], ignore_index=True)
            gaps = gaps.drop_duplicates(["symbol", "gap_after_id", "next_id"], keep="last")
        gaps.to_csv(report_path, index=False)
    return written


def flush_buffers(buffers: Dict[str, List[dict]], out_dir: Path) -> int:
    total = 0
    for symbol, rows in list(buffers.items()):
        if rows:
            total += save_symbol_rows(rows, out_dir, symbol)
            buffers[symbol] = []
    return total


def build_stream_url(base_url: str, symbols: Iterable[str]) -> str:
    streams = "/".join(f"{s.lower()}@aggTrade" for s in symbols)
    return f"{base_url.rstrip('/')}?streams={streams}"


async def collect(args: argparse.Namespace) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise SystemExit("Missing dependency: install `websockets` to run websocket collection.") from exc

    symbols = parse_csv(args.symbols)
    url = build_stream_url(args.ws_base, symbols)
    stop = asyncio.Event()
    buffers: Dict[str, List[dict]] = {s: [] for s in symbols}
    last_flush = time.monotonic()

    def request_stop() -> None:
        stop.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_stop)
        except NotImplementedError:
            pass

    logging.info("Connecting to %s", url)
    while not stop.is_set():
        try:
            async with websockets.connect(url, ping_interval=None, close_timeout=10) as ws:
                logging.info("Connected. Collecting symbols=%s", ",".join(symbols))
                async for raw_msg in ws:
                    row = normalize_payload(json.loads(raw_msg))
                    buffers.setdefault(row["symbol"], []).append(row)
                    now = time.monotonic()
                    buffered_rows = sum(len(v) for v in buffers.values())
                    if buffered_rows >= args.flush_rows or now - last_flush >= args.flush_seconds:
                        flush_buffers(buffers, args.out_dir)
                        last_flush = now
                    if args.max_rows and sum(len(v) for v in buffers.values()) >= args.max_rows:
                        stop.set()
                        break
                    if stop.is_set():
                        break
        except Exception as exc:
            logging.warning("Websocket disconnected/error: %s", exc)
            flush_buffers(buffers, args.out_dir)
            if stop.is_set():
                break
            await asyncio.sleep(args.reconnect_sleep)

    flush_buffers(buffers, args.out_dir)
    logging.info("Collector stopped.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect Binance Spot aggTrades via websocket.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--out-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--ws-base", type=str, default=DEFAULT_WS_BASE)
    parser.add_argument("--flush-rows", type=int, default=10_000)
    parser.add_argument("--flush-seconds", type=float, default=30.0)
    parser.add_argument("--reconnect-sleep", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row limit.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.out_dir)
    asyncio.run(collect(args))


if __name__ == "__main__":
    main()
