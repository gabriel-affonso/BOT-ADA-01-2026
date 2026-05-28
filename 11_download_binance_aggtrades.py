#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
11_download_binance_aggtrades.py

Incrementally download Binance Spot aggregate trades and store parquet
partitions by UTC date.

Binance fields:
    a aggregate trade id
    p price
    q quantity
    f first trade id
    l last trade id
    T timestamp ms
    m is buyer maker
    M is best match
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from edge_research_utils import ensure_dir, setup_logging


ENDPOINT = "/api/v3/aggTrades"
DEFAULT_BASE_URL = "https://data-api.binance.vision"


def build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=[418, 429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def to_ms(value: str | None) -> int | None:
    if value is None:
        return None
    return int(pd.Timestamp(value, tz="UTC").timestamp() * 1000)


def request_page(
    session: requests.Session,
    base_url: str,
    symbol: str,
    limit: int,
    start_ms: int | None = None,
    end_ms: int | None = None,
    from_id: int | None = None,
) -> List[dict]:
    params: Dict[str, object] = {"symbol": symbol, "limit": limit}
    if from_id is not None:
        params["fromId"] = int(from_id)
    else:
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        if end_ms is not None:
            params["endTime"] = int(end_ms)

    response = session.get(base_url.rstrip("/") + ENDPOINT, params=params, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"Binance aggTrades request failed: HTTP {response.status_code} - {response.text[:500]}")
    data = response.json()
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected aggTrades response: {data}")
    return data


def normalize(rows: List[dict], symbol: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "aggregate_trade_id",
                "price",
                "quantity",
                "first_trade_id",
                "last_trade_id",
                "timestamp",
                "is_buyer_maker",
                "is_best_match",
                "symbol",
            ]
        )
    df = pd.DataFrame(rows)
    out = pd.DataFrame(
        {
            "aggregate_trade_id": pd.to_numeric(df["a"], errors="coerce").astype("int64"),
            "price": pd.to_numeric(df["p"], errors="coerce").astype("float64"),
            "quantity": pd.to_numeric(df["q"], errors="coerce").astype("float64"),
            "first_trade_id": pd.to_numeric(df["f"], errors="coerce").astype("int64"),
            "last_trade_id": pd.to_numeric(df["l"], errors="coerce").astype("int64"),
            "timestamp": pd.to_datetime(df["T"], unit="ms", utc=True),
            "is_buyer_maker": df["m"].astype(bool),
            "is_best_match": df["M"].astype(bool),
            "symbol": symbol,
        }
    )
    return out.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")


def partition_path(out_dir: Path, symbol: str, date: str) -> Path:
    return out_dir / "raw" / "binance" / "spot" / symbol / "aggTrades" / f"date={date}" / f"{symbol}_aggTrades_{date}.parquet"


def save_partitions(df: pd.DataFrame, out_dir: Path, symbol: str) -> int:
    if df.empty:
        return 0
    df = df.copy()
    df["date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    written = 0
    for date, part in df.groupby("date", sort=True):
        path = partition_path(out_dir, symbol, date)
        ensure_dir(path.parent)
        if path.exists():
            existing = pd.read_parquet(path)
            combined = pd.concat([existing, part.drop(columns=["date"])], ignore_index=True)
        else:
            combined = part.drop(columns=["date"]).copy()
        combined = combined.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")
        combined.to_parquet(path, index=False)
        written += len(combined)
        logging.info("Saved %s rows=%d", path, len(combined))
    return written


def latest_existing_id(out_dir: Path, symbol: str) -> int | None:
    root = out_dir / "raw" / "binance" / "spot" / symbol / "aggTrades"
    paths = sorted(root.glob("date=*/**/*.parquet"))
    if not paths:
        return None
    max_id = None
    for path in paths[-10:]:
        df = pd.read_parquet(path, columns=["aggregate_trade_id"])
        val = int(df["aggregate_trade_id"].max())
        max_id = val if max_id is None else max(max_id, val)
    return max_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Binance Spot aggTrades incrementally.")
    parser.add_argument("--symbol", type=str, default="ADAUSDC")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--base-url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--sleep", type=float, default=0.20)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.limit > 1000:
        raise ValueError("Binance aggTrades limit max is 1000.")

    start_ms = to_ms(args.start)
    end_ms = to_ms(args.end)
    from_id = None
    if args.incremental:
        latest = latest_existing_id(args.out_dir, args.symbol)
        if latest is not None:
            from_id = latest + 1
            logging.info("Incremental mode starting from aggregate_trade_id=%d.", from_id)

    session = build_session()
    all_rows: List[pd.DataFrame] = []
    pages = 0

    while True:
        rows = request_page(
            session=session,
            base_url=args.base_url,
            symbol=args.symbol,
            limit=args.limit,
            start_ms=start_ms,
            end_ms=end_ms,
            from_id=from_id,
        )
        if not rows:
            break
        page = normalize(rows, args.symbol)
        if end_ms is not None:
            page = page[page["timestamp"] <= pd.to_datetime(end_ms, unit="ms", utc=True)]
        if start_ms is not None:
            page = page[page["timestamp"] >= pd.to_datetime(start_ms, unit="ms", utc=True)]

        if not page.empty:
            all_rows.append(page)
            logging.info(
                "Page %d rows=%d ids=[%d,%d] time=[%s,%s]",
                pages + 1,
                len(page),
                int(page["aggregate_trade_id"].min()),
                int(page["aggregate_trade_id"].max()),
                page["timestamp"].min(),
                page["timestamp"].max(),
            )

        pages += 1
        if args.max_pages is not None and pages >= args.max_pages:
            break
        if len(rows) < args.limit:
            break

        last_id = int(rows[-1]["a"])
        from_id = last_id + 1
        start_ms = None

        if end_ms is not None:
            last_ts = int(rows[-1]["T"])
            if last_ts >= end_ms:
                break
        time.sleep(args.sleep)

    if not all_rows:
        logging.info("No new aggTrades returned.")
        return

    final = pd.concat(all_rows, ignore_index=True)
    final = final.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")
    if args.dry_run:
        logging.info("Dry-run: would save %d rows.", len(final))
        return
    save_partitions(final, args.out_dir, args.symbol)
    logging.info("Done. New rows downloaded=%d pages=%d.", len(final), pages)


if __name__ == "__main__":
    main()
