#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download historical Binance Spot aggTrades into the new aggtrade research tree.

Primary source:
  - Binance Vision daily/monthly public zip files.

Fallback/source option:
  - Public REST `GET /api/v3/aggTrades` on data-api.binance.vision.

Output:
  data/aggtrades/raw/symbol=SOLUSDC/date=YYYY-MM-DD/aggtrades.parquet
"""

from __future__ import annotations

import argparse
import io
import logging
import time
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from edge_research_utils import ensure_dir, setup_logging


REST_ENDPOINT = "/api/v3/aggTrades"
DEFAULT_REST_BASE = "https://data-api.binance.vision"
DEFAULT_VISION_BASE = "https://data.binance.vision"
DEFAULT_SYMBOLS = ["SOLUSDC", "BTCUSDC"]
ZIP_COLUMNS = [
    "aggregate_trade_id",
    "price",
    "quantity",
    "first_trade_id",
    "last_trade_id",
    "timestamp_raw",
    "is_buyer_maker",
    "is_best_match",
]


def parse_csv(raw: str) -> List[str]:
    return [x.strip().upper() for x in raw.split(",") if x.strip()]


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


def raw_partition_path(out_dir: Path, symbol: str, date: str) -> Path:
    return out_dir / "raw" / f"symbol={symbol}" / f"date={date}" / "aggtrades.parquet"


def gap_report_path(out_dir: Path, symbol: str) -> Path:
    return out_dir / "reports" / f"{symbol}_historical_gap_report.csv"


def timestamp_to_utc(raw: pd.Series) -> pd.Series:
    vals = pd.to_numeric(raw, errors="coerce")
    unit = "us" if vals.dropna().median() > 10**14 else "ms"
    return pd.to_datetime(vals, unit=unit, utc=True)


def normalize_rest_rows(rows: List[dict], symbol: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return pd.DataFrame(
        {
            "symbol": symbol,
            "aggregate_trade_id": pd.to_numeric(df["a"], errors="coerce").astype("int64"),
            "price": pd.to_numeric(df["p"], errors="coerce").astype("float64"),
            "quantity": pd.to_numeric(df["q"], errors="coerce").astype("float64"),
            "first_trade_id": pd.to_numeric(df["f"], errors="coerce").astype("int64"),
            "last_trade_id": pd.to_numeric(df["l"], errors="coerce").astype("int64"),
            "timestamp": pd.to_datetime(df["T"], unit="ms", utc=True),
            "is_buyer_maker": df["m"].astype(bool),
            "is_best_match": df["M"].astype(bool),
            "source": "rest",
        }
    )


def normalize_zip_frame(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    if list(df.columns[: len(ZIP_COLUMNS)]) != ZIP_COLUMNS:
        df = df.iloc[:, : len(ZIP_COLUMNS)]
        df.columns = ZIP_COLUMNS
    out = pd.DataFrame(
        {
            "symbol": symbol,
            "aggregate_trade_id": pd.to_numeric(df["aggregate_trade_id"], errors="coerce").astype("int64"),
            "price": pd.to_numeric(df["price"], errors="coerce").astype("float64"),
            "quantity": pd.to_numeric(df["quantity"], errors="coerce").astype("float64"),
            "first_trade_id": pd.to_numeric(df["first_trade_id"], errors="coerce").astype("int64"),
            "last_trade_id": pd.to_numeric(df["last_trade_id"], errors="coerce").astype("int64"),
            "timestamp": timestamp_to_utc(df["timestamp_raw"]),
            "is_buyer_maker": df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"]),
            "is_best_match": df["is_best_match"].astype(str).str.lower().isin(["true", "1"]),
            "source": "binance_vision",
        }
    )
    return out.dropna(subset=["timestamp"]).sort_values(["timestamp", "aggregate_trade_id"])


def save_partitions(df: pd.DataFrame, out_dir: Path, symbol: str) -> int:
    if df.empty:
        return 0
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["date"] = work["timestamp"].dt.strftime("%Y-%m-%d")
    written = 0
    gap_rows = []

    for date, part in work.groupby("date", sort=True):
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
        gaps = find_id_gaps(combined, symbol)
        if not gaps.empty:
            gap_rows.append(gaps)
        logging.info("Saved %s rows=%d total_partition_rows=%d", path, len(part), len(combined))

    if gap_rows:
        report = pd.concat(gap_rows, ignore_index=True)
        report_path = gap_report_path(out_dir, symbol)
        ensure_dir(report_path.parent)
        if report_path.exists():
            old = pd.read_csv(report_path)
            report = pd.concat([old, report], ignore_index=True)
        report = report.drop_duplicates(["symbol", "gap_after_id", "next_id"], keep="last")
        report.to_csv(report_path, index=False)
    return written


def find_id_gaps(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    ids = pd.to_numeric(df["aggregate_trade_id"], errors="coerce").dropna().astype("int64").sort_values()
    if ids.empty:
        return pd.DataFrame()
    diff = ids.diff()
    rows = []
    prev_id = None
    for value, d in zip(ids, diff):
        if prev_id is not None and d > 1:
            rows.append(
                {
                    "symbol": symbol,
                    "gap_after_id": int(prev_id),
                    "next_id": int(value),
                    "missing_ids": int(value - prev_id - 1),
                    "timestamp": pd.Timestamp.utcnow().isoformat(),
                }
            )
        prev_id = int(value)
    return pd.DataFrame(rows)


def vision_url(base: str, symbol: str, date: pd.Timestamp, interval: str) -> str:
    if interval == "daily":
        filename = f"{symbol}-aggTrades-{date.strftime('%Y-%m-%d')}.zip"
        return f"{base.rstrip('/')}/data/spot/daily/aggTrades/{symbol}/{filename}"
    if interval == "monthly":
        filename = f"{symbol}-aggTrades-{date.strftime('%Y-%m')}.zip"
        return f"{base.rstrip('/')}/data/spot/monthly/aggTrades/{symbol}/{filename}"
    raise ValueError(f"Unsupported vision interval: {interval}")


def download_vision_zip(session: requests.Session, url: str, symbol: str) -> pd.DataFrame:
    response = session.get(url, timeout=60)
    if response.status_code == 404:
        logging.warning("Vision file not found: %s", url)
        return pd.DataFrame()
    if response.status_code != 200:
        raise RuntimeError(f"Vision download failed HTTP {response.status_code}: {url}")
    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        csv_names = [name for name in zf.namelist() if name.endswith(".csv")]
        if not csv_names:
            raise RuntimeError(f"No CSV found inside {url}")
        with zf.open(csv_names[0]) as handle:
            df = pd.read_csv(handle, header=None)
    if len(df.columns) >= len(ZIP_COLUMNS):
        first = [str(x) for x in df.iloc[0, : len(ZIP_COLUMNS)].tolist()]
        if first[0].lower().startswith("agg") or first[0].lower() in {"aggregate_trade_id", "agg_trade_id"}:
            df = df.iloc[1:].reset_index(drop=True)
    df = df.iloc[:, : len(ZIP_COLUMNS)]
    df.columns = ZIP_COLUMNS
    return normalize_zip_frame(df, symbol)


def request_rest_page(
    session: requests.Session,
    base_url: str,
    symbol: str,
    limit: int,
    start_ms: int | None,
    end_ms: int | None,
    from_id: int | None,
) -> List[dict]:
    params: Dict[str, object] = {"symbol": symbol, "limit": limit}
    if from_id is not None:
        params["fromId"] = int(from_id)
    else:
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        if end_ms is not None:
            params["endTime"] = int(end_ms)
    response = session.get(base_url.rstrip("/") + REST_ENDPOINT, params=params, timeout=30)
    if response.status_code != 200:
        raise RuntimeError(f"REST aggTrades failed HTTP {response.status_code}: {response.text[:300]}")
    data = response.json()
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected REST response: {data}")
    return data


def download_rest_range(args: argparse.Namespace, session: requests.Session, symbol: str) -> int:
    start_ms = int(pd.Timestamp(args.start, tz="UTC").timestamp() * 1000) if args.start else None
    end_ms = int(pd.Timestamp(args.end, tz="UTC").timestamp() * 1000) if args.end else None
    from_id = args.from_id
    pages = 0
    written = 0

    while True:
        rows = request_rest_page(session, args.rest_base, symbol, args.limit, start_ms, end_ms, from_id)
        if not rows:
            break
        df = normalize_rest_rows(rows, symbol)
        if start_ms is not None:
            df = df[df["timestamp"] >= pd.to_datetime(start_ms, unit="ms", utc=True)]
        if end_ms is not None:
            df = df[df["timestamp"] <= pd.to_datetime(end_ms, unit="ms", utc=True)]
        if not df.empty:
            written += save_partitions(df, args.out_dir, symbol)
        pages += 1
        if args.max_pages and pages >= args.max_pages:
            break
        if len(rows) < args.limit:
            break
        from_id = int(rows[-1]["a"]) + 1
        start_ms = None
        if end_ms is not None and int(rows[-1]["T"]) >= end_ms:
            break
        time.sleep(args.sleep)
    return written


def date_range(start: str, end: str, interval: str) -> Iterable[pd.Timestamp]:
    freq = "MS" if interval == "monthly" else "D"
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    if interval == "monthly":
        start_ts = start_ts.replace(day=1)
        end_ts = end_ts.replace(day=1)
    return pd.date_range(start_ts, end_ts, freq=freq)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download historical Binance Spot aggTrades.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--start", type=str, required=True)
    parser.add_argument("--end", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--source", choices=["vision", "rest", "vision_then_rest"], default="vision_then_rest")
    parser.add_argument("--vision-interval", choices=["daily", "monthly"], default="daily")
    parser.add_argument("--vision-base", type=str, default=DEFAULT_VISION_BASE)
    parser.add_argument("--rest-base", type=str, default=DEFAULT_REST_BASE)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--sleep", type=float, default=0.25)
    parser.add_argument("--from-id", type=int, default=None)
    parser.add_argument("--max-pages", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.limit > 1000:
        raise ValueError("Binance aggTrades limit max is 1000.")
    ensure_dir(args.out_dir)
    session = build_session()

    for symbol in parse_csv(args.symbols):
        total = 0
        if args.source in {"vision", "vision_then_rest"}:
            for date in date_range(args.start, args.end, args.vision_interval):
                url = vision_url(args.vision_base, symbol, date, args.vision_interval)
                df = download_vision_zip(session, url, symbol)
                if not df.empty:
                    start_ts = pd.Timestamp(args.start, tz="UTC")
                    end_ts = pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
                    df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
                    total += save_partitions(df, args.out_dir, symbol)
                time.sleep(args.sleep)
        if args.source == "rest" or (args.source == "vision_then_rest" and total == 0):
            total += download_rest_range(args, session, symbol)
        logging.info("Done symbol=%s rows_written=%d", symbol, total)


if __name__ == "__main__":
    main()
