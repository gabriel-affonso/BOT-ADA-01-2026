#!/usr/bin/env python3
"""
01_download_binance_klines.py

Download Binance Spot kline/candlestick data for ADAUSDC and BTCUSDC and save it
as raw Parquet files for an empirical day-trading dataset.

Default use case:
    python 01_download_binance_klines.py --start 2023-01-01 --end 2026-05-20

Incremental update:
    python 01_download_binance_klines.py --start 2023-01-01 --incremental

Dependencies:
    pip install pandas requests pyarrow tqdm

Notes:
    - Uses Binance Spot REST endpoint /api/v3/klines.
    - Klines are uniquely identified by open_time.
    - Binance returns at most 1000 klines per request for this endpoint.
    - This script stores one Parquet file per symbol/timeframe.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry


BINANCE_SPOT_BASE_URL = "https://api.binance.com"
KLINES_ENDPOINT = "/api/v3/klines"

KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "num_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]

NUMERIC_FLOAT_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]

NUMERIC_INT_COLUMNS = ["num_trades"]

INTERVAL_TO_MS = {
    "1m": 60_000,
    "3m": 3 * 60_000,
    "5m": 5 * 60_000,
    "15m": 15 * 60_000,
    "30m": 30 * 60_000,
    "1h": 60 * 60_000,
    "2h": 2 * 60 * 60_000,
    "4h": 4 * 60 * 60_000,
    "6h": 6 * 60 * 60_000,
    "8h": 8 * 60 * 60_000,
    "12h": 12 * 60 * 60_000,
    "1d": 24 * 60 * 60_000,
}


@dataclass(frozen=True)
class DownloadConfig:
    symbols: list[str]
    interval: str
    start: str
    end: str | None
    out_dir: Path
    quote_asset: str
    limit: int
    sleep: float
    incremental: bool
    validate_grid: bool


def build_session() -> requests.Session:
    """Create a requests session with conservative retries."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.2,
        status_forcelist=[418, 429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def to_milliseconds(value: str | pd.Timestamp | None) -> int | None:
    if value is None:
        return None
    ts = pd.Timestamp(value, tz="UTC")
    return int(ts.timestamp() * 1000)


def from_milliseconds(ms: int) -> pd.Timestamp:
    return pd.to_datetime(ms, unit="ms", utc=True)


def parquet_path(out_dir: Path, symbol: str, interval: str) -> Path:
    return out_dir / "raw" / "binance" / "spot" / symbol / interval / f"{symbol}_{interval}_klines.parquet"


def request_klines(
    session: requests.Session,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None,
    limit: int,
) -> list[list]:
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_ms,
        "limit": limit,
    }
    if end_ms is not None:
        params["endTime"] = end_ms

    response = session.get(
        BINANCE_SPOT_BASE_URL + KLINES_ENDPOINT,
        params=params,
        timeout=30,
    )

    if response.status_code != 200:
        raise RuntimeError(
            f"Binance request failed for {symbol} {interval}: "
            f"HTTP {response.status_code} - {response.text[:500]}"
        )

    data = response.json()
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected Binance response for {symbol}: {data}")
    return data


def normalize_klines(raw_rows: list[list], symbol: str, interval: str) -> pd.DataFrame:
    if not raw_rows:
        return pd.DataFrame(columns=KLINE_COLUMNS)

    df = pd.DataFrame(raw_rows, columns=KLINE_COLUMNS)
    df["symbol"] = symbol
    df["interval"] = interval

    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    for col in NUMERIC_FLOAT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in NUMERIC_INT_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    df = df.drop(columns=["ignore"])
    df = df.sort_values("open_time")
    df = df.drop_duplicates(subset=["open_time"], keep="last")
    return df


def load_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], utc=True)
    return df.sort_values("open_time")


def validate_time_grid(df: pd.DataFrame, interval: str, symbol: str) -> None:
    if df.empty:
        logging.warning("%s has no rows after download.", symbol)
        return

    expected_freq = pd.to_timedelta(INTERVAL_TO_MS[interval], unit="ms")
    diffs = df["open_time"].sort_values().diff().dropna()
    gaps = diffs[diffs != expected_freq]

    if gaps.empty:
        logging.info("%s time grid OK: no missing interval gaps detected.", symbol)
        return

    logging.warning(
        "%s has %d non-standard interval gaps. First gaps: %s",
        symbol,
        len(gaps),
        gaps.head(10).to_list(),
    )


def download_symbol(config: DownloadConfig, symbol: str, session: requests.Session) -> pd.DataFrame:
    if config.interval not in INTERVAL_TO_MS:
        raise ValueError(f"Unsupported interval: {config.interval}. Add it to INTERVAL_TO_MS.")

    path = parquet_path(config.out_dir, symbol, config.interval)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_existing(path)

    requested_start_ms = to_milliseconds(config.start)
    end_ms = to_milliseconds(config.end) if config.end else int(pd.Timestamp.utcnow().timestamp() * 1000)

    if requested_start_ms is None:
        raise ValueError("start cannot be None")

    if config.incremental and not existing.empty:
        last_open_time = existing["open_time"].max()
        start_ms = int(last_open_time.timestamp() * 1000) + INTERVAL_TO_MS[config.interval]
        logging.info(
            "%s incremental mode: existing rows=%d, last open_time=%s, next start=%s",
            symbol,
            len(existing),
            last_open_time,
            from_milliseconds(start_ms),
        )
    else:
        start_ms = requested_start_ms

    if start_ms >= end_ms:
        logging.info("%s already up to date for requested range.", symbol)
        return existing

    all_chunks: list[pd.DataFrame] = []
    current_ms = start_ms
    interval_ms = INTERVAL_TO_MS[config.interval]

    estimated_requests = max(1, int((end_ms - current_ms) / (interval_ms * config.limit)) + 1)
    progress = tqdm(total=estimated_requests, desc=f"Downloading {symbol} {config.interval}")

    while current_ms < end_ms:
        rows = request_klines(
            session=session,
            symbol=symbol,
            interval=config.interval,
            start_ms=current_ms,
            end_ms=end_ms,
            limit=config.limit,
        )

        if not rows:
            break

        chunk = normalize_klines(rows, symbol=symbol, interval=config.interval)
        if chunk.empty:
            break

        all_chunks.append(chunk)

        last_open_ms = int(chunk["open_time"].iloc[-1].timestamp() * 1000)
        next_ms = last_open_ms + interval_ms

        if next_ms <= current_ms:
            raise RuntimeError(f"Pagination stalled for {symbol}: current_ms={current_ms}, next_ms={next_ms}")

        current_ms = next_ms
        progress.update(1)
        time.sleep(config.sleep)

        if len(rows) < config.limit:
            break

    progress.close()

    new_data = pd.concat(all_chunks, ignore_index=True) if all_chunks else pd.DataFrame()

    if not existing.empty and not new_data.empty:
        final = pd.concat([existing, new_data], ignore_index=True)
    elif not existing.empty:
        final = existing.copy()
    else:
        final = new_data.copy()

    if final.empty:
        logging.warning("No data downloaded for %s.", symbol)
        return final

    final = final.sort_values("open_time")
    final = final.drop_duplicates(subset=["open_time"], keep="last")
    final = final.reset_index(drop=True)

    if config.validate_grid:
        validate_time_grid(final, config.interval, symbol)

    final.to_parquet(path, index=False)
    logging.info(
        "Saved %s rows=%d range=[%s, %s]",
        path,
        len(final),
        final["open_time"].min(),
        final["open_time"].max(),
    )
    return final


def parse_symbols(symbols: str, quote_asset: str) -> list[str]:
    parsed = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    if not parsed:
        raise ValueError("At least one symbol must be provided.")

    # Convenience: allow ADA,BTC and transform into ADAUSDC,BTCUSDC.
    normalized = []
    for s in parsed:
        if s.endswith(quote_asset):
            normalized.append(s)
        else:
            normalized.append(f"{s}{quote_asset}")
    return normalized


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download Binance Spot klines for ADA/BTC dataset construction."
    )
    parser.add_argument(
        "--symbols",
        default="ADA,BTC",
        help="Comma-separated symbols or base assets. Example: ADA,BTC or ADAUSDC,BTCUSDC.",
    )
    parser.add_argument(
        "--quote-asset",
        default="USDC",
        help="Quote asset appended when symbols are given as base assets. Default: USDC.",
    )
    parser.add_argument(
        "--interval",
        default="1m",
        help="Binance kline interval. Default: 1m.",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="UTC start date/time. Example: 2023-01-01 or 2023-01-01T00:00:00Z.",
    )
    parser.add_argument(
        "--end",
        default=None,
        help="UTC end date/time. If omitted, downloads until now.",
    )
    parser.add_argument(
        "--out-dir",
        default="data",
        help="Base output directory. Default: data.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Klines per API request. Binance Spot max is 1000. Default: 1000.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.2,
        help="Sleep seconds between requests. Default: 0.2.",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Continue from the last saved candle if a Parquet file already exists.",
    )
    parser.add_argument(
        "--no-validate-grid",
        action="store_true",
        help="Skip interval gap validation.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.limit > 1000:
        raise ValueError("Binance Spot /api/v3/klines limit should not exceed 1000.")

    symbols = parse_symbols(args.symbols, args.quote_asset.upper())

    config = DownloadConfig(
        symbols=symbols,
        interval=args.interval,
        start=args.start,
        end=args.end,
        out_dir=Path(args.out_dir),
        quote_asset=args.quote_asset.upper(),
        limit=args.limit,
        sleep=args.sleep,
        incremental=args.incremental,
        validate_grid=not args.no_validate_grid,
    )

    logging.info("Starting download: symbols=%s interval=%s", config.symbols, config.interval)

    session = build_session()
    for symbol in config.symbols:
        download_symbol(config, symbol, session)

    logging.info("Done.")


if __name__ == "__main__":
    main()
