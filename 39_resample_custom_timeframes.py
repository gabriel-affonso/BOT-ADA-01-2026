#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
39_resample_custom_timeframes.py

Build custom OHLCV candles for cross_market_intraday_edge_research.

Outputs:
    data/resampled_custom/<SYMBOL>_<timeframe>.parquet
    reports/custom_timeframe_resampling_summary.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cross_market_intraday_utils import (
    CUSTOM_TIMEFRAMES,
    DEFAULT_SYMBOLS,
    OHLCV_AGGREGATION,
    custom_resampled_path,
    ensure_dir,
    parse_csv,
    raw_kline_path,
    read_parquet_ohlcv,
    setup_logging,
    timeframe_to_minutes,
    timeframe_to_timedelta,
)


def find_source(base_dir: Path, symbol: str, source_timeframe: str) -> Path:
    path = raw_kline_path(base_dir, symbol, source_timeframe)
    if not path.exists():
        raise FileNotFoundError(f"Missing source klines: {path}")
    return path


def resample_ohlcv(df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    minutes = timeframe_to_minutes(timeframe)
    freq = timeframe_to_timedelta(timeframe)
    available_agg = {k: v for k, v in OHLCV_AGGREGATION.items() if k in df.columns}
    out = df.resample(freq, label="left", closed="left", origin="epoch").agg(available_agg)
    source_count = df["close"].resample(freq, label="left", closed="left", origin="epoch").count()
    out["source_1m_count"] = source_count.astype("int64")
    out = out.loc[out["source_1m_count"] == minutes].dropna(subset=["open", "high", "low", "close"]).copy()
    out["open_time"] = out.index
    out["close_time"] = out.index + freq - pd.Timedelta(milliseconds=1)
    out["symbol"] = symbol.upper()
    out["interval"] = timeframe
    preferred = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "num_trades",
        "number_of_trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "symbol",
        "interval",
        "source_1m_count",
    ]
    return out[[c for c in preferred if c in out.columns]].reset_index(drop=True)


def missing_ratio(df: pd.DataFrame, timeframe: str) -> float:
    if len(df) < 2:
        return 0.0
    freq = timeframe_to_timedelta(timeframe)
    expected = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz="UTC")
    return float(1.0 - len(df.index.intersection(expected)) / max(len(expected), 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resample Binance 1m klines to custom intraday timeframes.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default=",".join(CUSTOM_TIMEFRAMES))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--source-timeframe", type=str, default="1m")
    parser.add_argument("--output-dir", type=Path, default=Path("data/resampled_custom"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    rows = []

    for symbol in parse_csv(args.symbols):
        try:
            src = read_parquet_ohlcv(find_source(args.raw_dir, symbol, args.source_timeframe))
        except FileNotFoundError as exc:
            logging.warning("%s", exc)
            continue
        logging.info("%s source rows=%d range=[%s, %s]", symbol, len(src), src.index.min(), src.index.max())

        for timeframe in parse_csv(args.timeframes):
            out_path = custom_resampled_path(args.output_dir, symbol, timeframe)
            if out_path.exists() and not args.overwrite:
                out = read_parquet_ohlcv(out_path)
            else:
                out_save = resample_ohlcv(src, symbol, timeframe)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_save.to_parquet(out_path, index=False)
                out = read_parquet_ohlcv(out_path)
            rows.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "rows": len(out),
                    "start_timestamp": out.index.min(),
                    "end_timestamp": out.index.max(),
                    "missing_ratio": missing_ratio(out, timeframe),
                    "output_path": str(out_path),
                }
            )
            logging.info("Saved %s %s rows=%d to %s", symbol, timeframe, len(out), out_path)

    pd.DataFrame(rows).to_csv(args.reports_dir / "custom_timeframe_resampling_summary.csv", index=False)


if __name__ == "__main__":
    main()
