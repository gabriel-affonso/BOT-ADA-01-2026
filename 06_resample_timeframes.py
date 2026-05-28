#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_resample_timeframes.py

Derive larger Binance Spot kline timeframes from the local 1m candles.

Outputs:
    data/raw/binance/spot/<SYMBOL>/<TF>/<SYMBOL>_<TF>_klines.parquet
    reports/resample_timeframes_gaps.csv
    data/labels/multiframe_label_plan.json
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import pandas as pd

from edge_research_utils import (
    ensure_dir,
    interval_to_minutes,
    interval_to_timedelta,
    MULTIFRAME_LABEL_PLAN,
    parse_csv,
    read_kline_parquet,
    setup_logging,
    validate_time_grid,
    write_json,
)


AGGREGATION = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "quote_volume": "sum",
    "num_trades": "sum",
    "taker_buy_base_volume": "sum",
    "taker_buy_quote_volume": "sum",
}


LABEL_PLAN = MULTIFRAME_LABEL_PLAN


def raw_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / symbol / timeframe / f"{symbol}_{timeframe}_klines.parquet"


def resample_klines(df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
    minutes = interval_to_minutes(timeframe)
    freq = interval_to_timedelta(timeframe)
    available = {k: v for k, v in AGGREGATION.items() if k in df.columns}
    out = df.resample(freq, label="left", closed="left", origin="epoch").agg(available)
    source_count = df["close"].resample(freq, label="left", closed="left", origin="epoch").count()
    out["source_1m_count"] = source_count.astype("int64")
    complete = out["source_1m_count"] == minutes
    before = len(out)
    out = out.loc[complete].dropna(subset=["open", "high", "low", "close"]).copy()
    dropped = before - len(out)
    if dropped:
        logging.warning("%s %s dropped %d incomplete resampled candles.", symbol, timeframe, dropped)

    out["open_time"] = out.index
    out["close_time"] = out.index + freq - pd.Timedelta(milliseconds=1)
    out["symbol"] = symbol
    out["interval"] = timeframe
    cols = [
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
        "symbol",
        "interval",
        "source_1m_count",
    ]
    cols = [c for c in cols if c in out.columns]
    return out[cols].reset_index(drop=True)


def build_label_plan(timeframes: List[str]) -> Dict[str, List[dict]]:
    plan: Dict[str, List[dict]] = {}
    for tf in timeframes:
        tf_minutes = interval_to_minutes(tf)
        rows = []
        for item in LABEL_PLAN.get(tf, []):
            row = dict(item)
            row["horizon_bars"] = int(row["horizon_minutes"] // tf_minutes)
            if row["horizon_minutes"] % tf_minutes:
                row["horizon_bars"] += 1
            rows.append(row)
        plan[tf] = rows
    return plan


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resample local 1m Binance klines to larger timeframes.")
    parser.add_argument("--symbols", type=str, default="ADAUSDC,BTCUSDC")
    parser.add_argument("--timeframes", type=str, default="3m,5m,15m")
    parser.add_argument("--base-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--source-timeframe", type=str, default="1m")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    symbols = parse_csv(args.symbols)
    timeframes = parse_csv(args.timeframes)
    ensure_dir(args.reports_dir)

    gap_rows = []

    for symbol in symbols:
        in_path = raw_path(args.base_dir, symbol, args.source_timeframe)
        src = read_kline_parquet(in_path)
        src_gaps = validate_time_grid(src, args.source_timeframe)
        for _, row in src_gaps.iterrows():
            gap_rows.append({"symbol": symbol, "timeframe": args.source_timeframe, "stage": "source", **row.to_dict()})

        logging.info(
            "%s source %s rows=%d range=[%s, %s]",
            symbol,
            args.source_timeframe,
            len(src),
            src.index.min(),
            src.index.max(),
        )

        for timeframe in timeframes:
            out_path = raw_path(args.base_dir, symbol, timeframe)
            if out_path.exists() and not args.overwrite:
                logging.info("Skipping existing %s. Pass --overwrite to rebuild.", out_path)
                out_df = read_kline_parquet(out_path)
            else:
                out_df = resample_klines(src, symbol, timeframe)
                ensure_dir(out_path.parent)
                out_df.to_parquet(out_path, index=False)
                out_df = read_kline_parquet(out_path)
                logging.info(
                    "Saved %s %s rows=%d range=[%s, %s] to %s",
                    symbol,
                    timeframe,
                    len(out_df),
                    out_df.index.min(),
                    out_df.index.max(),
                    out_path,
                )

            gaps = validate_time_grid(out_df, timeframe)
            for _, row in gaps.iterrows():
                gap_rows.append({"symbol": symbol, "timeframe": timeframe, "stage": "resampled", **row.to_dict()})

    gap_report = pd.DataFrame(gap_rows)
    gap_report.to_csv(args.reports_dir / "resample_timeframes_gaps.csv", index=False)
    write_json(Path("data/labels/multiframe_label_plan.json"), build_label_plan(timeframes))

    logging.info("Saved gap report to %s", args.reports_dir / "resample_timeframes_gaps.csv")
    logging.info("Saved label plan to data/labels/multiframe_label_plan.json")


if __name__ == "__main__":
    main()
