#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the market regime dataset used by Conditional Edge Discovery."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from conditional_edge_utils import (
    DEFAULT_TIMEFRAMES,
    REPORT_DIR,
    available_symbols,
    build_regime_frame,
    label_path,
    parse_csv,
    write_report,
)
from edge_research_utils import ensure_dir, setup_logging


def build_universe_returns(symbols: list[str], timeframe: str) -> pd.DataFrame:
    series = []
    for symbol in symbols:
        path = label_path(symbol, timeframe)
        if not path.exists():
            continue
        df = pd.read_parquet(path, columns=["close"])
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.get("open_time", df.index), utc=True)
        df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
        series.append(df["close"].pct_change(max(1, 60 // (5 if timeframe == "5m" else 15))).rename(symbol))
    if not series:
        return pd.DataFrame()
    return pd.concat(series, axis=1).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="", help="Comma-separated symbols. Default: all labeled symbols.")
    parser.add_argument("--timeframes", default=",".join(DEFAULT_TIMEFRAMES))
    parser.add_argument("--max-symbols", type=int, default=0)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    timeframes = [x.lower() for x in parse_csv(args.timeframes)]
    symbols = parse_csv(args.symbols) or available_symbols(timeframes)
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]

    all_frames = []
    skipped = []
    for timeframe in timeframes:
        universe = build_universe_returns(symbols, timeframe)
        for symbol in symbols:
            if not label_path(symbol, timeframe).exists():
                skipped.append(f"{symbol} {timeframe}: missing labels")
                continue
            logging.info("Building regimes for %s %s", symbol, timeframe)
            try:
                all_frames.append(build_regime_frame(symbol, timeframe, universe))
            except Exception as exc:
                skipped.append(f"{symbol} {timeframe}: {exc}")

    if not all_frames:
        raise SystemExit("No regime frames built.")

    regimes = pd.concat(all_frames, ignore_index=True)
    regimes.to_parquet(REPORT_DIR / "regime_dataset.parquet", index=False)

    bucket_cols = [
        "timeframe",
        "volatility_bucket",
        "atr_bucket",
        "volume_bucket",
        "btc_trend_bucket",
        "eth_trend_bucket",
        "corr_btc_bucket",
        "rs_btc_bucket",
        "rs_universe_bucket",
        "vol_state",
        "liquidity_bucket",
        "ema_distance_bucket",
        "rsi_bucket",
        "drawdown_bucket",
        "breakout_range_condition",
    ]
    summary_rows = []
    for col in bucket_cols[1:]:
        part = (
            regimes.groupby(["symbol", "timeframe", col], dropna=False)
            .size()
            .reset_index(name="rows")
            .rename(columns={col: "bucket"})
        )
        part["regime_dimension"] = col
        summary_rows.append(part[["symbol", "timeframe", "regime_dimension", "bucket", "rows"]])
    summary = pd.concat(summary_rows, ignore_index=True).sort_values(
        ["symbol", "timeframe", "regime_dimension", "rows"], ascending=[True, True, True, False]
    )
    summary.to_csv(REPORT_DIR / "regime_summary.csv", index=False)

    lines = [
        "Conditional Edge Discovery - Regime Dataset Report",
        "",
        f"Rows: {len(regimes):,}",
        f"Symbols: {regimes['symbol'].nunique()}",
        f"Timeframes: {', '.join(sorted(regimes['timeframe'].unique()))}",
        f"Timestamp range: {regimes['timestamp'].min()} to {regimes['timestamp'].max()}",
        "",
        "Features included: realized volatility, relative ATR, relative volume, local trend, BTC/ETH trend, BTC correlation, relative strength vs BTC, relative strength vs universe, volatility compression/expansion, UTC hour, day of week, liquidity proxy, EMA distance, RSI bucket, multi-window returns, local drawdown, breakout/range condition.",
        "",
        "Leakage control: all regime features are contemporaneous or backward-looking rolling calculations from labeled/OHLCV frames.",
        "",
        "Skipped inputs:",
    ]
    lines.extend(skipped or ["none"])
    write_report(REPORT_DIR / "REGIME_DATASET_REPORT.txt", lines)
    logging.info("Wrote %s", REPORT_DIR)


if __name__ == "__main__":
    main()
