#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
45_build_orderbook_features.py

Aggregate collected order book snapshots into causal imbalance/liquidity
features for future model integration.

Outputs:
    data/orderbook_features/<symbol>_<window>s_orderbook_features.parquet
    reports/orderbook_feature_summary.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cross_market_intraday_utils import ensure_dir, parse_csv, rolling_zscore, setup_logging


DEFAULT_OB_SYMBOLS = ["BTCUSDC", "ETHUSDC", "XRPUSDC", "ADAUSDC", "SOLUSDC", "BNBUSDC", "DOGEUSDC"]


def read_snapshots(input_dir: Path, symbol: str) -> pd.DataFrame:
    files = sorted((input_dir / symbol).glob("date=*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No orderbook snapshots found for {symbol} under {input_dir}")
    frames = []
    for path in files:
        df = pd.read_parquet(path)
        df["symbol"] = symbol
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["local_timestamp"] = pd.to_datetime(out["local_timestamp"], utc=True)
    out = out.sort_values("local_timestamp").drop_duplicates("local_timestamp")
    return out.set_index("local_timestamp")


def aggregate_window(df: pd.DataFrame, window_seconds: int) -> pd.DataFrame:
    freq = f"{window_seconds}s"
    out = pd.DataFrame(index=df.resample(freq).last().index)
    for col in ["obi_top1", "obi_top5", "obi_top10", "spread_bps", "microprice_deviation"]:
        if col in df:
            out[f"{col}_mean_{window_seconds}s"] = df[col].resample(freq).mean()
            out[f"{col}_std_{window_seconds}s"] = df[col].resample(freq).std()
            out[f"{col}_last_{window_seconds}s"] = df[col].resample(freq).last()
    out[f"obi_top5_change_{window_seconds}s"] = out[f"obi_top5_last_{window_seconds}s"].diff()
    out[f"spread_rolling_mean_{window_seconds}s"] = out[f"spread_bps_mean_{window_seconds}s"].rolling(5, min_periods=2).mean()
    spread_z = rolling_zscore(out[f"spread_bps_mean_{window_seconds}s"], 20, min_periods=5)
    out[f"spread_widening_flag_{window_seconds}s"] = (spread_z > 2.0).astype("int8")
    out[f"microprice_pressure_{window_seconds}s"] = out[f"microprice_deviation_mean_{window_seconds}s"]
    liq_cols = [c for c in ["bid_volume_top10", "ask_volume_top10"] if c in df.columns]
    if liq_cols:
        liq = df[liq_cols].sum(axis=1).resample(freq).mean()
        liq_z = rolling_zscore(liq, 20, min_periods=5)
        out[f"liquidity_withdrawal_flag_{window_seconds}s"] = (liq_z < -2.0).astype("int8")
    else:
        out[f"liquidity_withdrawal_flag_{window_seconds}s"] = 0
    out[f"imbalance_persistence_{window_seconds}s"] = (
        out[f"obi_top5_last_{window_seconds}s"].abs().rolling(5, min_periods=2).mean()
    )
    return out.replace([np.inf, -np.inf], np.nan).dropna(how="all").reset_index(names="timestamp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build orderbook imbalance features.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_OB_SYMBOLS))
    parser.add_argument("--input-dir", type=Path, default=Path("data/orderbook_snapshots"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/orderbook_features"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--windows", type=str, default="10,30,60,180,300")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    rows = []
    for symbol in parse_csv(args.symbols):
        try:
            df = read_snapshots(args.input_dir, symbol)
        except FileNotFoundError as exc:
            logging.warning("%s", exc)
            continue
        for raw_w in parse_csv(args.windows):
            window = int(raw_w)
            features = aggregate_window(df, window)
            out_path = args.output_dir / f"{symbol.lower()}_{window}s_orderbook_features.parquet"
            features.to_parquet(out_path, index=False)
            rows.append(
                {
                    "symbol": symbol,
                    "window_seconds": window,
                    "rows": len(features),
                    "start_timestamp": features["timestamp"].min() if len(features) else None,
                    "end_timestamp": features["timestamp"].max() if len(features) else None,
                    "output_path": str(out_path),
                }
            )
            logging.info("Orderbook features %s %ss rows=%d", symbol, window, len(features))
    pd.DataFrame(rows).to_csv(args.reports_dir / "orderbook_feature_summary.csv", index=False)


if __name__ == "__main__":
    main()
