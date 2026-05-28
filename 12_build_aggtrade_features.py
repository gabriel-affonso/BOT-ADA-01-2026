#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
12_build_aggtrade_features.py

Aggregate Binance aggTrades into candle-aligned flow features and optionally
join them to the existing feature datasets.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    interval_to_timedelta,
    normalize_datetime_index,
    parse_csv,
    read_feature_columns,
    setup_logging,
    write_json,
    write_lines,
)


FLOW_FEATURES = [
    "aggtrade_count",
    "trade_count_proxy",
    "buy_aggressor_volume",
    "sell_aggressor_volume",
    "buy_sell_imbalance",
    "signed_volume",
    "signed_quote_volume",
    "avg_trade_size",
    "large_trade_count",
    "large_trade_volume",
    "large_trade_imbalance",
    "volume_burst",
    "trade_intensity",
    "aggressor_pressure",
    "cumulative_delta",
    "delta_change",
    "absorption_proxy",
]


def aggtrade_root(data_dir: Path, symbol: str) -> Path:
    return data_dir / "raw" / "binance" / "spot" / symbol / "aggTrades"


def load_aggtrades(data_dir: Path, symbol: str, start: str | None, end: str | None) -> pd.DataFrame:
    root = aggtrade_root(data_dir, symbol)
    paths = sorted(root.glob("date=*/**/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No aggTrade parquet partitions found under {root}")
    frames = []
    start_ts = pd.Timestamp(start, tz="UTC") if start else None
    end_ts = pd.Timestamp(end, tz="UTC") if end else None
    for path in paths:
        df = pd.read_parquet(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        if start_ts is not None:
            df = df[df["timestamp"] >= start_ts]
        if end_ts is not None:
            df = df[df["timestamp"] <= end_ts]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError("aggTrade partitions exist but no rows matched the requested time range.")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")
    return out


def add_trade_level_fields(trades: pd.DataFrame, large_quantile: float, threshold_window: int) -> pd.DataFrame:
    out = trades.copy()
    out["quote_quantity"] = out["price"] * out["quantity"]
    out["trade_count_proxy"] = (out["last_trade_id"] - out["first_trade_id"] + 1).clip(lower=1)
    out["is_buy_aggressor"] = ~out["is_buyer_maker"].astype(bool)
    out["signed_quantity"] = np.where(out["is_buy_aggressor"], out["quantity"], -out["quantity"])
    out["signed_quote_quantity"] = np.where(out["is_buy_aggressor"], out["quote_quantity"], -out["quote_quantity"])
    out["large_threshold"] = (
        out["quantity"].rolling(threshold_window, min_periods=max(1000, threshold_window // 20)).quantile(large_quantile).shift(1)
    )
    fallback = out["quantity"].expanding(min_periods=1000).quantile(large_quantile).shift(1)
    out["large_threshold"] = out["large_threshold"].fillna(fallback)
    out["is_large_trade"] = out["quantity"] >= out["large_threshold"]
    out["large_signed_quantity"] = np.where(out["is_large_trade"], out["signed_quantity"], 0.0)
    return out


def aggregate_to_timeframe(trades: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    freq = interval_to_timedelta(timeframe)
    t = trades.copy()
    t["open_time"] = t["timestamp"].dt.floor(freq)
    grouped = t.groupby("open_time", sort=True)

    out = pd.DataFrame(index=grouped.size().index)
    out.index = pd.DatetimeIndex(out.index, tz="UTC")
    out["aggtrade_count"] = grouped.size().astype("int64")
    out["trade_count_proxy"] = grouped["trade_count_proxy"].sum()
    out["buy_aggressor_volume"] = grouped.apply(lambda g: g.loc[g["is_buy_aggressor"], "quantity"].sum(), include_groups=False)
    out["sell_aggressor_volume"] = grouped.apply(lambda g: g.loc[~g["is_buy_aggressor"], "quantity"].sum(), include_groups=False)
    total_volume = out["buy_aggressor_volume"] + out["sell_aggressor_volume"]
    out["buy_sell_imbalance"] = (out["buy_aggressor_volume"] - out["sell_aggressor_volume"]) / (total_volume + 1e-12)
    out["signed_volume"] = grouped["signed_quantity"].sum()
    out["signed_quote_volume"] = grouped["signed_quote_quantity"].sum()
    out["avg_trade_size"] = grouped["quantity"].mean()
    out["large_trade_count"] = grouped["is_large_trade"].sum()
    out["large_trade_volume"] = grouped.apply(lambda g: g.loc[g["is_large_trade"], "quantity"].sum(), include_groups=False)
    out["large_trade_imbalance"] = grouped["large_signed_quantity"].sum() / (out["large_trade_volume"] + 1e-12)

    bars_per_hour = max(int(pd.Timedelta(hours=1) / freq), 1)
    out["volume_burst"] = total_volume / (total_volume.rolling(20, min_periods=5).mean().shift(1) + 1e-12)
    out["trade_intensity"] = out["aggtrade_count"] / max(float(freq / pd.Timedelta(minutes=1)), 1.0)
    out["aggressor_pressure"] = out["buy_sell_imbalance"].rolling(5, min_periods=2).mean()
    out["cumulative_delta"] = out["signed_volume"].cumsum()
    out["delta_change"] = out["signed_volume"].diff()
    out["absorption_proxy"] = out["volume_burst"] * (1.0 - out["buy_sell_imbalance"].abs())
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.reindex(columns=FLOW_FEATURES)
    out.index.name = "open_time"
    return out


def default_base_feature_path(timeframe: str) -> Path:
    if timeframe == "1m":
        return Path("data/features/adausdc_1m_features.parquet")
    return Path(f"data/features/adausdc_{timeframe}_features.parquet")


def default_feature_cols_path(feature_path: Path, timeframe: str) -> Path:
    candidate = feature_path.with_name(feature_path.stem + "_feature_columns.txt")
    if candidate.exists():
        return candidate
    if timeframe == "1m":
        return Path("data/features/adausdc_1m_features_feature_columns.txt")
    return candidate


def join_to_feature_dataset(flow: pd.DataFrame, timeframe: str, out_dir: Path) -> None:
    feature_path = default_base_feature_path(timeframe)
    if not feature_path.exists():
        logging.warning("Base feature path missing for %s: %s. Skipping join.", timeframe, feature_path)
        return
    base = normalize_datetime_index(pd.read_parquet(feature_path))
    joined = base.join(flow, how="left")
    for col in FLOW_FEATURES:
        if col in joined.columns:
            joined[col] = joined[col].fillna(0.0)

    out_path = out_dir / f"ADAUSDC_{timeframe}_with_aggtrade_features.parquet"
    ensure_dir(out_path.parent)
    joined.to_parquet(out_path)

    base_cols = read_feature_columns(default_feature_cols_path(feature_path, timeframe))
    model_cols = list(dict.fromkeys(base_cols + FLOW_FEATURES))
    write_lines(out_path.with_name(out_path.stem + "_feature_columns.txt"), model_cols)
    write_json(
        out_path.with_name(out_path.stem + "_feature_metadata.json"),
        {
            "base_feature_file": str(feature_path),
            "timeframe": timeframe,
            "n_rows": int(len(joined)),
            "n_flow_features": len(FLOW_FEATURES),
            "flow_features": FLOW_FEATURES,
            "notes": [
                "is_buyer_maker=true is treated as sell aggressor.",
                "Large trade threshold uses shifted rolling quantiles over aggTrades.",
                "Same-timeframe flow is aligned to the closed candle, matching the existing close-of-candle feature convention.",
            ],
        },
    )
    logging.info("Saved aggTrade-joined features to %s", out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build candle-aligned aggTrade flow features.")
    parser.add_argument("--symbol", type=str, default="ADAUSDC")
    parser.add_argument("--timeframes", type=str, default="1m,3m,5m,15m")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--flow-output-dir", type=Path, default=Path("data/features/aggtrade_flow"))
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--large-trade-quantile", type=float, default=0.95)
    parser.add_argument("--large-threshold-window", type=int, default=100_000)
    parser.add_argument("--join-features", action="store_true", default=True)
    parser.add_argument("--no-join-features", dest="join_features", action="store_false")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    trades = load_aggtrades(args.data_dir, args.symbol, args.start, args.end)
    logging.info("Loaded aggTrades rows=%d range=[%s, %s]", len(trades), trades["timestamp"].min(), trades["timestamp"].max())
    trades = add_trade_level_fields(trades, args.large_trade_quantile, args.large_threshold_window)

    for timeframe in parse_csv(args.timeframes):
        flow = aggregate_to_timeframe(trades, timeframe)
        flow_path = args.flow_output_dir / f"{args.symbol}_{timeframe}_aggtrade_flow_features.parquet"
        ensure_dir(flow_path.parent)
        flow.to_parquet(flow_path)
        logging.info("Saved %s rows=%d", flow_path, len(flow))
        if args.join_features and timeframe in {"1m", "5m"}:
            join_to_feature_dataset(flow, timeframe, args.features_dir)


if __name__ == "__main__":
    main()
