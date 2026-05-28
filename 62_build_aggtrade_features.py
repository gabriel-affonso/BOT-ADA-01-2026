#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build microstructure features from Binance Spot aggTrades.

Features are computed on closed time windows and saved per symbol/window under:
    data/aggtrades/features/SOLUSDC_5s_features.parquet

Aggressor direction:
  is_buyer_maker = true  -> seller was taker -> sell aggressor volume
  is_buyer_maker = false -> buyer was taker  -> buy aggressor volume
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd

from edge_research_utils import ensure_dir, setup_logging


DEFAULT_SYMBOLS = ["SOLUSDC", "BTCUSDC", "ETHUSDC", "XRPUSDC", "ADAUSDC", "DOGEUSDC", "BNBUSDC"]
DEFAULT_WINDOWS = ["5s", "10s", "30s", "60s", "180s"]


def parse_csv(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def symbol_root(data_dir: Path, symbol: str) -> Path:
    return data_dir / "raw" / f"symbol={symbol.upper()}"


def load_raw_aggtrades(data_dir: Path, symbol: str, start: str | None, end: str | None) -> pd.DataFrame:
    root = symbol_root(data_dir, symbol)
    paths = sorted(root.glob("date=*/aggtrades.parquet"))
    if not paths:
        raise FileNotFoundError(f"No raw aggTrade parquet partitions found under {root}")
    start_ts = pd.Timestamp(start, tz="UTC") if start else None
    end_ts = pd.Timestamp(end, tz="UTC") if end else None
    frames = []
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
        raise ValueError(f"Raw aggTrade partitions exist for {symbol}, but no rows matched the requested range.")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")
    out["symbol"] = symbol.upper()
    return out


def add_trade_fields(trades: pd.DataFrame, large_quantile: float, large_window: int) -> pd.DataFrame:
    out = trades.copy()
    out["price"] = pd.to_numeric(out["price"], errors="coerce").astype("float64")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce").astype("float64")
    out = out.dropna(subset=["timestamp", "price", "quantity"])
    out = out[out["quantity"] > 0].copy()
    out["quote_quantity"] = out["price"] * out["quantity"]
    out["is_buy_aggressor"] = ~out["is_buyer_maker"].astype(bool)
    out["buy_volume"] = np.where(out["is_buy_aggressor"], out["quantity"], 0.0)
    out["sell_volume"] = np.where(out["is_buy_aggressor"], 0.0, out["quantity"])
    out["signed_volume"] = out["buy_volume"] - out["sell_volume"]
    out["signed_quote_volume"] = out["signed_volume"] * out["price"]
    out["trade_count_proxy"] = (
        pd.to_numeric(out["last_trade_id"], errors="coerce") - pd.to_numeric(out["first_trade_id"], errors="coerce") + 1
    ).clip(lower=1)
    out["trade_count_proxy"] = out["trade_count_proxy"].fillna(1).astype("int64")
    threshold = (
        out["quantity"].rolling(large_window, min_periods=max(100, large_window // 20)).quantile(large_quantile).shift(1)
    )
    fallback = out["quantity"].expanding(min_periods=500).quantile(large_quantile).shift(1)
    out["large_threshold"] = threshold.fillna(fallback)
    out["is_large_trade"] = out["quantity"] >= out["large_threshold"]
    return out


def zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    mean = series.rolling(window, min_periods=min_periods).mean().shift(1)
    std = series.rolling(window, min_periods=min_periods).std(ddof=0).shift(1)
    return (series - mean) / (std + 1e-12)


def rolling_quantile(series: pd.Series, window: int, q: float, min_periods: int) -> pd.Series:
    return series.rolling(window, min_periods=min_periods).quantile(q).shift(1)


def aggregate_window(trades: pd.DataFrame, window: str, baseline_windows: int) -> pd.DataFrame:
    freq = pd.Timedelta(window)
    t = trades.copy()
    t["window_start"] = t["timestamp"].dt.floor(freq)
    grouped = t.groupby("window_start", sort=True)

    out = pd.DataFrame(index=grouped.size().index)
    out.index = pd.DatetimeIndex(out.index, tz="UTC")
    out.index.name = "window_start"
    out["window_end"] = out.index + freq
    out["symbol"] = str(t["symbol"].iloc[0])
    out["window"] = window
    out["open_price"] = grouped["price"].first()
    out["high_price"] = grouped["price"].max()
    out["low_price"] = grouped["price"].min()
    out["close_price"] = grouped["price"].last()
    out["total_volume"] = grouped["quantity"].sum()
    out["quote_volume"] = grouped["quote_quantity"].sum()
    out["buy_volume"] = grouped["buy_volume"].sum()
    out["sell_volume"] = grouped["sell_volume"].sum()
    out["delta_volume"] = out["buy_volume"] - out["sell_volume"]
    out["imbalance"] = out["delta_volume"] / (out["total_volume"] + 1e-12)
    out["cvd"] = out["delta_volume"].cumsum()
    out["cvd_slope"] = out["cvd"].diff()
    out["trade_count"] = grouped.size().astype("int64")
    out["trade_count_proxy"] = grouped["trade_count_proxy"].sum().astype("int64")
    out["buy_trade_count"] = grouped["is_buy_aggressor"].sum().astype("int64")
    out["sell_trade_count"] = out["trade_count"] - out["buy_trade_count"]
    out["avg_trade_size"] = grouped["quantity"].mean()
    out["max_trade_size"] = grouped["quantity"].max()
    out["large_trade_count"] = grouped["is_large_trade"].sum().astype("int64")
    out["large_trade_volume"] = grouped.apply(lambda g: g.loc[g["is_large_trade"], "quantity"].sum(), include_groups=False)
    out["large_trade_share"] = out["large_trade_volume"] / (out["total_volume"] + 1e-12)
    out["large_trade_delta"] = grouped.apply(
        lambda g: g.loc[g["is_large_trade"], "signed_volume"].sum(), include_groups=False
    )
    out["price_change"] = out["close_price"] / out["open_price"] - 1.0
    out["price_range"] = out["high_price"] / out["low_price"] - 1.0
    out["abs_price_change_bps"] = out["price_change"].abs() * 10_000.0
    out["volume_per_price_move"] = out["total_volume"] / (out["abs_price_change_bps"] + 0.1)
    out["delta_per_price_move"] = out["delta_volume"].abs() / (out["abs_price_change_bps"] + 0.1)
    out["implicit_spread_bps"] = out["price_range"] * 10_000.0
    out["rolling_volatility"] = out["price_change"].rolling(max(10, baseline_windows // 4), min_periods=10).std().shift(1)

    min_periods = max(20, baseline_windows // 5)
    out["volume_zscore"] = zscore(out["total_volume"], baseline_windows, min_periods)
    out["trade_count_zscore"] = zscore(out["trade_count"], baseline_windows, min_periods)
    out["imbalance_zscore"] = zscore(out["imbalance"], baseline_windows, min_periods)
    out["delta_zscore"] = zscore(out["delta_volume"], baseline_windows, min_periods)
    out["price_change_zscore"] = zscore(out["price_change"], baseline_windows, min_periods)
    out["flow_acceleration"] = out["delta_volume"] - out["delta_volume"].rolling(3, min_periods=2).mean().shift(1)
    out["flow_acceleration_zscore"] = zscore(out["flow_acceleration"], baseline_windows, min_periods)
    out["burst_score"] = np.nanmax(
        np.vstack(
            [
                out["volume_zscore"].to_numpy(float),
                out["trade_count_zscore"].to_numpy(float),
                out["delta_zscore"].abs().to_numpy(float),
            ]
        ),
        axis=0,
    )
    out["absorption_score"] = (
        out["delta_zscore"].abs().clip(lower=0)
        * out["volume_zscore"].clip(lower=0)
        / (out["abs_price_change_bps"] + 1.0)
    )

    breakout_window = max(6, int(pd.Timedelta(minutes=5) / freq))
    out["recent_high"] = out["high_price"].rolling(breakout_window, min_periods=2).max().shift(1)
    out["recent_low"] = out["low_price"].rolling(breakout_window, min_periods=2).min().shift(1)
    out["recent_high_breakout"] = out["close_price"] > out["recent_high"]
    out["recent_low_breakout"] = out["close_price"] < out["recent_low"]
    out["positive_displacement"] = out["price_change"] > (out["rolling_volatility"].fillna(0.0) * 0.25)
    out["negative_displacement"] = out["price_change"] < -(out["rolling_volatility"].fillna(0.0) * 0.25)

    out["buy_imbalance_q90"] = rolling_quantile(out["imbalance"], baseline_windows, 0.90, min_periods)
    out["sell_imbalance_q10"] = rolling_quantile(out["imbalance"], baseline_windows, 0.10, min_periods)
    out["volume_q80"] = rolling_quantile(out["total_volume"], baseline_windows, 0.80, min_periods)
    out["spread_q90"] = rolling_quantile(out["implicit_spread_bps"], baseline_windows, 0.90, min_periods)
    out["burst_q95"] = rolling_quantile(out["burst_score"], baseline_windows, 0.95, min_periods)
    out["absorption_q90"] = rolling_quantile(out["absorption_score"], baseline_windows, 0.90, min_periods)

    is_burst = out["burst_score"] >= out["burst_q95"]
    last_burst_index = pd.Series(np.where(is_burst, np.arange(len(out)), np.nan), index=out.index).ffill()
    out["time_since_last_burst"] = (np.arange(len(out)) - last_burst_index).astype(float)
    out.loc[last_burst_index.isna(), "time_since_last_burst"] = np.nan
    out["continuation_after_burst"] = np.where(
        out["delta_volume"].shift(1) > 0,
        out["price_change"],
        np.where(out["delta_volume"].shift(1) < 0, -out["price_change"], np.nan),
    )

    ordered = [
        "symbol",
        "window",
        "window_end",
        "open_price",
        "high_price",
        "low_price",
        "close_price",
        "total_volume",
        "quote_volume",
        "buy_volume",
        "sell_volume",
        "delta_volume",
        "imbalance",
        "cvd",
        "cvd_slope",
        "trade_count",
        "trade_count_proxy",
        "buy_trade_count",
        "sell_trade_count",
        "avg_trade_size",
        "max_trade_size",
        "large_trade_count",
        "large_trade_volume",
        "large_trade_share",
        "large_trade_delta",
        "price_change",
        "price_range",
        "implicit_spread_bps",
        "volume_per_price_move",
        "delta_per_price_move",
        "absorption_score",
        "burst_score",
        "flow_acceleration",
        "flow_acceleration_zscore",
        "imbalance_zscore",
        "delta_zscore",
        "volume_zscore",
        "trade_count_zscore",
        "price_change_zscore",
        "rolling_volatility",
        "recent_high",
        "recent_low",
        "recent_high_breakout",
        "recent_low_breakout",
        "positive_displacement",
        "negative_displacement",
        "buy_imbalance_q90",
        "sell_imbalance_q10",
        "volume_q80",
        "spread_q90",
        "burst_q95",
        "absorption_q90",
        "time_since_last_burst",
        "continuation_after_burst",
    ]
    return out.replace([np.inf, -np.inf], np.nan).reindex(columns=ordered)


def write_gap_summary(trades: pd.DataFrame, out_dir: Path, symbol: str) -> None:
    ids = pd.to_numeric(trades["aggregate_trade_id"], errors="coerce").dropna().astype("int64").sort_values()
    rows = []
    prev = None
    for value in ids:
        value = int(value)
        if prev is not None and value - prev > 1:
            rows.append({"symbol": symbol, "gap_after_id": prev, "next_id": value, "missing_ids": value - prev - 1})
        prev = value
    report = pd.DataFrame(rows)
    path = out_dir / "reports" / f"{symbol}_feature_input_gap_report.csv"
    ensure_dir(path.parent)
    report.to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build second-level aggTrade microstructure features.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--windows", type=str, default=",".join(DEFAULT_WINDOWS))
    parser.add_argument("--data-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--large-trade-quantile", type=float, default=0.95)
    parser.add_argument("--large-trade-window", type=int, default=100_000)
    parser.add_argument("--baseline-windows", type=int, default=720)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    for symbol in parse_csv(args.symbols):
        trades = load_raw_aggtrades(args.data_dir, symbol, args.start, args.end)
        logging.info("Loaded %s raw aggTrades rows=%d range=[%s,%s]", symbol, len(trades), trades["timestamp"].min(), trades["timestamp"].max())
        write_gap_summary(trades, args.data_dir, symbol)
        trades = add_trade_fields(trades, args.large_trade_quantile, args.large_trade_window)
        for window in parse_csv(args.windows):
            features = aggregate_window(trades, window, args.baseline_windows)
            path = args.data_dir / "features" / f"{symbol}_{window}_features.parquet"
            ensure_dir(path.parent)
            features.to_parquet(path)
            logging.info("Saved %s rows=%d", path, len(features))


if __name__ == "__main__":
    main()
