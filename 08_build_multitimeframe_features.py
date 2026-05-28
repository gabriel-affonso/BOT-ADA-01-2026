#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_build_multitimeframe_features.py

Append closed 15m/1h context features to a 1m or 5m execution dataset.

Critical alignment rule:
    For an execution candle timestamp t, only context candles whose close time
    is <= t are joined.  A 15m candle opening at 10:00 is not available for
    10:07 execution; the latest available 15m candle is the one opening 09:45.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from edge_research_utils import (
    average_true_range,
    causal_join_by_available_at,
    ensure_dir,
    interval_to_timedelta,
    normalize_datetime_index,
    parse_csv,
    read_feature_columns,
    read_kline_parquet,
    setup_logging,
    write_json,
    write_lines,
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


def default_feature_path(symbol: str, timeframe: str, features_dir: Path) -> Path:
    return features_dir / f"{symbol.lower()}_{timeframe}_features.parquet"


def raw_path(symbol: str, timeframe: str, base_dir: Path) -> Path:
    return base_dir / symbol / timeframe / f"{symbol}_{timeframe}_klines.parquet"


def load_or_resample_context(symbol: str, timeframe: str, base_dir: Path) -> pd.DataFrame:
    path = raw_path(symbol, timeframe, base_dir)
    if path.exists():
        return read_kline_parquet(path)

    source = raw_path(symbol, "1m", base_dir)
    logging.info("%s not found; deriving %s %s context from %s.", path, symbol, timeframe, source)
    df = read_kline_parquet(source)
    freq = interval_to_timedelta(timeframe)
    available = {k: v for k, v in AGGREGATION.items() if k in df.columns}
    out = df.resample(freq, label="left", closed="left", origin="epoch").agg(available)
    expected = int(freq / pd.Timedelta(minutes=1))
    counts = df["close"].resample(freq, label="left", closed="left", origin="epoch").count()
    out = out.loc[counts == expected].dropna(subset=["open", "high", "low", "close"]).copy()
    out["open_time"] = out.index
    out["close_time"] = out.index + freq - pd.Timedelta(milliseconds=1)
    out["symbol"] = symbol
    out["interval"] = timeframe
    return out


def build_context_features(asset: pd.DataFrame, btc: pd.DataFrame | None, timeframe: str) -> pd.DataFrame:
    close = asset["close"]
    high = asset["high"]
    low = asset["low"]
    prefix = f"ctx_{timeframe}_"
    out = pd.DataFrame(index=asset.index)

    for w in [9, 21, 50]:
        out[f"{prefix}ema_{w}"] = close.ewm(span=w, adjust=False, min_periods=w).mean()

    out[f"{prefix}ema_spread_9_21"] = out[f"{prefix}ema_9"] / out[f"{prefix}ema_21"] - 1
    out[f"{prefix}ema_spread_21_50"] = out[f"{prefix}ema_21"] / out[f"{prefix}ema_50"] - 1
    out[f"{prefix}close_to_ema_21"] = close / out[f"{prefix}ema_21"] - 1
    out[f"{prefix}close_to_ema_50"] = close / out[f"{prefix}ema_50"] - 1
    out[f"{prefix}slope_ema_21"] = out[f"{prefix}ema_21"].pct_change(3)
    out[f"{prefix}slope_ema_50"] = out[f"{prefix}ema_50"].pct_change(3)

    out[f"{prefix}atr"] = average_true_range(asset, window=14)
    out[f"{prefix}atr_pct"] = out[f"{prefix}atr"] / close
    logret = np.log(close / close.shift(1))
    out[f"{prefix}realized_volatility"] = logret.rolling(20, min_periods=20).std()
    rv_slow = logret.rolling(60, min_periods=60).std()

    mid = close.rolling(20, min_periods=20).mean()
    sd = close.rolling(20, min_periods=20).std()
    out[f"{prefix}bollinger_width"] = (4 * sd) / (mid + 1e-12)
    out[f"{prefix}volatility_expansion_ratio"] = out[f"{prefix}realized_volatility"] / (rv_slow + 1e-12)

    recent_high = high.rolling(20, min_periods=20).max()
    recent_low = low.rolling(20, min_periods=20).min()
    sign_ret = np.sign(close.pct_change())
    out[f"{prefix}trend_strength"] = out[f"{prefix}ema_spread_21_50"].abs()
    out[f"{prefix}directional_persistence"] = sign_ret.rolling(10, min_periods=10).sum() / 10
    out[f"{prefix}compression_score"] = 1.0 / (out[f"{prefix}bollinger_width"] + 1e-12)
    out[f"{prefix}range_position"] = (close - recent_low) / ((recent_high - recent_low) + 1e-12)
    out[f"{prefix}distance_to_recent_high"] = close / recent_high - 1
    out[f"{prefix}distance_to_recent_low"] = close / recent_low - 1

    if btc is not None and not btc.empty:
        aligned_btc = btc[["close"]].rename(columns={"close": "btc_close"}).reindex(asset.index).ffill()
        btc_close = aligned_btc["btc_close"]
        asset_ret = close.pct_change()
        btc_ret = btc_close.pct_change()
        if timeframe == "15m":
            out[f"{prefix}btc_return_15m"] = btc_ret
        if timeframe == "1h":
            out[f"{prefix}btc_return_1h"] = btc_ret
        out[f"{prefix}alpha_return_1p"] = asset_ret - btc_ret
        for w in [15, 30, 60]:
            out[f"{prefix}alpha_return_{w}p"] = close.pct_change(w) - btc_close.pct_change(w)
            out[f"{prefix}rolling_corr_btc_{w}"] = asset_ret.rolling(w, min_periods=w).corr(btc_ret)
        btc_ema21 = btc_close.ewm(span=21, adjust=False, min_periods=21).mean()
        btc_ema50 = btc_close.ewm(span=50, adjust=False, min_periods=50).mean()
        out[f"{prefix}btc_trend_regime"] = np.select(
            [btc_ema21 > btc_ema50, btc_ema21 < btc_ema50],
            [1, -1],
            default=0,
        ).astype("int8")

    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def causal_join_context(exec_df: pd.DataFrame, ctx_df: pd.DataFrame, context_timeframe: str) -> pd.DataFrame:
    return causal_join_by_available_at(exec_df, ctx_df, context_timeframe)


def discover_symbols(base_dir: Path, limit: int) -> List[str]:
    symbols = sorted(p.name.upper() for p in base_dir.iterdir() if p.is_dir() and p.name.upper().endswith("USDC"))
    preferred = [s for s in symbols if s != "BTCUSDC"] + (["BTCUSDC"] if "BTCUSDC" in symbols else [])
    return preferred[:limit]


def build_cross_sectional_rank_features(
    symbols: List[str],
    base_dir: Path,
    timeframe: str = "5m",
    momentum_periods: int = 12,
    volatility_periods: int = 12,
) -> pd.DataFrame:
    frames = []
    for symbol in symbols:
        try:
            df = load_or_resample_context(symbol, timeframe, base_dir)
        except FileNotFoundError:
            logging.warning("Skipping %s in cross-sectional rank: no %s data.", symbol, timeframe)
            continue
        close = pd.to_numeric(df["close"], errors="coerce")
        logret = np.log(close / close.shift(1))
        momentum = close.pct_change(momentum_periods)
        volatility = logret.rolling(volatility_periods, min_periods=volatility_periods).std()
        score = momentum / (volatility * np.sqrt(momentum_periods) + 1e-12)
        frames.append(pd.DataFrame({"timestamp": df.index, "symbol": symbol, "xsec_momentum_vol_score": score.to_numpy(float)}))

    if not frames:
        raise ValueError("No symbol data available for cross-sectional ranking.")

    stacked = pd.concat(frames, ignore_index=True).dropna(subset=["xsec_momentum_vol_score"])
    stacked["xsec_rank_1h_mom_vol"] = stacked.groupby("timestamp")["xsec_momentum_vol_score"].rank(
        method="first",
        ascending=False,
    )
    stacked["xsec_rank_pct_1h_mom_vol"] = stacked.groupby("timestamp")["xsec_momentum_vol_score"].rank(
        pct=True,
        ascending=True,
    )
    return stacked


def symbol_rank_frame(ranks: pd.DataFrame, symbol: str) -> pd.DataFrame:
    out = ranks[ranks["symbol"] == symbol].copy()
    if out.empty:
        raise ValueError(f"Cross-sectional rank has no rows for {symbol}.")
    out = out.set_index("timestamp").sort_index()
    return out[["xsec_momentum_vol_score", "xsec_rank_1h_mom_vol", "xsec_rank_pct_1h_mom_vol"]]


def attach_label_columns(features: pd.DataFrame, symbol: str, execution_timeframe: str, labels_dir: Path, out_path: Path) -> None:
    lower_path = labels_dir / f"{symbol.lower()}_{execution_timeframe}_labeled.parquet"
    upper_path = labels_dir / f"{symbol.upper()}_{execution_timeframe}_labeled.parquet"
    label_path = lower_path if lower_path.exists() else upper_path
    if not label_path.exists():
        logging.warning("No label source found for %s; skipping labeled output.", execution_timeframe)
        return

    schema_cols = pq.ParquetFile(label_path).schema.names
    label_cols = [
        c
        for c in schema_cols
        if c.startswith(("target_", "label_valid_", "tp_first_", "sl_first_", "neither_", "ambiguous_", "time_to_event_", "event_type_", "future_"))
    ]
    labels = normalize_datetime_index(pd.read_parquet(label_path, columns=label_cols))
    joined = features.join(labels[label_cols], how="left")
    ensure_dir(out_path.parent)
    joined.to_parquet(out_path)
    logging.info("Saved labeled multi-timeframe dataset to %s", out_path)


def build_one(
    symbol: str,
    execution_timeframe: str,
    context_timeframes: List[str],
    symbols: List[str],
    base_dir: Path,
    features_dir: Path,
    labels_dir: Path,
    drop_context_nans: bool,
    add_cross_sectional_rank: bool,
    rank_timeframe: str,
) -> None:
    symbol = symbol.upper()
    feature_path = default_feature_path(symbol, execution_timeframe, features_dir)
    feature_cols_path = feature_path.with_name(feature_path.stem + "_feature_columns.txt")

    exec_df = normalize_datetime_index(pd.read_parquet(feature_path))
    base_feature_cols = read_feature_columns(feature_cols_path)
    original_rows = len(exec_df)
    added_cols: List[str] = []

    logging.info(
        "Execution %s base rows=%d range=[%s, %s]",
        execution_timeframe,
        len(exec_df),
        exec_df.index.min(),
        exec_df.index.max(),
    )

    for ctx_tf in context_timeframes:
        asset_ctx = load_or_resample_context(symbol, ctx_tf, base_dir)
        btc_ctx = load_or_resample_context("BTCUSDC", ctx_tf, base_dir)
        ctx_features = build_context_features(asset_ctx, btc_ctx, ctx_tf)
        ctx_cols = list(ctx_features.columns)
        exec_df = causal_join_context(exec_df, ctx_features, ctx_tf)
        added_cols.extend(ctx_cols)
        logging.info("Attached %d context columns from %s.", len(ctx_cols), ctx_tf)

    if add_cross_sectional_rank:
        rank_symbols = symbols or discover_symbols(base_dir, limit=20)
        ranks = build_cross_sectional_rank_features(rank_symbols, base_dir, timeframe=rank_timeframe)
        rank_features = symbol_rank_frame(ranks, symbol)
        rank_cols = list(rank_features.columns)
        exec_df = causal_join_context(exec_df, rank_features, rank_timeframe)
        added_cols.extend(rank_cols)
        logging.info("Attached cross-sectional rank columns for %s using %d symbols.", symbol, len(rank_symbols))

    if drop_context_nans:
        before = len(exec_df)
        exec_df = exec_df.dropna(subset=added_cols).copy()
        logging.info("Dropped %d rows with context warm-up NaNs.", before - len(exec_df))

    ctx_suffix = "_".join(context_timeframes)
    out_path = features_dir / f"{symbol}_{execution_timeframe}_with_{ctx_suffix}_context.parquet"
    ensure_dir(out_path.parent)
    exec_df.to_parquet(out_path)

    model_cols = list(dict.fromkeys(base_feature_cols + added_cols))
    write_lines(out_path.with_name(out_path.stem + "_feature_columns.txt"), model_cols)
    write_json(
        out_path.with_name(out_path.stem + "_feature_metadata.json"),
        {
            "execution_timeframe": execution_timeframe,
            "symbol": symbol,
            "context_timeframes": context_timeframes,
            "cross_sectional_rank_timeframe": rank_timeframe if add_cross_sectional_rank else None,
            "cross_sectional_rank_symbols": rank_symbols if add_cross_sectional_rank else [],
            "rows_before_context": int(original_rows),
            "rows_after_context": int(len(exec_df)),
            "n_base_features": int(len(base_feature_cols)),
            "n_context_features": int(len(added_cols)),
            "n_total_features": int(len(model_cols)),
            "causal_alignment": "merge_asof on context open_time + context duration <= execution open_time",
            "output": str(out_path),
        },
    )

    labeled_out = labels_dir / f"{symbol}_{execution_timeframe}_with_{ctx_suffix}_context_labeled.parquet"
    attach_label_columns(exec_df, symbol, execution_timeframe, labels_dir, labeled_out)
    write_lines(labeled_out.with_name(labeled_out.stem.replace("_labeled", "") + "_model_columns.txt"), model_cols)
    logging.info("Saved multi-timeframe features to %s", out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build causal multi-timeframe context features.")
    parser.add_argument("--execution-timeframes", type=str, default="1m,5m")
    parser.add_argument("--context-timeframes", type=str, default="15m,1h")
    parser.add_argument("--symbol", type=str, default="ADAUSDC")
    parser.add_argument("--symbols", type=str, default="", help="CSV universe for cross-sectional ranking. Defaults to first 20 USDC symbols.")
    parser.add_argument("--base-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--rank-timeframe", type=str, default="5m")
    parser.add_argument("--no-cross-sectional-rank", action="store_true")
    parser.add_argument("--keep-context-nans", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    context_timeframes = parse_csv(args.context_timeframes)
    symbols = parse_csv(args.symbols)
    for execution_timeframe in parse_csv(args.execution_timeframes):
        build_one(
            symbol=args.symbol,
            execution_timeframe=execution_timeframe,
            context_timeframes=context_timeframes,
            symbols=symbols,
            base_dir=args.base_dir,
            features_dir=args.features_dir,
            labels_dir=args.labels_dir,
            drop_context_nans=not args.keep_context_nans,
            add_cross_sectional_rank=not args.no_cross_sectional_rank,
            rank_timeframe=args.rank_timeframe,
        )


if __name__ == "__main__":
    main()
