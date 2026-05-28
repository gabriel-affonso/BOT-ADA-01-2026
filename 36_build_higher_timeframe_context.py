#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build leakage-safe 1h/4h context for 5m/15m decision timestamps."""

from __future__ import annotations

import argparse
import logging
from functools import reduce

import numpy as np
import pandas as pd

from conditional_edge_utils import DEFAULT_TIMEFRAMES, REPORT_DIR, available_symbols, label_path, normalize_time_index, parse_csv, write_report
from edge_research_utils import ensure_dir, interval_to_minutes, setup_logging


HTF_WINDOWS = ["1h", "4h"]


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def htf_features_from_base(symbol: str, source_timeframe: str, htf: str) -> pd.DataFrame:
    base = normalize_time_index(pd.read_parquet(label_path(symbol, source_timeframe), columns=["open", "high", "low", "close", "volume", "quote_volume"]))
    ohlc = base.resample(htf, label="right", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
    )
    ohlc = ohlc.dropna(subset=["open", "high", "low", "close"])
    close = ohlc["close"]
    ret = close.pct_change()
    out = pd.DataFrame(index=ohlc.index)
    prefix = f"{htf}_"
    out[prefix + "close"] = close
    out[prefix + "ret_1"] = close.pct_change(1)
    out[prefix + "ret_3"] = close.pct_change(3)
    out[prefix + "ret_6"] = close.pct_change(6)
    out[prefix + "ret_12"] = close.pct_change(12)
    out[prefix + "realized_vol_12"] = ret.rolling(12, min_periods=6).std()
    out[prefix + "realized_vol_48"] = ret.rolling(48, min_periods=24).std()
    tr = pd.concat(
        [
            (ohlc["high"] - ohlc["low"]) / close.shift(1),
            (ohlc["high"] / close.shift(1) - 1.0).abs(),
            (ohlc["low"] / close.shift(1) - 1.0).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out[prefix + "atr_pct_14"] = tr.rolling(14, min_periods=7).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    out[prefix + "dist_ema21"] = close / ema21 - 1.0
    out[prefix + "dist_ema50"] = close / ema50 - 1.0
    out[prefix + "ema21_slope_3"] = ema21.pct_change(3)
    out[prefix + "ema50_slope_3"] = ema50.pct_change(3)
    out[prefix + "trend_score"] = np.sign(out[prefix + "dist_ema21"]).fillna(0) + np.sign(out[prefix + "ema21_slope_3"]).fillna(0) + np.sign(ema21 / ema50 - 1.0).fillna(0)
    out[prefix + "rsi14"] = rsi(close, 14)
    mid = close.rolling(20, min_periods=10).mean()
    sd = close.rolling(20, min_periods=10).std()
    out[prefix + "bb_width20"] = (4 * sd) / mid.replace(0, np.nan)
    out[prefix + "bb_width20_pct120"] = out[prefix + "bb_width20"].rolling(120, min_periods=40).rank(pct=True)
    out[prefix + "range_position_20"] = (close - ohlc["low"].rolling(20, min_periods=10).min()) / (
        ohlc["high"].rolling(20, min_periods=10).max() - ohlc["low"].rolling(20, min_periods=10).min()
    ).replace(0, np.nan)
    out[prefix + "breakout_high_20"] = (close >= ohlc["high"].rolling(20, min_periods=10).max().shift(1)).astype("int8")
    out[prefix + "drawdown_50"] = close / close.rolling(50, min_periods=20).max() - 1.0
    out[prefix + "volume_rel_20"] = ohlc["quote_volume"] / ohlc["quote_volume"].rolling(20, min_periods=10).mean()
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def merge_htf_context(symbol: str, base_timeframe: str, htf_by_symbol: dict[tuple[str, str], pd.DataFrame]) -> pd.DataFrame:
    base = normalize_time_index(pd.read_parquet(label_path(symbol, base_timeframe), columns=["close"]))
    out = pd.DataFrame({"timestamp": base.index, "symbol": symbol, "timeframe": base_timeframe, "base_close": base["close"].astype("float32").to_numpy()})
    for htf in HTF_WINDOWS:
        own = htf_by_symbol[(symbol, htf)].reset_index().rename(columns={"timestamp": "htf_close_time"})
        own = own.rename(columns={c: f"pair_{c}" for c in own.columns if c != "htf_close_time"})
        out = pd.merge_asof(out.sort_values("timestamp"), own.sort_values("htf_close_time"), left_on="timestamp", right_on="htf_close_time", direction="backward")
        out = out.rename(columns={"htf_close_time": f"{htf}_pair_close_time"})
        for ctx_symbol, ctx_name in [("BTCUSDC", "btc"), ("ETHUSDC", "eth")]:
            if (ctx_symbol, htf) not in htf_by_symbol:
                continue
            ctx = htf_by_symbol[(ctx_symbol, htf)].reset_index().rename(columns={"timestamp": "htf_close_time"})
            keep = [c for c in ctx.columns if c == "htf_close_time" or c.endswith(("ret_3", "ret_6", "ret_12", "trend_score", "realized_vol_12", "bb_width20_pct120"))]
            ctx = ctx[keep].rename(columns={c: f"{ctx_name}_{c}" for c in keep if c != "htf_close_time"})
            out = pd.merge_asof(out.sort_values("timestamp"), ctx.sort_values("htf_close_time"), left_on="timestamp", right_on="htf_close_time", direction="backward")
            out = out.drop(columns=["htf_close_time"])
        pair_ret = f"pair_{htf}_ret_3"
        btc_ret = f"btc_{htf}_ret_3"
        eth_ret = f"eth_{htf}_ret_3"
        if pair_ret in out.columns and btc_ret in out.columns:
            out[f"{htf}_pair_minus_btc_ret3"] = out[pair_ret] - out[btc_ret]
        if pair_ret in out.columns and eth_ret in out.columns:
            out[f"{htf}_pair_minus_eth_ret3"] = out[pair_ret] - out[eth_ret]
        pair_trend = f"pair_{htf}_trend_score"
        btc_trend = f"btc_{htf}_trend_score"
        if pair_trend in out.columns and btc_trend in out.columns:
            out[f"{htf}_pair_btc_trend_alignment"] = np.sign(out[pair_trend]) == np.sign(out[btc_trend])
    if "pair_1h_trend_score" in out.columns and "pair_4h_trend_score" in out.columns:
        out["pair_1h_4h_trend_alignment"] = np.sign(out["pair_1h_trend_score"]) == np.sign(out["pair_4h_trend_score"])
        out["pair_15m_1h_momentum_divergence"] = np.sign(base["close"].pct_change(max(1, 15 // interval_to_minutes(base_timeframe))).reindex(base.index).to_numpy()) != np.sign(out["pair_1h_ret_3"])
    return out


def add_cross_sectional_htf_ranks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["pair_1h_ret_3", "pair_4h_ret_3", "1h_pair_minus_btc_ret3", "4h_pair_minus_btc_ret3", "pair_1h_volume_rel_20", "pair_4h_volume_rel_20"]:
        if col in out.columns:
            out[col + "_rank_pct"] = out.groupby(["timeframe", "timestamp"])[col].rank(pct=True).astype("float32")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default="")
    parser.add_argument("--timeframes", default=",".join(DEFAULT_TIMEFRAMES))
    parser.add_argument("--max-symbols", type=int, default=0)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    timeframes = [x.lower() for x in parse_csv(args.timeframes)]
    symbols = parse_csv(args.symbols) or available_symbols(timeframes)
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
    source_timeframe = "15m"
    htf_by_symbol = {}
    for symbol in sorted(set(symbols + ["BTCUSDC", "ETHUSDC"])):
        if not label_path(symbol, source_timeframe).exists():
            continue
        for htf in HTF_WINDOWS:
            logging.info("Building %s features for %s from %s", htf, symbol, source_timeframe)
            htf_by_symbol[(symbol, htf)] = htf_features_from_base(symbol, source_timeframe, htf)

    frames = []
    for timeframe in timeframes:
        for symbol in symbols:
            if not label_path(symbol, timeframe).exists() or (symbol, "1h") not in htf_by_symbol:
                continue
            logging.info("Merging HTF context for %s %s", symbol, timeframe)
            frames.append(merge_htf_context(symbol, timeframe, htf_by_symbol))
    if not frames:
        raise SystemExit("No HTF context frames built.")
    out = add_cross_sectional_htf_ranks(pd.concat(frames, ignore_index=True))
    bool_cols = [c for c in out.columns if out[c].dtype == bool]
    for col in bool_cols:
        out[col] = out[col].astype("int8")
    float_cols = out.select_dtypes(include=["float64"]).columns
    out[float_cols] = out[float_cols].astype("float32")
    out.to_parquet(REPORT_DIR / "htf_context_dataset.parquet", index=False, compression="zstd")

    summary = out.groupby(["timeframe", "symbol"], as_index=False).agg(rows=("timestamp", "size"), start=("timestamp", "min"), end=("timestamp", "max"))
    summary.to_csv(REPORT_DIR / "htf_context_summary.csv", index=False)
    lines = [
        "Conditional Edge Discovery - Higher Timeframe Context Report",
        "",
        f"Rows: {len(out):,}",
        f"Symbols: {out['symbol'].nunique()}",
        f"Base timeframes: {', '.join(sorted(out['timeframe'].unique()))}",
        "HTF windows: 1h, 4h",
        "",
        "Leakage control: HTF candles are resampled with close-time labels and merged with merge_asof(direction='backward'), so each 5m/15m timestamp only sees the most recently closed 1h/4h candle.",
        "",
        "Context families: trend alignment, momentum divergence, BTC/ETH relative strength, HTF volatility/compression, HTF RSI, HTF EMA distance, HTF volume, cross-sectional HTF ranks.",
    ]
    write_report(REPORT_DIR / "HTF_CONTEXT_REPORT.txt", lines)


if __name__ == "__main__":
    main()
