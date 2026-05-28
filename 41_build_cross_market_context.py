#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
41_build_cross_market_context.py

Merge symbol intraday features with causal BTC/ETH context and market breadth.

Outputs:
    data/features_cross_market/<symbol>_<timeframe>_cross_market_features.parquet
    data/features_cross_market/<symbol>_<timeframe>_cross_market_feature_columns.txt
    reports/cross_market_context_summary.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cross_market_intraday_utils import (
    CUSTOM_TIMEFRAMES,
    DEFAULT_SYMBOLS,
    cross_feature_columns_path,
    cross_feature_path,
    ensure_dir,
    feature_columns_path,
    feature_path,
    parse_csv,
    read_feature_columns,
    setup_logging,
    write_lines,
)


def load_feature_frame(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "open_time" in df.columns:
        df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
        df = df.set_index("open_time")
    elif not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{path} needs open_time or DatetimeIndex")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df.sort_index()


def select_context(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    mapping = {
        "log_return_1": f"{prefix}_log_return_1",
        "cumulative_return_5": f"{prefix}_cumulative_return_5",
        "cumulative_return_10": f"{prefix}_cumulative_return_10",
        "cumulative_return_20": f"{prefix}_cumulative_return_20",
        "rolling_vol_20": f"{prefix}_rolling_vol_20",
        "jump_flag_20": f"{prefix}_jump_flag_20",
        "trend_regime_short": f"{prefix}_trend_regime",
        "vol_regime": f"{prefix}_vol_regime",
    }
    return df[[c for c in mapping if c in df.columns]].rename(columns={k: v for k, v in mapping.items() if k in df.columns})


def build_breadth(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pieces = []
    for symbol, df in frames.items():
        cols = [c for c in ["log_return_1", "cumulative_return_5", "cumulative_return_10", "rolling_vol_20", "jump_flag_20", "jump_zscore_return_20"] if c in df.columns]
        if not cols:
            continue
        piece = df[cols].copy()
        piece.columns = pd.MultiIndex.from_product([[symbol], cols])
        pieces.append(piece)
    if not pieces:
        return pd.DataFrame()
    wide = pd.concat(pieces, axis=1).sort_index()
    ret1 = wide.xs("log_return_1", axis=1, level=1)
    ret5 = wide.xs("cumulative_return_5", axis=1, level=1)
    ret10 = wide.xs("cumulative_return_10", axis=1, level=1)
    vol20 = wide.xs("rolling_vol_20", axis=1, level=1)
    jump20 = wide.xs("jump_flag_20", axis=1, level=1)
    z20 = wide.xs("jump_zscore_return_20", axis=1, level=1)

    out = pd.DataFrame(index=wide.index)
    out["market_mean_return_1"] = ret1.mean(axis=1)
    out["market_median_return_1"] = ret1.median(axis=1)
    out["market_mean_return_5"] = ret5.mean(axis=1)
    out["market_median_return_5"] = ret5.median(axis=1)
    out["market_positive_ratio_1"] = (ret1 > 0).mean(axis=1)
    out["market_positive_ratio_5"] = (ret5 > 0).mean(axis=1)
    out["market_positive_ratio_10"] = (ret10 > 0).mean(axis=1)
    out["market_volatility_mean_20"] = vol20.mean(axis=1)
    out["market_jump_count_20"] = jump20.sum(axis=1)
    out["market_strong_positive_count"] = (z20 > 2.5).sum(axis=1)
    out["market_strong_negative_count"] = (z20 < -2.5).sum(axis=1)
    return out


def add_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for w, asset_col in [(1, "log_return_1"), (5, "cumulative_return_5"), (10, "cumulative_return_10"), (20, "cumulative_return_20")]:
        if asset_col in out and f"btc_cumulative_return_{w}" in out:
            out[f"rel_return_vs_btc_{w}"] = out[asset_col] - out[f"btc_cumulative_return_{w}"]
        elif w == 1 and asset_col in out and "btc_log_return_1" in out:
            out["rel_return_vs_btc_1"] = out[asset_col] - out["btc_log_return_1"]
        if asset_col in out and f"eth_cumulative_return_{w}" in out:
            out[f"rel_return_vs_eth_{w}"] = out[asset_col] - out[f"eth_cumulative_return_{w}"]
        elif w == 1 and asset_col in out and "eth_log_return_1" in out:
            out["rel_return_vs_eth_1"] = out[asset_col] - out["eth_log_return_1"]
    return out


def add_corr_beta(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    r = out["log_return_1"] if "log_return_1" in out else pd.Series(index=out.index, dtype=float)
    for base in ["btc", "eth"]:
        b = out.get(f"{base}_log_return_1")
        if b is None:
            continue
        for w in [20, 50]:
            out[f"rolling_corr_with_{base}_{w}"] = r.rolling(w, min_periods=w).corr(b)
        cov = r.rolling(50, min_periods=50).cov(b)
        var = b.rolling(50, min_periods=50).var()
        out[f"rolling_beta_to_{base}_50"] = cov / var.replace(0, np.nan)
    return out


def add_market_regimes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["market_risk_on_flag"] = (
        (out.get("btc_cumulative_return_5", 0) > 0)
        & (out.get("eth_cumulative_return_5", 0) > 0)
        & (out.get("market_positive_ratio_5", 0) > 0.60)
        & (out.get("market_jump_count_20", 0) <= 2)
    ).astype("int8")
    out["market_risk_off_flag"] = (
        (out.get("btc_cumulative_return_5", 0) < -0.002)
        | (out.get("eth_cumulative_return_5", 0) < -0.002)
        | (out.get("market_strong_negative_count", 0) >= 3)
    ).astype("int8")
    out["market_chop_flag"] = (
        (out.get("market_mean_return_5", 0).abs() < 0.0005)
        & (out.get("market_volatility_mean_20", 0) > out.get("market_volatility_mean_20", pd.Series(index=out.index)).rolling(100, min_periods=20).median())
    ).astype("int8")
    out["btc_stable_flag"] = (
        (out.get("btc_cumulative_return_5", 0).abs() < 0.0015)
        & (out.get("btc_rolling_vol_20", 0) < out.get("btc_rolling_vol_20", pd.Series(index=out.index)).rolling(100, min_periods=20).median())
    ).astype("int8")
    out["btc_adverse_jump_flag"] = (out.get("btc_jump_flag_20", 0) == 1).astype("int8")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build BTC/ETH and breadth context datasets.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default=",".join(CUSTOM_TIMEFRAMES))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features_intraday"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/features_cross_market"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    rows = []

    for timeframe in parse_csv(args.timeframes):
        frames: dict[str, pd.DataFrame] = {}
        feature_cols_by_symbol: dict[str, list[str]] = {}
        for symbol in parse_csv(args.symbols):
            path = feature_path(args.features_dir, symbol, timeframe)
            cols_path = feature_columns_path(args.features_dir, symbol, timeframe)
            if path.exists() and cols_path.exists():
                frames[symbol] = load_feature_frame(path)
                feature_cols_by_symbol[symbol] = read_feature_columns(cols_path)
        if not frames:
            logging.warning("No intraday features found for timeframe %s", timeframe)
            continue
        if "BTCUSDC" not in frames or "ETHUSDC" not in frames:
            logging.warning("Skipping %s: BTCUSDC and ETHUSDC context are required", timeframe)
            continue

        btc = select_context(frames["BTCUSDC"], "btc")
        eth = select_context(frames["ETHUSDC"], "eth")
        breadth = build_breadth(frames)

        for symbol, df in frames.items():
            out_path = cross_feature_path(args.output_dir, symbol, timeframe)
            cols_path = cross_feature_columns_path(args.output_dir, symbol, timeframe)
            if out_path.exists() and cols_path.exists() and not args.overwrite:
                out = pd.read_parquet(out_path)
                cols = read_feature_columns(cols_path)
            else:
                out = df.join(btc, how="left").join(eth, how="left").join(breadth, how="left")
                out = add_relative_features(out)
                out = add_corr_beta(out)
                out = add_market_regimes(out)
                out = out.replace([np.inf, -np.inf], np.nan)
                base_cols = feature_cols_by_symbol[symbol]
                context_cols = [c for c in out.columns if c not in df.columns and c != "open_time"]
                cols = [c for c in base_cols + context_cols if c in out.columns]
                out.reset_index().to_parquet(out_path, index=False)
                write_lines(cols_path, cols)
            rows.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "rows": len(out),
                    "feature_count": len(cols),
                    "start_timestamp": pd.to_datetime(out["open_time"]).min() if "open_time" in out else out.index.min(),
                    "end_timestamp": pd.to_datetime(out["open_time"]).max() if "open_time" in out else out.index.max(),
                    "output_path": str(out_path),
                }
            )
            logging.info("Cross-market %s %s rows=%d features=%d", symbol, timeframe, len(out), len(cols))

    pd.DataFrame(rows).to_csv(args.reports_dir / "cross_market_context_summary.csv", index=False)


if __name__ == "__main__":
    main()
