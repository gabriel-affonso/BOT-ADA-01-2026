#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
40_build_intraday_parlike_features.py

Build causal intraday, jump, regime, acceleration, curvature and PAR-like
features for each symbol/timeframe.

Outputs:
    data/features_intraday/<symbol>_<timeframe>_intraday_features.parquet
    data/features_intraday/<symbol>_<timeframe>_intraday_feature_columns.txt
    reports/intraday_feature_build_summary.csv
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
    custom_resampled_path,
    ensure_dir,
    feature_columns_path,
    feature_path,
    parse_csv,
    raw_kline_path,
    read_parquet_ohlcv,
    rolling_percentile_rank,
    rolling_zscore,
    setup_logging,
    timeframe_to_minutes,
    true_range,
    write_lines,
)


def load_input(symbol: str, timeframe: str, raw_dir: Path, resampled_dir: Path) -> pd.DataFrame:
    custom = custom_resampled_path(resampled_dir, symbol, timeframe)
    if custom.exists():
        return read_parquet_ohlcv(custom)
    raw = raw_kline_path(raw_dir, symbol, timeframe)
    if raw.exists():
        return read_parquet_ohlcv(raw)
    raise FileNotFoundError(f"No data for {symbol} {timeframe}: checked {custom} and {raw}")


def rolling_slope(s: pd.Series, window: int) -> pd.Series:
    x = np.arange(window, dtype=float)
    x = x - x.mean()
    denom = float((x * x).sum())

    def _slope(values: np.ndarray) -> float:
        if not np.isfinite(values).all():
            return np.nan
        y = values - values.mean()
        return float((x * y).sum() / denom)

    return s.rolling(window, min_periods=window).apply(_slope, raw=True)


def add_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    feature_cols: list[str] = []
    eps = 1e-12
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float) if "volume" in out else pd.Series(0.0, index=out.index)

    for w in [1, 2, 3, 5, 10, 20, 50]:
        col = f"log_return_{w}"
        out[col] = np.log(close / close.shift(w))
        feature_cols.append(col)
    for w in [3, 5, 10, 20]:
        col = f"cumulative_return_{w}"
        out[col] = close / close.shift(w) - 1.0
        feature_cols.append(col)

    lr1 = out["log_return_1"]
    for w in [5, 10, 20, 50]:
        col = f"rolling_vol_{w}"
        out[col] = lr1.rolling(w, min_periods=w).std(ddof=0)
        feature_cols.append(col)
    out["volatility_zscore_20"] = rolling_zscore(out["rolling_vol_20"], 20)
    out["volatility_zscore_50"] = rolling_zscore(out["rolling_vol_50"], 50)
    out["true_range"] = true_range(high, low, close)
    out["atr_14"] = out["true_range"].rolling(14, min_periods=14).mean()
    out["atr_pct"] = out["atr_14"] / close.replace(0, np.nan)
    feature_cols += ["volatility_zscore_20", "volatility_zscore_50", "true_range", "atr_14", "atr_pct"]

    out["return_diff_1"] = lr1.diff()
    out["return_acceleration_3"] = out["log_return_3"].diff()
    out["return_acceleration_5"] = out["log_return_5"].diff()
    feature_cols += ["return_diff_1", "return_acceleration_3", "return_acceleration_5"]
    for w in [5, 10, 20]:
        slope = f"slope_{w}"
        curv = f"curvature_{w}"
        out[slope] = rolling_slope(np.log(close), w)
        out[curv] = out[slope].diff()
        feature_cols += [slope, curv]
    out["slope_change_5_20"] = out["slope_5"] - out["slope_20"]
    feature_cols.append("slope_change_5_20")

    poly_sources = ["log_return_1", "cumulative_return_5", "cumulative_return_10", "slope_10"]
    for src in poly_sources:
        out[f"{src}_sq"] = out[src] ** 2
        out[f"{src}_cube"] = out[src] ** 3
        feature_cols += [f"{src}_sq", f"{src}_cube"]
    out["volatility_interaction_return"] = out["rolling_vol_20"] * out["cumulative_return_5"]
    out["acceleration_vol_interaction"] = out["return_acceleration_5"] * out["rolling_vol_20"]
    feature_cols += ["volatility_interaction_return", "acceleration_vol_interaction"]

    out["jump_zscore_return_20"] = rolling_zscore(lr1, 20)
    out["jump_zscore_return_50"] = rolling_zscore(lr1, 50)
    out["jump_flag_20"] = (out["jump_zscore_return_20"].abs() > 2.5).astype("int8")
    out["jump_flag_50"] = (out["jump_zscore_return_50"].abs() > 2.5).astype("int8")
    out["positive_jump_flag"] = ((out["jump_zscore_return_20"] > 2.5) | (out["jump_zscore_return_50"] > 2.5)).astype("int8")
    out["negative_jump_flag"] = ((out["jump_zscore_return_20"] < -2.5) | (out["jump_zscore_return_50"] < -2.5)).astype("int8")
    for w in [1, 3, 5]:
        out[f"post_jump_{w}"] = out["jump_flag_20"].shift(1).rolling(w, min_periods=1).max().fillna(0).astype("int8")
        feature_cols.append(f"post_jump_{w}")
    feature_cols += [
        "jump_zscore_return_20",
        "jump_zscore_return_50",
        "jump_flag_20",
        "jump_flag_50",
        "positive_jump_flag",
        "negative_jump_flag",
    ]

    out["volume_zscore_20"] = rolling_zscore(volume, 20)
    out["volume_zscore_50"] = rolling_zscore(volume, 50)
    out["dollar_volume"] = close * volume
    out["dollar_volume_zscore_20"] = rolling_zscore(out["dollar_volume"], 20)
    if "taker_buy_base_volume" in out.columns:
        out["taker_buy_ratio"] = out["taker_buy_base_volume"].astype(float) / volume.replace(0, np.nan)
        out["taker_buy_ratio_zscore_20"] = rolling_zscore(out["taker_buy_ratio"], 20)
    else:
        out["taker_buy_ratio"] = np.nan
        out["taker_buy_ratio_zscore_20"] = np.nan
    out["volume_price_interaction"] = out["volume_zscore_20"] * out["log_return_1"]
    out["spread_proxy"] = (high - low) / close.replace(0, np.nan)
    feature_cols += [
        "volume_zscore_20",
        "volume_zscore_50",
        "dollar_volume",
        "dollar_volume_zscore_20",
        "taker_buy_ratio",
        "taker_buy_ratio_zscore_20",
        "volume_price_interaction",
        "spread_proxy",
    ]

    hour = out.index.hour
    dow = out.index.dayofweek
    out["hour_utc"] = hour.astype("int8")
    out["day_of_week"] = dow.astype("int8")
    out["is_weekend"] = (dow >= 5).astype("int8")
    out["sin_hour"] = np.sin(2 * np.pi * hour / 24.0)
    out["cos_hour"] = np.cos(2 * np.pi * hour / 24.0)
    out["sin_dayofweek"] = np.sin(2 * np.pi * dow / 7.0)
    out["cos_dayofweek"] = np.cos(2 * np.pi * dow / 7.0)
    feature_cols += ["hour_utc", "day_of_week", "is_weekend", "sin_hour", "cos_hour", "sin_dayofweek", "cos_dayofweek"]

    out["trend_regime_short"] = np.sign(out["cumulative_return_10"]).fillna(0).astype("int8")
    medium_src = out["log_return_50"] if "log_return_50" in out else out["slope_20"]
    out["trend_regime_medium"] = np.sign(medium_src).fillna(0).astype("int8")
    vol_pct = rolling_percentile_rank(out["rolling_vol_20"], 100)
    liq_pct = rolling_percentile_rank(out["dollar_volume"], 100)
    out["vol_regime"] = pd.cut(vol_pct, bins=[-np.inf, 0.33, 0.66, np.inf], labels=[0, 1, 2]).astype("float").fillna(1).astype("int8")
    out["liquidity_regime"] = pd.cut(liq_pct, bins=[-np.inf, 0.33, 0.66, np.inf], labels=[0, 1, 2]).astype("float").fillna(1).astype("int8")
    out["momentum_regime"] = np.sign(out["cumulative_return_20"]).fillna(0).astype("int8")
    out["reversal_risk_flag"] = (
        (out["jump_flag_20"] == 1)
        & (out["volume_zscore_20"].abs() > 2.0)
        & (out["volatility_zscore_20"].abs() > 1.5)
    ).astype("int8")
    feature_cols += [
        "trend_regime_short",
        "trend_regime_medium",
        "vol_regime",
        "liquidity_regime",
        "momentum_regime",
        "reversal_risk_flag",
    ]

    out = out.replace([np.inf, -np.inf], np.nan)
    return out, feature_cols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build intraday PAR-like features without leakage.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default=",".join(CUSTOM_TIMEFRAMES))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--resampled-dir", type=Path, default=Path("data/resampled_custom"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/features_intraday"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--min-rows", type=int, default=500)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    rows = []

    for symbol in parse_csv(args.symbols):
        for timeframe in parse_csv(args.timeframes):
            out_path = feature_path(args.output_dir, symbol, timeframe)
            cols_path = feature_columns_path(args.output_dir, symbol, timeframe)
            if out_path.exists() and cols_path.exists() and not args.overwrite:
                df = pd.read_parquet(out_path)
                feature_cols = [x.strip() for x in cols_path.read_text().splitlines() if x.strip()]
            else:
                try:
                    src = load_input(symbol, timeframe, args.raw_dir, args.resampled_dir)
                except FileNotFoundError as exc:
                    logging.warning("%s", exc)
                    continue
                if len(src) < args.min_rows:
                    logging.warning("Skipping %s %s: only %d rows", symbol, timeframe, len(src))
                    continue
                df, feature_cols = add_features(src)
                df.drop(columns=["open_time"], errors="ignore").reset_index().to_parquet(out_path, index=False)
                write_lines(cols_path, feature_cols)
            warm = df.iloc[min(100, max(len(df) - 1, 0)) :]
            null_ratio = float(warm[feature_cols].isna().mean().mean()) if feature_cols and len(warm) else np.nan
            rows.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "rows": len(df),
                    "feature_count": len(feature_cols),
                    "start_timestamp": pd.to_datetime(df["open_time"]).min() if "open_time" in df else None,
                    "end_timestamp": pd.to_datetime(df["open_time"]).max() if "open_time" in df else None,
                    "null_ratio_after_warmup": null_ratio,
                    "output_path": str(out_path),
                }
            )
            logging.info("Features %s %s rows=%d features=%d", symbol, timeframe, len(df), len(feature_cols))

    pd.DataFrame(rows).to_csv(args.reports_dir / "intraday_feature_build_summary.csv", index=False)


if __name__ == "__main__":
    main()
