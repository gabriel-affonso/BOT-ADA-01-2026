#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_detect_market_regimes.py

Deterministic, causal market regime detection for ADAUSDC research datasets.

Outputs:
    data/regimes/ADAUSDC_regimes.parquet
    reports/market_regime_distribution.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from edge_research_utils import ensure_dir, normalize_datetime_index, setup_logging, write_json


def pick_col(df: pd.DataFrame, *candidates: str) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def causal_quantile(s: pd.Series, q: float, window: int, min_periods: int) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").rolling(window, min_periods=min_periods).quantile(q).shift(1)


def build_regime_inputs(df: pd.DataFrame, quantile_window: int, min_periods: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = pd.to_numeric(df["close"], errors="coerce") if "close" in df.columns else pd.Series(index=df.index, dtype=float)

    ema21_col = pick_col(df, "ctx_15m_ema_21", "ema_21")
    ema50_col = pick_col(df, "ctx_15m_ema_50", "ema_50")
    slope21_col = pick_col(df, "ctx_15m_slope_ema_21", "ema_21_slope_5m")
    dp_col = pick_col(df, "ctx_15m_directional_persistence", "directional_persistence_15", "directional_persistence_30")
    bbw_col = pick_col(df, "ctx_15m_bollinger_width", "bb_width_20")
    rv_col = pick_col(df, "ctx_15m_realized_volatility", "realized_vol_60", "realized_vol_30")
    vex_col = pick_col(df, "ctx_15m_volatility_expansion_ratio", "vol_expansion_30_120")
    range_pos_col = pick_col(df, "ctx_15m_range_position", "range_position_60", "range_position_30")
    trend_strength_col = pick_col(df, "ctx_15m_trend_strength", "efficiency_ratio_30", "efficiency_ratio_60")
    dist_high_col = pick_col(df, "ctx_15m_distance_to_recent_high", "dist_roll_high_60", "dist_roll_high_30")
    dist_low_col = pick_col(df, "ctx_15m_distance_to_recent_low", "dist_roll_low_60", "dist_roll_low_30")

    out["ema21"] = pd.to_numeric(df[ema21_col], errors="coerce") if ema21_col else close.ewm(span=21, adjust=False).mean()
    out["ema50"] = pd.to_numeric(df[ema50_col], errors="coerce") if ema50_col else close.ewm(span=50, adjust=False).mean()
    out["slope21"] = pd.to_numeric(df[slope21_col], errors="coerce") if slope21_col else out["ema21"].pct_change(5)
    out["directional_persistence"] = (
        pd.to_numeric(df[dp_col], errors="coerce") if dp_col else np.sign(close.pct_change()).rolling(15, min_periods=15).sum() / 15
    )
    out["bollinger_width"] = pd.to_numeric(df[bbw_col], errors="coerce") if bbw_col else np.nan
    out["realized_volatility"] = pd.to_numeric(df[rv_col], errors="coerce") if rv_col else close.pct_change().rolling(60, min_periods=60).std()
    out["volatility_expansion_ratio"] = pd.to_numeric(df[vex_col], errors="coerce") if vex_col else np.nan
    out["range_position"] = pd.to_numeric(df[range_pos_col], errors="coerce") if range_pos_col else np.nan
    out["trend_strength"] = pd.to_numeric(df[trend_strength_col], errors="coerce") if trend_strength_col else (out["ema21"] / out["ema50"] - 1).abs()
    out["distance_to_recent_high"] = pd.to_numeric(df[dist_high_col], errors="coerce") if dist_high_col else np.nan
    out["distance_to_recent_low"] = pd.to_numeric(df[dist_low_col], errors="coerce") if dist_low_col else np.nan

    sign_ret = np.sign(close.pct_change()).fillna(0)
    out["direction_changes"] = (sign_ret != sign_ret.shift(1)).astype(float).rolling(30, min_periods=15).mean()

    out["dp_q60"] = causal_quantile(out["directional_persistence"].abs(), 0.60, quantile_window, min_periods)
    out["bbw_q25"] = causal_quantile(out["bollinger_width"], 0.25, quantile_window, min_periods)
    out["rv_q30"] = causal_quantile(out["realized_volatility"], 0.30, quantile_window, min_periods)
    out["rv_q60"] = causal_quantile(out["realized_volatility"], 0.60, quantile_window, min_periods)
    out["rv_q70"] = causal_quantile(out["realized_volatility"], 0.70, quantile_window, min_periods)
    out["vex_q75"] = causal_quantile(out["volatility_expansion_ratio"], 0.75, quantile_window, min_periods)
    out["trend_q30"] = causal_quantile(out["trend_strength"], 0.30, quantile_window, min_periods)
    out["changes_q70"] = causal_quantile(out["direction_changes"], 0.70, quantile_window, min_periods)
    return out


def detect_regimes(df: pd.DataFrame, quantile_window: int, min_periods: int) -> pd.DataFrame:
    x = build_regime_inputs(df, quantile_window, min_periods)

    trend_up = (x["ema21"] > x["ema50"]) & (x["slope21"] > 0) & (x["directional_persistence"].abs() > x["dp_q60"])
    trend_down = (x["ema21"] < x["ema50"]) & (x["slope21"] < 0) & (x["directional_persistence"].abs() > x["dp_q60"])
    compression = (x["bollinger_width"] < x["bbw_q25"]) & (x["realized_volatility"] < x["rv_q30"])
    breakout_expansion = (
        (x["volatility_expansion_ratio"] > x["vex_q75"])
        & ((x["distance_to_recent_high"] > -0.0005) | (x["distance_to_recent_low"] < 0.0005))
    )
    low_slope = x["slope21"].abs() < x["slope21"].abs().rolling(quantile_window, min_periods=min_periods).quantile(0.35).shift(1)
    inside_range = x["range_position"].between(0.20, 0.80)
    range_low_vol = low_slope & (x["realized_volatility"] < x["rv_q60"]) & inside_range
    range_high_vol = low_slope & (x["realized_volatility"] > x["rv_q70"]) & inside_range
    choppy_noise = (
        (x["direction_changes"] > x["changes_q70"])
        & (x["trend_strength"] < x["trend_q30"])
        & (x["directional_persistence"].abs() < x["dp_q60"])
    )

    regime = pd.Series("unknown", index=df.index, dtype=object)
    priority = [
        ("breakout_expansion", breakout_expansion),
        ("compression", compression),
        ("trend_up", trend_up),
        ("trend_down", trend_down),
        ("range_low_vol", range_low_vol),
        ("range_high_vol", range_high_vol),
        ("choppy_noise", choppy_noise),
    ]
    for name, mask in priority:
        regime[(regime == "unknown") & mask.fillna(False)] = name

    out = x.copy()
    out["market_regime"] = regime
    out["is_trend"] = out["market_regime"].isin(["trend_up", "trend_down"]).astype("int8")
    out["is_range"] = out["market_regime"].isin(["range_low_vol", "range_high_vol"]).astype("int8")
    out["is_risk_off"] = out["market_regime"].isin(["choppy_noise", "range_high_vol"]).astype("int8")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect deterministic ADAUSDC market regimes.")
    parser.add_argument("--input", type=Path, default=Path("data/features/ADAUSDC_1m_with_15m_1h_context.parquet"))
    parser.add_argument("--fallback-input", type=Path, default=Path("data/features/adausdc_1m_features.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/regimes/ADAUSDC_regimes.parquet"))
    parser.add_argument("--report", type=Path, default=Path("reports/market_regime_distribution.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("reports/market_regime_metadata.json"))
    parser.add_argument("--quantile-window", type=int, default=1440)
    parser.add_argument("--min-periods", type=int, default=720)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    input_path = args.input if args.input.exists() else args.fallback_input
    logging.info("Reading regime input from %s", input_path)
    df = normalize_datetime_index(pd.read_parquet(input_path))
    regimes = detect_regimes(df, args.quantile_window, args.min_periods)

    ensure_dir(args.output.parent)
    regimes[["market_regime", "is_trend", "is_range", "is_risk_off"]].to_parquet(args.output)

    summary = (
        regimes["market_regime"]
        .value_counts(dropna=False)
        .rename_axis("market_regime")
        .reset_index(name="n_candles")
    )
    summary["share"] = summary["n_candles"] / len(regimes)
    ensure_dir(args.report.parent)
    summary.to_csv(args.report, index=False)
    write_json(
        args.metadata,
        {
            "input": str(input_path),
            "output": str(args.output),
            "rows": int(len(regimes)),
            "start": str(regimes.index.min()),
            "end": str(regimes.index.max()),
            "quantile_window": args.quantile_window,
            "min_periods": args.min_periods,
            "notes": [
                "Rolling quantile thresholds are shifted one bar to avoid using the current row.",
                "Regimes are deterministic hypotheses, not fitted clusters.",
            ],
        },
    )
    logging.info("Saved regimes to %s", args.output)
    logging.info("\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
