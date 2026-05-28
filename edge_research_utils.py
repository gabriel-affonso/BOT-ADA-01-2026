#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared helpers for the incremental ADA/USDC edge research scripts.

The original project uses numbered scripts, so importing their functions needs
importlib instead of normal Python imports.  This module keeps the new scripts
small and keeps compatibility with the existing pipeline.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd


INTERVAL_MINUTES = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "1d": 1440,
}


OHLCV_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "num_trades",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
]


MULTIFRAME_LABEL_PLAN = {
    "3m": [
        {"name": "tp050_sl025_h30", "tp": 0.0050, "sl": 0.0025, "horizon_minutes": 30},
        {"name": "tp060_sl030_h45", "tp": 0.0060, "sl": 0.0030, "horizon_minutes": 45},
    ],
    "5m": [
        {"name": "tp050_sl025_h30", "tp": 0.0050, "sl": 0.0025, "horizon_minutes": 30},
        {"name": "tp060_sl030_h60", "tp": 0.0060, "sl": 0.0030, "horizon_minutes": 60},
        {"name": "tp080_sl040_h60", "tp": 0.0080, "sl": 0.0040, "horizon_minutes": 60},
        {"name": "tp100_sl050_h90", "tp": 0.0100, "sl": 0.0050, "horizon_minutes": 90},
    ],
    "15m": [
        {"name": "tp080_sl040_h90", "tp": 0.0080, "sl": 0.0040, "horizon_minutes": 90},
        {"name": "tp100_sl050_h120", "tp": 0.0100, "sl": 0.0050, "horizon_minutes": 120},
        {"name": "tp120_sl060_h180", "tp": 0.0120, "sl": 0.0060, "horizon_minutes": 180},
    ],
}


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def interval_to_timedelta(interval: str) -> pd.Timedelta:
    if interval not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    return pd.Timedelta(minutes=INTERVAL_MINUTES[interval])


def interval_to_minutes(interval: str) -> int:
    if interval not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    return INTERVAL_MINUTES[interval]


def load_numbered_module(path: Path, module_name: str):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def normalize_datetime_index(df: pd.DataFrame, timestamp_name: str = "timestamp") -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        idx = pd.to_datetime(out.index, utc=True)
    elif "open_time" in out.columns:
        idx = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
    elif timestamp_name in out.columns:
        idx = pd.to_datetime(out[timestamp_name], utc=True, errors="coerce")
    else:
        raise ValueError("DataFrame must have a DatetimeIndex, open_time, or timestamp column.")

    out = out.loc[~pd.isna(idx)].copy()
    idx = pd.DatetimeIndex(pd.to_datetime(idx[~pd.isna(idx)], utc=True))
    out.index = idx
    out.index.name = "open_time"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def read_kline_parquet(path: Path, required: Sequence[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df = normalize_datetime_index(df)
    required_cols = list(required or OHLCV_COLUMNS)
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    for col in [c for c in OHLCV_COLUMNS if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "num_trades" in df.columns:
        df["num_trades"] = df["num_trades"].fillna(0).astype("int64")
    return df


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def average_true_range(df: pd.DataFrame, window: int = 14) -> pd.Series:
    required = ["high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"ATR input missing required columns: {missing}")
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    return true_range(high, low, close).rolling(window, min_periods=window).mean()


def causal_join_by_available_at(
    left: pd.DataFrame,
    right: pd.DataFrame,
    right_timeframe: str,
    *,
    direction: str = "backward",
) -> pd.DataFrame:
    """
    Join right-side candle features only after their candle has closed.

    A 15m candle with open_time 10:00 becomes available at 10:15, so execution
    rows between 10:00 and 10:14:59 cannot see it.
    """
    freq = interval_to_timedelta(right_timeframe)
    rhs = right.copy()
    rhs["available_at"] = pd.DatetimeIndex(rhs.index + freq).tz_convert("UTC").as_unit("ns")
    rhs = rhs.reset_index(drop=True).sort_values("available_at")

    lhs = left.copy()
    lhs["timestamp"] = pd.DatetimeIndex(lhs.index).tz_convert("UTC").as_unit("ns")
    lhs = lhs.sort_values("timestamp")
    merged = pd.merge_asof(lhs, rhs, left_on="timestamp", right_on="available_at", direction=direction)
    merged = merged.set_index("timestamp")
    merged.index.name = "open_time"
    return merged.drop(columns=["available_at"], errors="ignore")


def validate_time_grid(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    expected = interval_to_timedelta(interval)
    if df.empty:
        return pd.DataFrame(columns=["gap_start", "gap_end", "observed_delta", "missing_bars"])
    idx = pd.DatetimeIndex(df.index).sort_values()
    diffs = idx.to_series().diff().dropna()
    bad = diffs[diffs != expected]
    rows = []
    for ts, delta in bad.items():
        missing = max(int(delta / expected) - 1, 0)
        rows.append(
            {
                "gap_start": str(ts - delta),
                "gap_end": str(ts),
                "observed_delta": str(delta),
                "missing_bars": missing,
            }
        )
    return pd.DataFrame(rows)


def read_feature_columns(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    cols = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not cols:
        raise ValueError(f"No feature columns found in {path}")
    return cols


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_lines(path: Path, lines: Iterable[str]) -> None:
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def max_drawdown_from_returns(returns: np.ndarray) -> float:
    returns = np.asarray(returns, dtype=float)
    if len(returns) == 0:
        return 0.0
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def profit_factor(returns: np.ndarray) -> float:
    returns = np.asarray(returns, dtype=float)
    gross_profit = float(returns[returns > 0].sum())
    gross_loss = float(-returns[returns < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def sharpe_like(returns: np.ndarray) -> float:
    returns = np.asarray(returns, dtype=float)
    if len(returns) < 2:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    if sd <= 0:
        return 0.0
    return float(np.mean(returns) / sd * np.sqrt(len(returns)))


def parse_csv(raw: str | None) -> List[str]:
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_threshold_grid(raw: str | None) -> List[float]:
    vals = parse_csv(raw)
    if not vals:
        return [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    return [float(x) for x in vals]
