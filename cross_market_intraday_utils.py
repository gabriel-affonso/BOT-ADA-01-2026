#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utilities for the cross_market_intraday_edge_research phase.

The existing project already has numbered scripts for the core ADA/XRP
research pipeline.  This module keeps the new phase modular and avoids
changing those scripts.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


DEFAULT_SYMBOLS = [
    "ADAUSDC",
    "AVAXUSDC",
    "BCHUSDC",
    "BNBUSDC",
    "BTCUSDC",
    "DOGEUSDC",
    "DOTUSDC",
    "ETHUSDC",
    "FILUSDC",
    "ICPUSDC",
    "LINKUSDC",
    "LTCUSDC",
    "MATICUSDC",
    "SHIBUSDC",
    "SOLUSDC",
    "TRXUSDC",
    "UNIUSDC",
    "XLMUSDC",
    "XRPUSDC",
]

CUSTOM_TIMEFRAMES = [
    "3m",
    "5m",
    "7m",
    "11m",
    "15m",
    "17m",
    "23m",
    "30m",
    "31m",
    "43m",
    "53m",
    "60m",
    "61m",
    "67m",
    "89m",
]


@dataclass(frozen=True)
class LabelSpec:
    name: str
    tp: float
    sl: float
    horizon: int


SHORT_MEDIUM_LABELS = [
    LabelSpec("tp030_sl020_h10", 0.0030, 0.0020, 10),
    LabelSpec("tp040_sl020_h15", 0.0040, 0.0020, 15),
    LabelSpec("tp050_sl025_h20", 0.0050, 0.0025, 20),
    LabelSpec("tp060_sl030_h30", 0.0060, 0.0030, 30),
    LabelSpec("tp080_sl040_h40", 0.0080, 0.0040, 40),
]

LARGER_TIMEFRAME_LABELS = [
    LabelSpec("tp050_sl030_h5", 0.0050, 0.0030, 5),
    LabelSpec("tp080_sl040_h8", 0.0080, 0.0040, 8),
    LabelSpec("tp100_sl050_h10", 0.0100, 0.0050, 10),
    LabelSpec("tp120_sl060_h12", 0.0120, 0.0060, 12),
]


OHLCV_AGGREGATION = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "quote_volume": "sum",
    "num_trades": "sum",
    "number_of_trades": "sum",
    "taker_buy_base_volume": "sum",
    "taker_buy_quote_volume": "sum",
}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [x.strip().upper() if x.strip().endswith("USDC") else x.strip() for x in raw.split(",") if x.strip()]


def timeframe_to_minutes(timeframe: str) -> int:
    tf = timeframe.strip().lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    raise ValueError(f"Unsupported timeframe: {timeframe}")


def timeframe_to_timedelta(timeframe: str) -> pd.Timedelta:
    return pd.Timedelta(minutes=timeframe_to_minutes(timeframe))


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        idx = pd.to_datetime(out.index, utc=True)
    elif "open_time" in out.columns:
        idx = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
    elif "timestamp" in out.columns:
        idx = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    else:
        raise ValueError("DataFrame needs a DatetimeIndex, open_time, or timestamp column.")
    out = out.loc[~pd.isna(idx)].copy()
    out.index = pd.DatetimeIndex(pd.to_datetime(idx[~pd.isna(idx)], utc=True))
    out.index.name = "open_time"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    for col in [c for c in OHLCV_AGGREGATION if c in out.columns]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "number_of_trades" in out.columns and "num_trades" not in out.columns:
        out["num_trades"] = out["number_of_trades"]
    if "num_trades" in out.columns:
        out["num_trades"] = out["num_trades"].fillna(0).astype("int64")
    return out


def read_parquet_ohlcv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return normalize_ohlcv(pd.read_parquet(path))


def raw_kline_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / symbol.upper() / timeframe / f"{symbol.upper()}_{timeframe}_klines.parquet"


def custom_resampled_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / f"{symbol.upper()}_{timeframe}.parquet"


def feature_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / f"{symbol.lower()}_{timeframe}_intraday_features.parquet"


def feature_columns_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / f"{symbol.lower()}_{timeframe}_intraday_feature_columns.txt"


def cross_feature_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / f"{symbol.lower()}_{timeframe}_cross_market_features.parquet"


def cross_feature_columns_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / f"{symbol.lower()}_{timeframe}_cross_market_feature_columns.txt"


def label_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / f"{symbol.lower()}_{timeframe}_labeled.parquet"


def write_lines(path: Path, lines: Iterable[str]) -> None:
    ensure_dir(path.parent)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_feature_columns(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]


def write_json(path: Path, payload: dict) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def safe_divide(a: pd.Series, b: pd.Series | float, eps: float = 1e-12) -> pd.Series:
    return a / (b if not isinstance(b, pd.Series) else b.replace(0, np.nan)).replace(0, np.nan) if isinstance(b, pd.Series) else a / (b + eps)


def rolling_zscore(s: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    mp = min_periods or window
    mu = s.rolling(window, min_periods=mp).mean()
    sd = s.rolling(window, min_periods=mp).std(ddof=0)
    return (s - mu) / sd.replace(0, np.nan)


def rolling_percentile_rank(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=window).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)


def max_drawdown(returns: Sequence[float]) -> float:
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return 0.0
    equity = np.cumsum(arr)
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def profit_factor(returns: Sequence[float]) -> float:
    arr = np.asarray(returns, dtype=float)
    gp = float(arr[arr > 0].sum())
    gl = float(-arr[arr < 0].sum())
    if gl == 0:
        return float("inf") if gp > 0 else 0.0
    return gp / gl


def sharpe_like(returns: Sequence[float]) -> float:
    arr = np.asarray(returns, dtype=float)
    if arr.size < 2:
        return 0.0
    sd = float(arr.std(ddof=1))
    if sd <= 0:
        return 0.0
    return float(arr.mean() / sd * np.sqrt(arr.size))


def labels_for_timeframe(timeframe: str) -> list[LabelSpec]:
    return LARGER_TIMEFRAME_LABELS if timeframe_to_minutes(timeframe) >= 30 else SHORT_MEDIUM_LABELS


def label_specs_as_dicts(specs: Sequence[LabelSpec]) -> list[dict]:
    return [asdict(x) for x in specs]
