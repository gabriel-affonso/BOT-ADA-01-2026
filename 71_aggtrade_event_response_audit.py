#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 71: aggTrade event-response audit.

This script is an event study, not a model search. It tests whether simple,
observable events built from Binance spot aggTrades, candles and cross-pair
relationships have a consistent forward-return signature.

No order book data, ML training, paper trading or external downloads are used.

Aggressor direction convention:
    Binance aggTrade field m / is_buyer_maker:
      True  -> buyer is maker, seller is taker, sell aggressor volume.
      False -> buyer is taker, buy aggressor volume.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(".")
AGG_RAW_DIR = ROOT / "data/aggtrades/raw"
CANDLE_DIR = ROOT / "data/raw/binance/spot"
OUT_DIR = ROOT / "data/aggtrade_event_study"
AGG_OUT_DIR = OUT_DIR / "aggregated"
REPORT_OUT_DIR = OUT_DIR / "reports"
INTEGRITY_MD = ROOT / "reports/71_data_integrity_audit.md"
RAW_REPORT_MD = ROOT / "RAW_AGGTRADE_EVENT_RESPONSE_REPORT.md"
FREEZE_SCRIPT = ROOT / "72_freeze_simple_event_strategy.py"

DEFAULT_SYMBOLS = ["BTCUSDC", "ETHUSDC", "SOLUSDC", "XRPUSDC"]
DEFAULT_AGG_WINDOWS = ["10s", "30s", "60s", "5m"]
DEFAULT_HORIZONS = ["1m", "3m", "5m", "10m", "15m", "30m", "60m", "120m", "240m"]
THRESHOLDS = ["z2", "z3", "p90", "p95"]
COST_SCENARIOS = {
    "gross_no_cost": 0.0,
    "low_cost": 0.0008,
    "realistic_cost": 0.0015,
}
MIN_SUFFICIENT_AGG_DAYS = 7
RANDOM_SEED = 71


@dataclass(frozen=True)
class PriceSource:
    symbol: str
    prices: pd.DataFrame


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_csv(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def td_label(td: pd.Timedelta) -> str:
    seconds = int(td.total_seconds())
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    if seconds % 60 == 0:
        return f"{seconds // 60}m"
    return f"{seconds}s"


def datetime_to_ns(values: Iterable[object]) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return idx.to_numpy(dtype="datetime64[ns]").astype("int64")


def window_to_timedelta(window: str) -> pd.Timedelta:
    return pd.Timedelta(window)


def rolling_zscore(series: pd.Series, window: int, min_periods: int | None = None) -> pd.Series:
    minp = min_periods or max(20, window // 5)
    mean = series.rolling(window, min_periods=minp).mean().shift(1)
    std = series.rolling(window, min_periods=minp).std(ddof=0).shift(1)
    return (series - mean) / (std + 1e-12)


def rolling_quantile(series: pd.Series, window: int, q: float, min_periods: int | None = None) -> pd.Series:
    minp = min_periods or max(20, window // 5)
    return series.rolling(window, min_periods=minp).quantile(q).shift(1)


def max_drawdown(returns: np.ndarray) -> float:
    values = np.asarray(returns, dtype=float)
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min()) if len(equity) else np.nan


def profit_factor(returns: np.ndarray) -> float:
    values = np.asarray(returns, dtype=float)
    gains = values[values > 0].sum()
    losses = values[values < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else np.nan
    return float(gains / abs(losses))


def t_stat(returns: np.ndarray) -> float:
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan
    std = values.std(ddof=1)
    if std <= 0:
        return np.nan
    return float(values.mean() / std * math.sqrt(len(values)))


def summarize_return_sample(df: pd.DataFrame, ret_col: str, extra: dict[str, object]) -> dict[str, object]:
    clean = df.dropna(subset=[ret_col]).copy()
    returns = clean[ret_col].to_numpy(float)
    n = len(returns)
    out = {
        **extra,
        "n_events": int(n),
        "mean_return": float(np.mean(returns)) if n else np.nan,
        "median_return": float(np.median(returns)) if n else np.nan,
        "hit_rate": float((returns > 0).mean()) if n else np.nan,
        "profit_factor": profit_factor(returns),
        "expectancy": float(np.mean(returns)) if n else np.nan,
        "cumulative_return_simple": float(np.sum(returns)) if n else 0.0,
        "max_drawdown_approx": max_drawdown(returns),
        "t_stat_diagnostic": t_stat(returns),
    }
    if n and "event_time" in clean.columns:
        times = pd.to_datetime(clean["event_time"], utc=True)
        monthly = pd.Series(returns, index=times).groupby(pd.Grouper(freq="MS")).sum()
        yearly = pd.Series(returns, index=times).groupby(pd.Grouper(freq="YS")).sum()
        out["months_observed"] = int(len(monthly))
        out["years_observed"] = int(len(yearly))
        out["positive_month_fraction"] = float((monthly > 0).mean()) if len(monthly) else np.nan
        out["positive_year_fraction"] = float((yearly > 0).mean()) if len(yearly) else np.nan
        out["best_month_return"] = float(monthly.max()) if len(monthly) else np.nan
        out["worst_month_return"] = float(monthly.min()) if len(monthly) else np.nan
        out["temporal_stability_score"] = stability_score(clean, ret_col)
        first, second, lastq = split_returns(clean, ret_col)
        out["first_50_expectancy"] = first
        out["last_50_expectancy"] = second
        out["last_25_expectancy"] = lastq
    else:
        out["months_observed"] = 0
        out["years_observed"] = 0
        out["positive_month_fraction"] = np.nan
        out["positive_year_fraction"] = np.nan
        out["best_month_return"] = np.nan
        out["worst_month_return"] = np.nan
        out["temporal_stability_score"] = np.nan
        out["first_50_expectancy"] = np.nan
        out["last_50_expectancy"] = np.nan
        out["last_25_expectancy"] = np.nan
    return out


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df is None or df.empty:
        return "No rows."
    view = df.head(max_rows).copy() if max_rows else df.copy()
    view = view.fillna("")
    cols = list(view.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in view.iterrows():
        values = [str(row[col]).replace("|", "\\|").replace("\n", " ") for col in cols]
        lines.append("| " + " | ".join(values) + " |")
    if max_rows and len(df) > max_rows:
        lines.append(f"\nShowing {max_rows} of {len(df)} rows.")
    return "\n".join(lines)


def split_returns(df: pd.DataFrame, ret_col: str) -> tuple[float, float, float]:
    ordered = df.sort_values("event_time")
    n = len(ordered)
    if n < 4:
        return np.nan, np.nan, np.nan
    mid = n // 2
    q3 = int(n * 0.75)
    return (
        float(ordered.iloc[:mid][ret_col].mean()),
        float(ordered.iloc[mid:][ret_col].mean()),
        float(ordered.iloc[q3:][ret_col].mean()),
    )


def stability_score(df: pd.DataFrame, ret_col: str) -> float:
    ordered = df.sort_values("event_time")
    n = len(ordered)
    if n < 20:
        return np.nan
    chunks = np.array_split(ordered[ret_col].to_numpy(float), 4)
    means = np.array([np.nanmean(chunk) for chunk in chunks if len(chunk)])
    if len(means) < 2 or not np.isfinite(means).all():
        return np.nan
    denom = abs(np.nanmean(means)) + np.nanstd(means) + 1e-12
    return float(np.nanmean(means) / denom)


def agg_symbol_root(symbol: str) -> Path:
    return AGG_RAW_DIR / f"symbol={symbol.upper()}"


def candle_path(symbol: str, interval: str = "1m") -> Path:
    symbol = symbol.upper()
    return CANDLE_DIR / symbol / interval / f"{symbol}_{interval}_klines.parquet"


def discover_agg_inventory(symbols: list[str]) -> pd.DataFrame:
    rows = []
    for symbol in symbols:
        root = agg_symbol_root(symbol)
        paths = sorted(root.glob("date=*/aggtrades.parquet"))
        dates = [p.parent.name.split("=", 1)[1] for p in paths]
        sample_rows = np.nan
        columns: list[str] = []
        if paths:
            sample = pd.read_parquet(paths[0])
            sample_rows = len(sample)
            columns = list(sample.columns)
        rows.append(
            {
                "symbol": symbol,
                "aggtrade_partitions": len(paths),
                "aggtrade_start": min(dates) if dates else "",
                "aggtrade_end": max(dates) if dates else "",
                "first_partition_rows": sample_rows,
                "has_required_columns": all(
                    c in columns
                    for c in ["timestamp", "price", "quantity", "aggregate_trade_id", "is_buyer_maker"]
                ),
                "sufficient_for_event_study": len(paths) >= MIN_SUFFICIENT_AGG_DAYS,
            }
        )
    return pd.DataFrame(rows)


def discover_candle_inventory(symbols: list[str]) -> pd.DataFrame:
    rows = []
    for symbol in symbols:
        path = candle_path(symbol, "1m")
        if not path.exists():
            rows.append({"symbol": symbol, "path": str(path), "exists": False})
            continue
        df = pd.read_parquet(path)
        time_col = "open_time" if "open_time" in df.columns else ("timestamp" if "timestamp" in df.columns else df.columns[0])
        ts = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        rows.append(
            {
                "symbol": symbol,
                "path": str(path),
                "exists": True,
                "rows": len(df),
                "start": str(ts.min()),
                "end": str(ts.max()),
                "columns": ",".join(df.columns),
            }
        )
    return pd.DataFrame(rows)


def load_raw_aggtrades(symbol: str) -> pd.DataFrame:
    paths = sorted(agg_symbol_root(symbol).glob("date=*/aggtrades.parquet"))
    if not paths:
        raise FileNotFoundError(f"No aggTrade partitions for {symbol}")
    frames = []
    columns = [
        "symbol",
        "aggregate_trade_id",
        "price",
        "quantity",
        "first_trade_id",
        "last_trade_id",
        "timestamp",
        "is_buyer_maker",
    ]
    for path in paths:
        df = pd.read_parquet(path, columns=columns)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out["quantity"] = pd.to_numeric(out["quantity"], errors="coerce")
    out["aggregate_trade_id"] = pd.to_numeric(out["aggregate_trade_id"], errors="coerce")
    out = out.dropna(subset=["timestamp", "price", "quantity", "aggregate_trade_id"])
    out = out[out["quantity"] > 0].copy()
    out["aggregate_trade_id"] = out["aggregate_trade_id"].astype("int64")
    out = out.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")
    out["symbol"] = symbol.upper()
    out["is_buyer_maker"] = out["is_buyer_maker"].astype(bool)
    out["is_buy_aggressor"] = ~out["is_buyer_maker"]
    out["buy_aggressive_volume"] = np.where(out["is_buy_aggressor"], out["quantity"], 0.0)
    out["sell_aggressive_volume"] = np.where(out["is_buy_aggressor"], 0.0, out["quantity"])
    out["signed_volume"] = out["buy_aggressive_volume"] - out["sell_aggressive_volume"]
    return out


def load_candles(symbol: str) -> pd.DataFrame:
    path = candle_path(symbol, "1m")
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["open_time"]).sort_values("open_time").drop_duplicates("open_time", keep="last")
    for col in ["open", "high", "low", "close", "volume", "quote_volume", "num_trades"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["close_time_event"] = df["open_time"] + pd.Timedelta(minutes=1)
    df["symbol"] = symbol.upper()
    return df


def audit_trades(symbol: str, trades: pd.DataFrame) -> dict[str, object]:
    idx = pd.to_datetime(trades["timestamp"], utc=True)
    diffs = idx.sort_values().diff().dropna()
    id_diffs = trades["aggregate_trade_id"].sort_values().diff().dropna()
    return {
        "symbol": symbol,
        "data_type": "aggtrades",
        "rows": len(trades),
        "start": str(idx.min()),
        "end": str(idx.max()),
        "timezone": str(idx.dt.tz),
        "duplicate_timestamps": int(idx.duplicated().sum()),
        "duplicate_aggregate_trade_id": int(trades["aggregate_trade_id"].duplicated().sum()),
        "is_monotonic_by_timestamp_id": bool(trades.sort_values(["timestamp", "aggregate_trade_id"]).index.equals(trades.index)),
        "max_time_gap_seconds": float(diffs.max().total_seconds()) if len(diffs) else np.nan,
        "gaps_over_60s": int((diffs > pd.Timedelta(seconds=60)).sum()),
        "aggregate_trade_id_gaps": int((id_diffs > 1).sum()),
    }


def audit_candles(symbol: str, candles: pd.DataFrame) -> dict[str, object]:
    idx = pd.to_datetime(candles["open_time"], utc=True)
    diffs = idx.sort_values().diff().dropna()
    return {
        "symbol": symbol,
        "data_type": "candles_1m",
        "rows": len(candles),
        "start": str(idx.min()),
        "end": str(idx.max()),
        "timezone": str(idx.dt.tz),
        "duplicate_open_time": int(idx.duplicated().sum()),
        "is_monotonic_open_time": bool(idx.is_monotonic_increasing),
        "max_time_gap_seconds": float(diffs.max().total_seconds()) if len(diffs) else np.nan,
        "gaps_over_2m": int((diffs > pd.Timedelta(minutes=2)).sum()),
    }


def aggregate_trades(symbol: str, trades: pd.DataFrame, window: str) -> pd.DataFrame:
    freq = window_to_timedelta(window)
    t = trades.copy()
    t["window_start"] = t["timestamp"].dt.floor(freq)
    grouped = t.groupby("window_start", sort=True)
    out = pd.DataFrame(index=grouped.size().index)
    out.index = pd.DatetimeIndex(out.index, tz="UTC")
    out.index.name = "window_start"
    out["event_time"] = out.index + freq
    out["symbol"] = symbol
    out["agg_window"] = window
    out["price_open"] = grouped["price"].first()
    out["price_close"] = grouped["price"].last()
    out["price_high"] = grouped["price"].max()
    out["price_low"] = grouped["price"].min()
    out["total_volume"] = grouped["quantity"].sum()
    out["trade_count"] = grouped.size().astype("int64")
    out["buy_aggressive_volume"] = grouped["buy_aggressive_volume"].sum()
    out["sell_aggressive_volume"] = grouped["sell_aggressive_volume"].sum()
    out["signed_volume"] = out["buy_aggressive_volume"] - out["sell_aggressive_volume"]
    out["imbalance"] = out["signed_volume"] / (out["total_volume"] + 1e-12)
    out["buy_trade_count"] = grouped["is_buy_aggressor"].sum().astype("int64")
    out["sell_trade_count"] = out["trade_count"] - out["buy_trade_count"]
    out["trade_count_imbalance"] = (out["buy_trade_count"] - out["sell_trade_count"]) / (out["trade_count"] + 1e-12)
    out["avg_trade_size"] = out["total_volume"] / (out["trade_count"] + 1e-12)
    out["return_window"] = np.log(out["price_close"] / out["price_open"])
    out["realized_range"] = np.log(out["price_high"] / out["price_low"])
    out["CVD"] = out["signed_volume"].cumsum()

    baseline = max(60, int(pd.Timedelta(hours=2) / freq))
    minp = max(20, baseline // 5)
    slope_bars = max(3, int(pd.Timedelta(minutes=5) / freq))
    out["buy_aggressive_volume_zscore"] = rolling_zscore(out["buy_aggressive_volume"], baseline, minp)
    out["sell_aggressive_volume_zscore"] = rolling_zscore(out["sell_aggressive_volume"], baseline, minp)
    out["volume_zscore"] = rolling_zscore(out["total_volume"], baseline, minp)
    out["trade_count_zscore"] = rolling_zscore(out["trade_count"], baseline, minp)
    out["signed_volume_zscore"] = rolling_zscore(out["signed_volume"], baseline, minp)
    out["realized_vol_zscore"] = rolling_zscore(out["realized_range"], baseline, minp)
    out["return_zscore"] = rolling_zscore(out["return_window"], baseline, minp)
    out["abs_return_q30"] = rolling_quantile(out["return_window"].abs(), baseline, 0.30, minp)
    out["abs_return_q70"] = rolling_quantile(out["return_window"].abs(), baseline, 0.70, minp)
    out["vol_q20"] = rolling_quantile(out["realized_range"], baseline, 0.20, minp)
    out["vol_q30"] = rolling_quantile(out["realized_range"], baseline, 0.30, minp)
    out["volume_q20"] = rolling_quantile(out["total_volume"], baseline, 0.20, minp)
    out["volume_q30"] = rolling_quantile(out["total_volume"], baseline, 0.30, minp)
    out["volume_q90"] = rolling_quantile(out["total_volume"], baseline, 0.90, minp)
    out["volume_q95"] = rolling_quantile(out["total_volume"], baseline, 0.95, minp)
    out["buy_volume_q90"] = rolling_quantile(out["buy_aggressive_volume"], baseline, 0.90, minp)
    out["buy_volume_q95"] = rolling_quantile(out["buy_aggressive_volume"], baseline, 0.95, minp)
    out["sell_volume_q90"] = rolling_quantile(out["sell_aggressive_volume"], baseline, 0.90, minp)
    out["sell_volume_q95"] = rolling_quantile(out["sell_aggressive_volume"], baseline, 0.95, minp)
    out["CVD_rolling_slope"] = (out["CVD"] - out["CVD"].shift(slope_bars)) / slope_bars
    out["price_rolling_slope"] = (np.log(out["price_close"]) - np.log(out["price_close"]).shift(slope_bars)) / slope_bars
    out["CVD_slope_zscore"] = rolling_zscore(out["CVD_rolling_slope"], baseline, minp)
    lookback = max(6, int(pd.Timedelta(minutes=15) / freq))
    out["recent_price_low"] = out["price_low"].rolling(lookback, min_periods=max(3, lookback // 3)).min().shift(1)
    out["recent_price_high"] = out["price_high"].rolling(lookback, min_periods=max(3, lookback // 3)).max().shift(1)
    out["recent_cvd_low"] = out["CVD"].rolling(lookback, min_periods=max(3, lookback // 3)).min().shift(1)
    out["recent_cvd_high"] = out["CVD"].rolling(lookback, min_periods=max(3, lookback // 3)).max().shift(1)
    out["own_vol_regime"] = pd.cut(
        out["realized_range"].rolling(baseline, min_periods=minp).rank(pct=True),
        bins=[-np.inf, 0.33, 0.66, np.inf],
        labels=["low_vol", "mid_vol", "high_vol"],
    ).astype("object")
    out["own_vol_regime"] = out["own_vol_regime"].fillna("unknown")
    return out.replace([np.inf, -np.inf], np.nan).reset_index()


def threshold_masks(df: pd.DataFrame, side: str, threshold: str) -> tuple[pd.Series, pd.Series]:
    if side == "buy":
        aggr = "buy_aggressive_volume"
        zcol = "buy_aggressive_volume_zscore"
        q90 = "buy_volume_q90"
        q95 = "buy_volume_q95"
    else:
        aggr = "sell_aggressive_volume"
        zcol = "sell_aggressive_volume_zscore"
        q90 = "sell_volume_q90"
        q95 = "sell_volume_q95"
    if threshold == "z2":
        aggr_mask = df[zcol] > 2.0
        volume_mask = df["volume_zscore"] > 2.0
    elif threshold == "z3":
        aggr_mask = df[zcol] > 3.0
        volume_mask = df["volume_zscore"] > 3.0
    elif threshold == "p90":
        aggr_mask = df[aggr] >= df[q90]
        volume_mask = df["total_volume"] >= df["volume_q90"]
    elif threshold == "p95":
        aggr_mask = df[aggr] >= df[q95]
        volume_mask = df["total_volume"] >= df["volume_q95"]
    else:
        raise ValueError(threshold)
    return aggr_mask.fillna(False), volume_mask.fillna(False)


def decluster_events(df: pd.DataFrame, time_col: str = "event_time") -> pd.DataFrame:
    if df.empty:
        return df
    window = str(df["agg_window"].iloc[0]) if "agg_window" in df.columns else "60s"
    cooldown = max(pd.Timedelta(hours=24), pd.Timedelta(window) * 3)
    ordered = df.sort_values(time_col).copy()
    keep = []
    last_time: pd.Timestamp | None = None
    for ts in pd.to_datetime(ordered[time_col], utc=True):
        if last_time is None or ts - last_time >= cooldown:
            keep.append(True)
            last_time = ts
        else:
            keep.append(False)
    return ordered.loc[keep]


def build_agg_events(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        z = 2.0 if threshold in {"z2", "p90"} else 3.0
        buy_aggr, volume = threshold_masks(df, "buy", threshold)
        sell_aggr, sell_volume = threshold_masks(df, "sell", threshold)
        pos_expand = (df["return_window"] > df["abs_return_q70"]) | (df["return_zscore"] > 1.0)
        neg_expand = (df["return_window"] < -df["abs_return_q70"]) | (df["return_zscore"] < -1.0)
        absorbed = df["return_window"].abs() <= df["abs_return_q30"]
        low_vol_prev = (df["realized_range"].shift(1) <= df["vol_q30"].shift(1)) & (
            df["total_volume"].shift(1) <= df["volume_q30"].shift(1)
        )
        very_low_vol_prev = (df["realized_range"].shift(1) <= df["vol_q20"].shift(1)) & (
            df["total_volume"].shift(1) <= df["volume_q20"].shift(1)
        )
        compression = low_vol_prev if threshold in {"z2", "p90"} else very_low_vol_prev

        event_specs = [
            ("buy_burst_expansive", buy_aggr & volume & pos_expand, 1),
            ("buy_burst_absorbed", buy_aggr & volume & (absorbed | (df["return_window"] <= 0)), -1),
            ("sell_burst_expansive", sell_aggr & sell_volume & neg_expand, -1),
            ("sell_burst_absorbed", sell_aggr & sell_volume & (absorbed | (df["return_window"] >= 0)), 1),
            (
                "cvd_bullish_divergence",
                (df["return_zscore"] < -z)
                & (df["price_low"] <= df["recent_price_low"])
                & ((df["CVD"] > df["recent_cvd_low"]) | (df["CVD_slope_zscore"] > z / 2.0)),
                1,
            ),
            (
                "cvd_bearish_divergence",
                (df["return_zscore"] > z)
                & (df["price_high"] >= df["recent_price_high"])
                & ((df["CVD"] < df["recent_cvd_high"]) | (df["CVD_slope_zscore"] < -z / 2.0)),
                -1,
            ),
            ("compression_then_burst_up", compression & volume & pos_expand, 1),
            ("compression_then_burst_down", compression & sell_volume & neg_expand, -1),
        ]
        for name, mask, side in event_specs:
            picked = df.loc[mask.fillna(False)].copy()
            if picked.empty:
                continue
            picked["event_name"] = name
            picked["threshold"] = threshold
            picked["side"] = side
            picked = decluster_events(picked)
            rows.append(
                picked[
                    [
                        "event_time",
                        "symbol",
                        "agg_window",
                        "event_name",
                        "threshold",
                        "side",
                        "own_vol_regime",
                        "return_window",
                        "volume_zscore",
                        "buy_aggressive_volume_zscore",
                        "sell_aggressive_volume_zscore",
                        "CVD_slope_zscore",
                    ]
                ]
            )
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def price_source_from_agg(agg: pd.DataFrame, symbol: str) -> PriceSource:
    prices = agg[["event_time", "price_close", "own_vol_regime"]].copy()
    prices = prices.rename(columns={"event_time": "price_time", "price_close": "price"})
    prices["price_time"] = pd.to_datetime(prices["price_time"], utc=True)
    prices = prices.dropna(subset=["price_time", "price"]).sort_values("price_time").drop_duplicates("price_time")
    return PriceSource(symbol=symbol, prices=prices)


def price_source_from_candles(candles: pd.DataFrame, symbol: str) -> PriceSource:
    prices = candles[["close_time_event", "close"]].copy()
    prices = prices.rename(columns={"close_time_event": "price_time", "close": "price"})
    prices["price_time"] = pd.to_datetime(prices["price_time"], utc=True)
    prices = prices.dropna(subset=["price_time", "price"]).sort_values("price_time").drop_duplicates("price_time")
    ret = np.log(prices["price"] / prices["price"].shift(1))
    vol = ret.rolling(60, min_periods=20).std().shift(1)
    pct = vol.rolling(60 * 24 * 14, min_periods=60 * 24).rank(pct=True)
    prices["own_vol_regime"] = pd.cut(
        pct, bins=[-np.inf, 0.33, 0.66, np.inf], labels=["low_vol", "mid_vol", "high_vol"]
    ).astype("object")
    prices["own_vol_regime"] = prices["own_vol_regime"].fillna("unknown")
    return PriceSource(symbol=symbol, prices=prices)


def build_market_regimes(candle_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = []
    for symbol, df in candle_map.items():
        temp = df[["close_time_event", "close"]].copy()
        temp = temp.rename(columns={"close_time_event": "event_time", "close": symbol})
        frames.append(temp)
    if not frames:
        return pd.DataFrame()
    wide = frames[0]
    for frame in frames[1:]:
        wide = wide.merge(frame, on="event_time", how="outer")
    wide = wide.sort_values("event_time").ffill()
    wide["event_time"] = pd.to_datetime(wide["event_time"], utc=True)
    symbols = [c for c in wide.columns if c != "event_time"]
    for symbol in symbols:
        wide[f"{symbol}_ret_60m"] = np.log(wide[symbol] / wide[symbol].shift(60))
        wide[f"{symbol}_ret_5m"] = np.log(wide[symbol] / wide[symbol].shift(5))
    if "BTCUSDC" in symbols:
        btc_ret = wide["BTCUSDC_ret_60m"]
        btc_vol = np.log(wide["BTCUSDC"] / wide["BTCUSDC"].shift(1)).rolling(60, min_periods=30).std().shift(1)
        btc_vol_pct = btc_vol.rolling(60 * 24 * 14, min_periods=60 * 24).rank(pct=True)
        wide["btc_direction_regime"] = np.select(
            [btc_ret > 0.0015, btc_ret < -0.0015],
            ["BTC_up", "BTC_down"],
            default="BTC_flat",
        )
        wide["btc_vol_regime"] = np.select(
            [btc_vol_pct >= 0.80, btc_vol_pct <= 0.20],
            ["BTC_high_vol", "BTC_low_vol"],
            default="BTC_mid_vol",
        )
    else:
        wide["btc_direction_regime"] = "BTC_unknown"
        wide["btc_vol_regime"] = "BTC_unknown"
    ret_cols = [f"{s}_ret_5m" for s in symbols if f"{s}_ret_5m" in wide.columns]
    if ret_cols:
        dispersion = wide[ret_cols].std(axis=1)
        disp_pct = dispersion.rolling(60 * 24 * 14, min_periods=60 * 24).rank(pct=True)
        wide["cross_dispersion_regime"] = np.where(disp_pct >= 0.70, "cross_dispersion_high", "cross_dispersion_low")
    else:
        wide["cross_dispersion_regime"] = "cross_dispersion_unknown"
    if "BTCUSDC_ret_60m" in wide.columns and "ETHUSDC_ret_60m" in wide.columns:
        aligned = np.sign(wide["BTCUSDC_ret_60m"].fillna(0.0)) == np.sign(wide["ETHUSDC_ret_60m"].fillna(0.0))
        wide["btc_eth_alignment_regime"] = np.where(aligned, "BTC_ETH_aligned", "BTC_ETH_divergent")
    else:
        wide["btc_eth_alignment_regime"] = "BTC_ETH_unknown"
    wide["btc_regime"] = wide["btc_direction_regime"].astype(str) + "|" + wide["btc_vol_regime"].astype(str)
    wide["cross_market_regime"] = (
        wide["cross_dispersion_regime"].astype(str) + "|" + wide["btc_eth_alignment_regime"].astype(str)
    )
    return wide[
        ["event_time", "btc_regime", "cross_market_regime", "btc_direction_regime", "btc_vol_regime"]
    ].dropna(subset=["event_time"])


def add_regimes(events: pd.DataFrame, regimes: pd.DataFrame, price_sources: dict[str, PriceSource]) -> pd.DataFrame:
    if events.empty:
        return events
    out = events.copy()
    out["event_time"] = pd.to_datetime(out["event_time"], utc=True)
    if regimes.empty:
        out["btc_regime"] = "unknown"
        out["cross_market_regime"] = "unknown"
    else:
        out = pd.merge_asof(
            out.sort_values("event_time"),
            regimes.sort_values("event_time"),
            on="event_time",
            direction="backward",
        )
        out["btc_regime"] = out["btc_regime"].fillna("unknown")
        out["cross_market_regime"] = out["cross_market_regime"].fillna("unknown")
    if "own_vol_regime" not in out.columns:
        out["own_vol_regime"] = "unknown"
    for symbol, source in price_sources.items():
        mask = out["symbol"].eq(symbol) & out["own_vol_regime"].isna()
        if not mask.any():
            continue
        vol = source.prices[["price_time", "own_vol_regime"]].rename(columns={"price_time": "event_time"})
        merged = pd.merge_asof(
            out.loc[mask, ["event_time"]].sort_values("event_time"),
            vol.sort_values("event_time"),
            on="event_time",
            direction="backward",
        )
        out.loc[mask, "own_vol_regime"] = merged["own_vol_regime"].to_numpy()
    out["own_vol_regime"] = out["own_vol_regime"].fillna("unknown")
    return out


def compute_forward_returns(events: pd.DataFrame, price_sources: dict[str, PriceSource], horizons: list[pd.Timedelta]) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    rows = []
    for symbol, group in events.groupby("symbol"):
        source = price_sources.get(symbol)
        if source is None or source.prices.empty:
            logging.warning("No price source for %s; skipping %d events", symbol, len(group))
            continue
        prices = source.prices.sort_values("price_time")
        times = datetime_to_ns(prices["price_time"])
        vals = prices["price"].to_numpy(float)
        valid = np.isfinite(vals) & (vals > 0)
        times = times[valid]
        vals = vals[valid]
        if len(vals) < 10:
            continue
        for _, event in group.iterrows():
            event_ns = int(pd.Timestamp(event["event_time"]).to_datetime64().astype("datetime64[ns]").astype("int64"))
            entry_i = int(np.searchsorted(times, event_ns, side="right"))
            if entry_i >= len(vals):
                continue
            entry_time_ns = int(times[entry_i])
            entry_price = float(vals[entry_i])
            for horizon in horizons:
                exit_i = int(np.searchsorted(times, entry_time_ns + int(horizon.value), side="left"))
                if exit_i >= len(vals):
                    continue
                gross = float(event["side"]) * (float(vals[exit_i]) / entry_price - 1.0)
                base = event.to_dict()
                base.update(
                    {
                        "horizon": td_label(horizon),
                        "entry_time": pd.Timestamp(entry_time_ns, unit="ns", tz="UTC"),
                        "exit_time": pd.Timestamp(int(times[exit_i]), unit="ns", tz="UTC"),
                        "entry_price": entry_price,
                        "exit_price": float(vals[exit_i]),
                        "gross_return": gross,
                    }
                )
                for cost_name, cost in COST_SCENARIOS.items():
                    row = dict(base)
                    row["cost_scenario"] = cost_name
                    row["cost_return"] = cost
                    row["net_return"] = gross - cost
                    row["baseline_type"] = "event"
                    rows.append(row)
    return pd.DataFrame(rows)


def sample_baseline_times(
    symbol: str,
    n: int,
    price_sources: dict[str, PriceSource],
    after: pd.Timestamp | None,
    before: pd.Timestamp | None,
    own_vol_regime: str | None = None,
) -> pd.DataFrame:
    source = price_sources.get(symbol)
    if source is None:
        return pd.DataFrame()
    prices = source.prices.copy()
    if after is not None:
        prices = prices[prices["price_time"] >= after]
    if before is not None:
        prices = prices[prices["price_time"] <= before]
    if own_vol_regime:
        prices = prices[prices["own_vol_regime"].eq(own_vol_regime)]
    if prices.empty or n <= 0:
        return pd.DataFrame()
    rng = np.random.default_rng(abs(hash((symbol, n, own_vol_regime, RANDOM_SEED))) % (2**32))
    take = min(n, len(prices))
    idx = rng.choice(np.arange(len(prices)), size=take, replace=False)
    return prices.iloc[idx][["price_time", "own_vol_regime"]].rename(columns={"price_time": "event_time"})


def build_baseline_events(event_returns: pd.DataFrame, price_sources: dict[str, PriceSource]) -> pd.DataFrame:
    if event_returns.empty:
        return pd.DataFrame()
    combos = event_returns[event_returns["baseline_type"].eq("event")][
        ["symbol", "agg_window", "event_name", "threshold", "horizon", "side"]
    ].drop_duplicates()
    rows = []
    for _, combo in combos.iterrows():
        subset = event_returns[
            (event_returns["baseline_type"].eq("event"))
            & (event_returns["symbol"].eq(combo["symbol"]))
            & (event_returns["agg_window"].eq(combo["agg_window"]))
            & (event_returns["event_name"].eq(combo["event_name"]))
            & (event_returns["threshold"].eq(combo["threshold"]))
            & (event_returns["horizon"].eq(combo["horizon"]))
            & (event_returns["cost_scenario"].eq("gross_no_cost"))
        ]
        n = len(subset)
        if n == 0:
            continue
        after = pd.to_datetime(subset["event_time"], utc=True).min()
        before = pd.to_datetime(subset["event_time"], utc=True).max()
        horizon_td = pd.Timedelta(str(combo["horizon"]))

        sampled = sample_baseline_times(combo["symbol"], min(n, 100), price_sources, after, before, None)
        if not sampled.empty:
            sampled["symbol"] = combo["symbol"]
            sampled["agg_window"] = combo["agg_window"]
            sampled["event_name"] = combo["event_name"]
            sampled["threshold"] = combo["threshold"]
            sampled["side"] = combo["side"]
            sampled["baseline_type"] = "random_same_frequency"
            sampled["own_vol_regime"] = sampled["own_vol_regime"].fillna("unknown")
            sampled["btc_regime"] = "baseline"
            sampled["cross_market_regime"] = "baseline"
            ret = compute_forward_returns(sampled, price_sources, [horizon_td])
            if not ret.empty:
                ret["baseline_type"] = "random_same_frequency"
                rows.append(ret)

        same_vol_parts = []
        for vol_regime, vol_group in subset.groupby("own_vol_regime", dropna=False):
            sampled_vol = sample_baseline_times(
                combo["symbol"], min(len(vol_group), 50), price_sources, after, before, str(vol_regime)
            )
            if not sampled_vol.empty:
                same_vol_parts.append(sampled_vol)
        if same_vol_parts:
            sampled_vol = pd.concat(same_vol_parts, ignore_index=True)
            sampled_vol["symbol"] = combo["symbol"]
            sampled_vol["agg_window"] = combo["agg_window"]
            sampled_vol["event_name"] = combo["event_name"]
            sampled_vol["threshold"] = combo["threshold"]
            sampled_vol["side"] = combo["side"]
            sampled_vol["baseline_type"] = "random_same_vol_regime"
            sampled_vol["own_vol_regime"] = sampled_vol["own_vol_regime"].fillna("unknown")
            sampled_vol["btc_regime"] = "baseline"
            sampled_vol["cross_market_regime"] = "baseline"
            ret = compute_forward_returns(sampled_vol, price_sources, [horizon_td])
            if not ret.empty:
                ret["baseline_type"] = "random_same_vol_regime"
                rows.append(ret)

        all_prices = price_sources[combo["symbol"]].prices
        all_events = all_prices[["price_time", "own_vol_regime"]].rename(columns={"price_time": "event_time"}).copy()
        all_events = all_events[(all_events["event_time"] >= after) & (all_events["event_time"] <= before)]
        all_events["symbol"] = combo["symbol"]
        all_events["agg_window"] = combo["agg_window"]
        all_events["event_name"] = combo["event_name"]
        all_events["threshold"] = combo["threshold"]
        all_events["side"] = combo["side"]
        all_events["baseline_type"] = "all_prices_same_horizon"
        all_events["btc_regime"] = "baseline"
        all_events["cross_market_regime"] = "baseline"
        if len(all_events) > 200:
            all_events = all_events.sample(200, random_state=RANDOM_SEED)
        ret = compute_forward_returns(all_events, price_sources, [horizon_td])
        if not ret.empty:
            ret["baseline_type"] = "all_prices_same_horizon"
            rows.append(ret)

        source = price_sources.get(combo["symbol"])
        if source is not None:
            period = source.prices[(source.prices["price_time"] >= after) & (source.prices["price_time"] <= before)]
            if len(period) >= 2:
                gross = float(combo["side"]) * (period["price"].iloc[-1] / period["price"].iloc[0] - 1.0)
                for cost_name, cost in COST_SCENARIOS.items():
                    rows.append(
                        pd.DataFrame(
                            [
                                {
                                    "event_time": after,
                                    "symbol": combo["symbol"],
                                    "agg_window": combo["agg_window"],
                                    "event_name": combo["event_name"],
                                    "threshold": combo["threshold"],
                                    "side": combo["side"],
                                    "own_vol_regime": "baseline",
                                    "btc_regime": "baseline",
                                    "cross_market_regime": "baseline",
                                    "horizon": combo["horizon"],
                                    "gross_return": gross,
                                    "cost_scenario": cost_name,
                                    "cost_return": cost,
                                    "net_return": gross - cost,
                                    "baseline_type": "buy_and_hold_period",
                                }
                            ]
                        )
                    )
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def forward_returns_for_times(
    symbol: str,
    event_times: Iterable[object],
    side: int,
    horizon: pd.Timedelta,
    price_sources: dict[str, PriceSource],
) -> tuple[np.ndarray, pd.Series]:
    source = price_sources.get(symbol)
    if source is None or source.prices.empty:
        return np.array([], dtype=float), pd.Series(dtype="datetime64[ns, UTC]")
    prices = source.prices.sort_values("price_time")
    price_times = datetime_to_ns(prices["price_time"])
    vals = prices["price"].to_numpy(float)
    valid_prices = np.isfinite(vals) & (vals > 0)
    price_times = price_times[valid_prices]
    vals = vals[valid_prices]
    if len(vals) < 10:
        return np.array([], dtype=float), pd.Series(dtype="datetime64[ns, UTC]")
    event_ns = datetime_to_ns(event_times)
    entry_i = np.searchsorted(price_times, event_ns, side="right")
    valid = entry_i < len(vals)
    entry_i = entry_i[valid]
    if len(entry_i) == 0:
        return np.array([], dtype=float), pd.Series(dtype="datetime64[ns, UTC]")
    exit_targets = price_times[entry_i] + int(horizon.value)
    exit_i = np.searchsorted(price_times, exit_targets, side="left")
    valid_exit = exit_i < len(vals)
    entry_i = entry_i[valid_exit]
    exit_i = exit_i[valid_exit]
    returns = float(side) * (vals[exit_i] / vals[entry_i] - 1.0)
    kept_times = pd.to_datetime(np.asarray(event_ns)[valid][valid_exit], utc=True)
    return returns, pd.Series(kept_times)


def build_baseline_summary(event_returns: pd.DataFrame, price_sources: dict[str, PriceSource]) -> pd.DataFrame:
    if event_returns.empty:
        return pd.DataFrame()
    combo_cols = ["symbol", "agg_window", "event_name", "threshold", "horizon", "side"]
    gross_events = event_returns[
        event_returns["baseline_type"].eq("event") & event_returns["cost_scenario"].eq("gross_no_cost")
    ].copy()
    rows = []
    for keys, subset in gross_events.groupby(combo_cols, dropna=False):
        combo = dict(zip(combo_cols, keys))
        if subset.empty:
            continue
        after = pd.to_datetime(subset["event_time"], utc=True).min()
        before = pd.to_datetime(subset["event_time"], utc=True).max()
        horizon_td = pd.Timedelta(str(combo["horizon"]))
        base_extra = {
            "symbol": combo["symbol"],
            "agg_window": combo["agg_window"],
            "event_name": combo["event_name"],
            "threshold": combo["threshold"],
            "horizon": combo["horizon"],
            "btc_regime": "baseline",
            "cross_market_regime": "baseline",
        }

        baseline_sets: list[tuple[str, pd.DataFrame, str]] = []
        sampled = sample_baseline_times(combo["symbol"], min(len(subset), 100), price_sources, after, before, None)
        baseline_sets.append(("random_same_frequency", sampled, "baseline"))

        same_vol_parts = []
        for vol_regime, vol_group in subset.groupby("own_vol_regime", dropna=False):
            sampled_vol = sample_baseline_times(
                combo["symbol"], min(len(vol_group), 50), price_sources, after, before, str(vol_regime)
            )
            if not sampled_vol.empty:
                same_vol_parts.append(sampled_vol)
        baseline_sets.append(
            (
                "random_same_vol_regime",
                pd.concat(same_vol_parts, ignore_index=True) if same_vol_parts else pd.DataFrame(),
                "matched_vol",
            )
        )

        source = price_sources.get(combo["symbol"])
        if source is not None:
            all_events = source.prices[["price_time", "own_vol_regime"]].rename(columns={"price_time": "event_time"}).copy()
            all_events = all_events[(all_events["event_time"] >= after) & (all_events["event_time"] <= before)]
            if len(all_events) > 200:
                all_events = all_events.sample(200, random_state=RANDOM_SEED)
            baseline_sets.append(("all_prices_same_horizon", all_events, "baseline"))

            period = source.prices[(source.prices["price_time"] >= after) & (source.prices["price_time"] <= before)]
            if len(period) >= 2:
                gross = float(combo["side"]) * (period["price"].iloc[-1] / period["price"].iloc[0] - 1.0)
                for cost_name, cost in COST_SCENARIOS.items():
                    rows.append(
                        summarize_return_sample(
                            pd.DataFrame({"event_time": [after], "net_return": [gross - cost]}),
                            "net_return",
                            {
                                **base_extra,
                                "baseline_type": "buy_and_hold_period",
                                "own_vol_regime": "baseline",
                                "cost_scenario": cost_name,
                            },
                        )
                    )

        for baseline_type, sampled_df, vol_label in baseline_sets:
            if sampled_df.empty:
                continue
            gross_returns, kept_times = forward_returns_for_times(
                str(combo["symbol"]), sampled_df["event_time"], int(combo["side"]), horizon_td, price_sources
            )
            if len(gross_returns) == 0:
                continue
            for cost_name, cost in COST_SCENARIOS.items():
                temp = pd.DataFrame({"event_time": kept_times, "net_return": gross_returns - cost})
                rows.append(
                    summarize_return_sample(
                        temp,
                        "net_return",
                        {
                            **base_extra,
                            "baseline_type": baseline_type,
                            "own_vol_regime": vol_label,
                            "cost_scenario": cost_name,
                        },
                    )
                )
    return pd.DataFrame(rows)


def sample_pool(pool: pd.DataFrame, n: int, seed_key: object) -> pd.DataFrame:
    if pool.empty:
        return pool
    take = min(max(int(n), 1), len(pool))
    if len(pool) <= take:
        return pool.copy()
    seed = abs(hash((seed_key, RANDOM_SEED))) % (2**32)
    return pool.sample(take, random_state=seed).copy()


def build_baseline_summary(event_returns: pd.DataFrame, price_sources: dict[str, PriceSource]) -> pd.DataFrame:  # type: ignore[no-redef]
    if event_returns.empty:
        return pd.DataFrame()
    combo_cols = ["symbol", "agg_window", "event_name", "threshold", "horizon", "side"]
    gross_events = event_returns[
        event_returns["baseline_type"].eq("event") & event_returns["cost_scenario"].eq("gross_no_cost")
    ].copy()
    if gross_events.empty:
        return pd.DataFrame()

    pool_keys = gross_events[["symbol", "horizon", "side"]].drop_duplicates()
    pools: dict[tuple[str, str, int, str], pd.DataFrame] = {}
    buyhold: dict[tuple[str, int], float] = {}
    for _, key in pool_keys.iterrows():
        symbol = str(key["symbol"])
        horizon = str(key["horizon"])
        side = int(key["side"])
        source = price_sources.get(symbol)
        if source is None or source.prices.empty:
            continue
        prices = source.prices.sort_values("price_time")
        sample = prices[["price_time", "own_vol_regime"]].rename(columns={"price_time": "event_time"})
        if len(sample) > 5000:
            sample = sample.sample(5000, random_state=abs(hash((symbol, horizon, side, "all"))) % (2**32))
        gross, kept_times = forward_returns_for_times(symbol, sample["event_time"], side, pd.Timedelta(horizon), price_sources)
        pools[(symbol, horizon, side, "random_same_frequency")] = pd.DataFrame(
            {"event_time": kept_times, "net_return": gross}
        )
        pools[(symbol, horizon, side, "all_prices_same_horizon")] = pools[
            (symbol, horizon, side, "random_same_frequency")
        ].copy()
        for vol_regime in ["low_vol", "mid_vol", "high_vol", "unknown"]:
            vol_sample = sample[sample["own_vol_regime"].eq(vol_regime)]
            if len(vol_sample) > 1000:
                vol_sample = vol_sample.sample(
                    1000, random_state=abs(hash((symbol, horizon, side, vol_regime))) % (2**32)
                )
            gross_vol, kept_vol = forward_returns_for_times(
                symbol, vol_sample["event_time"], side, pd.Timedelta(horizon), price_sources
            )
            pools[(symbol, horizon, side, f"same_vol:{vol_regime}")] = pd.DataFrame(
                {"event_time": kept_vol, "net_return": gross_vol}
            )
        if (symbol, side) not in buyhold and len(prices) >= 2:
            buyhold[(symbol, side)] = float(side) * (prices["price"].iloc[-1] / prices["price"].iloc[0] - 1.0)

    rows = []
    for keys, subset in gross_events.groupby(combo_cols, dropna=False):
        combo = dict(zip(combo_cols, keys))
        symbol = str(combo["symbol"])
        horizon = str(combo["horizon"])
        side = int(combo["side"])
        base_extra = {
            "symbol": symbol,
            "agg_window": combo["agg_window"],
            "event_name": combo["event_name"],
            "threshold": combo["threshold"],
            "horizon": horizon,
            "btc_regime": "baseline",
            "cross_market_regime": "baseline",
        }
        for baseline_type in ["random_same_frequency", "all_prices_same_horizon"]:
            pool = pools.get((symbol, horizon, side, baseline_type), pd.DataFrame())
            picked = sample_pool(pool, min(len(subset), 200), (baseline_type, tuple(keys)))
            if picked.empty:
                continue
            for cost_name, cost in COST_SCENARIOS.items():
                temp = picked.copy()
                temp["net_return"] = temp["net_return"] - cost
                rows.append(
                    summarize_return_sample(
                        temp,
                        "net_return",
                        {
                            **base_extra,
                            "baseline_type": baseline_type,
                            "own_vol_regime": "baseline",
                            "cost_scenario": cost_name,
                        },
                    )
                )

        same_vol_parts = []
        for vol_regime, vol_group in subset.groupby("own_vol_regime", dropna=False):
            pool = pools.get((symbol, horizon, side, f"same_vol:{vol_regime}"), pd.DataFrame())
            same_vol_parts.append(sample_pool(pool, min(len(vol_group), 50), ("same_vol", tuple(keys), vol_regime)))
        non_empty_same_vol = [x for x in same_vol_parts if not x.empty]
        same_vol = pd.concat(non_empty_same_vol, ignore_index=True) if non_empty_same_vol else pd.DataFrame()
        if not same_vol.empty:
            for cost_name, cost in COST_SCENARIOS.items():
                temp = same_vol.copy()
                temp["net_return"] = temp["net_return"] - cost
                rows.append(
                    summarize_return_sample(
                        temp,
                        "net_return",
                        {
                            **base_extra,
                            "baseline_type": "random_same_vol_regime",
                            "own_vol_regime": "matched_vol",
                            "cost_scenario": cost_name,
                        },
                    )
                )

        if (symbol, side) in buyhold:
            event_time = pd.to_datetime(subset["event_time"], utc=True).min()
            gross_bh = buyhold[(symbol, side)]
            for cost_name, cost in COST_SCENARIOS.items():
                rows.append(
                    summarize_return_sample(
                        pd.DataFrame({"event_time": [event_time], "net_return": [gross_bh - cost]}),
                        "net_return",
                        {
                            **base_extra,
                            "baseline_type": "buy_and_hold_period",
                            "own_vol_regime": "baseline",
                            "cost_scenario": cost_name,
                        },
                    )
                )
    return pd.DataFrame(rows)


def resample_candle_window(candle_map: dict[str, pd.DataFrame], window: str) -> pd.DataFrame:
    frames = []
    freq = pd.Timedelta(window)
    if freq < pd.Timedelta(minutes=1):
        return pd.DataFrame()
    for symbol, candles in candle_map.items():
        temp = candles.set_index("open_time").sort_index()
        res = temp.resample(freq, label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        res = res.dropna(subset=["open", "close"]).reset_index()
        res["event_time"] = res["open_time"] + freq
        res["symbol"] = symbol
        res["return_window"] = np.log(res["close"] / res["open"])
        ret = res["return_window"]
        base = max(60, int(pd.Timedelta(hours=24) / freq))
        minp = max(30, base // 5)
        res["return_zscore"] = rolling_zscore(ret, base, minp)
        res["vol"] = ret.rolling(max(10, int(pd.Timedelta(hours=2) / freq)), min_periods=10).std().shift(1)
        frames.append(res[["event_time", "symbol", "close", "volume", "return_window", "return_zscore", "vol"]])
    if not frames:
        return pd.DataFrame()
    panel = pd.concat(frames, ignore_index=True)
    wide = panel.pivot(index="event_time", columns="symbol", values=["return_window", "return_zscore", "vol", "close"])
    wide.columns = [f"{symbol}_{field}" for field, symbol in wide.columns]
    wide = wide.reset_index().sort_values("event_time")
    return wide


def build_cross_pair_events(candle_map: dict[str, pd.DataFrame], windows: list[str]) -> pd.DataFrame:
    rows = []
    symbols = set(candle_map)
    for window in windows:
        wide = resample_candle_window(candle_map, window)
        if wide.empty:
            continue
        for threshold in THRESHOLDS:
            z = 2.0 if threshold in {"z2", "p90"} else 3.0
            q = 0.90 if threshold in {"z2", "p90"} else 0.95
            ret_cols = [c for c in wide.columns if c.endswith("_return_window")]
            if ret_cols:
                dispersion = wide[ret_cols].std(axis=1)
                disp_q = dispersion.rolling(500, min_periods=100).quantile(q).shift(1)
            else:
                dispersion = pd.Series(np.nan, index=wide.index)
                disp_q = pd.Series(np.nan, index=wide.index)

            if {"SOLUSDC", "XRPUSDC"}.issubset(symbols):
                sol_z = wide.get("SOLUSDC_return_zscore")
                xrp_z = wide.get("XRPUSDC_return_zscore")
                btc_ret = wide.get("BTCUSDC_return_window", pd.Series(0.0, index=wide.index))
                eth_ret = wide.get("ETHUSDC_return_window", pd.Series(0.0, index=wide.index))
                if sol_z is not None and xrp_z is not None:
                    up = (sol_z > z) & (xrp_z.abs() < z / 2.0) & (btc_ret > -0.001) & (eth_ret > -0.001)
                    down = (sol_z < -z) & (xrp_z.abs() < z / 2.0) & (btc_ret < 0.001) & (eth_ret < 0.001)
                    for mask, side in [(up, 1), (down, -1)]:
                        picked = wide.loc[mask.fillna(False), ["event_time"]].copy()
                        if picked.empty:
                            continue
                        picked["symbol"] = "XRPUSDC"
                        picked["agg_window"] = window
                        picked["event_name"] = "cross_pair_lag_SOL_to_XRP"
                        picked["threshold"] = threshold
                        picked["side"] = side
                        picked["own_vol_regime"] = "unknown"
                        rows.append(decluster_events(picked))

            if {"BTCUSDC", "ETHUSDC"}.issubset(symbols):
                btc_z = wide.get("BTCUSDC_return_zscore")
                eth_z = wide.get("ETHUSDC_return_zscore")
                for alt in ["SOLUSDC", "XRPUSDC"]:
                    alt_z = wide.get(f"{alt}_return_zscore")
                    if alt not in symbols or btc_z is None or eth_z is None or alt_z is None:
                        continue
                    up = (btc_z > z) & (eth_z > z / 2.0) & (alt_z < z / 2.0)
                    down = (btc_z < -z) & (eth_z < -z / 2.0) & (alt_z > -z / 2.0)
                    for mask, side in [(up, 1), (down, -1)]:
                        picked = wide.loc[mask.fillna(False), ["event_time"]].copy()
                        if picked.empty:
                            continue
                        picked["symbol"] = alt
                        picked["agg_window"] = window
                        picked["event_name"] = "cross_pair_lag_BTC_ETH_to_alt"
                        picked["threshold"] = threshold
                        picked["side"] = side
                        picked["own_vol_regime"] = "unknown"
                        rows.append(decluster_events(picked))

            if len(ret_cols) >= 3:
                returns = wide[ret_cols].copy()
                clean_names = [c.replace("_return_window", "") for c in ret_cols]
                returns.columns = clean_names
                vol_cols = {s: f"{s}_vol" for s in clean_names if f"{s}_vol" in wide.columns}
                adj = pd.DataFrame(index=wide.index)
                for symbol in clean_names:
                    vol = wide.get(vol_cols.get(symbol, ""), pd.Series(np.nan, index=wide.index))
                    adj[symbol] = returns[symbol] / (vol + 1e-12)
                adj = adj.replace([np.inf, -np.inf], np.nan)
                valid_adj = adj.notna().any(axis=1)
                top_symbol = pd.Series(index=wide.index, dtype="object")
                bottom_symbol = pd.Series(index=wide.index, dtype="object")
                top_symbol.loc[valid_adj] = adj.loc[valid_adj].idxmax(axis=1)
                bottom_symbol.loc[valid_adj] = adj.loc[valid_adj].idxmin(axis=1)
                high_disp = dispersion >= disp_q
                for symbol in clean_names:
                    if symbol not in price_candidate_symbols(candle_map):
                        continue
                    strong_top = adj[symbol] > z
                    strong_bottom = adj[symbol] < -z
                    top_mask = high_disp & top_symbol.eq(symbol) & strong_top
                    bottom_mask = high_disp & bottom_symbol.eq(symbol) & strong_bottom
                    for event_name, mask, side in [
                        ("relative_strength_continuation", top_mask, 1),
                        ("relative_mean_reversion", top_mask, -1),
                        ("relative_mean_reversion", bottom_mask, 1),
                    ]:
                        picked = wide.loc[mask.fillna(False), ["event_time"]].copy()
                        if picked.empty:
                            continue
                        picked["symbol"] = symbol
                        picked["agg_window"] = window
                        picked["event_name"] = event_name
                        picked["threshold"] = threshold
                        picked["side"] = side
                        picked["own_vol_regime"] = "unknown"
                        rows.append(decluster_events(picked))
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["event_time"] = pd.to_datetime(out["event_time"], utc=True)
    return out.drop_duplicates(["event_time", "symbol", "agg_window", "event_name", "threshold", "side"])


def price_candidate_symbols(candle_map: dict[str, pd.DataFrame]) -> set[str]:
    return set(candle_map)


def write_integrity_report(
    agg_inventory: pd.DataFrame,
    candle_inventory: pd.DataFrame,
    audit_summary: pd.DataFrame,
    align_summary: pd.DataFrame,
) -> None:
    ensure_dir(INTEGRITY_MD.parent)
    ensure_dir(REPORT_OUT_DIR)
    summary_path = OUT_DIR / "71_data_integrity_summary.csv"
    ensure_dir(summary_path.parent)
    audit_summary.to_csv(summary_path, index=False)
    lines = [
        "# Stage 71 data integrity audit",
        "",
        "## Data locations",
        "- Raw candles: `data/raw/binance/spot/<SYMBOL>/1m/<SYMBOL>_1m_klines.parquet`",
        "- Raw aggTrades: `data/aggtrades/raw/symbol=<SYMBOL>/date=<YYYY-MM-DD>/aggtrades.parquet`",
        "- Existing aggTrade features: `data/aggtrades/features/`",
        "- Existing model outputs: `data/models/`",
        "- Existing reports: `reports/` and root `*_REPORT.md` files",
        "",
        "## AggTrade inventory",
        markdown_table(agg_inventory),
        "",
        "## Candle inventory",
        markdown_table(candle_inventory[["symbol", "exists", "rows", "start", "end", "path"]]),
        "",
        "## Integrity checks",
        markdown_table(audit_summary),
        "",
        "## Candle/aggTrade alignment",
        markdown_table(align_summary) if not align_summary.empty else "No alignment rows.",
        "",
        "## Causality notes",
        "- aggTrade window features are computed on a closed window ending at `event_time`.",
        "- Rolling z-scores and quantiles use shifted rolling baselines, so the threshold reference excludes the current event window.",
        "- Forward returns enter at the first available price observation strictly after `event_time`.",
        "- The exit uses the first available price observation at or after `entry_time + horizon`.",
        "- Event families are de-clustered causally, keeping the first event per cluster with a minimum 24-hour gap for the same family/threshold/side.",
        "- Binance `m` / `is_buyer_maker=True` is treated as sell-aggressor flow; `False` is buy-aggressor flow.",
        "- No order book fields are read.",
        "",
    ]
    INTEGRITY_MD.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Wrote %s", INTEGRITY_MD)


def build_alignment_summary(agg_map: dict[str, dict[str, pd.DataFrame]], candle_map: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for symbol, by_window in agg_map.items():
        candles = candle_map.get(symbol)
        for window, agg in by_window.items():
            if candles is None or candles.empty:
                rows.append(
                    {
                        "symbol": symbol,
                        "agg_window": window,
                        "agg_start": str(agg["event_time"].min()),
                        "agg_end": str(agg["event_time"].max()),
                        "candle_start": "",
                        "candle_end": "",
                        "overlap_start": "",
                        "overlap_end": "",
                        "has_overlap": False,
                        "note": "missing 1m candles",
                    }
                )
                continue
            agg_start = pd.to_datetime(agg["event_time"], utc=True).min()
            agg_end = pd.to_datetime(agg["event_time"], utc=True).max()
            candle_start = pd.to_datetime(candles["close_time_event"], utc=True).min()
            candle_end = pd.to_datetime(candles["close_time_event"], utc=True).max()
            overlap_start = max(agg_start, candle_start)
            overlap_end = min(agg_end, candle_end)
            rows.append(
                {
                    "symbol": symbol,
                    "agg_window": window,
                    "agg_start": str(agg_start),
                    "agg_end": str(agg_end),
                    "candle_start": str(candle_start),
                    "candle_end": str(candle_end),
                    "overlap_start": str(overlap_start),
                    "overlap_end": str(overlap_end),
                    "has_overlap": bool(overlap_start <= overlap_end),
                    "note": "agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines",
                }
            )
    return pd.DataFrame(rows)


def summarize_results(full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if full.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, empty
    group_cols = [
        "baseline_type",
        "symbol",
        "agg_window",
        "event_name",
        "threshold",
        "horizon",
        "own_vol_regime",
        "btc_regime",
        "cross_market_regime",
        "cost_scenario",
    ]
    rows = []
    for keys, group in full.groupby(group_cols, dropna=False):
        extra = dict(zip(group_cols, keys))
        rows.append(summarize_return_sample(group, "net_return", extra))
    summary = pd.DataFrame(rows)

    month_rows = []
    event_rows = full[full["baseline_type"].eq("event")].copy()
    if not event_rows.empty:
        event_rows["month"] = pd.to_datetime(event_rows["event_time"], utc=True).dt.to_period("M").astype(str)
        month_cols = ["symbol", "agg_window", "event_name", "threshold", "horizon", "cost_scenario", "month"]
        for keys, group in event_rows.groupby(month_cols, dropna=False):
            month_rows.append(summarize_return_sample(group, "net_return", dict(zip(month_cols, keys))))
    by_month = pd.DataFrame(month_rows)

    regime_cols = ["symbol", "agg_window", "event_name", "threshold", "horizon", "own_vol_regime", "btc_regime", "cross_market_regime", "cost_scenario"]
    regime_rows = []
    for keys, group in event_rows.groupby(regime_cols, dropna=False):
        regime_rows.append(summarize_return_sample(group, "net_return", dict(zip(regime_cols, keys))))
    by_regime = pd.DataFrame(regime_rows)

    diag = summary[
        (summary["baseline_type"].eq("event"))
        & (summary["cost_scenario"].eq("realistic_cost"))
        & (summary["n_events"] >= 20)
    ].copy()
    if not diag.empty:
        diag["diagnostic_score"] = (
            diag["expectancy"].fillna(0.0) * np.sqrt(diag["n_events"].clip(lower=1))
            + 0.25 * diag["positive_month_fraction"].fillna(0.0) * diag["expectancy"].fillna(0.0).abs()
            + 0.25 * diag["temporal_stability_score"].fillna(0.0) * diag["expectancy"].fillna(0.0).abs()
        )
        diag = diag.sort_values(["expectancy", "temporal_stability_score", "n_events"], ascending=[False, False, False])
    return summary, by_month, by_regime, diag


def diagnostic_candidates(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    event = summary[
        (summary["baseline_type"].eq("event"))
        & (summary["cost_scenario"].eq("realistic_cost"))
        & (summary["n_events"] >= 100)
        & (summary["expectancy"] > 0)
        & (summary["positive_month_fraction"] >= 0.50)
        & (summary["first_50_expectancy"] > -0.0005)
        & (summary["last_50_expectancy"] > -0.0005)
        & (summary["last_25_expectancy"] > -0.0005)
    ].copy()
    if event.empty:
        return event
    event["candidate_reason"] = "positive realistic-cost expectancy with minimum count and temporal checks"
    return event.sort_values(["expectancy", "n_events"], ascending=[False, False])


def rejected_events(summary: pd.DataFrame, candidates: pd.DataFrame) -> list[str]:
    if summary.empty:
        return []
    all_events = set(summary.loc[summary["baseline_type"].eq("event"), "event_name"].dropna().astype(str))
    kept = set(candidates["event_name"].dropna().astype(str)) if not candidates.empty else set()
    return sorted(all_events - kept)


def write_raw_report(
    summary: pd.DataFrame,
    by_month: pd.DataFrame,
    candidates: pd.DataFrame,
    rejected: list[str],
    agg_inventory: pd.DataFrame,
) -> None:
    top_realistic = pd.DataFrame()
    if not summary.empty:
        top_realistic = summary[
            (summary["baseline_type"].eq("event")) & (summary["cost_scenario"].eq("realistic_cost"))
        ].sort_values(["expectancy", "n_events"], ascending=[False, False]).head(20)
    lines = [
        "# RAW aggTrade event response report",
        "",
        "## Executive answer",
    ]
    if candidates.empty:
        lines.extend(
            [
                "No event passed the conservative candidate gate in this run.",
                "Any positive rows below should be read as diagnostics, not as executable strategy evidence.",
            ]
        )
    else:
        lines.extend(
            [
                f"{len(candidates)} diagnostic candidate rows passed the conservative gate.",
                "They still require a frozen next-stage backtest before any strategy claim.",
            ]
        )
    lines.extend(
        [
            "",
            "## Data limitations",
            markdown_table(agg_inventory),
            "",
            "ETHUSDC and XRPUSDC aggTrade events are skipped unless raw aggTrade partitions exist. Cross-pair candle events can still use their 1m candles.",
            "",
            "## Top diagnostic rows by realistic-cost expectancy",
            markdown_table(top_realistic, max_rows=20) if not top_realistic.empty else "No realistic-cost event rows.",
            "",
            "## Candidate rows",
            markdown_table(candidates, max_rows=20) if not candidates.empty else "None.",
            "",
            "## Rejected event families",
            ", ".join(rejected) if rejected else "None.",
            "",
            "## Required questions",
            "1. Do aggTrade events have a consistent temporal signature? Check positive realistic-cost expectancy, month fraction and split metrics. Do not infer edge from isolated rows.",
            "2. Do absorbed and expansive bursts differ? Compare `*_burst_absorbed` versus `*_burst_expansive` rows under the same symbol/window/threshold/horizon.",
            "3. Is there reversal after absorption? Only `buy_burst_absorbed` short-side and `sell_burst_absorbed` long-side rows support that if they survive costs and time splits.",
            "4. Is there continuation after expansive burst? Only `buy_burst_expansive` long-side and `sell_burst_expansive` short-side rows support that if stable.",
            "5. Does CVD divergence help? Treat any positive row as diagnostic unless it beats random and same-vol baselines.",
            "6. Does compression then burst continue? Inspect `compression_then_burst_up/down` against baselines.",
            "7. Does cross-pair lead-lag appear? Inspect `cross_pair_lag_*`, noting candle availability and missing ETH/XRP aggTrades.",
            "8. Does anything survive realistic costs? Candidate rows require `realistic_cost` positive expectancy.",
            "9. Are results stable over time? Use month fraction, first/last split and last-quarter columns.",
            "10. Should any event become a simple strategy? Only rows in the candidate section qualify for stage 72 freezing.",
            "11. Could earlier tests have mixed opposing phenomena? If absorbed and expansive burst rows point in opposite directions, yes, the audit supports that as a plausible failure mode.",
            "12. Which hypotheses are rejected? Families listed above failed the conservative gate in this run.",
            "13. Next hypotheses to freeze: only the manually selected candidate rows, one at a time, without reoptimization.",
            "",
            "## Multiple-comparison warning",
            "This audit intentionally reports many transparent thresholds, horizons and regimes. Positive diagnostics are vulnerable to selection bias until frozen and retested.",
            "",
            "## Output files",
            "- `data/aggtrade_event_study/reports/event_response_full.csv`",
            "- `data/aggtrade_event_study/reports/event_response_summary.csv`",
            "- `data/aggtrade_event_study/reports/event_response_by_month.csv`",
            "- `data/aggtrade_event_study/reports/event_response_by_regime.csv`",
            "- `data/aggtrade_event_study/reports/best_event_candidates_diagnostic.csv`",
            "- `reports/71_data_integrity_audit.md`",
        ]
    )
    RAW_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    logging.info("Wrote %s", RAW_REPORT_MD)


def write_freeze_script_if_needed(candidates: pd.DataFrame) -> None:
    if candidates.empty:
        if FREEZE_SCRIPT.exists():
            logging.info("Not touching existing %s because this run found no candidates", FREEZE_SCRIPT)
        return
    content = '''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Freeze one manually selected event-study candidate from stage 71.

This script intentionally does not re-optimize. It filters the stage-71 full
event-response table to one supplied event/symbol/window/horizon/regime/threshold
and writes a simple frozen trade ledger plus summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("data/aggtrade_event_study/reports/event_response_full.csv")
OUT_DIR = Path("data/aggtrade_event_study/reports/frozen_event_strategy")


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--agg-window", required=True)
    parser.add_argument("--horizon", required=True)
    parser.add_argument("--threshold", required=True)
    parser.add_argument("--regime", default=None, help="Optional own_vol_regime filter, e.g. high_vol")
    parser.add_argument("--cost-scenario", default="realistic_cost")
    args = parser.parse_args()

    df = pd.read_csv(INPUT, parse_dates=["event_time", "entry_time", "exit_time"])
    mask = (
        df["baseline_type"].eq("event")
        & df["event_name"].eq(args.event)
        & df["symbol"].str.upper().eq(args.symbol.upper())
        & df["agg_window"].eq(args.agg_window)
        & df["horizon"].eq(args.horizon)
        & df["threshold"].eq(args.threshold)
        & df["cost_scenario"].eq(args.cost_scenario)
    )
    if args.regime:
        mask &= df["own_vol_regime"].eq(args.regime)
    trades = df.loc[mask].sort_values("event_time").copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.symbol.upper()}_{args.agg_window}_{args.event}_{args.threshold}_{args.horizon}_{args.cost_scenario}"
    trades.to_csv(OUT_DIR / f"{suffix}_trades.csv", index=False)
    returns = trades["net_return"].to_numpy(float)
    summary = pd.DataFrame([
        {
            "event": args.event,
            "symbol": args.symbol.upper(),
            "agg_window": args.agg_window,
            "horizon": args.horizon,
            "threshold": args.threshold,
            "regime": args.regime or "ALL",
            "cost_scenario": args.cost_scenario,
            "n_trades": len(trades),
            "expectancy": float(np.nanmean(returns)) if len(returns) else np.nan,
            "hit_rate": float((returns > 0).mean()) if len(returns) else np.nan,
            "cumulative_return_simple": float(np.nansum(returns)) if len(returns) else 0.0,
            "max_drawdown": max_drawdown(returns),
        }
    ])
    summary.to_csv(OUT_DIR / f"{suffix}_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
'''
    FREEZE_SCRIPT.write_text(content, encoding="utf-8")
    logging.info("Wrote optional freeze script %s", FREEZE_SCRIPT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 71 aggTrade event-response audit.")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--agg-windows", default=",".join(DEFAULT_AGG_WINDOWS))
    parser.add_argument("--horizons", default=",".join(DEFAULT_HORIZONS))
    parser.add_argument("--skip-existing-aggregations", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    symbols = [s.upper() for s in parse_csv(args.symbols)]
    agg_windows = parse_csv(args.agg_windows)
    horizons = [pd.Timedelta(h) for h in parse_csv(args.horizons)]
    ensure_dir(AGG_OUT_DIR)
    ensure_dir(REPORT_OUT_DIR)

    logging.info("Discovering project data")
    agg_inventory = discover_agg_inventory(symbols)
    candle_inventory = discover_candle_inventory(symbols)
    available_agg_symbols = agg_inventory.loc[
        agg_inventory["sufficient_for_event_study"] & agg_inventory["has_required_columns"], "symbol"
    ].tolist()
    logging.info("Available aggTrade symbols: %s", ",".join(available_agg_symbols) or "none")

    candle_map: dict[str, pd.DataFrame] = {}
    audit_rows: list[dict[str, object]] = []
    for symbol in symbols:
        try:
            candles = load_candles(symbol)
            candle_map[symbol] = candles
            audit_rows.append(audit_candles(symbol, candles))
        except Exception as exc:
            logging.warning("Skipping candles for %s: %s", symbol, exc)

    agg_map: dict[str, dict[str, pd.DataFrame]] = {}
    agg_events = []
    price_sources: dict[str, PriceSource] = {}
    for symbol in available_agg_symbols:
        logging.info("Loading raw aggTrades for %s", symbol)
        trades = load_raw_aggtrades(symbol)
        audit_rows.append(audit_trades(symbol, trades))
        agg_map[symbol] = {}
        for window in agg_windows:
            out_path = AGG_OUT_DIR / f"{symbol}_{window}_aggtrade_events.parquet"
            if args.skip_existing_aggregations and out_path.exists():
                agg = pd.read_parquet(out_path)
                agg["event_time"] = pd.to_datetime(agg["event_time"], utc=True)
            else:
                logging.info("Aggregating %s %s", symbol, window)
                agg = aggregate_trades(symbol, trades, window)
                agg.to_parquet(out_path, index=False)
                logging.info("Saved %s rows=%d", out_path, len(agg))
            agg_map[symbol][window] = agg
            events = build_agg_events(agg)
            if not events.empty:
                agg_events.append(events)
            if window not in price_sources.get(symbol, PriceSource(symbol, pd.DataFrame())).prices.get("source_window", pd.Series(dtype=object)).unique():
                if window == "10s" or symbol not in price_sources:
                    price_sources[symbol] = price_source_from_agg(agg, symbol)

    for symbol, candles in candle_map.items():
        if symbol not in price_sources:
            price_sources[symbol] = price_source_from_candles(candles, symbol)

    align_summary = build_alignment_summary(agg_map, candle_map)
    audit_summary = pd.DataFrame(audit_rows)
    write_integrity_report(agg_inventory, candle_inventory, audit_summary, align_summary)

    all_event_frames = []
    if agg_events:
        all_event_frames.append(pd.concat(agg_events, ignore_index=True))
    cross_events = build_cross_pair_events(candle_map, agg_windows)
    if not cross_events.empty:
        all_event_frames.append(cross_events)
    if not all_event_frames:
        raise SystemExit("No events were generated from the available data.")
    events = pd.concat(all_event_frames, ignore_index=True)
    events["event_time"] = pd.to_datetime(events["event_time"], utc=True)
    regimes = build_market_regimes(candle_map)
    events = add_regimes(events, regimes, price_sources)
    event_path = REPORT_OUT_DIR / "event_inventory.csv"
    events.to_csv(event_path, index=False)
    logging.info("Event inventory rows=%d saved=%s", len(events), event_path)

    logging.info("Computing forward returns")
    event_returns = compute_forward_returns(events, price_sources, horizons)
    logging.info("Event forward-return rows=%d", len(event_returns))
    logging.info("Computing baseline summaries")
    baseline_summary = build_baseline_summary(event_returns, price_sources)
    logging.info("Baseline summary rows=%d", len(baseline_summary))
    full = event_returns
    full_path = REPORT_OUT_DIR / "event_response_full.csv"
    full.to_csv(full_path, index=False)

    logging.info("Summarizing event responses")
    summary, by_month, by_regime, diag = summarize_results(full)
    if not baseline_summary.empty:
        summary = pd.concat([summary, baseline_summary], ignore_index=True)
    summary_path = REPORT_OUT_DIR / "event_response_summary.csv"
    month_path = REPORT_OUT_DIR / "event_response_by_month.csv"
    regime_path = REPORT_OUT_DIR / "event_response_by_regime.csv"
    diag_path = REPORT_OUT_DIR / "best_event_candidates_diagnostic.csv"
    summary.to_csv(summary_path, index=False)
    by_month.to_csv(month_path, index=False)
    by_regime.to_csv(regime_path, index=False)
    diag.to_csv(diag_path, index=False)

    candidates = diagnostic_candidates(summary)
    rejected = rejected_events(summary, candidates)
    write_raw_report(summary, by_month, candidates, rejected, agg_inventory)
    write_freeze_script_if_needed(candidates)

    if summary.empty or "baseline_type" not in summary.columns:
        top_expectancy = pd.DataFrame()
        top_stability = pd.DataFrame()
    else:
        top_expectancy = summary[
            (summary["baseline_type"].eq("event")) & (summary["cost_scenario"].eq("realistic_cost"))
        ].sort_values(["expectancy", "n_events"], ascending=[False, False]).head(20)
        top_stability = summary[
            (summary["baseline_type"].eq("event")) & (summary["cost_scenario"].eq("realistic_cost"))
        ].sort_values(["temporal_stability_score", "n_events"], ascending=[False, False]).head(20)

    print("\nGenerated files:")
    for path in [INTEGRITY_MD, full_path, summary_path, month_path, regime_path, diag_path, RAW_REPORT_MD]:
        print(f"- {path}")
    print("\nTop 20 events by realistic-cost expectancy (diagnostic only):")
    cols = ["symbol", "agg_window", "event_name", "threshold", "horizon", "own_vol_regime", "n_events", "expectancy", "positive_month_fraction", "temporal_stability_score"]
    print(top_expectancy[cols].to_string(index=False) if not top_expectancy.empty else "None")
    print("\nTop 20 events by temporal stability (diagnostic only):")
    print(top_stability[cols].to_string(index=False) if not top_stability.empty else "None")
    print("\nRejected event families:")
    print(", ".join(rejected) if rejected else "None")
    print("\nPromising candidates:")
    if candidates.empty:
        print("None under the conservative gate.")
    else:
        print(candidates[cols].head(20).to_string(index=False))
    print("\nRecommended next step:")
    if candidates.empty:
        print("Do not freeze a strategy yet. Review diagnostics versus baselines and reject fragile families.")
    else:
        print(f"Manually choose one candidate and run {FREEZE_SCRIPT} with explicit arguments; do not re-optimize.")


if __name__ == "__main__":
    main()
