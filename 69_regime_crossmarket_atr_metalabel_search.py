#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 69: regime/cross-market/ATR/meta-labeling search.

This stage intentionally moves away from aggTrade microstructure. It tests a
small set of interpretable long-only spot hypotheses on 15m, 30m and 60m bars,
with ATR exits, temporal walk-forward splits and cost-aware reporting.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    raise SystemExit("Missing sklearn in the active venv.") from exc


ROOT = Path(".")
REPORT_DIR = ROOT / "data/regime_crossmarket/reports"
REPORT_PATH = ROOT / "REGIME_CROSSMARKET_ATR_METALABEL_REPORT.md"

SYMBOLS = ["BTCUSDC", "ETHUSDC", "SOLUSDC", "XRPUSDC", "BNBUSDC", "ADAUSDC"]
TIMEFRAMES = ["15m", "30m", "60m"]

COST_SCENARIOS = {
    "gross_no_cost": {"fee_bps_per_side": 0.0, "slippage_bps_per_side": 0.0},
    "low_fee1_slip1": {"fee_bps_per_side": 1.0, "slippage_bps_per_side": 1.0},
    "default_fee10_slip2": {"fee_bps_per_side": 10.0, "slippage_bps_per_side": 2.0},
}

ATR_EXITS = [
    {"exit_id": "atr_tp1p5_sl1p0_t8", "tp_atr": 1.5, "sl_atr": 1.0, "timeout": 8},
    {"exit_id": "atr_tp2p0_sl1p0_t12", "tp_atr": 2.0, "sl_atr": 1.0, "timeout": 12},
    {"exit_id": "atr_tp2p5_sl1p2_t16", "tp_atr": 2.5, "sl_atr": 1.2, "timeout": 16},
]

SETUPS = ["trend_breakout", "trend_pullback", "range_reversion"]
THRESHOLDS = np.round(np.arange(0.35, 0.81, 0.05), 2)

MIN_DATA_ROWS = 4_000
MIN_BASE_TRADES_FOR_META = 120
MIN_TRAIN_TRADES = 80
MIN_VALID_TRADES = 30
MIN_TEST_TRADES = 30


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def timeframe_minutes(timeframe: str) -> int:
    tf = timeframe.lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    raise ValueError(f"Unsupported timeframe: {timeframe}")


def cost_return(cost_name: str) -> float:
    cfg = COST_SCENARIOS[cost_name]
    return (cfg["fee_bps_per_side"] * 2.0 + cfg["slippage_bps_per_side"] * 2.0) / 10_000.0


def to_utc_ns(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def load_frame(symbol: str, timeframe: str) -> pd.DataFrame:
    path = ROOT / f"data/features_cross_market/{symbol.lower()}_{timeframe}_cross_market_features.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df["open_time"] = to_utc_ns(df["open_time"])
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)
    return df


def inventory_files() -> pd.DataFrame:
    patterns = [
        ("resampled_candles", "data/resampled_custom/*.parquet"),
        ("intraday_features", "data/features_intraday/*.parquet"),
        ("cross_market_features", "data/features_cross_market/*.parquet"),
        ("intraday_labels", "data/labels_intraday/*.parquet"),
        ("meta_labeling_events", "data/meta_labeling_events/*.parquet"),
        ("model_predictions", "data/models/**/all_fold_predictions.parquet"),
        ("model_config", "data/models/**/*.json"),
        ("report_csv", "reports/**/*.csv"),
        ("aggtrade_reports", "data/aggtrades/reports/*.csv"),
        ("yaml_config", "**/*.yaml"),
    ]
    rows = []
    for kind, pattern in patterns:
        for path in sorted(ROOT.glob(pattern)):
            if not path.is_file():
                continue
            row = {
                "kind": kind,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "suffix": path.suffix,
                "rows": np.nan,
                "columns": np.nan,
                "start_timestamp": pd.NaT,
                "end_timestamp": pd.NaT,
                "symbol": None,
                "timeframe": None,
            }
            name = path.name.lower()
            match = re.search(r"([a-z0-9]+usdc)[_-]([0-9]+m|60m|1h)", name)
            if match:
                row["symbol"] = match.group(1).upper()
                row["timeframe"] = match.group(2)
            if path.suffix == ".parquet":
                try:
                    df = pd.read_parquet(path)
                    row["rows"] = len(df)
                    row["columns"] = len(df.columns)
                    for col in ["open_time", "timestamp", "date"]:
                        if col in df.columns:
                            ts = pd.to_datetime(df[col], utc=True, errors="coerce")
                            row["start_timestamp"] = ts.min()
                            row["end_timestamp"] = ts.max()
                            break
                except Exception as exc:
                    row["error"] = str(exc)
            elif path.suffix == ".csv":
                try:
                    row["rows"] = sum(1 for _ in path.open("r", encoding="utf-8", errors="ignore")) - 1
                except Exception:
                    pass
            rows.append(row)
    return pd.DataFrame(rows)


def add_indicators(df: pd.DataFrame, timeframe: str, btc_context: pd.DataFrame | None, eth_context: pd.DataFrame | None) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    volume = out["volume"].astype(float)
    prev_close = close.shift(1)

    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr14_abs"] = tr.rolling(14, min_periods=14).mean()
    out["atr14_pct"] = out["atr14_abs"] / close
    out["ema20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    out["ema50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()
    out["ema100"] = close.ewm(span=100, adjust=False, min_periods=100).mean()
    out["ema20_slope"] = out["ema20"].pct_change(5)
    out["ema50_slope"] = out["ema50"].pct_change(10)
    out["close_to_ema20"] = close / out["ema20"] - 1.0
    out["close_to_ema50"] = close / out["ema50"] - 1.0
    out["rolling_high_20"] = high.rolling(20, min_periods=20).max().shift(1)
    out["rolling_low_20"] = low.rolling(20, min_periods=20).min().shift(1)
    out["volume_rel20"] = volume / volume.rolling(20, min_periods=20).mean().shift(1)
    out["atr_pct_median_50"] = out["atr14_pct"].rolling(50, min_periods=30).median().shift(1)
    out["atr_pct_q90_100"] = out["atr14_pct"].rolling(100, min_periods=50).quantile(0.90).shift(1)
    out["sma20"] = close.rolling(20, min_periods=20).mean()
    out["std20"] = close.rolling(20, min_periods=20).std(ddof=0)
    out["bb_lower_20"] = out["sma20"] - 1.75 * out["std20"]
    out["bb_upper_20"] = out["sma20"] + 1.75 * out["std20"]
    out["ret1"] = close.pct_change(1)
    out["ret3"] = close.pct_change(3)
    out["ret5"] = close.pct_change(5)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi14"] = 100.0 - 100.0 / (1.0 + rs)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr = tr.rolling(14, min_periods=14).mean()
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).rolling(14, min_periods=14).mean() / atr.replace(0, np.nan)
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).rolling(14, min_periods=14).mean() / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["adx14"] = dx.rolling(14, min_periods=14).mean()

    minutes = timeframe_minutes(timeframe)
    bars_4h = max(1, int(round(240 / minutes)))
    for prefix, ctx in [("btc", btc_context), ("eth", eth_context)]:
        if ctx is None:
            continue
        small = ctx[["open_time", "close"]].rename(columns={"close": f"{prefix}_context_close"})
        out = out.merge(small, on="open_time", how="left")
        out[f"{prefix}_return_4h"] = out[f"{prefix}_context_close"].pct_change(bars_4h)
        out[f"{prefix}_ema20_context"] = out[f"{prefix}_context_close"].ewm(span=20, adjust=False, min_periods=20).mean()
        out[f"{prefix}_ema50_context"] = out[f"{prefix}_context_close"].ewm(span=50, adjust=False, min_periods=50).mean()
        out[f"{prefix}_trend_positive"] = (out[f"{prefix}_ema20_context"] > out[f"{prefix}_ema50_context"]).astype("int8")

    out["hour_utc"] = out["open_time"].dt.hour
    out["day_of_week"] = out["open_time"].dt.dayofweek
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int8")
    out["bar_index"] = np.arange(len(out))
    return out.replace([np.inf, -np.inf], np.nan)


def build_setup_signals(df: pd.DataFrame) -> dict[str, pd.Series]:
    btc_ok = df.get("btc_return_4h", pd.Series(0.0, index=df.index)).fillna(0.0) > -0.006
    eth_ok = df.get("eth_return_4h", pd.Series(0.0, index=df.index)).fillna(0.0) > -0.008
    btc_trend = df.get("btc_trend_positive", pd.Series(1, index=df.index)).fillna(1).astype(bool)
    eth_trend = df.get("eth_trend_positive", pd.Series(1, index=df.index)).fillna(1).astype(bool)
    market_not_bad = (df.get("market_risk_off_flag", pd.Series(0, index=df.index)).fillna(0) == 0)

    breakout = (
        (df["close"] > df["rolling_high_20"])
        & (df["close"] > df["ema20"])
        & (df["ema20"] > df["ema50"])
        & (df["volume_rel20"] > 1.15)
        & (df["atr14_pct"] > df["atr_pct_median_50"])
        & (df["atr14_pct"] < df["atr_pct_q90_100"])
        & btc_trend
        & eth_trend
        & market_not_bad
    )
    pullback = (
        (df["close"] > df["ema50"])
        & (df["ema50"] > df["ema100"])
        & (df["ema50_slope"] > 0)
        & (df["low"] <= df["ema20"] * 1.004)
        & (df["close"] >= df["ema20"] * 0.995)
        & (df["close"] > df["close"].shift(1))
        & (df["rsi14"].between(35, 58))
        & btc_ok
        & eth_ok
        & market_not_bad
    )
    range_reversion = (
        (df["adx14"] < 18)
        & (df["ema50_slope"].abs() < 0.003)
        & (df["close"] < df["bb_lower_20"])
        & (df["rsi14"] < 36)
        & (df.get("btc_return_4h", pd.Series(0.0, index=df.index)).fillna(0.0) > -0.01)
        & (df.get("btc_adverse_jump_flag", pd.Series(0, index=df.index)).fillna(0) == 0)
    )
    return {
        "trend_breakout": breakout.fillna(False),
        "trend_pullback": pullback.fillna(False),
        "range_reversion": range_reversion.fillna(False),
    }


def manual_regime_mask(df: pd.DataFrame, setup: str) -> pd.Series:
    base = pd.Series(True, index=df.index)
    risk_off = df.get("market_risk_off_flag", pd.Series(0, index=df.index)).fillna(0) == 1
    btc4h = df.get("btc_return_4h", pd.Series(0.0, index=df.index)).fillna(0.0)
    eth4h = df.get("eth_return_4h", pd.Series(0.0, index=df.index)).fillna(0.0)
    vol_ok = df["atr14_pct"] <= df["atr_pct_q90_100"]
    if setup == "trend_breakout":
        return base & (~risk_off) & (btc4h > 0) & (eth4h > -0.003) & vol_ok
    if setup == "trend_pullback":
        return base & (~risk_off) & (btc4h > -0.004) & (eth4h > -0.006) & vol_ok
    return base & (~risk_off) & (btc4h > -0.008) & (df["adx14"] < 20)


def simulate_trades(df: pd.DataFrame, setup: str, signal: pd.Series, exit_spec: dict, regime_filter: str) -> pd.DataFrame:
    mask = signal.copy()
    if regime_filter == "manual_regime":
        mask = mask & manual_regime_mask(df, setup)
    signal_idx = np.flatnonzero(mask.to_numpy(bool))
    rows = []
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    open_ = df["open"].to_numpy(float)
    close = df["close"].to_numpy(float)
    atr = df["atr14_abs"].to_numpy(float)
    ts = df["open_time"].to_numpy()
    n = len(df)
    timeout = int(exit_spec["timeout"])
    for i in signal_idx:
        entry_i = i + 1
        if entry_i >= n - 1:
            continue
        entry = open_[entry_i]
        atr_value = atr[i]
        if not np.isfinite(entry) or not np.isfinite(atr_value) or entry <= 0 or atr_value <= 0:
            continue
        tp_price = entry + exit_spec["tp_atr"] * atr_value
        sl_price = entry - exit_spec["sl_atr"] * atr_value
        last_i = min(entry_i + timeout - 1, n - 1)
        exit_i = last_i
        exit_reason = "timeout"
        exit_price = close[last_i]
        for j in range(entry_i, last_i + 1):
            hit_sl = low[j] <= sl_price
            hit_tp = high[j] >= tp_price
            if hit_sl and hit_tp:
                exit_i = j
                exit_reason = "SL"
                exit_price = sl_price
                break
            if hit_sl:
                exit_i = j
                exit_reason = "SL"
                exit_price = sl_price
                break
            if hit_tp:
                exit_i = j
                exit_reason = "TP"
                exit_price = tp_price
                break
        gross_return = exit_price / entry - 1.0
        rows.append(
            {
                "signal_time": pd.Timestamp(ts[i]),
                "entry_time": pd.Timestamp(ts[entry_i]),
                "exit_time": pd.Timestamp(ts[exit_i]),
                "setup": setup,
                "regime_filter": regime_filter,
                "exit_id": exit_spec["exit_id"],
                "entry_price": entry,
                "tp_price": tp_price,
                "sl_price": sl_price,
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "bars_held": int(exit_i - entry_i + 1),
                "gross_return": gross_return,
                "target": int(exit_reason == "TP"),
                "signal_bar_index": int(i),
            }
        )
    return pd.DataFrame(rows)


def make_folds(df: pd.DataFrame) -> list[Fold]:
    start = pd.to_datetime(df["open_time"].min(), utc=True)
    end = pd.to_datetime(df["open_time"].max(), utc=True)
    folds = []
    train_days = 360
    valid_days = 120
    test_days = 120
    step_days = 120
    fold_id = 1
    train_start = start
    train_end = start + pd.Timedelta(days=train_days)
    while train_end + pd.Timedelta(days=valid_days + test_days) <= end and fold_id <= 8:
        valid_start = train_end
        valid_end = valid_start + pd.Timedelta(days=valid_days)
        test_start = valid_end
        test_end = test_start + pd.Timedelta(days=test_days)
        folds.append(Fold(fold_id, train_start, train_end, valid_start, valid_end, test_start, test_end))
        train_end += pd.Timedelta(days=step_days)
        fold_id += 1
    if not folds:
        cut1 = start + (end - start) * 0.60
        cut2 = start + (end - start) * 0.80
        folds.append(Fold(1, start, cut1, cut1, cut2, cut2, end))
    return folds


def assign_splits(trades: pd.DataFrame, folds: list[Fold]) -> pd.DataFrame:
    out = trades.copy()
    out["fold_id"] = np.nan
    out["split"] = "unused"
    t = pd.to_datetime(out["signal_time"], utc=True)
    for fold in folds:
        out.loc[(t >= fold.train_start) & (t < fold.train_end), ["fold_id", "split"]] = [fold.fold_id, "train"]
        out.loc[(t >= fold.valid_start) & (t < fold.valid_end), ["fold_id", "split"]] = [fold.fold_id, "valid"]
        out.loc[(t >= fold.test_start) & (t < fold.test_end), ["fold_id", "split"]] = [fold.fold_id, "test"]
    out = out[out["split"] != "unused"].copy()
    out["fold_id"] = out["fold_id"].astype("int64")
    return out


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min()) if len(equity) else 0.0


def max_loss_streak(values: np.ndarray) -> int:
    streak = 0
    best = 0
    for value in values:
        if value < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def profit_factor(values: np.ndarray) -> float:
    gains = values[values > 0].sum()
    losses = values[values < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else np.nan
    return float(gains / abs(losses))


def summarize(df: pd.DataFrame, return_col: str, meta: dict) -> dict:
    values = df[return_col].to_numpy(float) if len(df) else np.array([], dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    row = {
        **meta,
        "trades": int(len(values)),
        "expectancy_mean": float(np.mean(values)) if len(values) else np.nan,
        "expectancy_median": float(np.median(values)) if len(values) else np.nan,
        "win_rate": float((values > 0).mean()) if len(values) else np.nan,
        "profit_factor": profit_factor(values),
        "cumulative_return": float(values.sum()) if len(values) else 0.0,
        "max_drawdown": max_drawdown(values),
        "max_loss_streak": max_loss_streak(values),
        "avg_gain": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "payoff_ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan,
    }
    if len(df):
        exposure = df["bars_held"].sum() / max(1, df["signal_bar_index"].max() - df["signal_bar_index"].min() + 1)
        daily = df.assign(date=pd.to_datetime(df["entry_time"], utc=True).dt.date).groupby("date")[return_col].sum()
        pos_total = daily[daily > 0].sum()
        top = daily.sort_values(ascending=False)
        row["exposure_bars_ratio"] = float(exposure)
        row["positive_days"] = int((daily > 0).sum())
        row["negative_days"] = int((daily < 0).sum())
        row["profit_top1_day_share"] = float(top.head(1).sum() / pos_total) if pos_total > 0 else np.nan
        row["profit_top2_day_share"] = float(top.head(2).sum() / pos_total) if pos_total > 0 else np.nan
    else:
        row["exposure_bars_ratio"] = np.nan
        row["positive_days"] = 0
        row["negative_days"] = 0
        row["profit_top1_day_share"] = np.nan
        row["profit_top2_day_share"] = np.nan
    return row


def add_cost_columns(trades: pd.DataFrame) -> pd.DataFrame:
    out = trades.copy()
    for cost_name in COST_SCENARIOS:
        out[f"return_{cost_name}"] = out["gross_return"] - cost_return(cost_name)
    return out


def summarize_by_cost(trades: pd.DataFrame, family: str, extra: dict) -> list[dict]:
    rows = []
    for cost_name in COST_SCENARIOS:
        for split in ["all", "train", "valid", "test"]:
            subset = trades if split == "all" else trades[trades["split"] == split]
            rows.append(
                summarize(
                    subset,
                    f"return_{cost_name}",
                    {**extra, "strategy_family": family, "cost_scenario": cost_name, "split": split},
                )
            )
    return rows


def period_summaries(trades: pd.DataFrame, family: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    if trades.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    base_cols = ["strategy_family", "symbol", "timeframe", "setup", "regime_filter", "exit_id", "variant", "model_name", "feature_set"]
    tmp = trades.copy()
    tmp["strategy_family"] = family
    tmp["date"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.date.astype(str)
    tmp["week"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("W-MON").astype(str)
    tmp["month"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("M").astype(str)
    frames = []
    for period_col in ["date", "week", "month"]:
        pieces = []
        for cost_name in COST_SCENARIOS:
            value_col = f"return_{cost_name}"
            group_cols = [c for c in base_cols if c in tmp.columns] + ["cost_scenario", period_col]
            piece = tmp.assign(cost_scenario=cost_name).groupby(group_cols, dropna=False)[value_col].agg(["count", "sum", "mean", "median"]).reset_index()
            pieces.append(piece)
        frames.append(pd.concat(pieces, ignore_index=True))
    return frames[0], frames[1], frames[2]


def feature_columns_for_meta(feature_set: str) -> list[str]:
    technical = [
        "atr14_pct",
        "volume_rel20",
        "rsi14",
        "adx14",
        "ema20_slope",
        "ema50_slope",
        "close_to_ema20",
        "close_to_ema50",
        "ret1",
        "ret3",
        "ret5",
        "rolling_vol_20",
        "hour_utc",
        "day_of_week",
        "is_weekend",
    ]
    cross = [
        "btc_log_return_1",
        "btc_cumulative_return_5",
        "btc_cumulative_return_10",
        "btc_cumulative_return_20",
        "btc_return_4h",
        "btc_trend_positive",
        "eth_log_return_1",
        "eth_cumulative_return_5",
        "eth_cumulative_return_10",
        "eth_cumulative_return_20",
        "eth_return_4h",
        "eth_trend_positive",
        "market_positive_ratio_5",
        "market_positive_ratio_10",
        "market_volatility_mean_20",
        "market_risk_on_flag",
        "market_risk_off_flag",
        "market_chop_flag",
        "rel_return_vs_btc_5",
        "rel_return_vs_eth_5",
        "rolling_corr_with_btc_20",
        "rolling_beta_to_btc_50",
    ]
    return technical if feature_set == "technical_regime" else technical + cross


def attach_meta_features(trades: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    feature_cols = sorted(set(feature_columns_for_meta("cross_market")))
    available = [c for c in feature_cols if c in df.columns]
    source = df[["bar_index"] + available].copy()
    out = trades.merge(source, left_on="signal_bar_index", right_on="bar_index", how="left")
    return out.drop(columns=["bar_index"], errors="ignore")


def make_model(model_name: str) -> Pipeline:
    if model_name == "logistic_regression":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=500, class_weight="balanced", C=0.5, solver="lbfgs")),
            ]
        )
    if model_name == "random_forest_simple":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=80,
                        max_depth=4,
                        min_samples_leaf=40,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError(model_name)


def evaluate_thresholds(valid: pd.DataFrame, proba: np.ndarray, return_col: str) -> pd.DataFrame:
    rows = []
    tmp = valid.copy()
    tmp["proba"] = proba
    for threshold in THRESHOLDS:
        selected = tmp[tmp["proba"] >= threshold]
        if len(selected) < MIN_VALID_TRADES:
            continue
        values = selected[return_col].to_numpy(float)
        rows.append(
            {
                "threshold": threshold,
                "trades": len(selected),
                "expectancy_mean": float(values.mean()),
                "profit_factor": profit_factor(values),
                "cumulative_return": float(values.sum()),
                "max_drawdown": max_drawdown(values),
            }
        )
    return pd.DataFrame(rows)


def run_metalabel_for_group(trades: pd.DataFrame, symbol: str, timeframe: str, setup: str, exit_id: str) -> tuple[list[dict], pd.DataFrame]:
    rows = []
    trade_frames = []
    if len(trades) < MIN_BASE_TRADES_FOR_META:
        return rows, pd.DataFrame()
    for feature_set in ["technical_regime", "cross_market"]:
        cols = [c for c in feature_columns_for_meta(feature_set) if c in trades.columns]
        if len(cols) < 5:
            continue
        for model_name in ["logistic_regression", "random_forest_simple"]:
            for fold_id, fold_df in trades.groupby("fold_id"):
                train = fold_df[fold_df["split"] == "train"].copy()
                valid = fold_df[fold_df["split"] == "valid"].copy()
                test = fold_df[fold_df["split"] == "test"].copy()
                if len(train) < MIN_TRAIN_TRADES or len(valid) < MIN_VALID_TRADES or len(test) < MIN_TEST_TRADES:
                    continue
                if train["target"].nunique() < 2:
                    continue
                model = make_model(model_name)
                model.fit(train[cols], train["target"].astype(int))
                valid_proba = model.predict_proba(valid[cols])[:, 1]
                curve = evaluate_thresholds(valid, valid_proba, "return_low_fee1_slip1")
                if curve.empty:
                    continue
                curve = curve.sort_values(["expectancy_mean", "profit_factor", "trades"], ascending=[False, False, False])
                best = curve.iloc[0]
                threshold = float(best["threshold"])
                for split_name, split_df in [("train", train), ("valid", valid), ("test", test)]:
                    scored = split_df.copy()
                    scored["proba"] = model.predict_proba(scored[cols])[:, 1]
                    selected = scored[scored["proba"] >= threshold].copy()
                    selected["variant"] = "metalabel"
                    selected["model_name"] = model_name
                    selected["feature_set"] = feature_set
                    selected["selected_threshold"] = threshold
                    selected["selection_split"] = split_name
                    selected["symbol"] = symbol
                    selected["timeframe"] = timeframe
                    selected["setup"] = setup
                    selected["exit_id"] = exit_id
                    trade_frames.append(selected)
                    for cost_name in COST_SCENARIOS:
                        rows.append(
                            summarize(
                                selected,
                                f"return_{cost_name}",
                                {
                                    "strategy_family": "metalabel",
                                    "symbol": symbol,
                                    "timeframe": timeframe,
                                    "setup": setup,
                                    "regime_filter": "base_signal",
                                    "exit_id": exit_id,
                                    "variant": "metalabel",
                                    "model_name": model_name,
                                    "feature_set": feature_set,
                                    "fold_id": int(fold_id),
                                    "cost_scenario": cost_name,
                                    "split": split_name,
                                    "selected_threshold": threshold,
                                    "valid_threshold_expectancy": float(best["expectancy_mean"]),
                                    "valid_threshold_pf": float(best["profit_factor"]),
                                },
                            )
                        )
    trades_out = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    return rows, trades_out


def build_strategy_universe(max_symbols: list[str], timeframes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base_summary_rows = []
    base_trade_frames = []
    meta_summary_rows = []
    meta_trade_frames = []

    context_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for timeframe in timeframes:
        for context_symbol in ["BTCUSDC", "ETHUSDC"]:
            try:
                context_cache[(context_symbol, timeframe)] = load_frame(context_symbol, timeframe)[["open_time", "close"]].copy()
            except FileNotFoundError:
                context_cache[(context_symbol, timeframe)] = None

    for symbol in max_symbols:
        for timeframe in timeframes:
            try:
                raw = load_frame(symbol, timeframe)
            except FileNotFoundError:
                logging.warning("Missing cross-market features for %s %s", symbol, timeframe)
                continue
            if len(raw) < MIN_DATA_ROWS:
                logging.warning("Skipping %s %s rows=%d", symbol, timeframe, len(raw))
                continue
            df = add_indicators(
                raw,
                timeframe,
                context_cache.get(("BTCUSDC", timeframe)),
                context_cache.get(("ETHUSDC", timeframe)),
            )
            folds = make_folds(df)
            signals = build_setup_signals(df)
            logging.info("Processing %s %s rows=%d folds=%d", symbol, timeframe, len(df), len(folds))
            for setup_name, signal in signals.items():
                for exit_spec in ATR_EXITS:
                    base_for_meta = None
                    for regime_filter in ["none", "manual_regime"]:
                        trades = simulate_trades(df, setup_name, signal, exit_spec, regime_filter)
                        if trades.empty:
                            continue
                        trades["symbol"] = symbol
                        trades["timeframe"] = timeframe
                        trades["variant"] = "base_setup" if regime_filter == "none" else "manual_regime_filter"
                        trades["model_name"] = "none"
                        trades["feature_set"] = "manual"
                        trades = assign_splits(trades, folds)
                        if trades.empty:
                            continue
                        trades = add_cost_columns(trades)
                        base_trade_frames.append(trades)
                        base_summary_rows.extend(
                            summarize_by_cost(
                                trades,
                                "base_setup",
                                {
                                    "symbol": symbol,
                                    "timeframe": timeframe,
                                    "setup": setup_name,
                                    "regime_filter": regime_filter,
                                    "exit_id": exit_spec["exit_id"],
                                    "variant": trades["variant"].iloc[0],
                                    "model_name": "none",
                                    "feature_set": "manual",
                                },
                            )
                        )
                        if regime_filter == "none":
                            base_for_meta = trades
                    if base_for_meta is not None and len(base_for_meta) >= MIN_BASE_TRADES_FOR_META:
                        featured = attach_meta_features(base_for_meta, df)
                        rows, mt = run_metalabel_for_group(featured, symbol, timeframe, setup_name, exit_spec["exit_id"])
                        meta_summary_rows.extend(rows)
                        if not mt.empty:
                            meta_trade_frames.append(mt)

    base_summary = pd.DataFrame(base_summary_rows)
    base_trades = pd.concat(base_trade_frames, ignore_index=True) if base_trade_frames else pd.DataFrame()
    meta_summary = pd.DataFrame(meta_summary_rows)
    meta_trades = pd.concat(meta_trade_frames, ignore_index=True) if meta_trade_frames else pd.DataFrame()
    return base_summary, base_trades, meta_summary, meta_trades


def combined_split_summary(base_summary: pd.DataFrame, meta_summary: pd.DataFrame) -> pd.DataFrame:
    parts = []
    if not base_summary.empty:
        parts.append(base_summary)
    if not meta_summary.empty:
        parts.append(meta_summary)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def combined_period_summaries(base_trades: pd.DataFrame, meta_trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames_daily = []
    frames_weekly = []
    frames_monthly = []
    if not base_trades.empty:
        d, w, m = period_summaries(base_trades, "base_setup")
        frames_daily.append(d)
        frames_weekly.append(w)
        frames_monthly.append(m)
    if not meta_trades.empty:
        d, w, m = period_summaries(meta_trades, "metalabel")
        frames_daily.append(d)
        frames_weekly.append(w)
        frames_monthly.append(m)
    return (
        pd.concat(frames_daily, ignore_index=True) if frames_daily else pd.DataFrame(),
        pd.concat(frames_weekly, ignore_index=True) if frames_weekly else pd.DataFrame(),
        pd.concat(frames_monthly, ignore_index=True) if frames_monthly else pd.DataFrame(),
    )


def select_candidates(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    test = summary[(summary["split"] == "test") & (summary["cost_scenario"] == "low_fee1_slip1")].copy()
    if test.empty:
        return pd.DataFrame()
    group_cols = [
        "strategy_family",
        "symbol",
        "timeframe",
        "setup",
        "regime_filter",
        "exit_id",
        "variant",
        "model_name",
        "feature_set",
    ]
    test["passes_min_trades"] = test["trades"] >= 200
    test["passes_expectancy"] = test["expectancy_mean"] > 0
    test["passes_pf"] = test["profit_factor"] > 1.10
    test["passes_concentration"] = test["profit_top2_day_share"].fillna(1.0) < 0.55
    test["passes_stability"] = test["positive_days"] >= test["negative_days"] * 0.5
    test["candidate_alive"] = (
        test["passes_min_trades"]
        & test["passes_expectancy"]
        & test["passes_pf"]
        & test["passes_concentration"]
        & test["passes_stability"]
    )
    return test.sort_values(["candidate_alive", "expectancy_mean", "profit_factor"], ascending=[False, False, False])


def classify_result(selection: pd.DataFrame, summary: pd.DataFrame) -> tuple[str, str]:
    if not selection.empty and selection["candidate_alive"].any():
        alive = selection[selection["candidate_alive"]]
        if (alive["trades"] >= 300).any() and (alive["profit_factor"] >= 1.20).any():
            return "f) candidato elegivel para forward monitoring/paper trading, sem capital real", "Ao menos um candidato passou os criterios low-cost no teste final; ainda exige confirmacao fora da amostra."
        return "e) candidato promissor para nova confirmacao fora da amostra", "Existe candidato low-cost vivo, mas ainda sem folga suficiente para paper trading."
    if summary.empty:
        return "a) nenhum edge encontrado", "Nenhuma combinacao gerou trades avaliaveis."
    test = summary[summary["split"].eq("test") & summary["cost_scenario"].eq("low_fee1_slip1")]
    gross = summary[summary["split"].eq("test") & summary["cost_scenario"].eq("gross_no_cost")]
    if not test.empty and (test["strategy_family"].eq("metalabel") & (test["expectancy_mean"] > 0)).any():
        return "d) meta-labeling melhora selecao, mas ainda insuficiente", "Meta-labeling gerou melhoria parcial, mas nao cumpriu todos os criterios de candidato vivo."
    if not test.empty and (test["variant"].eq("manual_regime_filter") & (test["expectancy_mean"] > 0)).any():
        return "c) filtros de regime melhoram estabilidade, mas ainda sem edge liquido", "Filtros manuais ajudam em parte, mas nao passam o conjunto de criterios low-cost."
    if not gross.empty and (gross["expectancy_mean"] > 0).any() and not (test["expectancy_mean"] > 0).any():
        return "b) setups base tem sinal bruto, mas nao sobrevivem a custos", "Ha sinais brutos positivos, mas eles evaporam no cenario low-cost."
    return "a) nenhum edge encontrado", "Nao houve evidencia robusta em test final com custos realistas."


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    view = df[[c for c in cols if c in df.columns]].head(max_rows).copy()
    if view.empty:
        return "_No rows._"

    def fmt(v) -> str:
        if pd.isna(v):
            return "NA"
        if isinstance(v, float):
            if math.isinf(v):
                return "inf"
            return f"{v:.6g}"
        return str(v).replace("|", "\\|").replace("\n", " ")

    rows = [[fmt(x) for x in row] for row in view.to_numpy()]
    headers = list(view.columns)
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows)
    return "\n".join(lines)


def write_report(inventory: pd.DataFrame, base_summary: pd.DataFrame, meta_summary: pd.DataFrame, split_summary: pd.DataFrame, selection: pd.DataFrame) -> None:
    classification, reason = classify_result(selection, split_summary)
    test_low = split_summary[(split_summary["split"] == "test") & (split_summary["cost_scenario"] == "low_fee1_slip1")].copy() if not split_summary.empty else pd.DataFrame()
    if not test_low.empty:
        test_low = test_low.sort_values(["expectancy_mean", "profit_factor", "trades"], ascending=[False, False, False])
    min_sample = test_low[test_low["trades"] >= 200].copy() if not test_low.empty else pd.DataFrame()
    if not min_sample.empty:
        min_sample = min_sample.sort_values(["expectancy_mean", "profit_factor", "trades"], ascending=[False, False, False])
    gross_test = split_summary[(split_summary["split"] == "test") & (split_summary["cost_scenario"] == "gross_no_cost")].copy() if not split_summary.empty else pd.DataFrame()
    if not gross_test.empty:
        gross_test = gross_test.sort_values(["expectancy_mean", "profit_factor"], ascending=[False, False])
    lines = [
        "# Regime Cross-Market ATR Meta-Label Report",
        "",
        "## Resumo executivo",
        "",
        "Esta etapa encerra aggTrades como linha principal e testa setups long-only spot de maior horizonte com regime, contexto BTC/ETH, exits por ATR e meta-labeling simples.",
        "",
        f"Classificacao final: **{classification}**.",
        "",
        f"Motivo: {reason}",
        "",
        "## Metodologia",
        "",
        "- Pares principais: BTCUSDC, ETHUSDC, SOLUSDC, XRPUSDC, BNBUSDC, ADAUSDC.",
        "- Timeframes principais: 15m, 30m e 60m.",
        "- Setups: trend_breakout, trend_pullback e range_reversion.",
        "- Exits: ATR TP/SL com timeout de 8, 12 e 16 candles.",
        "- Entrada: proximo open apos o candle que gera o sinal.",
        "- Splits: walk-forward temporal com train, valid e test.",
        "- Meta-labeling: logistic_regression e random_forest_simple, threshold escolhido apenas em valid.",
        "",
        "## Custos",
        "",
        "| scenario | fee por lado | slippage por lado | custo round-trip |",
        "|---|---:|---:|---:|",
    ]
    for name, cfg in COST_SCENARIOS.items():
        lines.append(f"| {name} | {cfg['fee_bps_per_side']:.1f} bps | {cfg['slippage_bps_per_side']:.1f} bps | {cost_return(name) * 100:.4f}% |")
    lines.extend(
        [
            "",
            "## Inventario",
            "",
            md_table(
                inventory.sort_values(["kind", "symbol", "timeframe"], na_position="last"),
                ["kind", "symbol", "timeframe", "rows", "columns", "start_timestamp", "end_timestamp", "path"],
                max_rows=30,
            ),
            "",
            "## Top resultados em test low-cost",
            "",
            md_table(
                test_low,
                [
                    "strategy_family",
                    "symbol",
                    "timeframe",
                    "setup",
                    "regime_filter",
                    "exit_id",
                    "variant",
                    "model_name",
                    "feature_set",
                    "trades",
                    "expectancy_mean",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "profit_top2_day_share",
                ],
                max_rows=30,
            ),
            "",
            "## Test low-cost com amostra minima",
            "",
            "Esta tabela aplica o corte minimo de 200 trades antes de olhar qualidade. Ela e o controle principal contra candidatos bonitos por baixa amostra.",
            "",
            md_table(
                min_sample,
                [
                    "strategy_family",
                    "symbol",
                    "timeframe",
                    "setup",
                    "regime_filter",
                    "exit_id",
                    "variant",
                    "model_name",
                    "feature_set",
                    "trades",
                    "expectancy_mean",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "profit_top2_day_share",
                ],
                max_rows=20,
            ),
            "",
            "## Top resultados brutos em test",
            "",
            md_table(
                gross_test,
                [
                    "strategy_family",
                    "symbol",
                    "timeframe",
                    "setup",
                    "regime_filter",
                    "exit_id",
                    "variant",
                    "model_name",
                    "feature_set",
                    "trades",
                    "expectancy_mean",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                ],
                max_rows=20,
            ),
            "",
            "## Seleção de candidatos",
            "",
            md_table(
                selection,
                [
                    "strategy_family",
                    "symbol",
                    "timeframe",
                    "setup",
                    "regime_filter",
                    "exit_id",
                    "variant",
                    "model_name",
                    "feature_set",
                    "trades",
                    "expectancy_mean",
                    "profit_factor",
                    "candidate_alive",
                    "passes_min_trades",
                    "passes_expectancy",
                    "passes_pf",
                    "passes_concentration",
                    "passes_stability",
                ],
                max_rows=40,
            ),
            "",
            "## Controles anti-leakage",
            "",
            "- Sinais usam apenas candle fechado e entram no candle seguinte.",
            "- Exits usam barras futuras apenas para rotular/avaliar trades, nunca como feature.",
            "- Indicadores rolling sao calculados de forma temporal; thresholds de meta-labeling sao escolhidos em validation.",
            "- Test final nao e usado para escolher threshold nem treinar modelos.",
            "- Configuracoes que falharam permanecem nos CSVs.",
            "",
            "## Conclusao conservadora",
            "",
            f"Classificacao: **{classification}**.",
            "",
            reason,
            "",
            "Nao declarar edge real sem nova confirmacao fora da amostra, robustez temporal e custo-realismo.",
            "",
            "## Proximo passo recomendado",
            "",
        ]
    )
    if classification.startswith(("e", "f")):
        lines.append("Executar uma etapa 70 confirmatoria fora da amostra, congelando apenas os candidatos que passaram os criterios de test low-cost.")
    elif classification.startswith(("c", "d")):
        lines.append("Investigar com parcimonia os filtros/modelos que melhoraram estabilidade, mas sem iniciar paper trading.")
    else:
        lines.append("Nao iniciar paper trading; revisar hipoteses de maior horizonte ou buscar outra fonte estrutural de edge.")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regime/cross-market/ATR/meta-labeling edge search.")
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument("--timeframes", default=",".join(TIMEFRAMES))
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(REPORT_DIR)
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    timeframes = [x.strip() for x in args.timeframes.split(",") if x.strip()]

    inventory = inventory_files()
    inventory.to_csv(REPORT_DIR / "regime_crossmarket_inventory.csv", index=False)
    logging.info("Saved inventory rows=%d", len(inventory))

    base_summary, base_trades, meta_summary, meta_trades = build_strategy_universe(symbols, timeframes)
    split_summary = combined_split_summary(base_summary, meta_summary)
    daily, weekly, monthly = combined_period_summaries(base_trades, meta_trades)
    selection = select_candidates(split_summary)

    outputs = {
        "regime_crossmarket_base_setups_summary.csv": base_summary,
        "regime_crossmarket_base_setups_trades.csv": base_trades,
        "regime_crossmarket_metalabel_summary.csv": meta_summary,
        "regime_crossmarket_metalabel_trades.csv": meta_trades,
        "regime_crossmarket_train_valid_test_summary.csv": split_summary,
        "regime_crossmarket_daily_summary.csv": daily,
        "regime_crossmarket_weekly_summary.csv": weekly,
        "regime_crossmarket_monthly_summary.csv": monthly,
        "regime_crossmarket_candidate_selection.csv": selection,
    }
    for name, df in outputs.items():
        path = REPORT_DIR / name
        df.to_csv(path, index=False)
        logging.info("Saved %s rows=%d", path, len(df))

    write_report(inventory, base_summary, meta_summary, split_summary, selection)
    logging.info("Saved report %s", REPORT_PATH)


if __name__ == "__main__":
    main()
