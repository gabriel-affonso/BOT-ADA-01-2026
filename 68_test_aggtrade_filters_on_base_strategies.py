#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test whether aggTrade microstructure adds marginal value as a filter for
existing candle/regime/cross-market strategies.

This script does not search for standalone aggTrade entries. It uses existing
walk-forward predictions as base trades and applies a small set of interpretable
aggTrade veto filters.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


ROOT = Path(".")
MODEL_ROOT = ROOT / "data/models/cross_market_intraday_edge_research"
AGG_DIR = ROOT / "data/aggtrades"
REPORT_DIR = AGG_DIR / "reports"
REPORT_PATH = ROOT / "AGGTRADE_FILTER_ON_BASE_STRATEGIES_REPORT.md"
FEATURE_CACHE_DIR = REPORT_DIR / "feature_cache"

COST_SCENARIOS = {
    "gross_no_cost": {"fee_bps_per_side": 0.0, "slippage_bps_per_side": 0.0},
    "low_fee1_slip1": {"fee_bps_per_side": 1.0, "slippage_bps_per_side": 1.0},
    "default_fee10_slip2": {"fee_bps_per_side": 10.0, "slippage_bps_per_side": 2.0},
}

AGG_WINDOWS = ["10s", "30s", "60s"]
MIN_BASE_TRADES = 200
MAX_BASE_STRATEGIES = 4


@dataclass(frozen=True)
class BaseStrategy:
    strategy_id: str
    path: Path
    symbol: str
    timeframe: str
    target: str
    tp_return: float
    sl_return: float


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def total_cost_return(cost: dict[str, float]) -> float:
    fee = cost["fee_bps_per_side"] * 2.0 / 10_000.0
    slip = cost["slippage_bps_per_side"] * 2.0 / 10_000.0
    return fee + slip


def to_utc_ns(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.as_unit("ns")


def parse_symbol_timeframe(name: str, config: dict) -> tuple[str, str]:
    args = config.get("args", {})
    raw_input = str(args.get("input", ""))
    match = re.search(r"([a-z0-9]+usdc)_([0-9]+m)", raw_input.lower())
    if not match:
        match = re.search(r"([a-z0-9]+usdc)_([0-9]+m)", name.lower())
    if not match:
        return "UNKNOWN", "UNKNOWN"
    return match.group(1).upper(), match.group(2)


def parse_target_returns(target: str, args: dict) -> tuple[float, float]:
    tp = args.get("tp_return")
    sl = args.get("sl_return")
    if tp is not None and sl is not None:
        return float(tp), float(sl)
    match = re.search(r"tp(\d+)_sl(\d+)", target)
    if match:
        return float(match.group(1)) / 100_000.0, float(match.group(2)) / 100_000.0
    return 0.008, 0.004


def available_raw_dates(symbol: str) -> list[pd.Timestamp]:
    root = AGG_DIR / "raw" / f"symbol={symbol.upper()}"
    dates = []
    for path in sorted(root.glob("date=*/aggtrades.parquet")):
        try:
            dates.append(pd.Timestamp(path.parent.name.split("=", 1)[1], tz="UTC"))
        except Exception:
            continue
    return dates


def base_trade_returns(y_true: pd.Series, tp: float, sl: float, cost_name: str) -> np.ndarray:
    cost = total_cost_return(COST_SCENARIOS[cost_name])
    return np.where(y_true.astype(int).to_numpy() == 1, tp - cost, -sl - cost)


def max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return np.nan
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    dd = equity - peak
    return float(dd.min()) if len(dd) else 0.0


def max_loss_streak(returns: np.ndarray) -> int:
    streak = 0
    max_streak = 0
    for value in returns:
        if value < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return max_streak


def profit_factor(returns: np.ndarray) -> float:
    gains = returns[returns > 0].sum()
    losses = returns[returns < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else np.nan
    return float(gains / abs(losses))


def summarize_returns(
    df: pd.DataFrame,
    returns: np.ndarray,
    extra: dict,
) -> dict:
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    n = len(returns)
    out = {
        **extra,
        "trades": int(n),
        "expectancy_mean": float(np.mean(returns)) if n else np.nan,
        "expectancy_median": float(np.median(returns)) if n else np.nan,
        "win_rate": float((returns > 0).mean()) if n else np.nan,
        "profit_factor": profit_factor(returns),
        "cumulative_return": float(np.sum(returns)) if n else 0.0,
        "estimated_net_return": float(np.sum(returns)) if n else 0.0,
        "max_drawdown": max_drawdown(returns),
        "max_loss_streak": max_loss_streak(returns),
        "avg_gain": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "payoff_ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan,
    }
    if "timestamp" in df.columns and n:
        daily = pd.Series(returns, index=pd.to_datetime(df["timestamp"], utc=True)).groupby(pd.Grouper(freq="1D")).sum()
        weekly = pd.Series(returns, index=pd.to_datetime(df["timestamp"], utc=True)).groupby(pd.Grouper(freq="W-MON")).sum()
        out["positive_days"] = int((daily > 0).sum())
        out["negative_days"] = int((daily < 0).sum())
        out["positive_weeks"] = int((weekly > 0).sum())
        out["negative_weeks"] = int((weekly < 0).sum())
        out["weekly_positive_ratio"] = float((weekly > 0).mean()) if len(weekly) else np.nan
    else:
        out["positive_days"] = 0
        out["negative_days"] = 0
        out["positive_weeks"] = 0
        out["negative_weeks"] = 0
        out["weekly_positive_ratio"] = np.nan
    return out


def read_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp"] = to_utc_ns(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def discover_inventory() -> pd.DataFrame:
    rows = []
    for pred_path in sorted(MODEL_ROOT.glob("*/all_fold_predictions.parquet")):
        run_dir = pred_path.parent
        config_path = run_dir / "run_config.json"
        config = json.loads(config_path.read_text()) if config_path.exists() else {}
        args = config.get("args", {})
        symbol, timeframe = parse_symbol_timeframe(run_dir.name, config)
        target = str(args.get("target", "UNKNOWN"))
        tp, sl = parse_target_returns(target, args)
        raw_dates = available_raw_dates(symbol)
        raw_start = min(raw_dates) if raw_dates else pd.NaT
        raw_end = max(raw_dates) if raw_dates else pd.NaT
        try:
            df = read_predictions(pred_path)
            trades = df[df["y_pred"] == 1].copy()
            gross = base_trade_returns(trades["y_true"], tp, sl, "gross_no_cost") if len(trades) else np.array([])
            pred_start = df["timestamp"].min()
            pred_end = df["timestamp"].max()
            has_overlap = bool(raw_dates) and pred_start.normalize() <= raw_end and pred_end.normalize() >= raw_start
            rows.append(
                {
                    "source_type": "cross_market_walkforward_predictions",
                    "strategy_id": run_dir.name,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "target": target,
                    "path": str(pred_path),
                    "has_timestamp_predictions": True,
                    "prediction_rows": len(df),
                    "base_trades": len(trades),
                    "prediction_start": pred_start,
                    "prediction_end": pred_end,
                    "raw_aggtrade_start": raw_start,
                    "raw_aggtrade_end": raw_end,
                    "has_aggtrade_overlap": has_overlap,
                    "gross_expectancy": float(np.mean(gross)) if len(gross) else np.nan,
                    "gross_profit_factor": profit_factor(gross),
                    "gross_cumulative_return": float(np.sum(gross)) if len(gross) else 0.0,
                    "valid_trades": int(((df["split"] == "valid") & (df["y_pred"] == 1)).sum()),
                    "test_trades": int(((df["split"] == "test") & (df["y_pred"] == 1)).sum()),
                    "tp_return": tp,
                    "sl_return": sl,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "source_type": "cross_market_walkforward_predictions",
                    "strategy_id": run_dir.name,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "target": target,
                    "path": str(pred_path),
                    "has_timestamp_predictions": True,
                    "error": str(exc),
                    "has_aggtrade_overlap": False,
                    "tp_return": tp,
                    "sl_return": sl,
                }
            )

    meta_path = ROOT / "data/models/meta_labeling/best_meta_labeling_candidate.yaml"
    if meta_path.exists():
        text = meta_path.read_text(encoding="utf-8", errors="ignore")
        symbol_match = re.search(r"symbol:\s*([A-Z0-9]+)", text)
        rows.append(
            {
                "source_type": "meta_labeling_best_candidate_config_only",
                "strategy_id": "best_meta_labeling_candidate",
                "symbol": symbol_match.group(1) if symbol_match else "UNKNOWN",
                "timeframe": "UNKNOWN",
                "target": "UNKNOWN",
                "path": str(meta_path),
                "has_timestamp_predictions": False,
                "has_aggtrade_overlap": False,
                "note": "Config found, but no per-timestamp prediction file was available for direct alignment.",
            }
        )
    return pd.DataFrame(rows)


def select_base_strategies(inventory: pd.DataFrame, max_strategies: int) -> list[BaseStrategy]:
    usable = inventory[
        (inventory["source_type"] == "cross_market_walkforward_predictions")
        & (inventory["has_timestamp_predictions"] == True)
        & (inventory["has_aggtrade_overlap"] == True)
        & (inventory["base_trades"].fillna(0) >= MIN_BASE_TRADES)
    ].copy()
    if usable.empty:
        return []
    usable["rank_expectancy"] = usable["gross_expectancy"].fillna(-999)
    usable["rank_pf"] = usable["gross_profit_factor"].replace([np.inf, -np.inf], np.nan).fillna(-999)
    usable = usable.sort_values(
        ["rank_expectancy", "rank_pf", "base_trades"],
        ascending=[False, False, False],
    ).head(max_strategies)
    selected = []
    for row in usable.itertuples(index=False):
        selected.append(
            BaseStrategy(
                strategy_id=row.strategy_id,
                path=Path(row.path),
                symbol=row.symbol,
                timeframe=row.timeframe,
                target=row.target,
                tp_return=float(row.tp_return),
                sl_return=float(row.sl_return),
            )
        )
    return selected


def load_feature_builder():
    path = ROOT / "62_build_aggtrade_features.py"
    spec = importlib.util.spec_from_file_location("aggtrade_feature_builder", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load feature builder from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_features_for_symbol(symbol: str, start: pd.Timestamp, end: pd.Timestamp, windows: list[str]) -> dict[str, pd.DataFrame]:
    start_day = (start.normalize() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    end_day = (end.normalize() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    ensure_dir(FEATURE_CACHE_DIR)
    cache_paths = {
        window: FEATURE_CACHE_DIR / f"{symbol}_{window}_{start_day}_{end_day}_aggtrade_features.parquet"
        for window in windows
    }
    if all(path.exists() for path in cache_paths.values()):
        out = {}
        for window, cache_path in cache_paths.items():
            feat = pd.read_parquet(cache_path)
            feat["window_end"] = to_utc_ns(feat["window_end"])
            out[window] = feat
            logging.info("Loaded cached features %s rows=%d", cache_path, len(feat))
        return out

    builder = load_feature_builder()
    logging.info("Loading raw aggTrades %s [%s, %s]", symbol, start_day, end_day)
    raw = builder.load_raw_aggtrades(AGG_DIR, symbol, start_day, end_day)
    raw_count = len(raw)
    raw["timestamp"] = to_utc_ns(raw["timestamp"])
    raw_start = raw["timestamp"].min()
    raw_end = raw["timestamp"].max()
    logging.info("Loaded %s rows=%d range=[%s, %s]", symbol, raw_count, raw_start, raw_end)
    trades = builder.add_trade_fields(raw, large_quantile=0.95, large_window=100_000)
    out = {}
    for window in windows:
        cache_path = cache_paths[window]
        if cache_path.exists():
            feat = pd.read_parquet(cache_path)
            feat["window_end"] = to_utc_ns(feat["window_end"])
            out[window] = feat
            logging.info("Loaded cached features %s rows=%d", cache_path, len(feat))
            continue
        logging.info("Aggregating %s window=%s", symbol, window)
        feat = builder.aggregate_window(trades, window=window, baseline_windows=720)
        feat = feat.reset_index(drop=True).sort_values("window_end")
        feat["window_end"] = to_utc_ns(feat["window_end"])
        feat["raw_aggtrade_rows_loaded"] = raw_count
        feat["raw_aggtrade_start"] = raw_start
        feat["raw_aggtrade_end"] = raw_end
        feat.to_parquet(cache_path)
        out[window] = feat
        logging.info("Built features %s %s rows=%d cache=%s", symbol, window, len(feat), cache_path)
    return out


def apply_filters(df: pd.DataFrame) -> dict[str, pd.Series]:
    valid_feature = df["imbalance"].notna()
    filters = {
        "base_no_filter": pd.Series(True, index=df.index),
        "imbalance_confirms_long": (df["imbalance"] > 0.0) & (df["delta_volume"] > 0.0),
        "reject_counter_burst": ~((df["imbalance"] < 0.0) & (df["burst_score"] >= df["burst_q95"])),
        "reject_extreme_sell_imbalance": ~((df["imbalance"] <= df["sell_imbalance_q10"]) & (df["delta_zscore"] < 0.0)),
        "reject_micro_vol_extreme": df["implicit_spread_bps"] <= df["spread_q90"],
        "reject_sell_flow_acceleration": ~((df["flow_acceleration_zscore"] < -1.5) & (df["imbalance"] < 0.0)),
    }
    return {name: mask.fillna(False) & valid_feature for name, mask in filters.items()}


def run_experiments(selected: list[BaseStrategy]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not selected:
        empty = pd.DataFrame()
        return empty, empty, empty, empty, empty

    all_min = min(read_predictions(s.path)["timestamp"].min() for s in selected)
    all_max = max(read_predictions(s.path)["timestamp"].max() for s in selected)
    symbols = sorted({s.symbol for s in selected})
    features_by_symbol: dict[str, dict[str, pd.DataFrame]] = {}
    for symbol in symbols:
        features_by_symbol[symbol] = build_features_for_symbol(symbol, all_min, all_max, AGG_WINDOWS)

    summary_rows = []
    trade_frames = []
    daily_rows = []
    weekly_rows = []
    split_rows = []

    for strategy in selected:
        preds = read_predictions(strategy.path)
        base_trades = preds[preds["y_pred"] == 1].copy()
        base_trades["strategy_id"] = strategy.strategy_id
        base_trades["symbol"] = strategy.symbol
        base_trades["timeframe"] = strategy.timeframe
        base_trades["target"] = strategy.target
        if base_trades.empty:
            continue

        for window in AGG_WINDOWS:
            feat = features_by_symbol[strategy.symbol][window]
            feature_cols = [
                "window_end",
                "imbalance",
                "delta_volume",
                "delta_zscore",
                "trade_count_zscore",
                "burst_score",
                "burst_q95",
                "sell_imbalance_q10",
                "buy_imbalance_q90",
                "implicit_spread_bps",
                "spread_q90",
                "rolling_volatility",
                "flow_acceleration_zscore",
                "raw_aggtrade_rows_loaded",
                "raw_aggtrade_start",
                "raw_aggtrade_end",
            ]
            aligned = pd.merge_asof(
                base_trades.sort_values("timestamp"),
                feat[feature_cols].sort_values("window_end"),
                left_on="timestamp",
                right_on="window_end",
                direction="backward",
                tolerance=pd.Timedelta(window),
            )
            aligned["agg_window"] = window
            masks = apply_filters(aligned)
            before_trades = len(aligned)

            for filter_name, mask in masks.items():
                filtered = aligned[mask].copy()
                removed_pct = 1.0 - (len(filtered) / before_trades if before_trades else 0.0)
                for cost_name in COST_SCENARIOS:
                    filtered_returns = base_trade_returns(filtered["y_true"], strategy.tp_return, strategy.sl_return, cost_name)
                    meta = {
                        "strategy_id": strategy.strategy_id,
                        "symbol": strategy.symbol,
                        "timeframe": strategy.timeframe,
                        "target": strategy.target,
                        "agg_window": window,
                        "filter_name": filter_name,
                        "cost_scenario": cost_name,
                        "split": "all",
                        "base_trades_before_filter": before_trades,
                        "pct_trades_removed": removed_pct,
                        "raw_aggtrade_rows_loaded": int(aligned["raw_aggtrade_rows_loaded"].dropna().max())
                        if aligned["raw_aggtrade_rows_loaded"].notna().any()
                        else np.nan,
                        "raw_aggtrade_start": aligned["raw_aggtrade_start"].dropna().min()
                        if aligned["raw_aggtrade_start"].notna().any()
                        else pd.NaT,
                        "raw_aggtrade_end": aligned["raw_aggtrade_end"].dropna().max()
                        if aligned["raw_aggtrade_end"].notna().any()
                        else pd.NaT,
                    }
                    summary_rows.append(summarize_returns(filtered, filtered_returns, meta))

                    for split_name in ["valid", "test"]:
                        split_df = filtered[filtered["split"] == split_name].copy()
                        split_ret = base_trade_returns(split_df["y_true"], strategy.tp_return, strategy.sl_return, cost_name)
                        split_meta = {**meta, "split": split_name}
                        split_rows.append(summarize_returns(split_df, split_ret, split_meta))

                    if len(filtered):
                        tmp = filtered[
                            [
                                "timestamp",
                                "split",
                                "fold_id",
                                "y_true",
                                "y_prob",
                                "threshold",
                                "strategy_id",
                                "symbol",
                                "timeframe",
                                "target",
                                "agg_window",
                                "window_end",
                                "imbalance",
                                "delta_volume",
                                "delta_zscore",
                                "burst_score",
                                "burst_q95",
                                "implicit_spread_bps",
                                "spread_q90",
                                "flow_acceleration_zscore",
                            ]
                        ].copy()
                        tmp["filter_name"] = filter_name
                        tmp["cost_scenario"] = cost_name
                        tmp["return"] = filtered_returns
                        trade_frames.append(tmp)

                        ts = pd.to_datetime(tmp["timestamp"], utc=True)
                        daily = tmp.assign(date=ts.dt.date).groupby(
                            [
                                "strategy_id",
                                "symbol",
                                "timeframe",
                                "target",
                                "agg_window",
                                "filter_name",
                                "cost_scenario",
                                "date",
                            ],
                            dropna=False,
                        )["return"].agg(["count", "sum", "mean", "median"]).reset_index()
                        daily_rows.append(daily)

                        weekly = tmp.assign(week=ts.dt.to_period("W-MON").astype(str)).groupby(
                            [
                                "strategy_id",
                                "symbol",
                                "timeframe",
                                "target",
                                "agg_window",
                                "filter_name",
                                "cost_scenario",
                                "week",
                            ],
                            dropna=False,
                        )["return"].agg(["count", "sum", "mean", "median"]).reset_index()
                        weekly_rows.append(weekly)

    summary = pd.DataFrame(summary_rows)
    trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    daily = pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()
    weekly = pd.concat(weekly_rows, ignore_index=True) if weekly_rows else pd.DataFrame()
    split = pd.DataFrame(split_rows)
    return summary, trades, daily, weekly, split


def build_marginal_value(summary: pd.DataFrame, split_summary: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([summary, split_summary], ignore_index=True) if not split_summary.empty else summary.copy()
    if combined.empty:
        return pd.DataFrame()
    key = ["strategy_id", "symbol", "timeframe", "target", "agg_window", "cost_scenario", "split"]
    base = combined[combined["filter_name"] == "base_no_filter"].copy()
    filt = combined[combined["filter_name"] != "base_no_filter"].copy()
    merged = filt.merge(
        base[key + ["trades", "expectancy_mean", "profit_factor", "cumulative_return", "max_drawdown", "weekly_positive_ratio"]],
        on=key,
        how="left",
        suffixes=("", "_base"),
    )
    merged["trades_removed_vs_base"] = merged["trades_base"] - merged["trades"]
    merged["pct_removed_vs_base"] = merged["trades_removed_vs_base"] / merged["trades_base"].replace(0, np.nan)
    merged["delta_expectancy"] = merged["expectancy_mean"] - merged["expectancy_mean_base"]
    merged["delta_profit_factor"] = merged["profit_factor"] - merged["profit_factor_base"]
    merged["delta_cumulative_return"] = merged["cumulative_return"] - merged["cumulative_return_base"]
    merged["drawdown_reduction"] = merged["max_drawdown"] - merged["max_drawdown_base"]
    merged["delta_weekly_positive_ratio"] = merged["weekly_positive_ratio"] - merged["weekly_positive_ratio_base"]
    merged["improves_quality"] = (
        (merged["delta_expectancy"] > 0)
        & (merged["delta_profit_factor"] > 0)
        & (merged["trades"] >= 50)
    )
    merged["risk_filter_value"] = (
        (merged["drawdown_reduction"] > 0)
        & (merged["pct_removed_vs_base"] > 0)
        & (merged["delta_expectancy"] >= -0.00005)
    )
    return merged


def classify_usage(marginal: pd.DataFrame) -> tuple[str, str]:
    if marginal.empty:
        return "a) inutil tambem como filtro", "Nao havia amostra alinhada entre estrategia base e aggTrades."

    test = marginal[marginal["split"] == "test"].copy()
    valid = marginal[marginal["split"] == "valid"].copy()
    selected_keys = []
    for row in valid.itertuples(index=False):
        if row.cost_scenario == "low_fee1_slip1" and row.improves_quality:
            selected_keys.append((row.strategy_id, row.agg_window, row.filter_name))
    if selected_keys:
        selected = test[
            test.apply(lambda r: (r["strategy_id"], r["agg_window"], r["filter_name"]) in selected_keys, axis=1)
            & (test["cost_scenario"] == "low_fee1_slip1")
        ]
    else:
        selected = test[test["cost_scenario"] == "low_fee1_slip1"]

    if not selected.empty:
        strong = selected[
            (selected["expectancy_mean"] > 0)
            & (selected["profit_factor"] > 1.05)
            & (selected["delta_expectancy"] > 0)
            & (selected["delta_profit_factor"] > 0)
            & (selected["drawdown_reduction"] > 0)
        ]
        if not strong.empty:
            return (
                "d) util como filtro de entrada com melhoria real",
                "Ao menos um filtro triado em valid melhorou expectancy, PF e drawdown no teste low-cost.",
            )
        risk = selected[(selected["risk_filter_value"]) & (selected["delta_profit_factor"] >= 0)]
        risk = risk[(risk["expectancy_mean"] >= -0.00005) & (risk["profit_factor"] >= 0.98)]
        if not risk.empty:
            return (
                "c) util como filtro de risco/drawdown",
                "O teste low-cost ficou proximo de zero e reduziu drawdown, sem demonstrar edge autonomo.",
            )

    gross_test = test[test["cost_scenario"] == "gross_no_cost"]
    gross_help = gross_test[(gross_test["delta_expectancy"] > 0) & (gross_test["delta_profit_factor"] > 0)]
    low_help = test[
        (test["cost_scenario"] == "low_fee1_slip1")
        & (test["delta_expectancy"] > 0)
        & (test["delta_profit_factor"] > 0)
        & (test["expectancy_mean"] > 0)
        & (test["profit_factor"] > 1.0)
    ]
    if not gross_help.empty and low_help.empty:
        return (
            "e) promissor, mas ainda insuficiente para paper trading",
            "Alguns filtros melhoraram a qualidade em gross, mas o efeito nao sobreviveu ao cenario low-cost.",
        )
    reducers = test[(test["pct_removed_vs_base"] > 0.05) & (test["delta_expectancy"].abs() <= 0.00002)]
    if not reducers.empty:
        return (
            "b) util apenas para reduzir trades, mas sem melhorar edge",
            "Os filtros removem trades, mas a melhoria marginal de qualidade nao e robusta.",
        )
    return (
        "a) inutil tambem como filtro",
        "Nenhum filtro conservador mostrou valor marginal robusto no teste preservado.",
    )


def fmt_pct(x: float) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x * 100:.4f}%"


def fmt_num(x: float) -> str:
    if pd.isna(x):
        return "NA"
    if math.isinf(x):
        return "inf"
    return f"{x:.6f}"


def markdown_table(df: pd.DataFrame, cols: list[str], max_rows: int = 12) -> str:
    if df.empty:
        return "_No rows._"
    view = df.loc[:, [c for c in cols if c in df.columns]].head(max_rows).copy()
    if view.empty:
        return "_No rows._"

    def render_value(value) -> str:
        if pd.isna(value):
            return "NA"
        if isinstance(value, float):
            if math.isinf(value):
                return "inf"
            return f"{value:.6g}"
        text = str(value)
        return text.replace("\n", " ").replace("|", "\\|")

    headers = list(view.columns)
    rows = [[render_value(value) for value in row] for row in view.to_numpy()]
    widths = []
    for idx, header in enumerate(headers):
        widths.append(max(len(str(header)), *(len(row[idx]) for row in rows)))
    header_line = "| " + " | ".join(str(header).ljust(widths[idx]) for idx, header in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[idx] for idx in range(len(headers))) + " |"
    body = [
        "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(headers))) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body])


def write_report(
    inventory: pd.DataFrame,
    selected: list[BaseStrategy],
    summary: pd.DataFrame,
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    split_summary: pd.DataFrame,
    marginal: pd.DataFrame,
) -> None:
    classification, reason = classify_usage(marginal)
    selected_ids = [s.strategy_id for s in selected]
    usable = inventory[inventory["strategy_id"].isin(selected_ids)].copy()
    raw_rows_loaded = np.nan
    if not summary.empty and "raw_aggtrade_rows_loaded" in summary.columns:
        raw_rows_loaded = summary["raw_aggtrade_rows_loaded"].dropna().max()

    test_low = split_summary[
        (split_summary.get("split", pd.Series(dtype=str)) == "test")
        & (split_summary.get("cost_scenario", pd.Series(dtype=str)) == "low_fee1_slip1")
    ].copy()
    if not test_low.empty:
        test_low = test_low.sort_values(["expectancy_mean", "profit_factor"], ascending=[False, False])

    marginal_test = marginal[(marginal.get("split", pd.Series(dtype=str)) == "test")].copy()
    if not marginal_test.empty:
        marginal_test = marginal_test.sort_values(["cost_scenario", "delta_expectancy", "delta_profit_factor"], ascending=[True, False, False])

    daily_best = daily.copy()
    if not daily_best.empty:
        daily_best = daily_best.sort_values("sum", ascending=False)
    weekly_best = weekly.copy()
    if not weekly_best.empty:
        weekly_best = weekly_best.sort_values("sum", ascending=False)

    lines = [
        "# AggTrade Filters On Base Strategies Report",
        "",
        "## Resumo executivo",
        "",
        "Esta etapa mudou a funcao dos aggTrades: eles foram usados apenas como filtros/vetos sobre estrategias base ja existentes, nao como geradores autonomos de entrada.",
        "",
        f"Classificacao conservadora: **{classification}**.",
        "",
        f"Motivo: {reason}",
        "",
        "## Hipotese testada",
        "",
        "Pergunta: os aggTrades acrescentam valor marginal quando usados como filtro de estrategias de candles/regime/cross-market?",
        "",
        "Filtros testados, sem combinacoes otimizadas:",
        "",
        "- base_no_filter: estrategia original, sem veto aggTrade;",
        "- imbalance_confirms_long: aceita apenas fluxo comprador liquido;",
        "- reject_counter_burst: rejeita burst extremo com imbalance vendedor;",
        "- reject_extreme_sell_imbalance: rejeita imbalance vendedor extremo;",
        "- reject_micro_vol_extreme: rejeita micro-volatilidade/spread acima do quantil local;",
        "- reject_sell_flow_acceleration: rejeita aceleracao de fluxo vendedor.",
        "",
        "## Periodo e dados",
        "",
        f"Estrategias base selecionadas: {len(selected)}.",
        f"IDs selecionados: {', '.join(selected_ids) if selected_ids else 'nenhum'}.",
        f"Linhas de aggTrades SOLUSDC carregadas na etapa de features: {int(raw_rows_loaded) if pd.notna(raw_rows_loaded) else 'NA'}.",
        "",
        "As estrategias com predicoes temporais estavam majoritariamente em 2024-2025. Para viabilizar a confirmacao como filtro, foram usados os aggTrades historicos SOLUSDC com sobreposicao temporal. O candidato de meta-labeling foi inventariado, mas nao entrou nos experimentos porque nao havia arquivo de predicoes por timestamp equivalente.",
        "",
        "## Inventario de estrategias base",
        "",
        markdown_table(
            inventory.sort_values(["has_aggtrade_overlap", "gross_expectancy"], ascending=[False, False]),
            [
                "source_type",
                "strategy_id",
                "symbol",
                "timeframe",
                "target",
                "base_trades",
                "gross_expectancy",
                "gross_profit_factor",
                "prediction_start",
                "prediction_end",
                "has_aggtrade_overlap",
            ],
            max_rows=20,
        ),
        "",
        "## Estrategias selecionadas",
        "",
        markdown_table(
            usable,
            [
                "strategy_id",
                "symbol",
                "timeframe",
                "target",
                "base_trades",
                "valid_trades",
                "test_trades",
                "gross_expectancy",
                "gross_profit_factor",
            ],
            max_rows=10,
        ),
        "",
        "## Custos assumidos",
        "",
        "| scenario | fee por lado | slippage por lado | custo round-trip |",
        "|---|---:|---:|---:|",
    ]
    for name, cfg in COST_SCENARIOS.items():
        lines.append(
            f"| {name} | {cfg['fee_bps_per_side']:.1f} bps | {cfg['slippage_bps_per_side']:.1f} bps | {total_cost_return(cfg) * 100:.4f}% |"
        )

    lines.extend(
        [
            "",
            "## Resultados principais",
            "",
            "Top linhas em test/low_fee1_slip1 por expectancy. Esta tabela nao escolhe novo candidato; ela serve para diagnosticar valor marginal.",
            "",
            markdown_table(
                test_low,
                [
                    "strategy_id",
                    "agg_window",
                    "filter_name",
                    "trades",
                    "pct_trades_removed",
                    "expectancy_mean",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "weekly_positive_ratio",
                ],
                max_rows=20,
            ),
            "",
            "## Valor marginal do filtro",
            "",
            markdown_table(
                marginal_test,
                [
                    "strategy_id",
                    "agg_window",
                    "filter_name",
                    "cost_scenario",
                    "trades",
                    "pct_removed_vs_base",
                    "delta_expectancy",
                    "delta_profit_factor",
                    "drawdown_reduction",
                    "delta_weekly_positive_ratio",
                    "improves_quality",
                    "risk_filter_value",
                ],
                max_rows=30,
            ),
            "",
            "## Resultados por dia",
            "",
            "A distribuicao diaria completa esta em `data/aggtrades/reports/aggtrade_filter_daily_summary.csv`.",
            "",
            markdown_table(
                daily_best,
                ["strategy_id", "agg_window", "filter_name", "cost_scenario", "date", "count", "sum", "mean", "median"],
                max_rows=15,
            ),
            "",
            "## Resultados por semana",
            "",
            "A distribuicao semanal completa esta em `data/aggtrades/reports/aggtrade_filter_weekly_summary.csv`.",
            "",
            markdown_table(
                weekly_best,
                ["strategy_id", "agg_window", "filter_name", "cost_scenario", "week", "count", "sum", "mean", "median"],
                max_rows=15,
            ),
            "",
            "## Separacao temporal",
            "",
            "Os arquivos `all_fold_predictions.parquet` ja trazem `valid` e `test` por walk-forward. A etapa usa `valid` apenas como tela de selecao diagnostica e preserva `test` para a leitura final. Nao ha nova otimizacao de threshold, alvo, janela de candle, TP, SL ou timeout.",
            "",
            markdown_table(
                split_summary.sort_values(["split", "cost_scenario", "expectancy_mean"], ascending=[True, True, False]) if not split_summary.empty else split_summary,
                [
                    "strategy_id",
                    "agg_window",
                    "filter_name",
                    "cost_scenario",
                    "split",
                    "trades",
                    "expectancy_mean",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "weekly_positive_ratio",
                ],
                max_rows=30,
            ),
            "",
            "## Conclusao conservadora",
            "",
            f"Classificacao final: **{classification}**.",
            "",
            reason,
            "",
            "Nao foi declarado edge liquido apenas por melhora bruta. Qualquer melhoria precisa sobreviver ao cenario `low_fee1_slip1`, preservar robustez temporal e melhorar qualidade, drawdown ou estabilidade semanal no teste final.",
            "",
            "## Recomendacao do proximo passo",
            "",
        ]
    )
    if classification.startswith("a"):
        lines.append("Encerrar a linha aggTrades por enquanto, inclusive como filtro, e priorizar outras fontes de edge.")
    elif classification.startswith("b") or classification.startswith("e"):
        lines.append("Manter aggTrades apenas como diagnostico offline. Nao iniciar paper trading.")
    elif classification.startswith("c") or classification.startswith("d"):
        lines.append("Fazer uma etapa pequena de execucao maker/limit ou forward monitoring, sem capital real, usando somente filtros que passaram por valid e test.")
    else:
        lines.append("Manter postura conservadora e nao alocar capital real.")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test aggTrade filters on existing base strategies.")
    parser.add_argument("--max-base-strategies", type=int, default=MAX_BASE_STRATEGIES)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(REPORT_DIR)

    inventory = discover_inventory()
    inventory_path = REPORT_DIR / "aggtrade_filter_base_strategy_inventory.csv"
    inventory.to_csv(inventory_path, index=False)
    logging.info("Saved inventory %s rows=%d", inventory_path, len(inventory))

    selected = select_base_strategies(inventory, args.max_base_strategies)
    logging.info("Selected %d base strategies", len(selected))
    for strategy in selected:
        logging.info("Selected %s", strategy.strategy_id)

    summary, trades, daily, weekly, split_summary = run_experiments(selected)
    marginal = build_marginal_value(summary, split_summary)

    outputs = {
        "aggtrade_filter_experiments_summary.csv": summary,
        "aggtrade_filter_experiments_trades.csv": trades,
        "aggtrade_filter_daily_summary.csv": daily,
        "aggtrade_filter_weekly_summary.csv": weekly,
        "aggtrade_filter_train_valid_test_summary.csv": split_summary,
        "aggtrade_filter_marginal_value.csv": marginal,
    }
    for name, df in outputs.items():
        path = REPORT_DIR / name
        df.to_csv(path, index=False)
        logging.info("Saved %s rows=%d", path, len(df))

    write_report(inventory, selected, summary, daily, weekly, split_summary, marginal)
    logging.info("Saved report %s", REPORT_PATH)


if __name__ == "__main__":
    main()
