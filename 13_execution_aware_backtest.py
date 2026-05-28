#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
13_execution_aware_backtest.py

Execution-aware long-only backtest from model predictions.  Signals are formed
on a closed candle and entries happen on a later candle open, with conservative
handling of same-candle TP/SL collisions.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from edge_research_utils import (
    average_true_range,
    causal_join_by_available_at,
    ensure_dir,
    interval_to_timedelta,
    max_drawdown_from_returns,
    normalize_datetime_index,
    profit_factor,
    read_kline_parquet,
    setup_logging,
    sharpe_like,
)


def load_predictions(model_dir: Path, predictions: Path | None, split: str) -> pd.DataFrame:
    path = predictions if predictions is not None else model_dir / "all_fold_predictions.parquet"
    if path.exists():
        preds = pd.read_parquet(path)
    else:
        frames = []
        for p in sorted(model_dir.glob("fold_*/predictions.parquet")):
            tmp = pd.read_parquet(p)
            try:
                tmp["fold_id"] = int(p.parent.name.split("_")[-1])
            except Exception:
                tmp["fold_id"] = -1
            frames.append(tmp)
        if not frames:
            raise FileNotFoundError(f"No prediction files found in {model_dir}")
        preds = pd.concat(frames, ignore_index=True)

    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)
    if split != "all" and "split" in preds.columns:
        preds = preds[preds["split"] == split].copy()
    preds = preds.sort_values("timestamp").drop_duplicates(["timestamp", "split"], keep="last")
    return preds


def load_ohlc(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = normalize_datetime_index(df)
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"OHLC file missing columns: {missing}")
    return df[required].astype(float)


def raw_path(symbol: str, timeframe: str, base_dir: Path) -> Path:
    return base_dir / symbol.upper() / timeframe / f"{symbol.upper()}_{timeframe}_klines.parquet"


def attach_dynamic_atr(data: pd.DataFrame, symbol: str, base_dir: Path, timeframe: str, window: int) -> pd.DataFrame:
    ohlc = read_kline_parquet(raw_path(symbol, timeframe, base_dir), required=["open", "high", "low", "close"])
    atr = pd.DataFrame(index=ohlc.index)
    atr["exec_atr_14_5m"] = average_true_range(ohlc, window=window)
    return causal_join_by_available_at(data, atr, timeframe)


def attach_15m_trend_filter(data: pd.DataFrame, symbol: str, base_dir: Path) -> pd.DataFrame:
    ohlc_15m = read_kline_parquet(raw_path(symbol, "15m", base_dir), required=["open", "high", "low", "close"])
    trend = pd.DataFrame(index=ohlc_15m.index)
    trend["regime_15m_close"] = pd.to_numeric(ohlc_15m["close"], errors="coerce")
    trend["regime_15m_ema_50"] = trend["regime_15m_close"].ewm(span=50, adjust=False, min_periods=50).mean()
    trend["macro_uptrend_15m"] = trend["regime_15m_close"] > trend["regime_15m_ema_50"]
    return causal_join_by_available_at(data, trend, "15m")


def load_regimes(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    regimes = normalize_datetime_index(pd.read_parquet(path))
    keep = [c for c in ["market_regime", "is_trend", "is_range", "is_risk_off"] if c in regimes.columns]
    return regimes[keep]


def parse_thresholds(path: Path | None) -> Dict[str, float]:
    if path is None or not path.exists():
        return {}
    if path.suffix.lower() == ".json":
        return {str(k): float(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
    df = pd.read_csv(path)
    if {"regime", "threshold_median"}.issubset(df.columns):
        if "tradeable" in df.columns:
            df = df[df["tradeable"].astype(str).str.lower().isin(["true", "1", "yes"])]
        return dict(zip(df["regime"].astype(str), df["threshold_median"].astype(float)))
    raise ValueError(f"Could not parse threshold mapping from {path}")


def scenario_params(base_slippage: float, base_spread: float, entry_delay: int, exit_delay: int, scenario: str) -> Dict[str, object]:
    if scenario == "conservative":
        return {
            "slippage": base_slippage * 1.5,
            "spread": base_spread * 1.5,
            "entry_delay": entry_delay + 1,
            "exit_delay": exit_delay,
            "same_candle_rule": "sl_first",
        }
    if scenario == "optimistic":
        return {
            "slippage": base_slippage * 0.5,
            "spread": base_spread * 0.5,
            "entry_delay": entry_delay,
            "exit_delay": exit_delay,
            "same_candle_rule": "tp_first",
        }
    return {
        "slippage": base_slippage,
        "spread": base_spread,
        "entry_delay": entry_delay,
        "exit_delay": exit_delay,
        "same_candle_rule": "sl_first",
    }


def should_trade(row: pd.Series, threshold: float | None, regime_thresholds: Dict[str, float], regime_filter: set[str]) -> bool:
    regime = str(row.get("market_regime", "unknown"))
    if regime_filter and regime not in regime_filter:
        return False
    th = regime_thresholds.get(regime)
    if th is None:
        th = threshold if threshold is not None else float(row.get("threshold", 1.0))
    return float(row["y_prob"]) >= float(th)


def simulate(
    data: pd.DataFrame,
    args: argparse.Namespace,
    scenario: str,
    regime_thresholds: Dict[str, float],
    regime_filter: set[str],
) -> pd.DataFrame:
    params = scenario_params(args.slippage, args.spread_proxy, args.entry_delay, args.exit_delay, scenario)
    slip = float(params["slippage"])
    spread = float(params["spread"])
    entry_delay = int(params["entry_delay"])
    exit_delay = int(params["exit_delay"])
    same_rule = str(params["same_candle_rule"])

    opens = data["open"].to_numpy(float)
    highs = data["high"].to_numpy(float)
    lows = data["low"].to_numpy(float)
    closes = data["close"].to_numpy(float)
    timestamps = data.index.to_numpy()
    signal_rows = np.flatnonzero(data["has_signal"].to_numpy(bool))
    next_available_i = 0
    trades: List[Dict[str, object]] = []

    for signal_i in signal_rows:
        if signal_i < next_available_i and not args.allow_overlap:
            continue
        row = data.iloc[signal_i]
        if not should_trade(row, args.threshold, regime_thresholds, regime_filter):
            continue
        if args.macro_trend_filter and not bool(row.get("macro_uptrend_15m", False)):
            continue

        entry_i = signal_i + entry_delay
        if entry_i >= len(data):
            continue
        if data.index[entry_i] - data.index[signal_i] > interval_to_timedelta(args.timeframe) * max(entry_delay + 2, 2):
            continue

        entry_ref = opens[entry_i]
        if not np.isfinite(entry_ref) or entry_ref <= 0:
            continue
        entry_price = entry_ref * (1.0 + slip + spread / 2.0)
        if args.fixed_barriers:
            tp_distance_pct = float(args.tp)
            sl_distance_pct = float(args.sl)
            tp_price = entry_price * (1.0 + tp_distance_pct)
            sl_price = entry_price * (1.0 - sl_distance_pct)
        else:
            atr = float(row.get("exec_atr_14_5m", np.nan))
            if not np.isfinite(atr) or atr <= 0:
                continue
            tp_price = entry_price + float(args.tp_atr) * atr
            sl_price = entry_price - float(args.sl_atr) * atr
            if sl_price <= 0:
                continue
            tp_distance_pct = tp_price / entry_price - 1.0
            sl_distance_pct = 1.0 - sl_price / entry_price
        if tp_distance_pct < args.min_tp_distance_pct:
            continue

        max_exit_i = min(entry_i + args.max_holding_time, len(data) - 1)
        exit_i = max_exit_i
        exit_reason = "time_stop"
        exit_ref = closes[max_exit_i]
        hit = False
        for i in range(entry_i, max_exit_i + 1):
            tp_hit = highs[i] >= tp_price
            sl_hit = lows[i] <= sl_price
            if tp_hit and sl_hit:
                if same_rule == "tp_first":
                    exit_ref = tp_price
                    exit_reason = "tp_same_candle"
                else:
                    exit_ref = sl_price
                    exit_reason = "sl_same_candle"
                exit_i = min(i + exit_delay, len(data) - 1)
                hit = True
                break
            if sl_hit:
                exit_ref = sl_price
                exit_reason = "sl"
                exit_i = min(i + exit_delay, len(data) - 1)
                hit = True
                break
            if tp_hit:
                exit_ref = tp_price
                exit_reason = "tp"
                exit_i = min(i + exit_delay, len(data) - 1)
                hit = True
                break

        if hit and exit_delay > 0:
            exit_ref = closes[exit_i]
        exit_price = exit_ref * (1.0 - slip - spread / 2.0)
        net_return = exit_price / entry_price - 1.0 - args.fee_roundtrip

        trades.append(
            {
                "scenario": scenario,
                "signal_timestamp": data.index[signal_i],
                "entry_timestamp": data.index[entry_i],
                "exit_timestamp": data.index[exit_i],
                "signal_y_prob": float(row["y_prob"]),
                "threshold_used": float(regime_thresholds.get(str(row.get("market_regime", "unknown")), args.threshold if args.threshold is not None else row.get("threshold", np.nan))),
                "market_regime": str(row.get("market_regime", "unknown")),
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "tp_price": float(tp_price),
                "sl_price": float(sl_price),
                "tp_distance_pct": float(tp_distance_pct),
                "sl_distance_pct": float(sl_distance_pct),
                "net_return": float(net_return),
                "exit_reason": exit_reason,
                "holding_bars": int(exit_i - entry_i + 1),
                "hour": int(pd.Timestamp(data.index[signal_i]).hour),
                "dayofweek": int(pd.Timestamp(data.index[signal_i]).dayofweek),
                "signal_volatility": float(row.get("signal_volatility", np.nan)),
                "macro_uptrend_15m": bool(row.get("macro_uptrend_15m", False)),
                "exec_atr_14_5m": float(row.get("exec_atr_14_5m", np.nan)),
            }
        )
        if not args.allow_overlap:
            next_available_i = exit_i + 1

    return pd.DataFrame(trades)


def summarize_trades(trades: pd.DataFrame, data_rows: int, timeframe: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(
            [
                {
                    "scope": "overall",
                    "key": "ALL",
                    "total_trades": 0,
                    "win_rate": 0.0,
                    "avg_win": 0.0,
                    "avg_loss": 0.0,
                    "net_expectancy": 0.0,
                    "profit_factor": 0.0,
                    "max_drawdown": 0.0,
                    "longest_losing_streak": 0,
                    "exposure_time": 0.0,
                    "average_holding_time": 0.0,
                    "sharpe_like": 0.0,
                }
            ]
        )

    def one(scope: str, key: str, g: pd.DataFrame) -> Dict[str, object]:
        r = g["net_return"].to_numpy(float)
        losses = r <= 0
        longest = 0
        current = 0
        for is_loss in losses:
            current = current + 1 if is_loss else 0
            longest = max(longest, current)
        return {
            "scope": scope,
            "key": str(key),
            "total_trades": int(len(g)),
            "win_rate": float((r > 0).mean()),
            "avg_win": float(r[r > 0].mean()) if (r > 0).any() else 0.0,
            "avg_loss": float(r[r <= 0].mean()) if (r <= 0).any() else 0.0,
            "net_expectancy": float(r.mean()),
            "profit_factor": profit_factor(r),
            "max_drawdown": max_drawdown_from_returns(r),
            "longest_losing_streak": int(longest),
            "exposure_time": float(g["holding_bars"].sum() / max(data_rows, 1)),
            "average_holding_time": float(g["holding_bars"].mean()),
            "sharpe_like": sharpe_like(r),
        }

    rows = [one("overall", "ALL", trades)]
    for col, scope in [("market_regime", "regime"), ("hour", "hour_of_day"), ("dayofweek", "day_of_week")]:
        if col in trades.columns:
            for key, g in trades.groupby(col, dropna=False):
                rows.append(one(scope, key, g))
    if "signal_volatility" in trades.columns and trades["signal_volatility"].notna().sum() >= 20:
        buckets = pd.qcut(trades["signal_volatility"], q=5, duplicates="drop").astype(str)
        for key, g in trades.groupby(buckets, dropna=False):
            rows.append(one("volatility_bucket", key, g))
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run execution-aware backtest from model predictions.")
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/xgboost_walkforward"))
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--ohlc", type=Path, default=Path("data/raw/binance/spot/ADAUSDC/1m/ADAUSDC_1m_klines.parquet"))
    parser.add_argument("--regimes", type=Path, default=Path("data/regimes/ADAUSDC_regimes.parquet"))
    parser.add_argument("--symbol", type=str, default="ADAUSDC")
    parser.add_argument("--base-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--split", type=str, default="test", choices=["test", "valid", "all"])
    parser.add_argument("--timeframe", type=str, default="1m")
    parser.add_argument("--scenario", type=str, default="all", choices=["conservative", "neutral", "optimistic", "all"])
    parser.add_argument("--fee-roundtrip", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--exit-delay", type=int, default=0)
    parser.add_argument("--max-holding-time", type=int, default=15)
    parser.add_argument("--tp", type=float, default=0.003)
    parser.add_argument("--sl", type=float, default=0.002)
    parser.add_argument("--fixed-barriers", action="store_true", help="Use fixed --tp/--sl instead of ATR barriers.")
    parser.add_argument("--tp-atr", type=float, default=1.5)
    parser.add_argument("--sl-atr", type=float, default=1.0)
    parser.add_argument("--atr-timeframe", type=str, default="5m")
    parser.add_argument("--atr-window", type=int, default=14)
    parser.add_argument("--min-tp-distance-pct", type=float, default=0.0025)
    parser.add_argument("--macro-trend-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold-map", type=Path, default=None)
    parser.add_argument("--regime-filter", type=str, default="")
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument("--summary-output", type=Path, default=Path("reports/execution_aware_backtest_summary.csv"))
    parser.add_argument("--trades-output", type=Path, default=Path("reports/execution_aware_trades.parquet"))
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    preds = load_predictions(args.model_dir, args.predictions, args.split)
    ohlc = load_ohlc(args.ohlc)
    regimes = load_regimes(args.regimes)
    data = ohlc.copy()
    if not args.fixed_barriers:
        data = attach_dynamic_atr(data, args.symbol, args.base_dir, args.atr_timeframe, args.atr_window)
    if args.macro_trend_filter:
        data = attach_15m_trend_filter(data, args.symbol, args.base_dir)
    if not regimes.empty:
        data = data.join(regimes, how="left")
    data["market_regime"] = data.get("market_regime", "unknown")
    data["signal_volatility"] = np.log(data["close"] / data["close"].shift(1)).rolling(60, min_periods=20).std()
    data = data.join(preds.set_index("timestamp")[["y_prob", "threshold"]], how="left")
    data["has_signal"] = data["y_prob"].notna()
    regime_thresholds = parse_thresholds(args.threshold_map)
    regime_filter = {x.strip() for x in args.regime_filter.split(",") if x.strip()}

    scenarios = ["conservative", "neutral", "optimistic"] if args.scenario == "all" else [args.scenario]
    trade_frames = []
    summary_frames = []
    for scenario in scenarios:
        trades = simulate(data, args, scenario, regime_thresholds, regime_filter)
        trade_frames.append(trades)
        summary = summarize_trades(trades, len(data), args.timeframe)
        summary.insert(0, "scenario", scenario)
        summary_frames.append(summary)
        logging.info("%s trades=%d", scenario, len(trades))

    all_trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
    all_summary = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    ensure_dir(args.summary_output.parent)
    all_summary.to_csv(args.summary_output, index=False)
    all_trades.to_parquet(args.trades_output, index=False)
    logging.info("Saved summary to %s", args.summary_output)
    logging.info("Saved trades to %s", args.trades_output)
    if not all_summary.empty:
        logging.info("\n%s", all_summary[all_summary["scope"] == "overall"].to_string(index=False))


if __name__ == "__main__":
    main()
