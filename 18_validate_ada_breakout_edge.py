#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
18_validate_ada_breakout_edge.py

Event-level validation for the ADAUSDC 5m breakout_volatility candidate found
by the strategy-family scanner.

This script is intentionally separate from the scanner.  The scanner ranks many
hypotheses cheaply; this script materializes the trades for the selected rule,
replays the original walk-forward windows, adds a post-scan holdout, and writes
diagnostics that are useful before turning the setup into a bot or an ML-gated
signal.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    max_drawdown_from_returns,
    normalize_datetime_index,
    profit_factor,
    setup_logging,
    sharpe_like,
)


@dataclass(frozen=True)
class VariantSpec:
    variant: str
    hypothesis_id: str
    tp: float
    sl: float
    max_hold_bars: int
    btc_filter: str


@dataclass(frozen=True)
class PeriodSpec:
    period: str
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]


BASE_RULE = "breakout_high_60=1 & bb_width_60_pct_240<=0.35 & rel_volume_60>=1.8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the ADAUSDC 5m breakout edge event by event.")
    parser.add_argument("--features", type=Path, default=Path("data/labels/adausdc_5m_labeled.parquet"))
    parser.add_argument(
        "--scan-config",
        type=Path,
        default=Path("reports/strategy_family_scan_net_cross_temporal_top20_adausdc_5m/strategy_family_scan_config.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/ada_breakout_edge_validation"))
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--fee-roundtrip", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--cooldown-bars-after-exit", type=int, default=1)
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument("--same-candle-rule", type=str, default="sl_first", choices=["sl_first", "tp_first"])
    parser.add_argument("--compression-max", type=float, default=0.35)
    parser.add_argument("--rel-volume-min", type=float, default=1.8)
    parser.add_argument("--min-filter-train-trades", type=int, default=80)
    parser.add_argument("--min-filter-holdout-trades", type=int, default=30)
    return parser.parse_args()


def as_utc(value: object | None) -> Optional[pd.Timestamp]:
    if value is None or value == "":
        return None
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def load_scan_config(path: Path) -> dict:
    if not path.exists():
        logging.warning("Scan config not found: %s", path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_feature_frame(path: Path, start: str | None, end: str | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df = normalize_datetime_index(df)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].copy()
    if start:
        df = df.loc[df.index >= as_utc(start)]
    if end:
        df = df.loc[df.index <= as_utc(end)]
    required = ["open", "high", "low", "close", "breakout_high_60", "bb_width_60", "rel_volume_60"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    numeric_cols = sorted(
        set(
            [
                "open",
                "high",
                "low",
                "close",
                "volume",
                "breakout_high_60",
                "bb_width_60",
                "bb_width_60_pct_240",
                "rel_volume_60",
                "btc_trend_regime",
                "btc_ema_21",
                "btc_ema_50",
                "btc_ret_60m",
                "ada_trend_regime_fast",
                "ada_trend_regime_slow",
                "ada_vol_regime",
                "ada_compression_regime",
                "trend_alignment_fast",
                "trend_alignment_slow",
                "ema_21_slope_5m",
                "dist_ema_21",
                "atr_pct_14",
                "rsi_14",
                "ret_5m",
            ]
        )
    )
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "bb_width_60_pct_240" not in df.columns:
        df["bb_width_60_pct_240"] = df["bb_width_60"].rolling(240, min_periods=120).rank(pct=True)
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.to_period("M").astype(str)
    return df.replace([np.inf, -np.inf], np.nan)


def btc_neutral_or_up(df: pd.DataFrame) -> np.ndarray:
    if "btc_trend_regime" in df.columns:
        return pd.to_numeric(df["btc_trend_regime"], errors="coerce").fillna(0).to_numpy(float) >= 0
    if {"btc_ema_21", "btc_ema_50"}.issubset(df.columns):
        fast = pd.to_numeric(df["btc_ema_21"], errors="coerce").to_numpy(float)
        slow = pd.to_numeric(df["btc_ema_50"], errors="coerce").to_numpy(float)
        return fast >= slow
    return np.ones(len(df), dtype=bool)


def build_base_signal(df: pd.DataFrame, compression_max: float, rel_volume_min: float, btc_filter: str) -> np.ndarray:
    finite = np.ones(len(df), dtype=bool)
    for col in ["open", "high", "low", "close", "breakout_high_60", "bb_width_60_pct_240", "rel_volume_60"]:
        finite &= np.isfinite(pd.to_numeric(df[col], errors="coerce").to_numpy(float))
    signal = (
        (pd.to_numeric(df["breakout_high_60"], errors="coerce").to_numpy(float) >= 1.0)
        & (pd.to_numeric(df["bb_width_60_pct_240"], errors="coerce").to_numpy(float) <= float(compression_max))
        & (pd.to_numeric(df["rel_volume_60"], errors="coerce").to_numpy(float) >= float(rel_volume_min))
        & finite
    )
    if btc_filter == "neutral_or_up":
        signal &= btc_neutral_or_up(df)
    elif btc_filter != "any":
        raise ValueError(f"Unsupported btc_filter: {btc_filter}")
    return signal


def signal_indices_in_period(df: pd.DataFrame, signal_mask: np.ndarray, period: PeriodSpec) -> np.ndarray:
    mask = signal_mask.copy()
    if period.start is not None:
        mask &= np.asarray(df.index >= period.start)
    if period.end is not None:
        mask &= np.asarray(df.index < period.end)
    return np.flatnonzero(mask)


def value_at(row: pd.Series, col: str) -> float:
    if col not in row.index:
        return float("nan")
    value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) else float("nan")


def simulate_trades(
    df: pd.DataFrame,
    signal_mask: np.ndarray,
    spec: VariantSpec,
    args: argparse.Namespace,
    period: PeriodSpec,
    extra_mask: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    combined_signal = signal_mask.copy()
    if extra_mask is not None:
        combined_signal &= extra_mask
    signal_rows = signal_indices_in_period(df, combined_signal, period)
    next_available_i = 0
    trades: List[Dict[str, object]] = []

    for signal_i in signal_rows:
        if signal_i < next_available_i and not args.allow_overlap:
            continue

        entry_i = signal_i + int(args.entry_delay)
        max_exit_i = entry_i + int(spec.max_hold_bars)
        if entry_i >= len(df) or max_exit_i >= len(df):
            continue

        entry_ref = opens[entry_i]
        if not np.isfinite(entry_ref) or entry_ref <= 0:
            continue

        entry_price = entry_ref * (1.0 + args.slippage + args.spread_proxy / 2.0)
        tp_price = entry_price * (1.0 + spec.tp)
        sl_price = entry_price * (1.0 - spec.sl)
        exit_i = max_exit_i
        exit_ref = closes[max_exit_i]
        exit_reason = "time_stop"

        for i in range(entry_i, max_exit_i + 1):
            tp_hit = highs[i] >= tp_price
            sl_hit = lows[i] <= sl_price
            if tp_hit and sl_hit:
                if args.same_candle_rule == "tp_first":
                    exit_ref = tp_price
                    exit_reason = "tp_same_candle"
                else:
                    exit_ref = sl_price
                    exit_reason = "sl_same_candle"
                exit_i = i
                break
            if sl_hit:
                exit_ref = sl_price
                exit_reason = "sl"
                exit_i = i
                break
            if tp_hit:
                exit_ref = tp_price
                exit_reason = "tp"
                exit_i = i
                break

        exit_price = exit_ref * (1.0 - args.slippage - args.spread_proxy / 2.0)
        net_return = exit_price / entry_price - 1.0 - args.fee_roundtrip
        signal_row = df.iloc[signal_i]
        trades.append(
            {
                "variant": spec.variant,
                "hypothesis_id": spec.hypothesis_id,
                "period": period.period,
                "rule": BASE_RULE,
                "btc_filter": spec.btc_filter,
                "tp": spec.tp,
                "sl": spec.sl,
                "max_hold_bars": spec.max_hold_bars,
                "signal_timestamp": df.index[signal_i],
                "entry_timestamp": df.index[entry_i],
                "exit_timestamp": df.index[exit_i],
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "net_return": float(net_return),
                "exit_reason": exit_reason,
                "holding_bars": int(exit_i - entry_i + 1),
                "hour": int(signal_row["hour"]),
                "dayofweek": int(signal_row["dayofweek"]),
                "month": str(signal_row["month"]),
                "signal_close": float(signal_row["close"]),
                "breakout_high_60": value_at(signal_row, "breakout_high_60"),
                "bb_width_60_pct_240": value_at(signal_row, "bb_width_60_pct_240"),
                "rel_volume_60": value_at(signal_row, "rel_volume_60"),
                "btc_trend_regime": value_at(signal_row, "btc_trend_regime"),
                "btc_ret_60m": value_at(signal_row, "btc_ret_60m"),
                "ada_trend_regime_fast": value_at(signal_row, "ada_trend_regime_fast"),
                "ada_trend_regime_slow": value_at(signal_row, "ada_trend_regime_slow"),
                "ada_vol_regime": value_at(signal_row, "ada_vol_regime"),
                "trend_alignment_fast": value_at(signal_row, "trend_alignment_fast"),
                "trend_alignment_slow": value_at(signal_row, "trend_alignment_slow"),
                "ema_21_slope_5m": value_at(signal_row, "ema_21_slope_5m"),
                "dist_ema_21": value_at(signal_row, "dist_ema_21"),
                "atr_pct_14": value_at(signal_row, "atr_pct_14"),
                "rsi_14": value_at(signal_row, "rsi_14"),
                "ret_5m": value_at(signal_row, "ret_5m"),
            }
        )
        if not args.allow_overlap:
            next_available_i = exit_i + 1 + int(args.cooldown_bars_after_exit)

    return pd.DataFrame(trades)


def longest_losing_streak(returns: Iterable[float]) -> int:
    longest = 0
    current = 0
    for ret in returns:
        if ret <= 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def summarize_trades(trades: pd.DataFrame, scope: str, key: str) -> Dict[str, object]:
    if trades.empty:
        return {
            "scope": scope,
            "key": key,
            "total_trades": 0,
            "win_rate": 0.0,
            "net_expectancy": 0.0,
            "median_trade_return": 0.0,
            "total_net_pnl": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "longest_losing_streak": 0,
            "average_holding_bars": 0.0,
            "sharpe_like": 0.0,
        }
    returns = trades["net_return"].to_numpy(float)
    gross_profit = float(returns[returns > 0].sum())
    gross_loss = float(-returns[returns < 0].sum())
    return {
        "scope": scope,
        "key": key,
        "total_trades": int(len(trades)),
        "win_rate": float((returns > 0).mean()),
        "net_expectancy": float(returns.mean()),
        "median_trade_return": float(np.median(returns)),
        "total_net_pnl": float(returns.sum()),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
        "longest_losing_streak": longest_losing_streak(returns),
        "average_holding_bars": float(trades["holding_bars"].mean()),
        "sharpe_like": sharpe_like(returns),
    }


def summarize_by(trades: pd.DataFrame, group_cols: List[str], scope: str) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    if trades.empty:
        return pd.DataFrame()
    for keys, group in trades.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: key for col, key in zip(group_cols, keys)}
        row.update(summarize_trades(group, scope, "|".join(str(k) for k in keys)))
        rows.append(row)
    return pd.DataFrame(rows)


def get_scan_periods(config: dict) -> List[PeriodSpec]:
    periods: List[PeriodSpec] = []
    for fold in config.get("folds", []):
        fold_id = fold.get("fold_id")
        for split in ["train", "valid", "test"]:
            periods.append(
                PeriodSpec(
                    period=f"scan_fold_{int(fold_id):02d}_{split}",
                    start=as_utc(fold.get(f"{split}_start")),
                    end=as_utc(fold.get(f"{split}_end")),
                )
            )
    return periods


def build_analysis_periods(config: dict, df: pd.DataFrame) -> List[PeriodSpec]:
    folds = config.get("folds", [])
    periods = [PeriodSpec("full_available_data", None, None)]
    if folds:
        first_test = min(as_utc(f["test_start"]) for f in folds)
        last_test = max(as_utc(f["test_end"]) for f in folds)
        periods.append(PeriodSpec("original_scan_test_span", first_test, last_test))
        periods.append(PeriodSpec("post_scan_holdout", last_test, None))
    else:
        split = df.index.min() + (df.index.max() - df.index.min()) * 0.70
        periods.append(PeriodSpec("last_30pct_holdout", split, None))
    return periods


def filter_mask(df: pd.DataFrame, condition: Callable[[pd.DataFrame], pd.Series | np.ndarray]) -> np.ndarray:
    raw = condition(df)
    if isinstance(raw, pd.Series):
        raw = raw.fillna(False).to_numpy(bool)
    return np.asarray(raw, dtype=bool)


def candidate_filters(df: pd.DataFrame, calibration_signal: np.ndarray) -> List[Dict[str, object]]:
    filters: List[Dict[str, object]] = [
        {"filter_name": "base", "condition": "no extra filter", "mask": np.ones(len(df), dtype=bool)},
        {"filter_name": "btc_neutral_or_up", "condition": "btc_trend_regime>=0", "mask": btc_neutral_or_up(df)},
    ]

    sessions = {
        "asia_00_06": (0, 6),
        "europe_06_13": (6, 13),
        "us_13_21": (13, 21),
        "late_us_21_24": (21, 24),
    }
    for name, (start_hour, end_hour) in sessions.items():
        hours = df["hour"].to_numpy(int)
        if end_hour == 24:
            mask = hours >= start_hour
        else:
            mask = (hours >= start_hour) & (hours < end_hour)
        filters.append({"filter_name": f"session_{name}", "condition": f"{start_hour}<=hour<{end_hour}", "mask": mask})
        filters.append({"filter_name": f"exclude_{name}", "condition": f"not({start_hour}<=hour<{end_hour})", "mask": ~mask})

    simple_conditions: List[tuple[str, str, Callable[[pd.DataFrame], pd.Series | np.ndarray]]] = [
        ("ada_trend_slow_ge_0", "ada_trend_regime_slow>=0", lambda x: x.get("ada_trend_regime_slow", 0) >= 0),
        ("ada_trend_slow_ge_1", "ada_trend_regime_slow>=1", lambda x: x.get("ada_trend_regime_slow", -999) >= 1),
        ("ada_trend_fast_ge_0", "ada_trend_regime_fast>=0", lambda x: x.get("ada_trend_regime_fast", 0) >= 0),
        ("trend_alignment_slow_ge_2", "trend_alignment_slow>=2", lambda x: x.get("trend_alignment_slow", -999) >= 2),
        ("trend_alignment_fast_ge_2", "trend_alignment_fast>=2", lambda x: x.get("trend_alignment_fast", -999) >= 2),
        ("ema21_slope_gt_0", "ema_21_slope_5m>0", lambda x: x.get("ema_21_slope_5m", -999) > 0),
        ("above_ema21", "dist_ema_21>0", lambda x: x.get("dist_ema_21", -999) > 0),
        ("rsi_14_ge_50", "rsi_14>=50", lambda x: x.get("rsi_14", -999) >= 50),
        ("rsi_14_lt_70", "rsi_14<70", lambda x: x.get("rsi_14", 999) < 70),
        ("bb_pct_le_020", "bb_width_60_pct_240<=0.20", lambda x: x["bb_width_60_pct_240"] <= 0.20),
        ("rel_volume_ge_200", "rel_volume_60>=2.0", lambda x: x["rel_volume_60"] >= 2.0),
        ("rel_volume_ge_250", "rel_volume_60>=2.5", lambda x: x["rel_volume_60"] >= 2.5),
        ("btc_ret_60m_ge_0", "btc_ret_60m>=0", lambda x: x.get("btc_ret_60m", 0) >= 0),
    ]
    for name, condition, fn in simple_conditions:
        filters.append({"filter_name": name, "condition": condition, "mask": filter_mask(df, fn)})

    if "ada_vol_regime" in df.columns:
        for value in [-1, 0, 1]:
            filters.append(
                {
                    "filter_name": f"ada_vol_regime_eq_{value}",
                    "condition": f"ada_vol_regime=={value}",
                    "mask": pd.to_numeric(df["ada_vol_regime"], errors="coerce").fillna(999).to_numpy(float) == value,
                }
            )

    for col in ["atr_pct_14", "rsi_14", "rel_volume_60", "bb_width_60_pct_240"]:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df.loc[calibration_signal, col], errors="coerce").dropna()
        if len(vals) < 30:
            continue
        q25, q50, q75 = [float(vals.quantile(q)) for q in [0.25, 0.50, 0.75]]
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        filters.extend(
            [
                {"filter_name": f"{col}_le_train_q25", "condition": f"{col}<={q25:.8f}", "mask": arr <= q25},
                {"filter_name": f"{col}_ge_train_q50", "condition": f"{col}>={q50:.8f}", "mask": arr >= q50},
                {"filter_name": f"{col}_ge_train_q75", "condition": f"{col}>={q75:.8f}", "mask": arr >= q75},
            ]
        )

    deduped: List[Dict[str, object]] = []
    seen = set()
    for item in filters:
        if item["filter_name"] in seen:
            continue
        seen.add(str(item["filter_name"]))
        deduped.append(item)
    return deduped


def score_filter(row: Dict[str, object]) -> float:
    expectancy = float(row.get("train_net_expectancy", 0.0) or 0.0)
    trades = float(row.get("train_trades", 0) or 0)
    pf = float(row.get("train_profit_factor", 0.0) or 0.0)
    if not np.isfinite(pf):
        pf = 2.0
    return float(expectancy * min(pf, 2.0) * min(1.0, trades / 120.0))


def run_filter_sweep(
    df: pd.DataFrame,
    base_signal: np.ndarray,
    spec: VariantSpec,
    args: argparse.Namespace,
    calibration: PeriodSpec,
    holdout: PeriodSpec,
) -> pd.DataFrame:
    calibration_signal = signal_indices_in_period(df, base_signal, calibration)
    calibration_mask = np.zeros(len(df), dtype=bool)
    calibration_mask[calibration_signal] = True
    filters = candidate_filters(df, calibration_mask)
    base_train = simulate_trades(df, base_signal, spec, args, calibration)
    base_holdout = simulate_trades(df, base_signal, spec, args, holdout)
    base_train_n = max(len(base_train), 1)
    base_holdout_n = max(len(base_holdout), 1)
    rows: List[Dict[str, object]] = []

    for item in filters:
        extra = np.asarray(item["mask"], dtype=bool)
        train_trades = simulate_trades(df, base_signal, spec, args, calibration, extra_mask=extra)
        holdout_trades = simulate_trades(df, base_signal, spec, args, holdout, extra_mask=extra)
        train_summary = summarize_trades(train_trades, "filter_train", str(item["filter_name"]))
        holdout_summary = summarize_trades(holdout_trades, "filter_holdout", str(item["filter_name"]))
        row = {
            "filter_name": item["filter_name"],
            "condition": item["condition"],
            "train_trades": train_summary["total_trades"],
            "train_net_expectancy": train_summary["net_expectancy"],
            "train_profit_factor": train_summary["profit_factor"],
            "train_max_drawdown": train_summary["max_drawdown"],
            "train_win_rate": train_summary["win_rate"],
            "train_keep_rate": float(train_summary["total_trades"] / base_train_n),
            "holdout_trades": holdout_summary["total_trades"],
            "holdout_net_expectancy": holdout_summary["net_expectancy"],
            "holdout_profit_factor": holdout_summary["profit_factor"],
            "holdout_max_drawdown": holdout_summary["max_drawdown"],
            "holdout_win_rate": holdout_summary["win_rate"],
            "holdout_keep_rate": float(holdout_summary["total_trades"] / base_holdout_n),
        }
        row["train_score"] = score_filter(row)
        row["passes_train_trade_floor"] = int(row["train_trades"]) >= args.min_filter_train_trades
        row["passes_holdout_trade_floor"] = int(row["holdout_trades"]) >= args.min_filter_holdout_trades
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["passes_train_trade_floor", "train_score", "train_net_expectancy", "train_profit_factor", "train_trades"],
        ascending=[False, False, False, False, False],
    )


def write_markdown_report(
    path: Path,
    df: pd.DataFrame,
    variant_summary: pd.DataFrame,
    period_summary: pd.DataFrame,
    fold_summary: pd.DataFrame,
    filter_summary: pd.DataFrame,
    config: dict,
) -> None:
    ensure_dir(path.parent)

    def markdown_table(frame: pd.DataFrame, cols: List[str], floatfmt: str = ".6f") -> str:
        if frame.empty:
            return "_No rows._"
        view = frame.loc[:, cols].copy()
        formatted = []
        for _, row in view.iterrows():
            out_row = []
            for col in cols:
                value = row[col]
                if isinstance(value, float):
                    out_row.append(format(value, floatfmt))
                else:
                    out_row.append(str(value))
            formatted.append(out_row)
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(row) + " |" for row in formatted]
        return "\n".join([header, sep, *body])

    lines: List[str] = [
        "# ADAUSDC 5m Breakout Edge Validation",
        "",
        f"- Input rows: {len(df):,}",
        f"- Input range: {df.index.min()} to {df.index.max()}",
        f"- Base rule: `{BASE_RULE}`",
        "- Execution: signal candle close, entry on next candle open, intrabar TP/SL, same-candle collision uses SL first, fee/slippage included.",
        "",
        "## Variant Summary",
        "",
    ]
    if not variant_summary.empty:
        cols = ["variant", "total_trades", "win_rate", "net_expectancy", "profit_factor", "max_drawdown", "total_net_pnl"]
        lines.append(markdown_table(variant_summary, cols))
    lines.extend(["", "## Period Summary", ""])
    if not period_summary.empty:
        cols = ["variant", "period", "total_trades", "win_rate", "net_expectancy", "profit_factor", "max_drawdown", "total_net_pnl"]
        lines.append(markdown_table(period_summary, cols))
    lines.extend(["", "## Original Scan Test Fold Check", ""])
    if not fold_summary.empty:
        test = fold_summary[fold_summary["scan_split"] == "test"].copy()
        cols = ["variant", "scan_fold", "total_trades", "net_expectancy", "profit_factor", "max_drawdown", "total_net_pnl"]
        lines.append(markdown_table(test, cols))
    lines.extend(["", "## Deterministic Filter Sweep", ""])
    if not filter_summary.empty:
        cols = [
            "filter_name",
            "condition",
            "train_trades",
            "train_net_expectancy",
            "train_profit_factor",
            "holdout_trades",
            "holdout_net_expectancy",
            "holdout_profit_factor",
            "holdout_max_drawdown",
        ]
        lines.append(markdown_table(filter_summary.head(15), cols))
        eligible = filter_summary[
            filter_summary["passes_train_trade_floor"].map(bool)
            & filter_summary["passes_holdout_trade_floor"].map(bool)
            & (filter_summary["train_net_expectancy"] > 0)
            & (filter_summary["train_profit_factor"] > 1)
        ].copy()
        if not eligible.empty:
            best_train = eligible.iloc[0]
            if float(best_train["holdout_net_expectancy"]) > 0 and float(best_train["holdout_profit_factor"]) > 1:
                verdict = "It also passes the holdout directionally, so it is worth deeper validation before bot use."
            else:
                verdict = "It fails the holdout directionally, so it should not be promoted to bot logic without a different filter or model gate."
            lines.extend(
                [
                    "",
                    "## Current Read",
                    "",
                    (
                        f"The top train-ranked filter with enough holdout trades is `{best_train['filter_name']}` "
                        f"({best_train['condition']}). Holdout PF={best_train['holdout_profit_factor']:.3f}, "
                        f"expectancy={best_train['holdout_net_expectancy']:.6f}, trades={int(best_train['holdout_trades'])}. "
                        f"{verdict}"
                    ),
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    "## Current Read",
                    "",
                    "No deterministic filter passed the train trade floor with positive train expectancy and profit factor above 1.0. This argues against promoting the raw breakout rule to a bot in its current form.",
                ]
            )
    if config.get("folds"):
        last_test = max(as_utc(f["test_end"]) for f in config["folds"])
        lines.extend(["", f"Post-scan holdout starts at `{last_test}`."])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)

    config = load_scan_config(args.scan_config)
    logging.info("Loading features from %s", args.features)
    df = load_feature_frame(args.features, args.start, args.end)
    logging.info("Rows=%d range=[%s, %s]", len(df), df.index.min(), df.index.max())

    variants = [
        VariantSpec("hold12_btc_any", "bre_0d558fba225b", 0.0100, 0.0045, 12, "any"),
        VariantSpec("hold12_btc_neutral_or_up", "bre_0d558fba225b_btc_filter", 0.0100, 0.0045, 12, "neutral_or_up"),
        VariantSpec("hold18_btc_any", "bre_9042710cad52_no_btc_filter", 0.0100, 0.0045, 18, "any"),
        VariantSpec("hold18_btc_neutral_or_up", "bre_9042710cad52", 0.0100, 0.0045, 18, "neutral_or_up"),
    ]

    signal_by_variant = {
        spec.variant: build_base_signal(df, args.compression_max, args.rel_volume_min, spec.btc_filter)
        for spec in variants
    }

    full_period = PeriodSpec("full_available_data", None, None)
    full_trade_frames = [
        simulate_trades(df, signal_by_variant[spec.variant], spec, args, full_period)
        for spec in variants
    ]
    all_trades = pd.concat(full_trade_frames, ignore_index=True) if full_trade_frames else pd.DataFrame()
    trades_path = args.output_dir / "ada_breakout_event_trades.parquet"
    trades_csv_path = args.output_dir / "ada_breakout_event_trades.csv"
    all_trades.to_parquet(trades_path, index=False)
    all_trades.to_csv(trades_csv_path, index=False)

    variant_summary = summarize_by(all_trades, ["variant"], "variant")
    variant_summary.to_csv(args.output_dir / "variant_summary.csv", index=False)

    analysis_period_rows: List[pd.DataFrame] = []
    for period in build_analysis_periods(config, df):
        for spec in variants:
            trades = simulate_trades(df, signal_by_variant[spec.variant], spec, args, period)
            summary = summarize_trades(trades, "period", period.period)
            summary.update({"variant": spec.variant, "period": period.period})
            analysis_period_rows.append(pd.DataFrame([summary]))
    period_summary = pd.concat(analysis_period_rows, ignore_index=True) if analysis_period_rows else pd.DataFrame()
    period_summary.to_csv(args.output_dir / "period_summary.csv", index=False)

    scan_fold_rows: List[Dict[str, object]] = []
    for period in get_scan_periods(config):
        parts = period.period.split("_")
        fold_id = int(parts[2])
        split = parts[3]
        for spec in variants:
            trades = simulate_trades(df, signal_by_variant[spec.variant], spec, args, period)
            summary = summarize_trades(trades, "scan_fold", period.period)
            summary.update({"variant": spec.variant, "scan_fold": fold_id, "scan_split": split})
            scan_fold_rows.append(summary)
    fold_summary = pd.DataFrame(scan_fold_rows)
    fold_summary.to_csv(args.output_dir / "scan_fold_summary.csv", index=False)

    monthly_summary = summarize_by(all_trades, ["variant", "month"], "month")
    monthly_summary.to_csv(args.output_dir / "monthly_summary.csv", index=False)
    exit_reason_summary = summarize_by(all_trades, ["variant", "exit_reason"], "exit_reason")
    exit_reason_summary.to_csv(args.output_dir / "exit_reason_summary.csv", index=False)
    hour_summary = summarize_by(all_trades, ["variant", "hour"], "hour")
    hour_summary.to_csv(args.output_dir / "hour_summary.csv", index=False)

    folds = config.get("folds", [])
    if folds:
        calibration = PeriodSpec("calibration_through_original_scan", None, max(as_utc(f["test_end"]) for f in folds))
        holdout = PeriodSpec("post_scan_holdout", calibration.end, None)
    else:
        split = df.index.min() + (df.index.max() - df.index.min()) * 0.70
        calibration = PeriodSpec("calibration_first_70pct", None, split)
        holdout = PeriodSpec("holdout_last_30pct", split, None)

    primary = variants[0]
    filter_summary = run_filter_sweep(df, signal_by_variant[primary.variant], primary, args, calibration, holdout)
    filter_summary.to_csv(args.output_dir / "deterministic_filter_sweep.csv", index=False)

    report_path = args.output_dir / "EDGE_VALIDATION_REPORT.md"
    write_markdown_report(report_path, df, variant_summary, period_summary, fold_summary, filter_summary, config)

    run_config = {
        "features": str(args.features),
        "scan_config": str(args.scan_config),
        "output_dir": str(args.output_dir),
        "fee_roundtrip": args.fee_roundtrip,
        "slippage": args.slippage,
        "spread_proxy": args.spread_proxy,
        "entry_delay": args.entry_delay,
        "cooldown_bars_after_exit": args.cooldown_bars_after_exit,
        "allow_overlap": args.allow_overlap,
        "same_candle_rule": args.same_candle_rule,
        "base_rule": BASE_RULE,
        "variants": [spec.__dict__ for spec in variants],
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    logging.info("Saved trades to %s", trades_path)
    logging.info("Saved report to %s", report_path)
    if not period_summary.empty:
        logging.info(
            "\nPeriod summary:\n%s",
            period_summary[["variant", "period", "total_trades", "net_expectancy", "profit_factor", "max_drawdown"]].to_string(index=False),
        )
    if not filter_summary.empty:
        logging.info(
            "\nTop train-ranked filters:\n%s",
            filter_summary[
                [
                    "filter_name",
                    "train_trades",
                    "train_net_expectancy",
                    "train_profit_factor",
                    "holdout_trades",
                    "holdout_net_expectancy",
                    "holdout_profit_factor",
                ]
            ]
            .head(10)
            .to_string(index=False),
        )


if __name__ == "__main__":
    main()
