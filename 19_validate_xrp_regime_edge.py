#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
19_validate_xrp_regime_edge.py

Event-level validation for the XRPUSDC 5m regime_filter candidates found by
the strategy-family scanner.

The scanner ranks many rules cheaply. This script replays the selected XRP
rule trade by trade, checks the original walk-forward test folds, adds the
post-scan holdout, and tests deterministic/ML gates only on the rule's own
signals.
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
    load_numbered_module,
    max_drawdown_from_returns,
    normalize_datetime_index,
    profit_factor,
    setup_logging,
    sharpe_like,
)


BASE_RULE = "range_reversion & ret_5m +/- 0.0075 & asset_vol_regime=1"
EXPANDED_RULE = "asset_vol_regime==1 & asset_trend_regime_slow==0 & ret_5m<=-0.0075 & bb_zscore_20<-1.0"
BASE_PARAMS = {
    "ret_abs": 0.0075,
    "ret_col": "ret_5m",
    "setup": "range_reversion",
    "trend_regime_fast_col": "asset_trend_regime_fast",
    "trend_regime_slow_col": "asset_trend_regime_slow",
    "vol_regime": 1,
    "vol_regime_col": "asset_vol_regime",
}


@dataclass(frozen=True)
class VariantSpec:
    variant: str
    hypothesis_id: str
    tp: float
    sl: float
    max_hold_bars: int


@dataclass(frozen=True)
class PeriodSpec:
    period: str
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate XRPUSDC 5m regime_filter candidates event by event.")
    parser.add_argument("--features", type=Path, default=Path("data/labels/xrpusdc_5m_labeled.parquet"))
    parser.add_argument(
        "--scan-config",
        type=Path,
        default=Path("reports/strategy_family_scan_net_cross_temporal_top20_xrpusdc_5m/strategy_family_scan_config.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/xrp_regime_edge_validation"))
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--fee-roundtrip", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--cooldown-bars-after-exit", type=int, default=1)
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument("--same-candle-rule", type=str, default="sl_first", choices=["sl_first", "tp_first"])
    parser.add_argument("--min-filter-train-trades", type=int, default=80)
    parser.add_argument("--min-filter-holdout-trades", type=int, default=50)
    parser.add_argument("--skip-ml-gate", action="store_true")
    parser.add_argument("--ml-valid-days", type=int, default=60)
    parser.add_argument("--ml-min-valid-trades", type=int, default=20)
    parser.add_argument("--ml-min-holdout-trades", type=int, default=30)
    return parser.parse_args()


def as_utc(value: object | None) -> Optional[pd.Timestamp]:
    if value is None or value == "":
        return None
    ts = pd.Timestamp(value)
    return ts.tz_convert("UTC") if ts.tzinfo else pd.Timestamp(value, tz="UTC")


def load_scan_config(path: Path) -> dict:
    if not path.exists():
        logging.warning("Scan config not found: %s", path)
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_feature_frame(path: Path, start: str | None, end: str | None, scanner) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df = normalize_datetime_index(df)
    df = scanner.add_scanner_features(df, vwap_windows=[20, 60])
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].copy()
    if start:
        df = df.loc[df.index >= as_utc(start)]
    if end:
        df = df.loc[df.index <= as_utc(end)]
    required = [
        "open",
        "high",
        "low",
        "close",
        "ret_5m",
        "asset_vol_regime",
        "asset_trend_regime_slow",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    for col in df.columns:
        if col in {"open_time", "timestamp"} or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if pd.api.types.is_object_dtype(df[col]):
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > 0:
                df[col] = converted
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["hour"] = df.index.hour
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.to_period("M").astype(str)
    return df.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"]).copy()


def make_scanner_hypothesis(scanner, spec: VariantSpec):
    return scanner.Hypothesis(
        hypothesis_id=spec.hypothesis_id,
        family="regime_filter",
        side="long",
        tp=float(spec.tp),
        sl=float(spec.sl),
        max_hold_bars=int(spec.max_hold_bars),
        params=dict(BASE_PARAMS),
        rule=BASE_RULE,
    )


def build_base_signal(df: pd.DataFrame, scanner, spec: VariantSpec) -> np.ndarray:
    hyp = make_scanner_hypothesis(scanner, spec)
    return np.asarray(scanner.build_signal_mask(df, hyp), dtype=bool)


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


def context_columns(df: pd.DataFrame) -> List[str]:
    candidates = [
        "ret_3m",
        "ret_5m",
        "ret_10m",
        "bb_zscore_20",
        "bb_zscore_60",
        "bb_position_20",
        "bb_position_60",
        "rsi_7",
        "rsi_14",
        "rsi_21",
        "atr_pct_14",
        "rel_volume_30",
        "rel_volume_60",
        "volume_zscore_30",
        "volume_zscore_60",
        "asset_vol_regime",
        "asset_trend_regime_fast",
        "asset_trend_regime_slow",
        "asset_compression_regime",
        "trend_alignment_fast",
        "trend_alignment_slow",
        "ema_21_slope_5m",
        "ema_50_slope_5m",
        "dist_ema_21",
        "dist_ema_50",
        "dist_vwap_20",
        "dist_vwap_60",
        "vwap_atr_z_20",
        "vwap_atr_z_60",
        "btc_trend_regime",
        "btc_ret_5m",
        "btc_ret_15m",
        "btc_ret_30m",
        "btc_ret_60m",
        "asset_minus_btc_ret_5m",
        "asset_minus_btc_ret_15m",
        "asset_minus_btc_ret_30m",
        "asset_minus_btc_ret_60m",
    ]
    return [c for c in candidates if c in df.columns]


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
    extra_cols = context_columns(df)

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
        row: Dict[str, object] = {
            "variant": spec.variant,
            "hypothesis_id": spec.hypothesis_id,
            "period": period.period,
            "rule": BASE_RULE,
            "expanded_rule": EXPANDED_RULE,
            "tp": spec.tp,
            "sl": spec.sl,
            "max_hold_bars": spec.max_hold_bars,
            "signal_index": int(signal_i),
            "entry_index": int(entry_i),
            "exit_index": int(exit_i),
            "signal_timestamp": df.index[signal_i],
            "entry_timestamp": df.index[entry_i],
            "exit_timestamp": df.index[exit_i],
            "entry_price": float(entry_price),
            "exit_price": float(exit_price),
            "net_return": float(net_return),
            "exit_reason": exit_reason,
            "tp_before_sl": bool(str(exit_reason).startswith("tp")),
            "holding_bars": int(exit_i - entry_i + 1),
            "hour": int(signal_row["hour"]),
            "dayofweek": int(signal_row["dayofweek"]),
            "month": str(signal_row["month"]),
            "signal_close": float(signal_row["close"]),
        }
        for col in extra_cols:
            row[col] = value_at(signal_row, col)
        trades.append(row)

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
            "tp_rate": 0.0,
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
        "tp_rate": float(trades["tp_before_sl"].astype(bool).mean()) if "tp_before_sl" in trades.columns else 0.0,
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
        periods.append(PeriodSpec("pre_scan_test_span", None, first_test))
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


def add_condition(
    filters: List[Dict[str, object]],
    df: pd.DataFrame,
    name: str,
    condition: str,
    fn: Callable[[pd.DataFrame], pd.Series | np.ndarray],
) -> None:
    try:
        filters.append({"filter_name": name, "condition": condition, "mask": filter_mask(df, fn)})
    except Exception as exc:
        logging.debug("Skipping filter %s: %s", name, exc)


def candidate_filters(df: pd.DataFrame, calibration_signal: np.ndarray) -> List[Dict[str, object]]:
    filters: List[Dict[str, object]] = [
        {"filter_name": "base", "condition": "no extra filter", "mask": np.ones(len(df), dtype=bool)},
    ]

    sessions = {
        "asia_00_06": (0, 6),
        "europe_06_13": (6, 13),
        "us_13_21": (13, 21),
        "late_us_21_24": (21, 24),
    }
    hours = df["hour"].to_numpy(int)
    for name, (start_hour, end_hour) in sessions.items():
        if end_hour == 24:
            mask = hours >= start_hour
        else:
            mask = (hours >= start_hour) & (hours < end_hour)
        filters.append({"filter_name": f"session_{name}", "condition": f"{start_hour}<=hour<{end_hour}", "mask": mask})
        filters.append({"filter_name": f"exclude_{name}", "condition": f"not({start_hour}<=hour<{end_hour})", "mask": ~mask})

    fixed_conditions: List[tuple[str, str, Callable[[pd.DataFrame], pd.Series | np.ndarray]]] = [
        ("btc_trend_ge_0", "btc_trend_regime>=0", lambda x: x.get("btc_trend_regime", 0) >= 0),
        ("btc_trend_eq_1", "btc_trend_regime==1", lambda x: x.get("btc_trend_regime", 999) == 1),
        ("btc_ret_5m_ge_0", "btc_ret_5m>=0", lambda x: x.get("btc_ret_5m", 0) >= 0),
        ("btc_ret_15m_ge_0", "btc_ret_15m>=0", lambda x: x.get("btc_ret_15m", 0) >= 0),
        ("btc_ret_30m_ge_0", "btc_ret_30m>=0", lambda x: x.get("btc_ret_30m", 0) >= 0),
        ("btc_ret_60m_ge_0", "btc_ret_60m>=0", lambda x: x.get("btc_ret_60m", 0) >= 0),
        ("btc_ret_15m_lt_0", "btc_ret_15m<0", lambda x: x.get("btc_ret_15m", 0) < 0),
        ("asset_trend_fast_ge_0", "asset_trend_regime_fast>=0", lambda x: x.get("asset_trend_regime_fast", -999) >= 0),
        ("asset_trend_fast_lt_0", "asset_trend_regime_fast<0", lambda x: x.get("asset_trend_regime_fast", 999) < 0),
        ("trend_alignment_fast_ge_1", "trend_alignment_fast>=1", lambda x: x.get("trend_alignment_fast", -999) >= 1),
        ("trend_alignment_fast_le_0", "trend_alignment_fast<=0", lambda x: x.get("trend_alignment_fast", 999) <= 0),
        ("rsi_14_lt_35", "rsi_14<35", lambda x: x.get("rsi_14", 999) < 35),
        ("rsi_14_lt_45", "rsi_14<45", lambda x: x.get("rsi_14", 999) < 45),
        ("rsi_14_ge_35", "rsi_14>=35", lambda x: x.get("rsi_14", -999) >= 35),
        ("bb_z20_le_m1_5", "bb_zscore_20<=-1.5", lambda x: x.get("bb_zscore_20", 999) <= -1.5),
        ("bb_z20_le_m2_0", "bb_zscore_20<=-2.0", lambda x: x.get("bb_zscore_20", 999) <= -2.0),
        ("rel_volume_60_ge_1_5", "rel_volume_60>=1.5", lambda x: x.get("rel_volume_60", -999) >= 1.5),
        ("rel_volume_60_ge_2_0", "rel_volume_60>=2.0", lambda x: x.get("rel_volume_60", -999) >= 2.0),
        ("ret_5m_le_m1pct", "ret_5m<=-0.0100", lambda x: x.get("ret_5m", 999) <= -0.0100),
        ("ret_5m_gt_m1pct", "ret_5m>-0.0100", lambda x: x.get("ret_5m", -999) > -0.0100),
        ("dist_ema21_lt_0", "dist_ema_21<0", lambda x: x.get("dist_ema_21", 999) < 0),
        ("vwap20_below", "dist_vwap_20<0", lambda x: x.get("dist_vwap_20", 999) < 0),
        ("vwap_atr_z20_le_m1_5", "vwap_atr_z_20<=-1.5", lambda x: x.get("vwap_atr_z_20", 999) <= -1.5),
    ]
    for name, condition, fn in fixed_conditions:
        add_condition(filters, df, name, condition, fn)

    for dow in range(7):
        add_condition(filters, df, f"dayofweek_eq_{dow}", f"dayofweek=={dow}", lambda x, d=dow: x["dayofweek"] == d)
        add_condition(filters, df, f"exclude_dayofweek_{dow}", f"dayofweek!={dow}", lambda x, d=dow: x["dayofweek"] != d)

    for col in [
        "atr_pct_14",
        "rsi_14",
        "rel_volume_60",
        "ret_5m",
        "bb_zscore_20",
        "dist_ema_21",
        "dist_vwap_20",
        "vwap_atr_z_20",
        "btc_ret_15m",
        "btc_ret_60m",
    ]:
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
                {"filter_name": f"{col}_le_train_q50", "condition": f"{col}<={q50:.8f}", "mask": arr <= q50},
                {"filter_name": f"{col}_ge_train_q50", "condition": f"{col}>={q50:.8f}", "mask": arr >= q50},
                {"filter_name": f"{col}_ge_train_q75", "condition": f"{col}>={q75:.8f}", "mask": arr >= q75},
            ]
        )

    deduped: List[Dict[str, object]] = []
    seen = set()
    for item in filters:
        name = str(item["filter_name"])
        if name in seen:
            continue
        seen.add(name)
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
        row["train_positive"] = bool(float(row["train_net_expectancy"]) > 0 and float(row["train_profit_factor"]) > 1)
        row["holdout_positive"] = bool(float(row["holdout_net_expectancy"]) > 0 and float(row["holdout_profit_factor"]) > 1)
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        [
            "passes_train_trade_floor",
            "train_positive",
            "train_score",
            "train_net_expectancy",
            "train_profit_factor",
            "train_trades",
        ],
        ascending=[False, False, False, False, False, False],
    )


def metrics_from_returns(returns: np.ndarray) -> Dict[str, object]:
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    if len(returns) == 0:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "net_expectancy": 0.0,
            "total_net_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
        }
    return {
        "trades": int(len(returns)),
        "win_rate": float((returns > 0).mean()),
        "net_expectancy": float(returns.mean()),
        "total_net_pnl": float(returns.sum()),
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
    }


def run_ml_gate(
    df: pd.DataFrame,
    trades: pd.DataFrame,
    args: argparse.Namespace,
    calibration_end: Optional[pd.Timestamp],
) -> pd.DataFrame:
    if trades.empty or calibration_end is None:
        return pd.DataFrame()
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as exc:
        logging.warning("Skipping ML gate because sklearn import failed: %s", exc)
        return pd.DataFrame()

    feature_cols = context_columns(df) + ["hour", "dayofweek"]
    feature_cols = [c for c in feature_cols if c in df.columns]
    data = trades.sort_values("signal_timestamp").reset_index(drop=True).copy()
    signal_indices = data["signal_index"].astype(int).to_numpy()
    x_all = df.iloc[signal_indices][feature_cols].reset_index(drop=True)
    y_all = data["tp_before_sl"].astype(bool).astype(int).to_numpy()
    returns = data["net_return"].to_numpy(float)
    timestamps = pd.to_datetime(data["signal_timestamp"], utc=True)

    valid_start = calibration_end - pd.Timedelta(days=int(args.ml_valid_days))
    train_mask = timestamps < valid_start
    valid_mask = (timestamps >= valid_start) & (timestamps < calibration_end)
    holdout_mask = timestamps >= calibration_end
    if train_mask.sum() < 80 or valid_mask.sum() < args.ml_min_valid_trades or holdout_mask.sum() < args.ml_min_holdout_trades:
        logging.warning(
            "Skipping ML gate: train=%d valid=%d holdout=%d",
            int(train_mask.sum()),
            int(valid_mask.sum()),
            int(holdout_mask.sum()),
        )
        return pd.DataFrame()

    models = {
        "logistic": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=7),
        ),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(max_iter=80, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=0.1, random_state=7),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=200,
                max_depth=4,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                random_state=7,
                n_jobs=1,
            ),
        ),
    }

    rows: List[Dict[str, object]] = []
    for model_name, model in models.items():
        model.fit(x_all.loc[train_mask], y_all[train_mask])
        valid_prob = model.predict_proba(x_all.loc[valid_mask])[:, 1]
        holdout_prob = model.predict_proba(x_all.loc[holdout_mask])[:, 1]
        valid_y = y_all[valid_mask]
        holdout_y = y_all[holdout_mask]
        valid_returns = returns[valid_mask]
        holdout_returns = returns[holdout_mask]

        valid_auc = float(roc_auc_score(valid_y, valid_prob)) if len(np.unique(valid_y)) > 1 else float("nan")
        holdout_auc = float(roc_auc_score(holdout_y, holdout_prob)) if len(np.unique(holdout_y)) > 1 else float("nan")
        best: Optional[tuple[float, float, Dict[str, object]]] = None
        thresholds = np.unique(np.quantile(valid_prob, np.linspace(0.10, 0.90, 17)))
        for threshold in thresholds:
            keep = valid_prob >= threshold
            if int(keep.sum()) < args.ml_min_valid_trades:
                continue
            valid_metrics = metrics_from_returns(valid_returns[keep])
            pf = float(valid_metrics["profit_factor"])
            if not np.isfinite(pf):
                pf = 2.0
            score = float(valid_metrics["net_expectancy"]) * min(pf, 2.0) * min(1.0, int(valid_metrics["trades"]) / 50.0)
            candidate = (score, float(threshold), valid_metrics)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is None:
            continue

        threshold = best[1]
        valid_metrics = best[2]
        holdout_keep = holdout_prob >= threshold
        holdout_metrics = metrics_from_returns(holdout_returns[holdout_keep])
        row = {
            "model": model_name,
            "target": "tp_before_sl",
            "feature_count": len(feature_cols),
            "train_trades": int(train_mask.sum()),
            "valid_trades": int(valid_mask.sum()),
            "holdout_trades": int(holdout_mask.sum()),
            "valid_auc": valid_auc,
            "holdout_auc": holdout_auc,
            "threshold": threshold,
            "selected_valid_trades": valid_metrics["trades"],
            "selected_valid_net_expectancy": valid_metrics["net_expectancy"],
            "selected_valid_profit_factor": valid_metrics["profit_factor"],
            "selected_valid_total_net_pnl": valid_metrics["total_net_pnl"],
            "selected_holdout_trades": holdout_metrics["trades"],
            "selected_holdout_net_expectancy": holdout_metrics["net_expectancy"],
            "selected_holdout_profit_factor": holdout_metrics["profit_factor"],
            "selected_holdout_total_net_pnl": holdout_metrics["total_net_pnl"],
            "selected_holdout_max_drawdown": holdout_metrics["max_drawdown"],
        }
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["selected_valid_net_expectancy", "selected_valid_profit_factor", "selected_holdout_net_expectancy"],
        ascending=[False, False, False],
    )


def write_markdown_report(
    path: Path,
    df: pd.DataFrame,
    variant_summary: pd.DataFrame,
    period_summary: pd.DataFrame,
    fold_summary: pd.DataFrame,
    filter_summary: pd.DataFrame,
    ml_summary: pd.DataFrame,
    config: dict,
) -> None:
    ensure_dir(path.parent)

    def markdown_table(frame: pd.DataFrame, cols: List[str], floatfmt: str = ".6f") -> str:
        if frame.empty:
            return "_No rows._"
        view = frame.loc[:, [c for c in cols if c in frame.columns]].copy()
        formatted = []
        for _, row in view.iterrows():
            out_row = []
            for col in view.columns:
                value = row[col]
                if isinstance(value, float):
                    out_row.append(format(value, floatfmt))
                else:
                    out_row.append(str(value))
            formatted.append(out_row)
        header = "| " + " | ".join(view.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(view.columns)) + " |"
        body = ["| " + " | ".join(row) + " |" for row in formatted]
        return "\n".join([header, sep, *body])

    lines: List[str] = [
        "# XRPUSDC 5m Regime Edge Validation",
        "",
        f"- Input rows: {len(df):,}",
        f"- Input range: {df.index.min()} to {df.index.max()}",
        f"- Scanner rule: `{BASE_RULE}`",
        f"- Expanded long signal: `{EXPANDED_RULE}`",
        "- Execution: signal candle close, entry on next candle open, intrabar TP/SL, same-candle collision uses SL first, fee/slippage included.",
        "",
        "## Variant Summary",
        "",
        markdown_table(
            variant_summary,
            ["variant", "total_trades", "win_rate", "tp_rate", "net_expectancy", "profit_factor", "max_drawdown", "total_net_pnl"],
        ),
        "",
        "## Period Summary",
        "",
        markdown_table(
            period_summary,
            ["variant", "period", "total_trades", "win_rate", "net_expectancy", "profit_factor", "max_drawdown", "total_net_pnl"],
        ),
        "",
        "## Original Scan Test Fold Replay",
        "",
    ]
    if not fold_summary.empty:
        test = fold_summary[fold_summary["scan_split"] == "test"].copy()
        lines.append(
            markdown_table(
                test,
                ["variant", "scan_fold", "total_trades", "net_expectancy", "profit_factor", "max_drawdown", "total_net_pnl"],
            )
        )
    else:
        lines.append("_No scan folds found._")

    lines.extend(["", "## Deterministic Filter Sweep", ""])
    if not filter_summary.empty:
        lines.append(
            markdown_table(
                filter_summary.head(15),
                [
                    "filter_name",
                    "condition",
                    "train_trades",
                    "train_net_expectancy",
                    "train_profit_factor",
                    "holdout_trades",
                    "holdout_net_expectancy",
                    "holdout_profit_factor",
                    "holdout_max_drawdown",
                ],
            )
        )
        eligible = filter_summary[
            filter_summary["passes_train_trade_floor"].map(bool)
            & filter_summary["passes_holdout_trade_floor"].map(bool)
            & filter_summary["train_positive"].map(bool)
        ].copy()
        lines.extend(["", "## Deterministic Read", ""])
        if eligible.empty:
            lines.append("No deterministic filter passed the train trade floor with positive train expectancy and profit factor above 1.0.")
        else:
            best_train = eligible.iloc[0]
            if bool(best_train["holdout_positive"]):
                verdict = "It also passes the post-scan holdout directionally, so it is worth deeper validation."
            else:
                verdict = "It fails the post-scan holdout directionally, so it should not be promoted as bot logic."
            lines.append(
                f"Top train-ranked eligible filter: `{best_train['filter_name']}` ({best_train['condition']}). "
                f"Holdout PF={best_train['holdout_profit_factor']:.3f}, "
                f"expectancy={best_train['holdout_net_expectancy']:.6f}, trades={int(best_train['holdout_trades'])}. {verdict}"
            )
    else:
        lines.append("_No filter sweep rows._")

    lines.extend(["", "## ML Gate", ""])
    if not ml_summary.empty:
        lines.append(
            markdown_table(
                ml_summary,
                [
                    "model",
                    "valid_auc",
                    "holdout_auc",
                    "selected_valid_trades",
                    "selected_valid_net_expectancy",
                    "selected_valid_profit_factor",
                    "selected_holdout_trades",
                    "selected_holdout_net_expectancy",
                    "selected_holdout_profit_factor",
                    "selected_holdout_max_drawdown",
                ],
            )
        )
        best_ml = ml_summary.iloc[0]
        if float(best_ml["selected_holdout_net_expectancy"]) > 0 and float(best_ml["selected_holdout_profit_factor"]) > 1:
            ml_read = "The best validation-selected ML gate also survives holdout directionally."
        else:
            ml_read = "The validation-selected ML gates do not survive the post-scan holdout."
        lines.extend(["", "## ML Read", "", ml_read])
    else:
        lines.append("_ML gate skipped or produced no valid rows._")

    if config.get("folds"):
        last_test = max(as_utc(f["test_end"]) for f in config["folds"])
        lines.extend(["", f"Post-scan holdout starts at `{last_test}`."])

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    scanner = load_numbered_module(Path("16_scan_strategy_families.py"), "strategy_family_scanner")

    config = load_scan_config(args.scan_config)
    logging.info("Loading features from %s", args.features)
    df = load_feature_frame(args.features, args.start, args.end, scanner)
    logging.info("Rows=%d range=[%s, %s]", len(df), df.index.min(), df.index.max())

    variants = [
        VariantSpec("tp080_sl040_hold6", "reg_d7a953f772b3", 0.0080, 0.0040, 6),
        VariantSpec("tp080_sl025_hold6", "reg_60ceecf07dc0", 0.0080, 0.0025, 6),
        VariantSpec("tp080_sl040_hold12", "reg_4813aa2c0f7a", 0.0080, 0.0040, 12),
    ]
    signal_mask = build_base_signal(df, scanner, variants[0])
    logging.info("Base signal rows=%d", int(signal_mask.sum()))

    full_period = PeriodSpec("full_available_data", None, None)
    full_trade_frames = [simulate_trades(df, signal_mask, spec, args, full_period) for spec in variants]
    all_trades = pd.concat(full_trade_frames, ignore_index=True) if full_trade_frames else pd.DataFrame()
    trades_path = args.output_dir / "xrp_regime_event_trades.parquet"
    trades_csv_path = args.output_dir / "xrp_regime_event_trades.csv"
    all_trades.to_parquet(trades_path, index=False)
    all_trades.to_csv(trades_csv_path, index=False)

    variant_summary = summarize_by(all_trades, ["variant"], "variant")
    variant_summary.to_csv(args.output_dir / "variant_summary.csv", index=False)

    analysis_period_rows: List[pd.DataFrame] = []
    for period in build_analysis_periods(config, df):
        for spec in variants:
            trades = simulate_trades(df, signal_mask, spec, args, period)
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
            trades = simulate_trades(df, signal_mask, spec, args, period)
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
    if {"variant", "btc_trend_regime"}.issubset(all_trades.columns):
        regime_summary = summarize_by(all_trades, ["variant", "btc_trend_regime"], "btc_trend_regime")
        regime_summary.to_csv(args.output_dir / "btc_regime_summary.csv", index=False)

    folds = config.get("folds", [])
    if folds:
        calibration_end = max(as_utc(f["test_end"]) for f in folds)
        calibration = PeriodSpec("calibration_through_original_scan", None, calibration_end)
        holdout = PeriodSpec("post_scan_holdout", calibration_end, None)
    else:
        split = df.index.min() + (df.index.max() - df.index.min()) * 0.70
        calibration_end = split
        calibration = PeriodSpec("calibration_first_70pct", None, split)
        holdout = PeriodSpec("holdout_last_30pct", split, None)

    primary = variants[0]
    filter_summary = run_filter_sweep(df, signal_mask, primary, args, calibration, holdout)
    filter_summary.to_csv(args.output_dir / "deterministic_filter_sweep.csv", index=False)

    if args.skip_ml_gate:
        ml_summary = pd.DataFrame()
    else:
        primary_trades = all_trades[all_trades["variant"] == primary.variant].copy()
        ml_summary = run_ml_gate(df, primary_trades, args, calibration_end)
    ml_summary.to_csv(args.output_dir / "ml_gate_summary.csv", index=False)

    report_path = args.output_dir / "EDGE_VALIDATION_REPORT.md"
    write_markdown_report(report_path, df, variant_summary, period_summary, fold_summary, filter_summary, ml_summary, config)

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
        "expanded_rule": EXPANDED_RULE,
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
    if not ml_summary.empty:
        logging.info(
            "\nML gate summary:\n%s",
            ml_summary[
                [
                    "model",
                    "valid_auc",
                    "holdout_auc",
                    "selected_valid_trades",
                    "selected_valid_net_expectancy",
                    "selected_holdout_trades",
                    "selected_holdout_net_expectancy",
                    "selected_holdout_profit_factor",
                ]
            ].to_string(index=False),
        )


if __name__ == "__main__":
    main()
