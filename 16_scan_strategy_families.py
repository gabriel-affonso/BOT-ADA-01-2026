#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
16_scan_strategy_families.py

Cheap vectorized scanner for raw edge families before ML.

The goal is not to find "the best parameter" directly.  It is to ask whether a
family of simple rules has positive, stable out-of-sample behavior across
walk-forward folds.  The script therefore writes both a full hypothesis scan
and a nested family selection view:

1. train split chooses parameterized rules
2. validation split chooses the candidate within each family
3. test split is recorded untouched

Example smoke run:
    /Users/gabriel.affonso/Documents/BOT/venv/bin/python 16_scan_strategy_families.py --max-folds 2 --max-hypotheses 200

Full default run:
    /Users/gabriel.affonso/Documents/BOT/venv/bin/python 16_scan_strategy_families.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    interval_to_minutes,
    max_drawdown_from_returns,
    parse_csv,
    profit_factor,
    setup_logging,
    sharpe_like,
)


MIN_ROWS_BY_TIMEFRAME = {
    "1m": {"train": 100_000, "valid": 10_000, "test": 10_000},
    "3m": {"train": 40_000, "valid": 7_500, "test": 7_500},
    "5m": {"train": 30_000, "valid": 5_000, "test": 5_000},
    "15m": {"train": 10_000, "valid": 1_500, "test": 1_500},
}


DEFAULT_FAMILIES = [
    "mean_reversion",
    "breakout_volatility",
    "trend_following",
    "cross_asset_relative",
    "regime_filter",
    "time_session_filter",
]


@dataclass(frozen=True)
class Hypothesis:
    hypothesis_id: str
    family: str
    side: str
    tp: float
    sl: float
    max_hold_bars: int
    params: Dict[str, object]
    rule: str


@dataclass(frozen=True)
class FoldWindow:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    valid_start: pd.Timestamp
    valid_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def stable_id(family: str, side: str, tp: float, sl: float, max_hold_bars: int, params: Dict[str, object]) -> str:
    payload = json.dumps(
        {
            "family": family,
            "side": side,
            "tp": round(float(tp), 8),
            "sl": round(float(sl), 8),
            "max_hold_bars": int(max_hold_bars),
            "params": params,
        },
        sort_keys=True,
        default=str,
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return f"{family[:3]}_{digest}"


def make_hypothesis(
    family: str,
    side: str,
    tp: float,
    sl: float,
    max_hold_bars: int,
    params: Dict[str, object],
    rule: str,
) -> Hypothesis:
    return Hypothesis(
        hypothesis_id=stable_id(family, side, tp, sl, max_hold_bars, params),
        family=family,
        side=side,
        tp=float(tp),
        sl=float(sl),
        max_hold_bars=int(max_hold_bars),
        params=params,
        rule=rule,
    )


def load_feature_frame(path: Path, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "open_time" in df.columns:
            df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
            df = df.set_index("open_time")
        elif "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        else:
            raise ValueError("Feature frame must have DatetimeIndex, open_time, or timestamp.")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].copy()
    if start:
        df = df.loc[df.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        df = df.loc[df.index <= pd.Timestamp(end, tz="UTC")]
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required OHLC columns: {missing}")
    for col in required + [c for c in ["volume", "btc_close"] if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.replace([np.inf, -np.inf], np.nan)


def add_scanner_features(df: pd.DataFrame, vwap_windows: Iterable[int]) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out.index.hour
    out["dayofweek"] = out.index.dayofweek
    out["minute"] = out.index.minute
    volume = out["volume"] if "volume" in out.columns else pd.Series(1.0, index=out.index)
    typical = (out["high"] + out["low"] + out["close"]) / 3.0

    for w in sorted(set(int(x) for x in vwap_windows)):
        pv = (typical * volume).rolling(w, min_periods=w).sum()
        vv = volume.rolling(w, min_periods=w).sum()
        out[f"vwap_{w}"] = pv / (vv + 1e-12)
        out[f"dist_vwap_{w}"] = out["close"] / out[f"vwap_{w}"] - 1.0
        if "atr_14" in out.columns:
            out[f"vwap_atr_z_{w}"] = (out["close"] - out[f"vwap_{w}"]) / (out["atr_14"] + 1e-12)

    if "bb_width_20" in out.columns:
        out["bb_width_20_pct_240"] = out["bb_width_20"].rolling(240, min_periods=120).rank(pct=True)
    if "bb_width_60" in out.columns:
        out["bb_width_60_pct_240"] = out["bb_width_60"].rolling(240, min_periods=120).rank(pct=True)
    return out.replace([np.inf, -np.inf], np.nan)


def generate_walkforward_folds(
    df: pd.DataFrame,
    args: argparse.Namespace,
) -> List[FoldWindow]:
    mins = MIN_ROWS_BY_TIMEFRAME.get(
        args.timeframe,
        {"train": args.min_train_rows or 1, "valid": args.min_valid_rows or 1, "test": args.min_test_rows or 1},
    )
    min_train_rows = int(args.min_train_rows or mins["train"])
    min_valid_rows = int(args.min_valid_rows or mins["valid"])
    min_test_rows = int(args.min_test_rows or mins["test"])

    start = df.index.min().floor("min")
    end = df.index.max().ceil("min")

    def build_folds(
        train_days: int,
        valid_days: int,
        test_days: int,
        step_days: int,
        train_rows_required: int,
        valid_rows_required: int,
        test_rows_required: int,
    ) -> List[FoldWindow]:
        folds: List[FoldWindow] = []
        current = start

        while True:
            train_start = current
            train_end = train_start + pd.Timedelta(days=train_days)
            valid_end = train_end + pd.Timedelta(days=valid_days)
            test_end = valid_end + pd.Timedelta(days=test_days)
            if test_end > end:
                break

            train_mask = (df.index >= train_start) & (df.index < train_end)
            valid_mask = (df.index >= train_end) & (df.index < valid_end)
            test_mask = (df.index >= valid_end) & (df.index < test_end)
            if (
                int(train_mask.sum()) >= train_rows_required
                and int(valid_mask.sum()) >= valid_rows_required
                and int(test_mask.sum()) >= test_rows_required
            ):
                folds.append(
                    FoldWindow(
                        fold_id=len(folds) + 1,
                        train_start=train_start,
                        train_end=train_end,
                        valid_start=train_end,
                        valid_end=valid_end,
                        test_start=valid_end,
                        test_end=test_end,
                    )
                )

            if args.max_folds is not None and len(folds) >= args.max_folds:
                break
            current = current + pd.Timedelta(days=step_days)
        return folds

    folds = build_folds(
        args.train_days,
        args.valid_days,
        args.test_days,
        args.step_days,
        min_train_rows,
        min_valid_rows,
        min_test_rows,
    )

    if not folds:
        bars_per_day = max(1, int(round(1440 / interval_to_minutes(args.timeframe))))
        requested_total_days = args.train_days + args.valid_days + args.test_days
        fallback_windows = [(120, 21, 21, 21), (90, 21, 21, 21), (60, 14, 14, 14), (45, 10, 10, 10)]
        for train_days, valid_days, test_days, step_days in fallback_windows:
            if train_days + valid_days + test_days > requested_total_days:
                continue
            train_rows_required = min(min_train_rows, max(2_000, int(train_days * bars_per_day * 0.45)))
            valid_rows_required = min(min_valid_rows, max(500, int(valid_days * bars_per_day * 0.45)))
            test_rows_required = min(min_test_rows, max(500, int(test_days * bars_per_day * 0.45)))
            folds = build_folds(
                train_days,
                valid_days,
                test_days,
                step_days,
                train_rows_required,
                valid_rows_required,
                test_rows_required,
            )
            if folds:
                logging.warning(
                    "Requested fold windows produced no folds; using adaptive windows "
                    "train=%sd valid=%sd test=%sd step=%sd min_rows=(%s,%s,%s).",
                    train_days,
                    valid_days,
                    test_days,
                    step_days,
                    train_rows_required,
                    valid_rows_required,
                    test_rows_required,
                )
                break
        if not folds:
            raise ValueError(
                "No valid folds generated. Try reducing --train-days/--valid-days/--test-days "
                "or minimum row requirements."
            )
    return folds


def default_exit_grid(family: str, timeframe: str) -> List[Tuple[float, float, int]]:
    minutes = interval_to_minutes(timeframe)
    def bars(real_minutes: int) -> int:
        return max(1, int(np.ceil(real_minutes / minutes)))

    if family == "mean_reversion":
        return [(tp, sl, h) for tp in [0.004, 0.006, 0.008] for sl in [0.0025, 0.0035] for h in [bars(30), bars(60)]]
    if family in {"breakout_volatility", "trend_following"}:
        return [(tp, sl, h) for tp in [0.006, 0.008, 0.010] for sl in [0.003, 0.0045] for h in [bars(60), bars(90)]]
    return [(tp, sl, h) for tp in [0.004, 0.006, 0.008] for sl in [0.0025, 0.004] for h in [bars(30), bars(60)]]


def add_exits(
    hypotheses: List[Hypothesis],
    family: str,
    side: str,
    params: Dict[str, object],
    rule: str,
    timeframe: str,
    max_hypotheses: Optional[int],
) -> None:
    for tp, sl, hold in default_exit_grid(family, timeframe):
        hypotheses.append(make_hypothesis(family, side, tp, sl, hold, dict(params), rule))
        if max_hypotheses is not None and len(hypotheses) >= max_hypotheses:
            return


def generate_hypotheses(df: pd.DataFrame, args: argparse.Namespace) -> List[Hypothesis]:
    families = parse_csv(args.families) or DEFAULT_FAMILIES
    hypotheses: List[Hypothesis] = []
    requested_max_hypotheses = args.max_hypotheses
    args.max_hypotheses = None

    def has(*cols: str) -> bool:
        return all(c in df.columns for c in cols)

    compression_regime_col = "asset_compression_regime" if "asset_compression_regime" in df.columns else "ada_compression_regime"
    vol_regime_col = "asset_vol_regime" if "asset_vol_regime" in df.columns else "ada_vol_regime"
    trend_regime_fast_col = "asset_trend_regime_fast" if "asset_trend_regime_fast" in df.columns else "ada_trend_regime_fast"
    trend_regime_slow_col = "asset_trend_regime_slow" if "asset_trend_regime_slow" in df.columns else "ada_trend_regime_slow"
    relative_prefix = "asset" if "asset_minus_btc_ret_5m" in df.columns else "ada"

    if "mean_reversion" in families:
        rsi_cols = [c for c in ["rsi_7", "rsi_14", "rsi_21"] if c in df.columns]
        ret_cols = [c for c in ["ret_3m", "ret_5m", "ret_10m"] if c in df.columns]
        for rsi_col in rsi_cols:
            for rsi_lt in [20, 25, 30, 35]:
                for z_col in [c for c in ["bb_zscore_20", "bb_zscore_60"] if c in df.columns]:
                    for z_lt in [-1.5, -2.0, -2.5]:
                        for ret_col in ret_cols:
                            for ret_lt in [-0.003, -0.006]:
                                for btc_filter in ["any", "neutral_or_up"]:
                                    params = {
                                        "trigger": "bb_zscore",
                                        "rsi_col": rsi_col,
                                        "rsi_lt": rsi_lt,
                                        "z_col": z_col,
                                        "z_lt": z_lt,
                                        "ret_col": ret_col,
                                        "ret_lt": ret_lt,
                                        "btc_filter": btc_filter,
                                    }
                                    rule = f"{rsi_col}<{rsi_lt} & {z_col}<{z_lt} & {ret_col}<{ret_lt}"
                                    add_exits(hypotheses, "mean_reversion", "long", params, rule, args.timeframe, args.max_hypotheses)
                                    if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                                        return hypotheses
                for vwap_col in [c for c in ["vwap_atr_z_20", "vwap_atr_z_60"] if c in df.columns]:
                    for vwap_lt in [-0.75, -1.25, -1.75, -2.25]:
                        for btc_filter in ["any", "neutral_or_up"]:
                            params = {
                                "trigger": "vwap_atr",
                                "rsi_col": rsi_col,
                                "rsi_lt": rsi_lt,
                                "vwap_col": vwap_col,
                                "vwap_lt": vwap_lt,
                                "btc_filter": btc_filter,
                            }
                            rule = f"{rsi_col}<{rsi_lt} & {vwap_col}<{vwap_lt}"
                            add_exits(hypotheses, "mean_reversion", "long", params, rule, args.timeframe, args.max_hypotheses)
                            if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                                return hypotheses

    if "breakout_volatility" in families:
        breakout_cols = [c for c in ["breakout_high_15", "breakout_high_30", "breakout_high_60"] if c in df.columns]
        compression_cols = [c for c in [compression_regime_col, "bb_width_20_pct_240", "bb_width_60_pct_240"] if c in df.columns]
        for breakout_col in breakout_cols:
            for compression_col in compression_cols:
                for compression_max in ([1.0] if compression_col in {"asset_compression_regime", "ada_compression_regime"} else [0.20, 0.35]):
                    for rel_vol_col in [c for c in ["rel_volume_30", "rel_volume_60"] if c in df.columns]:
                        for rel_vol_min in [1.1, 1.4, 1.8]:
                            for btc_filter in ["any", "neutral_or_up"]:
                                params = {
                                    "breakout_col": breakout_col,
                                    "compression_col": compression_col,
                                    "compression_max": compression_max,
                                    "rel_vol_col": rel_vol_col,
                                    "rel_vol_min": rel_vol_min,
                                    "btc_filter": btc_filter,
                                }
                                rule = f"{breakout_col}=1 & {compression_col}<={compression_max} & {rel_vol_col}>{rel_vol_min}"
                                add_exits(hypotheses, "breakout_volatility", "long", params, rule, args.timeframe, args.max_hypotheses)
                                if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                                    return hypotheses

    if "trend_following" in families and has("trend_alignment_slow"):
        for align_min in [2, 3]:
            for slope_col in [c for c in ["ema_21_slope_5m", "ema_50_slope_5m"] if c in df.columns]:
                for slope_min in [0.0, 0.0005]:
                    for pullback_mode in ["none", "above_ema21", "mid_band"]:
                        for btc_filter in ["any", "neutral_or_up"]:
                            params = {
                                "align_min": align_min,
                                "slope_col": slope_col,
                                "slope_min": slope_min,
                                "pullback_mode": pullback_mode,
                                "btc_filter": btc_filter,
                            }
                            rule = f"trend_alignment_slow>={align_min} & {slope_col}>{slope_min} & pullback={pullback_mode}"
                            add_exits(hypotheses, "trend_following", "long", params, rule, args.timeframe, args.max_hypotheses)
                            if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                                return hypotheses

    if "cross_asset_relative" in families:
        rel_cols = [c for c in [f"{relative_prefix}_minus_btc_ret_5m", f"{relative_prefix}_minus_btc_ret_15m", f"{relative_prefix}_minus_btc_ret_30m", f"{relative_prefix}_minus_btc_ret_60m"] if c in df.columns]
        for rel_col in rel_cols:
            btc_col = rel_col.replace(f"{relative_prefix}_minus_btc_", "btc_")
            if btc_col not in df.columns:
                continue
            for mode in ["catch_up", "leader"]:
                thresholds = [-0.003, -0.006, -0.010] if mode == "catch_up" else [0.003, 0.006, 0.010]
                for threshold in thresholds:
                    for btc_min in [-0.002, 0.0]:
                        params = {
                            "mode": mode,
                            "rel_col": rel_col,
                            "threshold": threshold,
                            "btc_col": btc_col,
                            "btc_min": btc_min,
                            "btc_filter": "neutral_or_up",
                        }
                        cmp = "<" if mode == "catch_up" else ">"
                        rule = f"{rel_col}{cmp}{threshold} & {btc_col}>{btc_min} & btc neutral/up"
                        add_exits(hypotheses, "cross_asset_relative", "long", params, rule, args.timeframe, args.max_hypotheses)
                        if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                            return hypotheses

    if "regime_filter" in families and has(vol_regime_col, trend_regime_slow_col):
        for setup in ["dip_in_uptrend", "momentum_high_vol", "range_reversion"]:
            for ret_col in [c for c in ["ret_3m", "ret_5m", "ret_10m"] if c in df.columns]:
                for ret_abs in [0.0025, 0.0050, 0.0075]:
                    for vol_regime in [-1, 0, 1]:
                        params = {
                            "setup": setup,
                            "ret_col": ret_col,
                            "ret_abs": ret_abs,
                            "vol_regime": vol_regime,
                            "vol_regime_col": vol_regime_col,
                            "trend_regime_fast_col": trend_regime_fast_col,
                            "trend_regime_slow_col": trend_regime_slow_col,
                        }
                        rule = f"{setup} & {ret_col} +/- {ret_abs} & {vol_regime_col}={vol_regime}"
                        add_exits(hypotheses, "regime_filter", "long", params, rule, args.timeframe, args.max_hypotheses)
                        if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                            return hypotheses

    if "time_session_filter" in families and has("hour"):
        sessions = {
            "asia": (0, 6),
            "europe": (6, 13),
            "us": (13, 21),
            "late_us": (21, 24),
        }
        for session_name, (start_hour, end_hour) in sessions.items():
            for setup in ["session_reversal", "session_momentum", "session_breakout"]:
                for ret_col in [c for c in ["ret_3m", "ret_5m", "ret_10m"] if c in df.columns]:
                    for ret_abs in [0.0025, 0.0050]:
                        params = {
                            "setup": setup,
                            "session": session_name,
                            "start_hour": start_hour,
                            "end_hour": end_hour,
                            "ret_col": ret_col,
                            "ret_abs": ret_abs,
                        }
                        rule = f"{session_name} & {setup} & {ret_col} +/- {ret_abs}"
                        add_exits(hypotheses, "time_session_filter", "long", params, rule, args.timeframe, args.max_hypotheses)
                        if args.max_hypotheses is not None and len(hypotheses) >= args.max_hypotheses:
                            return hypotheses

    args.max_hypotheses = requested_max_hypotheses
    if requested_max_hypotheses is not None and len(hypotheses) > requested_max_hypotheses:
        hypotheses = limit_hypotheses_balanced(hypotheses, requested_max_hypotheses)
    return hypotheses


def limit_hypotheses_balanced(hypotheses: List[Hypothesis], max_hypotheses: int) -> List[Hypothesis]:
    by_family: Dict[str, List[Hypothesis]] = {}
    for hyp in hypotheses:
        by_family.setdefault(hyp.family, []).append(hyp)

    families = sorted(by_family)
    if max_hypotheses >= len(hypotheses) or not families:
        return hypotheses

    base_quota = max_hypotheses // len(families)
    remainder = max_hypotheses % len(families)
    limited: List[Hypothesis] = []
    for i, family in enumerate(families):
        items = by_family[family]
        quota = base_quota + (1 if i < remainder else 0)
        quota = min(quota, len(items))
        if quota <= 0:
            continue
        if quota == len(items):
            limited.extend(items)
            continue
        indices = np.linspace(0, len(items) - 1, num=quota, dtype=int)
        seen = set()
        for idx in indices:
            if int(idx) not in seen:
                limited.append(items[int(idx)])
                seen.add(int(idx))

    if len(limited) < max_hypotheses:
        used = {h.hypothesis_id for h in limited}
        for hyp in hypotheses:
            if hyp.hypothesis_id not in used:
                limited.append(hyp)
                if len(limited) >= max_hypotheses:
                    break
    return limited


def get_array(df: pd.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), fill, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def btc_neutral_or_up(df: pd.DataFrame) -> np.ndarray:
    if "btc_trend_regime" in df.columns:
        return get_array(df, "btc_trend_regime", 0.0) >= 0
    if "btc_ema_21" in df.columns and "btc_ema_50" in df.columns:
        return get_array(df, "btc_ema_21") >= get_array(df, "btc_ema_50")
    return np.ones(len(df), dtype=bool)


def build_signal_mask(df: pd.DataFrame, hyp: Hypothesis) -> np.ndarray:
    p = hyp.params
    n = len(df)
    mask = np.ones(n, dtype=bool)

    def require_col(col: str) -> np.ndarray:
        return get_array(df, col)

    if hyp.family == "mean_reversion":
        mask &= require_col(str(p["rsi_col"])) < float(p["rsi_lt"])
        if p.get("trigger") == "bb_zscore":
            mask &= require_col(str(p["z_col"])) < float(p["z_lt"])
            mask &= require_col(str(p["ret_col"])) < float(p["ret_lt"])
        elif p.get("trigger") == "vwap_atr":
            mask &= require_col(str(p["vwap_col"])) < float(p["vwap_lt"])
        if p.get("btc_filter") == "neutral_or_up":
            mask &= btc_neutral_or_up(df)

    elif hyp.family == "breakout_volatility":
        breakout = require_col(str(p["breakout_col"])) >= 1
        compression_col = str(p["compression_col"])
        if compression_col in {"asset_compression_regime", "ada_compression_regime"}:
            compression = require_col(compression_col) >= 1
        else:
            compression = require_col(compression_col) <= float(p["compression_max"])
        rel_volume = require_col(str(p["rel_vol_col"])) >= float(p["rel_vol_min"])
        mask &= breakout & compression & rel_volume
        if p.get("btc_filter") == "neutral_or_up":
            mask &= btc_neutral_or_up(df)

    elif hyp.family == "trend_following":
        mask &= require_col("trend_alignment_slow") >= float(p["align_min"])
        mask &= require_col(str(p["slope_col"])) > float(p["slope_min"])
        mode = str(p["pullback_mode"])
        if mode == "above_ema21" and "dist_ema_21" in df.columns:
            mask &= require_col("dist_ema_21") > 0
        elif mode == "mid_band" and "bb_position_20" in df.columns:
            bb_pos = require_col("bb_position_20")
            mask &= (bb_pos >= 0.35) & (bb_pos <= 0.80)
        if p.get("btc_filter") == "neutral_or_up":
            mask &= btc_neutral_or_up(df)

    elif hyp.family == "cross_asset_relative":
        rel = require_col(str(p["rel_col"]))
        btc = require_col(str(p["btc_col"]))
        if p.get("mode") == "catch_up":
            mask &= rel < float(p["threshold"])
            if "rsi_14" in df.columns:
                mask &= require_col("rsi_14") < 45
        else:
            mask &= rel > float(p["threshold"])
            if "trend_alignment_fast" in df.columns:
                mask &= require_col("trend_alignment_fast") >= 1
        mask &= btc > float(p["btc_min"])
        mask &= btc_neutral_or_up(df)

    elif hyp.family == "regime_filter":
        setup = str(p["setup"])
        ret = require_col(str(p["ret_col"]))
        ret_abs = float(p["ret_abs"])
        vol_regime_col = str(p.get("vol_regime_col", "ada_vol_regime"))
        trend_regime_fast_col = str(p.get("trend_regime_fast_col", "ada_trend_regime_fast"))
        trend_regime_slow_col = str(p.get("trend_regime_slow_col", "ada_trend_regime_slow"))
        mask &= require_col(vol_regime_col) == float(p["vol_regime"])
        if setup == "dip_in_uptrend":
            mask &= require_col(trend_regime_slow_col) >= 0
            mask &= ret <= -ret_abs
            if "rsi_14" in df.columns:
                mask &= require_col("rsi_14") < 45
        elif setup == "momentum_high_vol":
            mask &= require_col(vol_regime_col) == 1
            mask &= require_col(trend_regime_fast_col) >= 0
            mask &= ret >= ret_abs
        else:
            mask &= require_col(trend_regime_slow_col) == 0
            mask &= ret <= -ret_abs
            if "bb_zscore_20" in df.columns:
                mask &= require_col("bb_zscore_20") < -1.0

    elif hyp.family == "time_session_filter":
        hour = require_col("hour")
        if int(p["end_hour"]) == 24:
            mask &= hour >= int(p["start_hour"])
        else:
            mask &= (hour >= int(p["start_hour"])) & (hour < int(p["end_hour"]))
        setup = str(p["setup"])
        ret = require_col(str(p["ret_col"]))
        ret_abs = float(p["ret_abs"])
        if setup == "session_reversal":
            mask &= ret <= -ret_abs
            if "rsi_14" in df.columns:
                mask &= require_col("rsi_14") < 45
        elif setup == "session_momentum":
            mask &= ret >= ret_abs
            if "trend_alignment_fast" in df.columns:
                mask &= require_col("trend_alignment_fast") >= 1
        else:
            breakout_col = "breakout_high_15" if "breakout_high_15" in df.columns else "breakout_high_30"
            mask &= require_col(breakout_col) >= 1

    else:
        return np.zeros(n, dtype=bool)

    finite = np.ones(n, dtype=bool)
    for col in ["open", "high", "low", "close"]:
        finite &= np.isfinite(require_col(col))
    return mask & finite


def outcome_specs(hypotheses: Iterable[Hypothesis]) -> List[Tuple[str, float, float, int]]:
    specs = sorted({(h.side, h.tp, h.sl, h.max_hold_bars) for h in hypotheses})
    return specs


def precompute_outcomes(
    df: pd.DataFrame,
    specs: Iterable[Tuple[str, float, float, int]],
    args: argparse.Namespace,
) -> Dict[Tuple[str, float, float, int], Tuple[np.ndarray, np.ndarray]]:
    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    n = len(df)
    results: Dict[Tuple[str, float, float, int], Tuple[np.ndarray, np.ndarray]] = {}

    for side, tp, sl, hold in specs:
        if side != "long":
            raise ValueError(f"Unsupported side for this spot scanner: {side}")

        returns = np.full(n, np.nan, dtype=float)
        holding_bars = np.zeros(n, dtype=np.int16)
        last_signal = n - args.entry_delay - hold
        if last_signal <= 0:
            results[(side, tp, sl, hold)] = (returns, holding_bars)
            continue

        signal_idx = np.arange(last_signal)
        entry_idx = signal_idx + args.entry_delay
        entry_ref = opens[entry_idx]
        valid = np.isfinite(entry_ref) & (entry_ref > 0)
        if not valid.any():
            results[(side, tp, sl, hold)] = (returns, holding_bars)
            continue

        entry_price = entry_ref * (1.0 + args.slippage + args.spread_proxy / 2.0)
        tp_price = entry_price * (1.0 + tp)
        sl_price = entry_price * (1.0 - sl)
        exit_ref = closes[entry_idx + hold]
        out = exit_ref * (1.0 - args.slippage - args.spread_proxy / 2.0) / entry_price - 1.0 - args.roundtrip_fee
        bars = np.full(last_signal, hold + 1, dtype=np.int16)
        active = valid.copy()

        for step in range(hold + 1):
            hi = highs[entry_idx + step]
            lo = lows[entry_idx + step]
            tp_hit = active & (hi >= tp_price)
            sl_hit = active & (lo <= sl_price)
            same = tp_hit & sl_hit
            sl_only = sl_hit & ~same
            tp_only = tp_hit & ~same

            if same.any():
                out[same] = sl_price[same] * (1.0 - args.slippage - args.spread_proxy / 2.0) / entry_price[same] - 1.0 - args.roundtrip_fee
                bars[same] = step + 1
            if sl_only.any():
                out[sl_only] = sl_price[sl_only] * (1.0 - args.slippage - args.spread_proxy / 2.0) / entry_price[sl_only] - 1.0 - args.roundtrip_fee
                bars[sl_only] = step + 1
            if tp_only.any():
                out[tp_only] = tp_price[tp_only] * (1.0 - args.slippage - args.spread_proxy / 2.0) / entry_price[tp_only] - 1.0 - args.roundtrip_fee
                bars[tp_only] = step + 1

            active &= ~(same | sl_only | tp_only)
            if not active.any():
                break

        out[~valid] = np.nan
        returns[signal_idx] = out
        holding_bars[signal_idx] = bars
        results[(side, tp, sl, hold)] = (returns, holding_bars)

    return results


def select_non_overlapping(indices: np.ndarray, holding_bars: np.ndarray, entry_delay: int) -> np.ndarray:
    selected: List[int] = []
    next_available = 0
    for idx in indices:
        i = int(idx)
        if i < next_available:
            continue
        selected.append(i)
        next_available = i + entry_delay + int(holding_bars[i]) + 1
    return np.asarray(selected, dtype=int)


def metrics_from_returns(returns: np.ndarray) -> Dict[str, float]:
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    n = int(len(returns))
    if n == 0:
        return {
            "n_trades": 0,
            "win_rate": 0.0,
            "net_expectancy": 0.0,
            "median_trade_return": 0.0,
            "total_net_pnl": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "sharpe_like": 0.0,
        }

    gross_profit = float(returns[returns > 0].sum())
    gross_loss = float(-returns[returns < 0].sum())
    return {
        "n_trades": n,
        "win_rate": float((returns > 0).mean()),
        "net_expectancy": float(returns.mean()),
        "median_trade_return": float(np.median(returns)),
        "total_net_pnl": float(returns.sum()),
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
        "sharpe_like": sharpe_like(returns),
    }


def score_from_metrics(row: pd.Series | Dict[str, object], min_score_trades: int = 500) -> float:
    expectancy = float(row.get("net_expectancy", row.get("median_fold_expectancy", 0.0)) or 0.0)
    positive_ratio = float(row.get("positive_fold_ratio", 1.0) or 0.0)
    trades = float(row.get("n_trades", row.get("total_trades", 0.0)) or 0.0)
    pf = float(row.get("profit_factor", row.get("aggregate_profit_factor", 0.0)) or 0.0)
    if not np.isfinite(pf):
        pf = 2.0
    return float(expectancy * positive_ratio * min(1.0, trades / min_score_trades) * min(pf, 2.0))


def split_mask(df: pd.DataFrame, fold: FoldWindow, split: str) -> np.ndarray:
    if split == "train":
        return np.asarray((df.index >= fold.train_start) & (df.index < fold.train_end))
    if split == "valid":
        return np.asarray((df.index >= fold.valid_start) & (df.index < fold.valid_end))
    if split == "test":
        return np.asarray((df.index >= fold.test_start) & (df.index < fold.test_end))
    raise ValueError(split)


def evaluate_hypothesis(
    df: pd.DataFrame,
    hyp: Hypothesis,
    signal_mask: np.ndarray,
    outcomes: Dict[Tuple[str, float, float, int], Tuple[np.ndarray, np.ndarray]],
    folds: List[FoldWindow],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    outcome_returns, holding_bars = outcomes[(hyp.side, hyp.tp, hyp.sl, hyp.max_hold_bars)]
    finite = np.isfinite(outcome_returns)
    rows: List[Dict[str, object]] = []

    for fold in folds:
        for split in ["train", "valid", "test"]:
            mask = signal_mask & finite & split_mask(df, fold, split)
            indices = np.flatnonzero(mask)
            if not args.allow_overlap:
                indices = select_non_overlapping(indices, holding_bars, args.entry_delay)
            metrics = metrics_from_returns(outcome_returns[indices])
            metrics["score"] = score_from_metrics(metrics)
            rows.append(
                {
                    "hypothesis_id": hyp.hypothesis_id,
                    "family": hyp.family,
                    "side": hyp.side,
                    "fold_id": fold.fold_id,
                    "split": split,
                    "tp": hyp.tp,
                    "sl": hyp.sl,
                    "max_hold_bars": hyp.max_hold_bars,
                    "rule": hyp.rule,
                    **metrics,
                }
            )
    return rows


def hypothesis_metadata(hypotheses: Iterable[Hypothesis]) -> pd.DataFrame:
    rows = []
    for h in hypotheses:
        rows.append(
            {
                "hypothesis_id": h.hypothesis_id,
                "family": h.family,
                "side": h.side,
                "tp": h.tp,
                "sl": h.sl,
                "max_hold_bars": h.max_hold_bars,
                "rule": h.rule,
                "params_json": json.dumps(h.params, sort_keys=True, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows).drop_duplicates("hypothesis_id")


def aggregate_hypothesis_scan(fold_metrics: pd.DataFrame, meta: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    test = fold_metrics[fold_metrics["split"] == "test"].copy()
    if test.empty:
        return pd.DataFrame()

    grouped = test.groupby("hypothesis_id", as_index=False).agg(
        family=("family", "first"),
        side=("side", "first"),
        tp=("tp", "first"),
        sl=("sl", "first"),
        max_hold_bars=("max_hold_bars", "first"),
        rule=("rule", "first"),
        folds_total=("fold_id", "nunique"),
        total_trades=("n_trades", "sum"),
        median_fold_expectancy=("net_expectancy", "median"),
        mean_fold_expectancy=("net_expectancy", "mean"),
        positive_folds=("net_expectancy", lambda x: int((x > 0).sum())),
        gross_profit=("gross_profit", "sum"),
        gross_loss=("gross_loss", "sum"),
        worst_fold_drawdown=("max_drawdown", "min"),
        median_fold_profit_factor=("profit_factor", "median"),
        mean_win_rate=("win_rate", "mean"),
        total_net_pnl=("total_net_pnl", "sum"),
        median_fold_trades=("n_trades", "median"),
    )
    grouped["positive_fold_ratio"] = grouped["positive_folds"] / grouped["folds_total"].clip(lower=1)
    grouped["aggregate_profit_factor"] = grouped["gross_profit"] / grouped["gross_loss"].replace(0, np.nan)
    grouped.loc[(grouped["gross_loss"] == 0) & (grouped["gross_profit"] > 0), "aggregate_profit_factor"] = np.inf
    grouped["score"] = grouped.apply(
        lambda row: score_from_metrics(
            {
                "median_fold_expectancy": row["median_fold_expectancy"],
                "positive_fold_ratio": row["positive_fold_ratio"],
                "total_trades": row["total_trades"],
                "aggregate_profit_factor": row["aggregate_profit_factor"],
            }
        ),
        axis=1,
    )

    grouped["passes_core_filter"] = (
        (grouped["median_fold_expectancy"] > args.min_net_expectancy)
        & (grouped["aggregate_profit_factor"].fillna(0) >= args.min_profit_factor)
        & (grouped["total_trades"] >= args.min_trades)
        & (grouped["positive_fold_ratio"] >= args.min_positive_fold_ratio)
        & (grouped["folds_total"] >= args.min_folds)
    )
    if args.max_abs_drawdown is not None:
        grouped["passes_core_filter"] &= grouped["worst_fold_drawdown"].abs() <= args.max_abs_drawdown

    grouped = grouped.merge(meta[["hypothesis_id", "params_json"]], on="hypothesis_id", how="left")
    return grouped.sort_values(
        ["passes_core_filter", "score", "median_fold_expectancy", "aggregate_profit_factor", "total_trades"],
        ascending=[False, False, False, False, False],
    )


def nested_family_selection(fold_metrics: pd.DataFrame, meta: pd.DataFrame, args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame]:
    selection_columns = [
        "fold_id",
        "family",
        "selected",
        "reason",
        "hypothesis_id",
        "rule",
        "tp",
        "sl",
        "max_hold_bars",
        "train_score",
        "train_trades",
        "train_expectancy",
        "train_profit_factor",
        "valid_score",
        "valid_trades",
        "valid_expectancy",
        "valid_profit_factor",
        "test_score",
        "test_trades",
        "test_expectancy",
        "test_profit_factor",
        "test_drawdown",
        "test_total_net_pnl",
        "params_json",
    ]
    nested_columns = [
        "family",
        "selected_folds",
        "total_test_trades",
        "median_test_expectancy",
        "mean_test_expectancy",
        "positive_test_folds",
        "median_test_profit_factor",
        "worst_test_drawdown",
        "total_test_net_pnl",
        "positive_test_fold_ratio",
        "score",
        "passes_nested_filter",
    ]
    if fold_metrics.empty:
        return pd.DataFrame(columns=selection_columns), pd.DataFrame(columns=nested_columns)

    rows: List[Dict[str, object]] = []
    families = sorted(fold_metrics["family"].dropna().unique())
    folds = sorted(fold_metrics["fold_id"].dropna().unique())

    for fold_id in folds:
        fold_df = fold_metrics[fold_metrics["fold_id"] == fold_id]
        for family in families:
            fam = fold_df[fold_df["family"] == family]
            train = fam[fam["split"] == "train"].copy()
            valid = fam[fam["split"] == "valid"].copy()
            test = fam[fam["split"] == "test"].copy()
            if train.empty or valid.empty or test.empty:
                continue

            train = train[
                (train["n_trades"] >= args.min_train_select_trades)
                & (train["net_expectancy"] > args.min_net_expectancy)
                & (train["profit_factor"].replace(np.inf, 999.0) >= args.min_train_select_profit_factor)
            ].copy()
            if train.empty:
                rows.append({"fold_id": fold_id, "family": family, "selected": False, "reason": "no_train_candidate"})
                continue
            train = train.sort_values(["score", "net_expectancy", "profit_factor", "n_trades"], ascending=[False, False, False, False])
            shortlist_ids = set(train.head(args.nested_train_top_k)["hypothesis_id"])

            valid = valid[valid["hypothesis_id"].isin(shortlist_ids)].copy()
            valid["valid_passes"] = (
                (valid["n_trades"] >= args.min_valid_select_trades)
                & (valid["net_expectancy"] > args.min_net_expectancy)
                & (valid["profit_factor"].replace(np.inf, 999.0) >= args.min_profit_factor)
            )
            valid_rank = valid[valid["valid_passes"]].copy()
            if valid_rank.empty:
                rows.append({"fold_id": fold_id, "family": family, "selected": False, "reason": "no_valid_candidate"})
                continue
            valid_rank = valid_rank.sort_values(["score", "net_expectancy", "profit_factor", "n_trades"], ascending=[False, False, False, False])
            selected_id = str(valid_rank.iloc[0]["hypothesis_id"])
            train_row = train[train["hypothesis_id"] == selected_id].iloc[0].to_dict()
            valid_row = valid_rank.iloc[0].to_dict()
            test_row = test[test["hypothesis_id"] == selected_id].iloc[0].to_dict()

            rows.append(
                {
                    "fold_id": fold_id,
                    "family": family,
                    "selected": True,
                    "reason": "selected",
                    "hypothesis_id": selected_id,
                    "rule": test_row.get("rule"),
                    "tp": test_row.get("tp"),
                    "sl": test_row.get("sl"),
                    "max_hold_bars": test_row.get("max_hold_bars"),
                    "train_score": train_row.get("score"),
                    "train_trades": train_row.get("n_trades"),
                    "train_expectancy": train_row.get("net_expectancy"),
                    "train_profit_factor": train_row.get("profit_factor"),
                    "valid_score": valid_row.get("score"),
                    "valid_trades": valid_row.get("n_trades"),
                    "valid_expectancy": valid_row.get("net_expectancy"),
                    "valid_profit_factor": valid_row.get("profit_factor"),
                    "test_score": test_row.get("score"),
                    "test_trades": test_row.get("n_trades"),
                    "test_expectancy": test_row.get("net_expectancy"),
                    "test_profit_factor": test_row.get("profit_factor"),
                    "test_drawdown": test_row.get("max_drawdown"),
                    "test_total_net_pnl": test_row.get("total_net_pnl"),
                }
            )

    selection = pd.DataFrame(rows)
    if selection.empty:
        return pd.DataFrame(columns=selection_columns), pd.DataFrame(columns=nested_columns)

    selected = selection[selection["selected"].map(bool)].copy()
    if selected.empty:
        return selection.reindex(columns=selection_columns), pd.DataFrame(columns=nested_columns)
    selected = selected.merge(meta[["hypothesis_id", "params_json"]], on="hypothesis_id", how="left")

    nested = selected.groupby("family", as_index=False).agg(
        selected_folds=("fold_id", "nunique"),
        total_test_trades=("test_trades", "sum"),
        median_test_expectancy=("test_expectancy", "median"),
        mean_test_expectancy=("test_expectancy", "mean"),
        positive_test_folds=("test_expectancy", lambda x: int((x > 0).sum())),
        median_test_profit_factor=("test_profit_factor", "median"),
        worst_test_drawdown=("test_drawdown", "min"),
        total_test_net_pnl=("test_total_net_pnl", "sum"),
    )
    nested["positive_test_fold_ratio"] = nested["positive_test_folds"] / nested["selected_folds"].clip(lower=1)
    nested["score"] = nested.apply(
        lambda row: score_from_metrics(
            {
                "median_fold_expectancy": row["median_test_expectancy"],
                "positive_fold_ratio": row["positive_test_fold_ratio"],
                "total_trades": row["total_test_trades"],
                "aggregate_profit_factor": row["median_test_profit_factor"],
            }
        ),
        axis=1,
    )
    nested["passes_nested_filter"] = (
        (nested["median_test_expectancy"] > args.min_net_expectancy)
        & (nested["median_test_profit_factor"].fillna(0) >= args.min_profit_factor)
        & (nested["total_test_trades"] >= args.min_trades)
        & (nested["positive_test_fold_ratio"] >= args.min_positive_fold_ratio)
        & (nested["selected_folds"] >= args.min_folds)
    )
    if args.max_abs_drawdown is not None:
        nested["passes_nested_filter"] &= nested["worst_test_drawdown"].abs() <= args.max_abs_drawdown
    nested = nested.sort_values(
        ["passes_nested_filter", "score", "median_test_expectancy", "positive_test_fold_ratio", "total_test_trades"],
        ascending=[False, False, False, False, False],
    )
    selected = selected.reindex(columns=selection_columns)
    nested = nested.reindex(columns=nested_columns)
    return selected, nested


def write_config(args: argparse.Namespace, df: pd.DataFrame, folds: List[FoldWindow], hypotheses: List[Hypothesis]) -> None:
    payload = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "input_rows": int(len(df)),
        "input_start": str(df.index.min()),
        "input_end": str(df.index.max()),
        "hypotheses": int(len(hypotheses)),
        "folds": [
            {
                "fold_id": f.fold_id,
                "train_start": str(f.train_start),
                "train_end": str(f.train_end),
                "valid_start": str(f.valid_start),
                "valid_end": str(f.valid_end),
                "test_start": str(f.test_start),
                "test_end": str(f.test_end),
            }
            for f in folds
        ],
        "scoring_note": (
            "score = median_expectancy * positive_fold_ratio * min(1, trades/500) * min(profit_factor, 2.0). "
            "Prefer nested family results for research decisions; direct hypothesis ranking is diagnostic."
        ),
    }
    ensure_dir(args.output_dir)
    (args.output_dir / "strategy_family_scan_config.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan simple strategy families before ML.")
    parser.add_argument("--features", type=Path, default=Path("data/features/adausdc_5m_features.parquet"))
    parser.add_argument("--timeframe", type=str, default="5m")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--families", type=str, default=",".join(DEFAULT_FAMILIES))
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)

    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--valid-days", type=int, default=30)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--step-days", type=int, default=30)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--min-folds", type=int, default=3)
    parser.add_argument("--min-train-rows", type=int, default=None)
    parser.add_argument("--min-valid-rows", type=int, default=None)
    parser.add_argument("--min-test-rows", type=int, default=None)

    parser.add_argument("--max-hypotheses", type=int, default=None)
    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--allow-overlap", action="store_true")

    parser.add_argument("--min-net-expectancy", type=float, default=0.0)
    parser.add_argument("--min-profit-factor", type=float, default=1.15)
    parser.add_argument("--min-trades", type=int, default=200)
    parser.add_argument("--min-positive-fold-ratio", type=float, default=0.50)
    parser.add_argument("--max-abs-drawdown", type=float, default=None)

    parser.add_argument("--nested-train-top-k", type=int, default=5)
    parser.add_argument("--min-train-select-trades", type=int, default=100)
    parser.add_argument("--min-valid-select-trades", type=int, default=50)
    parser.add_argument("--min-train-select-profit-factor", type=float, default=1.05)

    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)

    logging.info("Loading features from %s", args.features)
    df = load_feature_frame(args.features, args.start, args.end)
    df = add_scanner_features(df, vwap_windows=[20, 60])
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    logging.info("Rows=%d range=[%s, %s]", len(df), df.index.min(), df.index.max())

    folds = generate_walkforward_folds(df, args)
    hypotheses = generate_hypotheses(df, args)
    if not hypotheses:
        raise SystemExit("No hypotheses generated. Check --families and available feature columns.")
    logging.info("Generated %d hypotheses across %d folds.", len(hypotheses), len(folds))

    meta = hypothesis_metadata(hypotheses)
    specs = outcome_specs(hypotheses)
    logging.info("Precomputing %d unique TP/SL/hold outcome grids.", len(specs))
    outcomes = precompute_outcomes(df, specs, args)

    fold_rows: List[Dict[str, object]] = []
    for i, hyp in enumerate(hypotheses, start=1):
        if i == 1 or i % 250 == 0 or i == len(hypotheses):
            logging.info("Evaluating hypothesis %d/%d", i, len(hypotheses))
        signal_mask = build_signal_mask(df, hyp)
        if not signal_mask.any():
            continue
        fold_rows.extend(evaluate_hypothesis(df, hyp, signal_mask, outcomes, folds, args))

    if not fold_rows:
        raise SystemExit("No hypothesis produced any valid trades.")

    fold_metrics = pd.DataFrame(fold_rows)
    fold_path = args.output_dir / "strategy_family_fold_metrics.csv"
    all_path = args.output_dir / "strategy_family_scan_results.csv"
    candidates_path = args.output_dir / "edge_candidates.csv"
    selection_path = args.output_dir / "strategy_family_nested_selection.csv"
    family_path = args.output_dir / "edge_family_candidates.csv"
    meta_path = args.output_dir / "strategy_family_hypotheses.csv"

    fold_metrics.to_csv(fold_path, index=False)
    meta.to_csv(meta_path, index=False)

    scan_results = aggregate_hypothesis_scan(fold_metrics, meta, args)
    scan_results.to_csv(all_path, index=False)
    candidates = scan_results[scan_results["passes_core_filter"].map(bool)].copy()
    candidates.to_csv(candidates_path, index=False)

    selected, nested = nested_family_selection(fold_metrics, meta, args)
    selected.to_csv(selection_path, index=False)
    nested.to_csv(family_path, index=False)
    write_config(args, df, folds, hypotheses)

    logging.info("Saved fold metrics to %s", fold_path)
    logging.info("Saved direct scan results to %s", all_path)
    logging.info("Saved direct candidates to %s", candidates_path)
    logging.info("Saved nested family candidates to %s", family_path)
    if not nested.empty:
        logging.info("\nNested family ranking:\n%s", nested.head(10).to_string(index=False))
    if not candidates.empty:
        logging.info("\nTop direct candidates:\n%s", candidates.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
