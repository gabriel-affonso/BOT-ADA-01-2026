#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
20_validate_near_miss_queue.py

Realistic validator for exploratory near-miss candidates.

Reads the queue produced by 19_scan_strategy_near_misses.py, rebuilds each
hypothesis signal from family + params_json, and runs an event-level backtest
across key periods:
- original scan test span
- post-scan holdout
- full available data

Outputs an explicit pass/watch/reject table so we can prioritize candidates
without lowering validation standards.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    max_drawdown_from_returns,
    normalize_datetime_index,
    parse_csv,
    profit_factor,
    setup_logging,
    sharpe_like,
)


@dataclass(frozen=True)
class PeriodSpec:
    period: str
    start: Optional[pd.Timestamp]
    end: Optional[pd.Timestamp]


@dataclass(frozen=True)
class HypothesisLite:
    hypothesis_id: str
    family: str
    side: str
    tp: float
    sl: float
    max_hold_bars: int
    params: Dict[str, object]
    rule: str


@dataclass(frozen=True)
class CandidateKey:
    symbol: str
    timeframe: str
    scan_dir: str
    hypothesis_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate near-miss queue with realistic backtests.")
    parser.add_argument(
        "--queue-csv",
        type=Path,
        default=Path("reports/exploratory_near_misses/near_miss_validation_queue.csv"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/near_miss_queue_validation"))
    parser.add_argument("--tiers", type=str, default="A_core_candidate,B_retest_first,C_near_miss")
    parser.add_argument("--symbols", type=str, default="")
    parser.add_argument("--timeframes", type=str, default="")
    parser.add_argument("--max-candidates", type=int, default=120)
    parser.add_argument("--max-per-symbol-timeframe-family", type=int, default=3)
    parser.add_argument("--max-per-symbol-timeframe", type=int, default=15)
    parser.add_argument("--scenarios", type=str, default="neutral,conservative,optimistic")
    parser.add_argument("--fee-roundtrip", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--cooldown-bars-after-exit", type=int, default=1)
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument("--same-candle-rule", type=str, default="sl_first", choices=["sl_first", "tp_first"])
    parser.add_argument("--min-holdout-trades", type=int, default=60)
    parser.add_argument("--strong-pf-threshold", type=float, default=1.15)
    parser.add_argument("--watch-pf-threshold", type=float, default=1.05)
    parser.add_argument("--max-abs-holdout-drawdown", type=float, default=0.30)
    parser.add_argument("--save-trades", action="store_true")
    return parser.parse_args()


def parse_params(raw: object) -> dict:
    if pd.isna(raw):
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def as_utc(value: object | None) -> Optional[pd.Timestamp]:
    if value is None or value == "":
        return None
    ts = pd.Timestamp(value)
    return ts.tz_convert("UTC") if ts.tzinfo else pd.Timestamp(ts, tz="UTC")


def tier_rank(value: str) -> int:
    order = {
        "A_core_candidate": 0,
        "B_retest_first": 1,
        "C_near_miss": 2,
        "D_low_sample_positive": 3,
        "E_exploratory": 4,
    }
    return order.get(value, 99)


def read_scan_config(reports_dir: Path, scan_dir: str) -> dict:
    path = reports_dir / scan_dir / "strategy_family_scan_config.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logging.warning("Could not parse %s: %s", path, exc)
        return {}


def period_specs_from_config(df: pd.DataFrame, config: dict) -> List[PeriodSpec]:
    periods = [PeriodSpec("full_available_data", None, None)]
    folds = config.get("folds", [])
    if isinstance(folds, list) and folds:
        test_starts = [as_utc(fold.get("test_start")) for fold in folds]
        test_ends = [as_utc(fold.get("test_end")) for fold in folds]
        test_starts = [x for x in test_starts if x is not None]
        test_ends = [x for x in test_ends if x is not None]
        if test_starts and test_ends:
            first_test = min(test_starts)
            last_test = max(test_ends)
            periods.append(PeriodSpec("original_scan_test_span", first_test, last_test))
            periods.append(PeriodSpec("post_scan_holdout", last_test, None))
        for fold in folds:
            fid = int(fold.get("fold_id", 0))
            start = as_utc(fold.get("test_start"))
            end = as_utc(fold.get("test_end"))
            if start is not None and end is not None:
                periods.append(PeriodSpec(f"scan_fold_{fid:02d}_test", start, end))
    else:
        split = df.index.min() + (df.index.max() - df.index.min()) * 0.70
        periods.append(PeriodSpec("last_30pct_holdout", split, None))

    recent_start = df.index.max() - pd.Timedelta(days=180)
    periods.append(PeriodSpec("recent_180d", recent_start, None))
    return periods


def load_feature_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df = normalize_datetime_index(df)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        if col not in df.columns:
            raise ValueError(f"{path} missing required OHLC columns")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "hour" not in df.columns:
        df["hour"] = df.index.hour
    if "dayofweek" not in df.columns:
        df["dayofweek"] = df.index.dayofweek
    if "minute" not in df.columns:
        df["minute"] = df.index.minute

    # Match scanner-derived features that may not be persisted in labeled files.
    volume = df["volume"] if "volume" in df.columns else pd.Series(1.0, index=df.index)
    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    for window in [20, 60]:
        vwap_col = f"vwap_{window}"
        dist_col = f"dist_vwap_{window}"
        vwap_atr_col = f"vwap_atr_z_{window}"
        if vwap_col not in df.columns:
            pv = (typical * volume).rolling(window, min_periods=window).sum()
            vv = volume.rolling(window, min_periods=window).sum()
            df[vwap_col] = pv / (vv + 1e-12)
        if dist_col not in df.columns:
            df[dist_col] = df["close"] / (df[vwap_col] + 1e-12) - 1.0
        if vwap_atr_col not in df.columns and "atr_14" in df.columns:
            df[vwap_atr_col] = (df["close"] - df[vwap_col]) / (pd.to_numeric(df["atr_14"], errors="coerce") + 1e-12)

    if "bb_width_20_pct_240" not in df.columns and "bb_width_20" in df.columns:
        df["bb_width_20_pct_240"] = pd.to_numeric(df["bb_width_20"], errors="coerce").rolling(240, min_periods=120).rank(pct=True)
    if "bb_width_60_pct_240" not in df.columns and "bb_width_60" in df.columns:
        df["bb_width_60_pct_240"] = pd.to_numeric(df["bb_width_60"], errors="coerce").rolling(240, min_periods=120).rank(pct=True)

    df["month"] = df.index.to_period("M").astype(str)
    return df.replace([np.inf, -np.inf], np.nan)


def get_array(df: pd.DataFrame, col: str, fill: float = np.nan) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), fill, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(float)


def btc_neutral_or_up(df: pd.DataFrame) -> np.ndarray:
    if "btc_trend_regime" in df.columns:
        return get_array(df, "btc_trend_regime", 0.0) >= 0
    if {"btc_ema_21", "btc_ema_50"}.issubset(df.columns):
        return get_array(df, "btc_ema_21") >= get_array(df, "btc_ema_50")
    return np.ones(len(df), dtype=bool)


def build_signal_mask(df: pd.DataFrame, hyp: HypothesisLite) -> np.ndarray:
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


def scenario_params(args: argparse.Namespace, scenario: str) -> Dict[str, object]:
    if scenario == "conservative":
        return {
            "slippage": args.slippage * 1.5,
            "spread": args.spread_proxy * 1.5,
            "entry_delay": args.entry_delay + 1,
            "cooldown": args.cooldown_bars_after_exit + 1,
            "same_rule": "sl_first",
        }
    if scenario == "optimistic":
        same = "tp_first" if args.same_candle_rule == "tp_first" else "tp_first"
        return {
            "slippage": args.slippage * 0.5,
            "spread": args.spread_proxy * 0.5,
            "entry_delay": args.entry_delay,
            "cooldown": args.cooldown_bars_after_exit,
            "same_rule": same,
        }
    return {
        "slippage": args.slippage,
        "spread": args.spread_proxy,
        "entry_delay": args.entry_delay,
        "cooldown": args.cooldown_bars_after_exit,
        "same_rule": args.same_candle_rule,
    }


def period_mask(df: pd.DataFrame, period: PeriodSpec) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    if period.start is not None:
        mask &= np.asarray(df.index >= period.start)
    if period.end is not None:
        mask &= np.asarray(df.index < period.end)
    return mask


def simulate_trades(
    df: pd.DataFrame,
    signal_mask: np.ndarray,
    hyp: HypothesisLite,
    period: PeriodSpec,
    args: argparse.Namespace,
    scenario: str,
) -> pd.DataFrame:
    params = scenario_params(args, scenario)
    slippage = float(params["slippage"])
    spread = float(params["spread"])
    entry_delay = int(params["entry_delay"])
    cooldown = int(params["cooldown"])
    same_rule = str(params["same_rule"])

    opens = df["open"].to_numpy(float)
    highs = df["high"].to_numpy(float)
    lows = df["low"].to_numpy(float)
    closes = df["close"].to_numpy(float)

    mask = signal_mask & period_mask(df, period)
    signal_rows = np.flatnonzero(mask)
    next_available_i = 0
    rows: List[Dict[str, object]] = []

    for signal_i in signal_rows:
        if signal_i < next_available_i and not args.allow_overlap:
            continue

        entry_i = signal_i + entry_delay
        max_exit_i = entry_i + int(hyp.max_hold_bars)
        if entry_i >= len(df) or max_exit_i >= len(df):
            continue

        entry_ref = opens[entry_i]
        if not np.isfinite(entry_ref) or entry_ref <= 0:
            continue

        entry_price = entry_ref * (1.0 + slippage + spread / 2.0)
        tp_price = entry_price * (1.0 + float(hyp.tp))
        sl_price = entry_price * (1.0 - float(hyp.sl))

        exit_i = max_exit_i
        exit_ref = closes[max_exit_i]
        exit_reason = "time_stop"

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

        exit_price = exit_ref * (1.0 - slippage - spread / 2.0)
        net_return = exit_price / entry_price - 1.0 - args.fee_roundtrip

        rows.append(
            {
                "period": period.period,
                "scenario": scenario,
                "signal_timestamp": df.index[signal_i],
                "entry_timestamp": df.index[entry_i],
                "exit_timestamp": df.index[exit_i],
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "net_return": float(net_return),
                "exit_reason": exit_reason,
                "holding_bars": int(exit_i - entry_i + 1),
                "month": str(df.iloc[signal_i]["month"]),
                "hour": int(df.iloc[signal_i]["hour"]),
                "dayofweek": int(df.iloc[signal_i]["dayofweek"]),
            }
        )

        if not args.allow_overlap:
            next_available_i = exit_i + cooldown + 1

    return pd.DataFrame(rows)


def longest_losing_streak(returns: Iterable[float]) -> int:
    longest = 0
    current = 0
    for value in returns:
        if value <= 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def summarize_trades(trades: pd.DataFrame) -> Dict[str, object]:
    if trades.empty:
        return {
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
    gp = float(returns[returns > 0].sum())
    gl = float(-returns[returns < 0].sum())
    return {
        "total_trades": int(len(trades)),
        "win_rate": float((returns > 0).mean()),
        "net_expectancy": float(returns.mean()),
        "median_trade_return": float(np.median(returns)),
        "total_net_pnl": float(returns.sum()),
        "gross_profit": gp,
        "gross_loss": gl,
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
        "longest_losing_streak": longest_losing_streak(returns),
        "average_holding_bars": float(trades["holding_bars"].mean()),
        "sharpe_like": sharpe_like(returns),
    }


def choose_candidates(queue: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    tiers = set(parse_csv(args.tiers))
    symbols = set(s.upper() for s in parse_csv(args.symbols)) if args.symbols else None
    timeframes = set(parse_csv(args.timeframes)) if args.timeframes else None

    selected = queue.copy()
    if tiers:
        selected = selected[selected["validation_tier"].astype(str).isin(tiers)].copy()
    if symbols is not None:
        selected = selected[selected["symbol"].astype(str).str.upper().isin(symbols)].copy()
    if timeframes is not None:
        selected = selected[selected["timeframe"].astype(str).isin(timeframes)].copy()

    selected["tier_rank"] = selected["validation_tier"].map(tier_rank).fillna(99)
    selected["near_miss_score"] = pd.to_numeric(selected["near_miss_score"], errors="coerce").fillna(-999.0)
    selected = selected.sort_values(
        ["tier_rank", "near_miss_score", "median_fold_expectancy", "aggregate_profit_factor", "total_trades"],
        ascending=[True, False, False, False, False],
    )

    keep_rows: List[int] = []
    by_family: Dict[Tuple[str, str, str], int] = {}
    by_symbol_tf: Dict[Tuple[str, str], int] = {}
    for idx, row in selected.iterrows():
        key_family = (str(row["symbol"]), str(row["timeframe"]), str(row["family"]))
        key_symbol_tf = (str(row["symbol"]), str(row["timeframe"]))
        if by_family.get(key_family, 0) >= args.max_per_symbol_timeframe_family:
            continue
        if by_symbol_tf.get(key_symbol_tf, 0) >= args.max_per_symbol_timeframe:
            continue
        keep_rows.append(idx)
        by_family[key_family] = by_family.get(key_family, 0) + 1
        by_symbol_tf[key_symbol_tf] = by_symbol_tf.get(key_symbol_tf, 0) + 1
        if len(keep_rows) >= args.max_candidates:
            break
    out = selected.loc[keep_rows].copy()
    return out


def candidate_id(row: pd.Series) -> str:
    return f"{row['symbol']}|{row['timeframe']}|{row['scan_dir']}|{row['hypothesis_id']}"


def build_decision_table(summary: pd.DataFrame, selected: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    neutral = summary[summary["scenario"] == "neutral"].copy()
    if neutral.empty:
        return pd.DataFrame()

    def period_lookup(frame: pd.DataFrame, period_name: str, field: str) -> float:
        rows = frame[frame["period"] == period_name]
        if rows.empty:
            return np.nan
        return float(rows.iloc[0][field])

    decision_rows: List[Dict[str, object]] = []
    for cid, g in neutral.groupby("candidate_id", dropna=False):
        base_info = g.iloc[0].to_dict()
        holdout_row = g[g["period"] == "post_scan_holdout"]
        if holdout_row.empty:
            holdout_row = g[g["period"] == "last_30pct_holdout"]
        scan_row = g[g["period"] == "original_scan_test_span"]
        if scan_row.empty:
            scan_row = g[g["period"].str.contains("scan_fold_", na=False)]

        holdout_trades = int(holdout_row["total_trades"].sum()) if not holdout_row.empty else 0
        holdout_gp = float(holdout_row["gross_profit"].sum()) if not holdout_row.empty else 0.0
        holdout_gl = float(holdout_row["gross_loss"].sum()) if not holdout_row.empty else 0.0
        holdout_pf = (holdout_gp / holdout_gl) if holdout_gl > 0 else (np.inf if holdout_gp > 0 else 0.0)
        holdout_exp = float(holdout_row["total_net_pnl"].sum() / holdout_trades) if holdout_trades > 0 else 0.0
        holdout_dd = float(holdout_row["max_drawdown"].min()) if not holdout_row.empty else 0.0

        scan_trades = int(scan_row["total_trades"].sum()) if not scan_row.empty else 0
        scan_gp = float(scan_row["gross_profit"].sum()) if not scan_row.empty else 0.0
        scan_gl = float(scan_row["gross_loss"].sum()) if not scan_row.empty else 0.0
        scan_pf = (scan_gp / scan_gl) if scan_gl > 0 else (np.inf if scan_gp > 0 else 0.0)
        scan_exp = float(scan_row["total_net_pnl"].sum() / scan_trades) if scan_trades > 0 else np.nan

        if holdout_trades < args.min_holdout_trades:
            decision = "INSUFFICIENT_SAMPLE"
        elif (holdout_exp > 0) and (holdout_pf >= args.strong_pf_threshold) and (abs(holdout_dd) <= args.max_abs_holdout_drawdown):
            decision = "PASS_STRONG"
        elif (holdout_exp > 0) and (holdout_pf >= args.watch_pf_threshold):
            decision = "PASS_WATCH"
        else:
            decision = "REJECT"

        decision_rows.append(
            {
                "candidate_id": cid,
                "symbol": base_info["symbol"],
                "timeframe": base_info["timeframe"],
                "family": base_info["family"],
                "validation_tier": base_info["validation_tier"],
                "hypothesis_id": base_info["hypothesis_id"],
                "rule": base_info["rule"],
                "tp": base_info["tp"],
                "sl": base_info["sl"],
                "max_hold_bars": base_info["max_hold_bars"],
                "scan_test_trades": scan_trades,
                "scan_test_expectancy": scan_exp,
                "scan_test_profit_factor": scan_pf,
                "holdout_trades": holdout_trades,
                "holdout_expectancy": holdout_exp,
                "holdout_profit_factor": holdout_pf,
                "holdout_max_drawdown": holdout_dd,
                "expectancy_delta_holdout_minus_scan": holdout_exp - scan_exp if np.isfinite(scan_exp) else np.nan,
                "profit_factor_delta_holdout_minus_scan": holdout_pf - scan_pf if np.isfinite(scan_pf) else np.nan,
                "near_miss_score": base_info.get("near_miss_score", np.nan),
                "decision": decision,
            }
        )

    out = pd.DataFrame(decision_rows)
    if out.empty:
        return out
    out["tier_rank"] = out["validation_tier"].map(tier_rank).fillna(99)
    out["decision_rank"] = out["decision"].map(
        {"PASS_STRONG": 0, "PASS_WATCH": 1, "INSUFFICIENT_SAMPLE": 2, "REJECT": 3}
    ).fillna(9)
    out = out.sort_values(
        ["decision_rank", "tier_rank", "holdout_profit_factor", "holdout_expectancy", "holdout_trades"],
        ascending=[True, True, False, False, False],
    ).drop(columns=["tier_rank", "decision_rank"])

    # Keep only candidates that are still in the selected set.
    valid_ids = set(selected["candidate_id"])
    return out[out["candidate_id"].isin(valid_ids)].copy()


def write_report(path: Path, selected: pd.DataFrame, summary: pd.DataFrame, decisions: pd.DataFrame) -> None:
    ensure_dir(path.parent)

    def table(frame: pd.DataFrame, cols: List[str], max_rows: int = 20) -> str:
        if frame.empty:
            return "_No rows._"
        view = frame.loc[:, cols].head(max_rows).copy()
        rendered = []
        for _, row in view.iterrows():
            vals = []
            for col in cols:
                value = row[col]
                if isinstance(value, float):
                    vals.append(f"{value:.6f}")
                else:
                    vals.append(str(value))
            rendered.append(vals)
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(vals) + " |" for vals in rendered]
        return "\n".join([header, sep, *body])

    decision_counts = decisions["decision"].value_counts().rename_axis("decision").reset_index(name="rows") if not decisions.empty else pd.DataFrame()
    lines = [
        "# Near-Miss Queue Validation",
        "",
        f"- Candidates selected: {len(selected):,}",
        f"- Summary rows: {len(summary):,}",
        f"- Decisions rows: {len(decisions):,}",
        "",
        "## Decision Counts",
        "",
        table(decision_counts, ["decision", "rows"], max_rows=10),
        "",
        "## Top Pass/Watch",
        "",
        table(
            decisions[decisions["decision"].isin(["PASS_STRONG", "PASS_WATCH"])],
            [
                "symbol",
                "timeframe",
                "family",
                "validation_tier",
                "hypothesis_id",
                "holdout_trades",
                "holdout_expectancy",
                "holdout_profit_factor",
                "holdout_max_drawdown",
                "decision",
            ],
            max_rows=25,
        ),
        "",
        "## Top Rejects By Score",
        "",
        table(
            decisions[decisions["decision"] == "REJECT"],
            [
                "symbol",
                "timeframe",
                "family",
                "validation_tier",
                "hypothesis_id",
                "holdout_trades",
                "holdout_expectancy",
                "holdout_profit_factor",
                "near_miss_score",
            ],
            max_rows=25,
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)

    if not args.queue_csv.exists():
        raise FileNotFoundError(args.queue_csv)

    queue = pd.read_csv(args.queue_csv)
    if queue.empty:
        raise SystemExit("Queue is empty.")

    selected = choose_candidates(queue, args)
    if selected.empty:
        raise SystemExit("No candidates selected after filters.")
    selected["candidate_id"] = selected.apply(candidate_id, axis=1)

    summary_rows: List[Dict[str, object]] = []
    monthly_rows: List[Dict[str, object]] = []
    trade_frames: List[pd.DataFrame] = []
    config_cache: Dict[str, dict] = {}

    groups = selected.groupby(["features", "scan_dir", "symbol", "timeframe"], dropna=False)
    logging.info("Selected candidates: %d", len(selected))
    logging.info("Feature groups to process: %d", groups.ngroups)

    for (features, scan_dir, symbol, timeframe), group in groups:
        feature_path = Path(str(features))
        if not feature_path.exists():
            fallback = Path("data/labels") / f"{str(symbol).lower()}_{timeframe}_labeled.parquet"
            if fallback.exists():
                feature_path = fallback
            else:
                logging.warning("Skipping group %s %s: missing features %s", symbol, timeframe, feature_path)
                continue

        logging.info("Loading %s %s from %s", symbol, timeframe, feature_path)
        df = load_feature_frame(feature_path)

        if scan_dir not in config_cache:
            config_cache[scan_dir] = read_scan_config(args.reports_dir, str(scan_dir))
        periods = period_specs_from_config(df, config_cache[scan_dir])
        scenarios = [s for s in parse_csv(args.scenarios) if s]
        if not scenarios:
            scenarios = ["neutral"]

        for _, row in group.iterrows():
            try:
                hyp = HypothesisLite(
                    hypothesis_id=str(row["hypothesis_id"]),
                    family=str(row["family"]),
                    side=str(row.get("side", "long")),
                    tp=float(row["tp"]),
                    sl=float(row["sl"]),
                    max_hold_bars=int(row["max_hold_bars"]),
                    params=parse_params(row.get("params_json", "{}")),
                    rule=str(row.get("rule", "")),
                )
                signal_mask = build_signal_mask(df, hyp)
            except Exception as exc:  # noqa: BLE001
                logging.warning("Skipping candidate %s (%s %s): %s", row["hypothesis_id"], symbol, timeframe, exc)
                continue

            cid = row["candidate_id"]
            base = {
                "candidate_id": cid,
                "symbol": symbol,
                "timeframe": timeframe,
                "scan_dir": scan_dir,
                "validation_tier": row.get("validation_tier", ""),
                "near_miss_score": float(row.get("near_miss_score", np.nan)),
                "hypothesis_id": hyp.hypothesis_id,
                "family": hyp.family,
                "rule": hyp.rule,
                "tp": hyp.tp,
                "sl": hyp.sl,
                "max_hold_bars": hyp.max_hold_bars,
                "signal_rows_total": int(signal_mask.sum()),
            }

            for scenario in scenarios:
                for period in periods:
                    trades = simulate_trades(df, signal_mask, hyp, period, args, scenario)
                    metrics = summarize_trades(trades)
                    summary_rows.append(
                        {
                            **base,
                            "scenario": scenario,
                            "period": period.period,
                            "period_start": period.start,
                            "period_end": period.end,
                            **metrics,
                        }
                    )
                    if scenario == "neutral" and period.period in {"full_available_data", "post_scan_holdout", "last_30pct_holdout"} and not trades.empty:
                        for month, month_df in trades.groupby("month", dropna=False):
                            month_metrics = summarize_trades(month_df)
                            monthly_rows.append(
                                {
                                    "candidate_id": cid,
                                    "symbol": symbol,
                                    "timeframe": timeframe,
                                    "family": hyp.family,
                                    "hypothesis_id": hyp.hypothesis_id,
                                    "period": period.period,
                                    "month": month,
                                    **month_metrics,
                                }
                            )
                    if args.save_trades and not trades.empty:
                        tmp = trades.copy()
                        for key, value in base.items():
                            tmp[key] = value
                        trade_frames.append(tmp)

    summary = pd.DataFrame(summary_rows)
    monthly = pd.DataFrame(monthly_rows)
    decisions = build_decision_table(summary, selected, args) if not summary.empty else pd.DataFrame()

    selected.to_csv(args.output_dir / "selected_candidates.csv", index=False)
    summary.to_csv(args.output_dir / "validation_period_summary.csv", index=False)
    monthly.to_csv(args.output_dir / "validation_monthly_summary.csv", index=False)
    decisions.to_csv(args.output_dir / "validation_decisions.csv", index=False)
    if args.save_trades:
        trades_all = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame()
        trades_all.to_parquet(args.output_dir / "validation_trades.parquet", index=False)
    write_report(args.output_dir / "VALIDATION_REPORT.md", selected, summary, decisions)

    logging.info("Saved selected candidates to %s", args.output_dir / "selected_candidates.csv")
    logging.info("Saved period summary to %s", args.output_dir / "validation_period_summary.csv")
    logging.info("Saved decisions to %s", args.output_dir / "validation_decisions.csv")
    if not decisions.empty:
        logging.info(
            "\nTop decisions:\n%s",
            decisions[
                [
                    "symbol",
                    "timeframe",
                    "family",
                    "validation_tier",
                    "hypothesis_id",
                    "holdout_trades",
                    "holdout_expectancy",
                    "holdout_profit_factor",
                    "decision",
                ]
            ]
            .head(20)
            .to_string(index=False),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
