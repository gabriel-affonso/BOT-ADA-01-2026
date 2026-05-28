#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilities for the Conditional Edge Discovery research phase."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    interval_to_minutes,
    load_numbered_module,
    max_drawdown_from_returns,
    profit_factor,
    sharpe_like,
)


ROOT = Path(__file__).resolve().parent
REPORT_DIR = ROOT / "reports" / "conditional_edge"
LABEL_DIR = ROOT / "data" / "labels"
RAW_DIR = ROOT / "data" / "raw" / "binance" / "spot"
DEFAULT_TIMEFRAMES = ["5m", "15m"]


@dataclass(frozen=True)
class CandidateSpec:
    candidate_id: str
    source: str
    symbol: str
    timeframe: str
    family: str
    hypothesis_id: str
    rule: str
    side: str
    tp: float
    sl: float
    max_hold_bars: int
    params: Dict[str, object]
    score: float = 0.0


def parse_csv(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [x.strip().upper() for x in raw.split(",") if x.strip()]


def available_symbols(timeframes: Sequence[str] = DEFAULT_TIMEFRAMES) -> List[str]:
    symbols = set()
    for path in LABEL_DIR.glob("*_labeled.parquet"):
        name = path.name.lower()
        for tf in timeframes:
            suffix = f"_{tf}_labeled.parquet"
            if name.endswith(suffix):
                symbols.add(path.name[: -len(suffix)].upper())
    return sorted(symbols)


def label_path(symbol: str, timeframe: str) -> Path:
    return LABEL_DIR / f"{symbol.lower()}_{timeframe}_labeled.parquet"


def raw_path(symbol: str, timeframe: str) -> Path:
    return RAW_DIR / symbol.upper() / timeframe / f"{symbol.upper()}_{timeframe}_klines.parquet"


def load_labeled(symbol: str, timeframe: str, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    path = label_path(symbol, timeframe)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path, columns=list(columns) if columns else None)
    return normalize_time_index(df)


def normalize_time_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if isinstance(out.index, pd.DatetimeIndex):
        idx = pd.to_datetime(out.index, utc=True)
    elif "open_time" in out.columns:
        idx = pd.to_datetime(out["open_time"], utc=True, errors="coerce")
    elif "timestamp" in out.columns:
        idx = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    else:
        raise ValueError("Expected DatetimeIndex, open_time, or timestamp.")
    out = out.loc[~pd.isna(idx)].copy()
    out.index = pd.DatetimeIndex(idx[~pd.isna(idx)])
    out.index.name = "timestamp"
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def safe_qcut(series: pd.Series, labels: Sequence[str]) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    try:
        return pd.qcut(s, q=len(labels), labels=labels, duplicates="drop").astype("object")
    except ValueError:
        return pd.Series(["unknown"] * len(s), index=s.index, dtype="object")


def bucket_numeric(series: pd.Series, low: float, high: float, labels: Tuple[str, str, str]) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    return pd.Series(
        np.select([s <= low, s >= high], [labels[0], labels[2]], default=labels[1]),
        index=s.index,
        dtype="object",
    ).where(s.notna(), "unknown")


def build_regime_frame(symbol: str, timeframe: str, universe_returns: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "num_trades",
        "ret_5m",
        "ret_15m",
        "ret_30m",
        "ret_60m",
        "ret_120m",
        "ret_240m",
        "atr_pct_14",
        "atr_pct_60",
        "realized_vol_30",
        "realized_vol_60",
        "realized_vol_240",
        "vol_expansion_30_120",
        "bb_width_20",
        "bb_width_60",
        "dist_ema_21",
        "dist_ema_50",
        "ema_21_slope_5m",
        "ema_50_slope_5m",
        "rsi_14",
        "rsi_21",
        "rel_volume_30",
        "rel_volume_60",
        "range_position_60",
        "breakout_high_60",
        "breakout_low_60",
        "btc_close",
        "btc_ret_5m",
        "btc_ret_15m",
        "btc_ret_60m",
        "btc_ret_240m",
        "btc_trend_regime",
        "eth_close",
        "eth_ret_5m",
        "eth_ret_15m",
        "eth_ret_60m",
        "eth_ret_240m",
        "eth_trend_regime",
        "asset_vol_regime",
        "asset_trend_regime_fast",
        "asset_trend_regime_slow",
        "asset_compression_regime",
    ]
    existing = pd.read_parquet(label_path(symbol, timeframe), columns=None).columns
    use_cols = [c for c in cols if c in existing]
    df = load_labeled(symbol, timeframe, columns=use_cols)
    out = pd.DataFrame(index=df.index)
    out["symbol"] = symbol.upper()
    out["timeframe"] = timeframe
    for col in use_cols:
        out[col] = pd.to_numeric(df[col], errors="coerce")

    close = out["close"]
    ret = close.pct_change()
    out["realized_vol"] = out.get("realized_vol_60", ret.rolling(60, min_periods=30).std())
    out["atr_relative"] = out.get("atr_pct_14", (out["high"] - out["low"]) / close.replace(0, np.nan))
    out["volume_relative"] = out.get("rel_volume_60", out["volume"] / out["volume"].rolling(60, min_periods=30).mean())
    out["trend_local"] = out.get("ema_21_slope_5m", close.pct_change(12))
    out["btc_trend"] = out.get("btc_ret_240m", pd.Series(np.nan, index=out.index))
    out["eth_trend"] = out.get("eth_ret_240m", pd.Series(np.nan, index=out.index))
    out["corr_btc_60"] = ret.rolling(60, min_periods=30).corr(out.get("btc_ret_5m", pd.Series(np.nan, index=out.index)))
    out["relative_strength_btc_60"] = out.get("ret_60m", close.pct_change(12)) - out.get("btc_ret_60m", 0.0)
    out["vol_compression"] = out["realized_vol"] / out.get("realized_vol_240", out["realized_vol"].rolling(240, min_periods=120).median())
    out["hour_utc"] = out.index.hour
    out["day_of_week"] = out.index.dayofweek
    out["liquidity_proxy"] = np.log1p(out.get("quote_volume", out["volume"] * close))
    out["ema_distance"] = out.get("dist_ema_21", close / close.ewm(span=21, adjust=False).mean() - 1.0)
    rsi = out.get("rsi_14", pd.Series(np.nan, index=out.index))
    out["rsi_bucket"] = pd.cut(
        rsi,
        bins=[-np.inf, 30, 45, 55, 70, np.inf],
        labels=["oversold", "soft", "neutral", "firm", "overbought"],
    ).astype("object").fillna("unknown")
    for window in [5, 15, 30, 60, 120, 240]:
        col = f"ret_{window}m"
        out[f"recent_return_{window}m"] = out[col] if col in out.columns else close.pct_change(max(1, window // interval_to_minutes(timeframe)))
    roll_max = close.rolling(120, min_periods=30).max()
    out["local_drawdown"] = close / roll_max - 1.0
    out["breakout_range_condition"] = np.select(
        [out.get("breakout_high_60", 0).fillna(0) >= 1, out.get("breakout_low_60", 0).fillna(0) >= 1],
        ["breakout_up", "breakout_down"],
        default=np.where(out.get("range_position_60", 0.5).between(0.35, 0.65), "range_mid", "range_edge"),
    )

    if universe_returns is not None and not universe_returns.empty and symbol.upper() in universe_returns.columns:
        aligned = universe_returns.reindex(out.index)
        out["relative_strength_universe_60"] = aligned[symbol.upper()] - aligned.median(axis=1)
        out["universe_return_rank_pct"] = aligned.rank(axis=1, pct=True)[symbol.upper()]
    else:
        out["relative_strength_universe_60"] = np.nan
        out["universe_return_rank_pct"] = np.nan

    out["volatility_bucket"] = safe_qcut(out["realized_vol"], ["low_vol", "mid_vol", "high_vol"])
    out["atr_bucket"] = safe_qcut(out["atr_relative"], ["low_atr", "mid_atr", "high_atr"])
    out["volume_bucket"] = bucket_numeric(out["volume_relative"], 0.8, 1.3, ("low_volume", "normal_volume", "high_volume"))
    out["btc_trend_bucket"] = bucket_numeric(out["btc_trend"], -0.002, 0.002, ("btc_down", "btc_flat", "btc_up"))
    out["eth_trend_bucket"] = bucket_numeric(out["eth_trend"], -0.002, 0.002, ("eth_down", "eth_flat", "eth_up"))
    out["corr_btc_bucket"] = bucket_numeric(out["corr_btc_60"], 0.2, 0.7, ("low_btc_corr", "mid_btc_corr", "high_btc_corr"))
    out["rs_btc_bucket"] = bucket_numeric(out["relative_strength_btc_60"], -0.002, 0.002, ("weak_vs_btc", "neutral_vs_btc", "strong_vs_btc"))
    out["rs_universe_bucket"] = bucket_numeric(out["relative_strength_universe_60"], -0.001, 0.001, ("weak_vs_universe", "neutral_vs_universe", "strong_vs_universe"))
    out["vol_state"] = bucket_numeric(out["vol_compression"], 0.75, 1.25, ("compression", "normal_vol_state", "expansion"))
    out["liquidity_bucket"] = safe_qcut(out["liquidity_proxy"], ["low_liquidity", "mid_liquidity", "high_liquidity"])
    out["ema_distance_bucket"] = bucket_numeric(out["ema_distance"], -0.004, 0.004, ("below_ema", "near_ema", "above_ema"))
    out["drawdown_bucket"] = bucket_numeric(out["local_drawdown"], -0.04, -0.01, ("deep_drawdown", "mild_drawdown", "near_high"))
    return out.reset_index()


def load_regime_dataset(path: Path = REPORT_DIR / "regime_dataset.parquet") -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run 30_build_market_regime_dataset.py first.")
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def load_strategy_module():
    return load_numbered_module(ROOT / "16_scan_strategy_families.py", "strategy_family_scan_for_conditional_edge")


def _candidate_rows_from(path: Path, source: str, max_rows: int) -> List[CandidateSpec]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if df.empty:
        return []
    if "near_miss_score" in df.columns:
        df = df.sort_values("near_miss_score", ascending=False)
    elif "score" in df.columns:
        df = df.sort_values("score", ascending=False)
    rows: List[CandidateSpec] = []
    for _, row in df.head(max_rows).iterrows():
        params = {}
        raw_params = row.get("params_json")
        if isinstance(raw_params, str) and raw_params.strip():
            try:
                params = json.loads(raw_params)
            except json.JSONDecodeError:
                params = {}
        symbol = str(row.get("symbol", "")).upper()
        timeframe = str(row.get("timeframe", ""))
        hyp_id = str(row.get("hypothesis_id", row.get("candidate_id", "")))
        if not symbol or not timeframe or not hyp_id:
            continue
        rows.append(
            CandidateSpec(
                candidate_id=f"{source}|{symbol}|{timeframe}|{hyp_id}",
                source=source,
                symbol=symbol,
                timeframe=timeframe,
                family=str(row.get("family", row.get("strategy", "unknown"))),
                hypothesis_id=hyp_id,
                rule=str(row.get("rule", "")),
                side=str(row.get("side", "long")),
                tp=float(row.get("tp", 0.01) or 0.01),
                sl=float(row.get("sl", 0.005) or 0.005),
                max_hold_bars=int(row.get("max_hold_bars", 12) or 12),
                params=params,
                score=float(row.get("near_miss_score", row.get("score", 0.0)) or 0.0),
            )
        )
    return rows


def load_candidate_specs(max_per_source: int = 80) -> List[CandidateSpec]:
    paths = [
        (ROOT / "reports" / "exploratory_near_misses" / "near_miss_validation_queue.csv", "near_miss"),
        (ROOT / "reports" / "CONSOLIDATED_EDGE_CANDIDATES.csv", "consolidated"),
        (ROOT / "reports" / "top20_edge_candidates_consolidated.csv", "top20"),
    ]
    candidates: List[CandidateSpec] = []
    for path, source in paths:
        candidates.extend(_candidate_rows_from(path, source, max_per_source))
    for path in sorted((ROOT / "reports").glob("strategy_family_scan_net_cross_temporal_top20_*/*strategy_family_scan_results.csv")):
        candidates.extend(_candidate_rows_from(path, f"scan:{path.parent.name}", max(5, max_per_source // 8)))
    seen = set()
    unique = []
    for c in sorted(candidates, key=lambda x: x.score, reverse=True):
        key = (c.symbol, c.timeframe, c.hypothesis_id, c.tp, c.sl, c.max_hold_bars)
        if key in seen:
            continue
        if label_path(c.symbol, c.timeframe).exists():
            unique.append(c)
            seen.add(key)
    return unique


def candidate_trades(
    candidates: Sequence[CandidateSpec],
    max_candidates: int = 200,
    roundtrip_fee: float = 0.002,
    slippage: float = 0.0,
    spread_proxy: float = 0.0,
) -> pd.DataFrame:
    scanner = load_strategy_module()
    rows: List[pd.DataFrame] = []
    by_stf: Dict[Tuple[str, str], List[CandidateSpec]] = {}
    for cand in candidates[:max_candidates]:
        by_stf.setdefault((cand.symbol, cand.timeframe), []).append(cand)

    args = argparse.Namespace(entry_delay=1, roundtrip_fee=roundtrip_fee, slippage=slippage, spread_proxy=spread_proxy)
    for (symbol, timeframe), group in by_stf.items():
        df = scanner.load_feature_frame(label_path(symbol, timeframe), None, None)
        df = scanner.add_scanner_features(df, [20, 60])
        hypotheses = [
            scanner.make_hypothesis(c.family, c.side, c.tp, c.sl, c.max_hold_bars, c.params, c.rule)
            for c in group
            if c.params
        ]
        if not hypotheses:
            continue
        outcomes = scanner.precompute_outcomes(df, scanner.outcome_specs(hypotheses), args)
        timestamp_values = pd.Series(df.index, index=np.arange(len(df)))
        for cand, hyp in zip([c for c in group if c.params], hypotheses):
            try:
                signal_mask = scanner.build_signal_mask(df, hyp)
            except Exception:
                continue
            returns, holding_bars = outcomes[(hyp.side, hyp.tp, hyp.sl, hyp.max_hold_bars)]
            idx = np.flatnonzero(signal_mask & np.isfinite(returns))
            idx = scanner.select_non_overlapping(idx, holding_bars, args.entry_delay)
            if len(idx) == 0:
                continue
            part = pd.DataFrame(
                {
                    "timestamp": timestamp_values.loc[idx].to_numpy(),
                    "candidate_id": cand.candidate_id,
                    "source": cand.source,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "family": cand.family,
                    "hypothesis_id": cand.hypothesis_id,
                    "rule": cand.rule,
                    "tp": cand.tp,
                    "sl": cand.sl,
                    "max_hold_bars": cand.max_hold_bars,
                    "net_return": returns[idx],
                    "holding_bars": holding_bars[idx],
                }
            )
            rows.append(part)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out["month"] = out["timestamp"].dt.to_period("M").astype(str)
    out["date"] = out["timestamp"].dt.date.astype(str)
    return out.sort_values(["timestamp", "candidate_id"]).reset_index(drop=True)


def metrics_from_trade_frame(df: pd.DataFrame, return_col: str = "net_return") -> Dict[str, float]:
    rets = pd.to_numeric(df.get(return_col, pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(float)
    if len(rets) == 0:
        return empty_metrics()
    sorted_rets = np.sort(rets)[::-1]
    drop_n = max(1, int(math.ceil(len(rets) * 0.05)))
    trimmed = np.delete(rets, np.argsort(rets)[-drop_n:]) if len(rets) > drop_n else np.array([], dtype=float)
    by_day = df.assign(_r=rets).groupby("date")["_r"].sum() if "date" in df.columns and len(df) == len(rets) else pd.Series(dtype=float)
    by_month = df.assign(_r=rets).groupby("month")["_r"].sum() if "month" in df.columns and len(df) == len(rets) else pd.Series(dtype=float)
    return {
        "n_trades": int(len(rets)),
        "expectancy": float(np.mean(rets)),
        "profit_factor": float(profit_factor(rets)),
        "win_rate": float(np.mean(rets > 0)),
        "total_net_pnl": float(np.sum(rets)),
        "max_drawdown": float(max_drawdown_from_returns(rets)),
        "sharpe_like": float(sharpe_like(rets)),
        "profit_concentration_top5_pct": float(sorted_rets[: max(1, int(len(sorted_rets) * 0.05))].sum() / max(abs(rets.sum()), 1e-12)),
        "expectancy_without_top5_pct": float(np.mean(trimmed)) if len(trimmed) else 0.0,
        "positive_month_ratio": float((by_month > 0).mean()) if len(by_month) else 0.0,
        "positive_day_ratio": float((by_day > 0).mean()) if len(by_day) else 0.0,
        "active_days": int(by_day.shape[0]) if len(by_day) else 0,
        "active_months": int(by_month.shape[0]) if len(by_month) else 0,
    }


def empty_metrics() -> Dict[str, float]:
    return {
        "n_trades": 0,
        "expectancy": 0.0,
        "profit_factor": 0.0,
        "win_rate": 0.0,
        "total_net_pnl": 0.0,
        "max_drawdown": 0.0,
        "sharpe_like": 0.0,
        "profit_concentration_top5_pct": 0.0,
        "expectancy_without_top5_pct": 0.0,
        "positive_month_ratio": 0.0,
        "positive_day_ratio": 0.0,
        "active_days": 0,
        "active_months": 0,
    }


def conservative_status(metrics: Dict[str, float], min_trades: int = 80, min_months: int = 4) -> str:
    n = metrics["n_trades"]
    pf = metrics["profit_factor"] if np.isfinite(metrics["profit_factor"]) else 9.0
    concentration = metrics["profit_concentration_top5_pct"]
    if n < min_trades or metrics["active_months"] < min_months:
        return "REJECT"
    if metrics["expectancy"] <= 0 or pf < 1.08:
        return "REJECT"
    if metrics["expectancy_without_top5_pct"] <= 0 or concentration > 1.25:
        return "REJECT"
    if metrics["positive_month_ratio"] >= 0.58 and pf >= 1.18 and metrics["max_drawdown"] > -0.20:
        return "CONDITIONAL_GO"
    if metrics["positive_month_ratio"] >= 0.50 and pf >= 1.10:
        return "CONDITIONAL_WATCH"
    return "REJECT"


def write_report(path: Path, lines: Iterable[str]) -> None:
    ensure_dir(path.parent)
    path.write_text("\n".join(str(x) for x in lines) + "\n", encoding="utf-8")
