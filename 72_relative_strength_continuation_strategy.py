#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 72: frozen relative-strength continuation strategy.

This stage implements one disciplined hypothesis from the stage 71 post-mortem:
trade only the strongest liquid altcoin relative to BTC, ETH and the top-20
basket when the broad market is risk-on and the asset is in a high-volatility
trend state.

No aggTrades, meta-labeling, model scores, threshold search, or exit search are
used here. The ATR percentile thresholds are learned only from the discovery
block and then frozen for validation/holdout.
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


ROOT = Path(".")
FEATURE_DIR = ROOT / "data/features_cross_market"
REPORT_DIR = ROOT / "data/relative_strength_continuation/reports"
REPORT_PATH = ROOT / "RELATIVE_STRENGTH_CONTINUATION_REPORT.md"

TIMEFRAME = "30m"
TIMEFRAME_MINUTES = 30
LOOKBACK_BARS_4H = 8
EMA_SPAN = 48
ATR_WINDOW = 20
ATR_HIGH_Q = 0.80
ATR_LOW_Q = 0.20
STOP_ATR_MULTIPLE = 1.25
TOP_N = 20
REFERENCE_SYMBOLS = {"BTCUSDC", "ETHUSDC"}

COST_SCENARIOS = {
    "gross_no_cost": 0.0,
    "low_cost_8bps": 0.0008,
    "realistic_cost_15bps": 0.0015,
    "stress_cost_30bps": 0.0030,
}

BLOCKS = [
    ("discovery", 0.50),
    ("validation_a", 0.15),
    ("validation_b", 0.15),
    ("final_holdout", 0.20),
]

RANDOM_RUNS = 50
RANDOM_SEED = 72
MIN_TOTAL_TRADES = 200
MIN_FINAL_HOLDOUT_TRADES = 50


@dataclass(frozen=True)
class StrategySpec:
    name: str
    signal_type: str
    rank_col: str


STRATEGIES = [
    StrategySpec("relative_strength_continuation", "relative_high_atr", "relscore"),
    StrategySpec("absolute_high_atr_baseline", "absolute_high_atr", "ret_4h"),
    StrategySpec("simple_trend_baseline", "simple_trend", "ret_4h"),
    StrategySpec("low_atr_relative_baseline", "relative_low_atr", "relscore"),
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def symbol_from_path(path: Path, timeframe: str) -> str:
    match = re.match(r"([a-z0-9]+)_" + re.escape(timeframe) + r"_cross_market_features\.parquet$", path.name)
    if not match:
        raise ValueError(f"Could not parse symbol from {path}")
    return match.group(1).upper()


def to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.as_unit("ns")


def load_symbol_frame(symbol: str, timeframe: str) -> pd.DataFrame:
    path = FEATURE_DIR / f"{symbol.lower()}_{timeframe}_cross_market_features.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    required = ["open_time", "open", "high", "low", "close", "volume", "quote_volume"]
    df = pd.read_parquet(path)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    out = df[required].copy()
    out["open_time"] = to_utc(out["open_time"])
    out = out.dropna(subset=["open_time"]).sort_values("open_time").drop_duplicates("open_time", keep="last")
    for col in ["open", "high", "low", "close", "volume", "quote_volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["symbol"] = symbol
    return out.replace([np.inf, -np.inf], np.nan)


def discover_symbols(timeframe: str, symbols_arg: str | None) -> list[str]:
    if symbols_arg:
        symbols = [x.strip().upper() for x in symbols_arg.split(",") if x.strip()]
    else:
        pattern = f"*_{timeframe}_cross_market_features.parquet"
        symbols = [symbol_from_path(path, timeframe) for path in sorted(FEATURE_DIR.glob(pattern))]
    for ref in sorted(REFERENCE_SYMBOLS):
        if ref not in symbols:
            symbols.append(ref)
    return sorted(set(symbols))


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr20_abs"] = tr.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    out["atr20_pct"] = out["atr20_abs"] / close
    out["ema48"] = close.ewm(span=EMA_SPAN, adjust=False, min_periods=EMA_SPAN).mean()
    out["ret_4h"] = close / close.shift(LOOKBACK_BARS_4H) - 1.0
    out["dollar_volume_30d"] = out["quote_volume"].rolling(48 * 30, min_periods=48 * 7).sum().shift(1)
    return out.replace([np.inf, -np.inf], np.nan)


def build_panel(symbols: list[str], timeframe: str) -> pd.DataFrame:
    frames = []
    for symbol in symbols:
        try:
            frames.append(add_indicators(load_symbol_frame(symbol, timeframe)))
        except FileNotFoundError:
            logging.warning("Skipping missing symbol file: %s", symbol)
    if not frames:
        raise SystemExit("No input feature files found.")
    panel = pd.concat(frames, ignore_index=True).sort_values(["open_time", "symbol"]).reset_index(drop=True)
    have_refs = set(panel["symbol"].unique()) & REFERENCE_SYMBOLS
    if have_refs != REFERENCE_SYMBOLS:
        raise SystemExit(f"Missing reference symbols: {sorted(REFERENCE_SYMBOLS - have_refs)}")
    return panel


def assign_time_blocks(timestamps: pd.Series) -> pd.Series:
    unique_times = pd.Series(pd.to_datetime(timestamps.dropna().unique(), utc=True)).sort_values().reset_index(drop=True)
    labels = pd.Series(index=unique_times, dtype="object")
    start = 0
    total = len(unique_times)
    for idx, (name, frac) in enumerate(BLOCKS):
        end = total if idx == len(BLOCKS) - 1 else start + int(round(total * frac))
        labels.iloc[start:end] = name
        start = end
    mapping = dict(zip(unique_times, labels))
    return pd.to_datetime(timestamps, utc=True).map(mapping).astype("object")


def add_cross_sectional_features(panel: pd.DataFrame, top_n: int) -> pd.DataFrame:
    out = panel.copy()
    out["temporal_block"] = assign_time_blocks(out["open_time"])
    out["volume_rank"] = out.groupby("open_time")["dollar_volume_30d"].rank(method="first", ascending=False)
    out["in_liquid_universe"] = out["volume_rank"].le(top_n) | out["symbol"].isin(REFERENCE_SYMBOLS)

    eligible_for_basket = out[out["in_liquid_universe"]].copy()
    basket = eligible_for_basket.groupby("open_time")["ret_4h"].mean().rename("basket_ret_4h")
    out = out.merge(basket, on="open_time", how="left")

    ref = out[out["symbol"].isin(REFERENCE_SYMBOLS)][["open_time", "symbol", "close", "open", "ema48", "ret_4h"]].copy()
    ref_wide = ref.pivot(index="open_time", columns="symbol", values=["close", "open", "ema48", "ret_4h"])
    ref_wide.columns = [f"{symbol.lower()}_{field}" for field, symbol in ref_wide.columns]
    ref_wide = ref_wide.reset_index()
    out = out.merge(ref_wide, on="open_time", how="left")

    out["market_gate"] = (out["btcusdc_close"] > out["btcusdc_ema48"]) & (out["ethusdc_close"] > out["ethusdc_ema48"])
    out["relscore"] = out["ret_4h"] - out[["btcusdc_ret_4h", "ethusdc_ret_4h", "basket_ret_4h"]].max(axis=1)
    return out.replace([np.inf, -np.inf], np.nan)


def frozen_atr_thresholds(panel: pd.DataFrame) -> pd.DataFrame:
    discovery = panel[panel["temporal_block"].eq("discovery")].copy()
    rows = []
    for symbol, group in discovery.groupby("symbol"):
        values = pd.to_numeric(group["atr20_pct"], errors="coerce").dropna()
        if len(values) < 100:
            continue
        rows.append(
            {
                "symbol": symbol,
                "atr_low_q20": float(values.quantile(ATR_LOW_Q)),
                "atr_high_q80": float(values.quantile(ATR_HIGH_Q)),
                "discovery_rows": int(len(values)),
            }
        )
    thresholds = pd.DataFrame(rows)
    if thresholds.empty:
        raise SystemExit("Could not build frozen ATR thresholds from discovery block.")
    return thresholds


def add_signal_flags(panel: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    out = panel.merge(thresholds, on="symbol", how="left")
    tradable = ~out["symbol"].isin(REFERENCE_SYMBOLS)
    common = (
        tradable
        & out["in_liquid_universe"].fillna(False)
        & out["market_gate"].fillna(False)
        & (out["close"] > out["ema48"])
        & out["atr20_abs"].gt(0)
        & out["ret_4h"].notna()
        & out["basket_ret_4h"].notna()
        & out["btcusdc_ret_4h"].notna()
        & out["ethusdc_ret_4h"].notna()
    )
    out["flag_relative_high_atr"] = common & out["atr20_pct"].ge(out["atr_high_q80"]) & out["relscore"].gt(0)
    out["flag_absolute_high_atr"] = common & out["atr20_pct"].ge(out["atr_high_q80"])
    out["flag_simple_trend"] = common & out["ret_4h"].gt(0)
    out["flag_relative_low_atr"] = common & out["atr20_pct"].le(out["atr_low_q20"]) & out["relscore"].gt(0)
    return out


def best_signal_by_time(panel: pd.DataFrame, spec: StrategySpec) -> pd.DataFrame:
    flag_col = f"flag_{spec.signal_type}"
    subset = panel[panel[flag_col].fillna(False)].copy()
    if subset.empty:
        return subset
    subset["score"] = pd.to_numeric(subset[spec.rank_col], errors="coerce")
    subset = subset.dropna(subset=["score"])
    idx = subset.groupby("open_time")["score"].idxmax()
    return subset.loc[idx].sort_values("open_time").reset_index(drop=True)


def make_lookup(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[pd.Timestamp, int]]:
    times = pd.Series(pd.to_datetime(panel["open_time"].unique(), utc=True)).sort_values().reset_index(drop=True)
    time_index = {pd.Timestamp(ts): int(i) for i, ts in enumerate(times)}
    wide = panel.pivot(index="open_time", columns="symbol", values=["open", "high", "low", "close", "atr20_abs", "market_gate"])
    return wide.sort_index(), time_index


def wide_value(wide: pd.DataFrame, field: str, symbol: str, time: pd.Timestamp) -> float:
    try:
        return float(wide.loc[time, (field, symbol)])
    except KeyError:
        return np.nan


def market_gate_at(wide: pd.DataFrame, time: pd.Timestamp) -> bool:
    try:
        value = wide.loc[time, ("market_gate", "BTCUSDC")]
    except KeyError:
        return False
    return bool(value) if not pd.isna(value) else False


def benchmark_return(wide: pd.DataFrame, symbol: str, entry_time: pd.Timestamp, exit_time: pd.Timestamp) -> float:
    entry = wide_value(wide, "open", symbol, entry_time)
    exit_ = wide_value(wide, "close", symbol, exit_time)
    if not np.isfinite(entry) or not np.isfinite(exit_) or entry <= 0:
        return np.nan
    return exit_ / entry - 1.0


def basket_trade_return(
    wide: pd.DataFrame,
    panel: pd.DataFrame,
    entry_time: pd.Timestamp,
    exit_time: pd.Timestamp,
    top_n: int,
) -> float:
    universe = panel[(panel["open_time"].eq(entry_time)) & (panel["in_liquid_universe"])].copy()
    universe = universe.sort_values("volume_rank").head(top_n)
    rets = []
    for symbol in universe["symbol"].astype(str):
        value = benchmark_return(wide, symbol, entry_time, exit_time)
        if np.isfinite(value):
            rets.append(value)
    return float(np.mean(rets)) if rets else np.nan


def simulate_strategy(
    panel: pd.DataFrame,
    signals: pd.DataFrame,
    spec: StrategySpec,
    top_n: int,
    lookup: tuple[pd.DataFrame, dict[pd.Timestamp, int]] | None = None,
) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame()
    wide, time_index = lookup if lookup is not None else make_lookup(panel)
    times = list(wide.index)
    signal_map = {pd.Timestamp(row.open_time): row for row in signals.itertuples(index=False)}
    rows = []
    i = 0
    while i < len(times) - 1:
        signal_time = pd.Timestamp(times[i])
        signal = signal_map.get(signal_time)
        if signal is None:
            i += 1
            continue
        entry_i = i + 1
        if entry_i >= len(times):
            break
        entry_time = pd.Timestamp(times[entry_i])
        symbol = str(signal.symbol)
        entry_price = wide_value(wide, "open", symbol, entry_time)
        atr_entry = float(signal.atr20_abs)
        if not np.isfinite(entry_price) or not np.isfinite(atr_entry) or entry_price <= 0 or atr_entry <= 0:
            i += 1
            continue
        stop_price = entry_price - STOP_ATR_MULTIPLE * atr_entry
        timeout_i = min(entry_i + LOOKBACK_BARS_4H - 1, len(times) - 1)
        exit_i = timeout_i
        exit_reason = "timeout_240m"
        exit_price = wide_value(wide, "close", symbol, times[timeout_i])
        for j in range(entry_i, timeout_i + 1):
            current_time = pd.Timestamp(times[j])
            close_j = wide_value(wide, "close", symbol, current_time)
            if np.isfinite(close_j) and close_j <= stop_price:
                exit_i = j
                exit_reason = "atr_stop"
                exit_price = close_j
                break
            if j > entry_i and not market_gate_at(wide, current_time):
                exit_i = j
                exit_reason = "market_gate_off"
                exit_price = close_j
                break
        exit_time = pd.Timestamp(times[exit_i])
        if not np.isfinite(exit_price) or exit_price <= 0:
            i += 1
            continue
        gross = exit_price / entry_price - 1.0
        btc_ret = benchmark_return(wide, "BTCUSDC", entry_time, exit_time)
        eth_ret = benchmark_return(wide, "ETHUSDC", entry_time, exit_time)
        basket_ret = basket_trade_return(wide, panel, entry_time, exit_time, top_n)
        row = {
            "strategy_name": spec.name,
            "symbol": symbol,
            "signal_time": signal_time,
            "entry_time": entry_time,
            "exit_time": exit_time,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "bars_held": int(exit_i - entry_i + 1),
            "gross_return": gross,
            "btc_trade_return": btc_ret,
            "eth_trade_return": eth_ret,
            "basket_trade_return": basket_ret,
            "excess_vs_btc": gross - btc_ret if np.isfinite(btc_ret) else np.nan,
            "excess_vs_eth": gross - eth_ret if np.isfinite(eth_ret) else np.nan,
            "excess_vs_basket": gross - basket_ret if np.isfinite(basket_ret) else np.nan,
            "score": float(signal.score),
            "relscore": float(signal.relscore),
            "ret_4h": float(signal.ret_4h),
            "btc_ret_4h": float(signal.btcusdc_ret_4h),
            "eth_ret_4h": float(signal.ethusdc_ret_4h),
            "basket_ret_4h": float(signal.basket_ret_4h),
            "atr20_pct": float(signal.atr20_pct),
            "atr20_abs": atr_entry,
            "atr_high_q80": float(signal.atr_high_q80),
            "atr_low_q20": float(signal.atr_low_q20),
            "volume_rank": float(signal.volume_rank),
            "temporal_block": str(signal.temporal_block),
        }
        for cost_name, cost in COST_SCENARIOS.items():
            row[f"return_{cost_name}"] = gross - cost
        rows.append(row)
        i = max(exit_i + 1, i + 1)
    return pd.DataFrame(rows)


def random_signals(panel: pd.DataFrame, run_id: int, rng: np.random.Generator) -> pd.DataFrame:
    candidates = panel[
        (~panel["symbol"].isin(REFERENCE_SYMBOLS))
        & panel["in_liquid_universe"].fillna(False)
        & panel["market_gate"].fillna(False)
        & (panel["close"] > panel["ema48"])
        & panel["atr20_abs"].gt(0)
        & panel["ret_4h"].notna()
    ].copy()
    if candidates.empty:
        return candidates
    candidates["score"] = rng.random(len(candidates))
    idx = candidates.groupby("open_time")["score"].idxmax()
    out = candidates.loc[idx].copy()
    out["relscore"] = out["relscore"].fillna(0.0)
    out["random_run_id"] = run_id
    return out.sort_values("open_time").reset_index(drop=True)


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min())


def profit_factor(values: np.ndarray) -> float:
    gains = values[values > 0].sum()
    losses = values[values < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else np.nan
    return float(gains / abs(losses))


def top_profit_share(values: np.ndarray, n: int = 5) -> float:
    positives = values[values > 0]
    total = positives.sum()
    if total <= 0:
        return np.nan
    return float(np.sort(positives)[::-1][:n].sum() / total)


def summarize_values(values: Iterable[float], meta: dict) -> dict:
    clean = pd.to_numeric(pd.Series(list(values)), errors="coerce").dropna().to_numpy(float)
    wins = clean[clean > 0]
    losses = clean[clean < 0]
    return {
        **meta,
        "trades": int(len(clean)),
        "expectancy_mean": float(clean.mean()) if len(clean) else np.nan,
        "expectancy_median": float(np.median(clean)) if len(clean) else np.nan,
        "win_rate": float((clean > 0).mean()) if len(clean) else np.nan,
        "profit_factor": profit_factor(clean),
        "cumulative_return": float(clean.sum()) if len(clean) else 0.0,
        "max_drawdown": max_drawdown(clean),
        "avg_gain": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "top5_profit_share": top_profit_share(clean, 5),
    }


def summarize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if trades.empty:
        return pd.DataFrame()
    for strategy, group in trades.groupby("strategy_name"):
        for block in ["all"] + [name for name, _ in BLOCKS]:
            subset = group if block == "all" else group[group["temporal_block"].eq(block)]
            for cost_name in COST_SCENARIOS:
                rows.append(
                    summarize_values(
                        subset[f"return_{cost_name}"],
                        {
                            "strategy_name": strategy,
                            "temporal_block": block,
                            "cost_scenario": cost_name,
                        },
                    )
                )
    return pd.DataFrame(rows)


def summarize_relative_alpha(trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if trades.empty:
        return pd.DataFrame()
    for strategy, group in trades.groupby("strategy_name"):
        for block in ["all"] + [name for name, _ in BLOCKS]:
            subset = group if block == "all" else group[group["temporal_block"].eq(block)]
            for col in ["excess_vs_btc", "excess_vs_eth", "excess_vs_basket"]:
                rows.append(summarize_values(subset[col], {"strategy_name": strategy, "temporal_block": block, "relative_metric": col}))
    return pd.DataFrame(rows)


def period_summaries(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if trades.empty:
        return pd.DataFrame(), pd.DataFrame()
    tmp = trades.copy()
    tmp["week"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("W-MON").astype(str)
    tmp["month"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("M").astype(str)
    frames = []
    for period_col in ["week", "month"]:
        pieces = []
        for cost_name in COST_SCENARIOS:
            piece = (
                tmp.assign(cost_scenario=cost_name)
                .groupby(["strategy_name", "cost_scenario", period_col], dropna=False)[f"return_{cost_name}"]
                .agg(["count", "sum", "mean", "median"])
                .reset_index()
                .rename(columns={"count": "trades", "sum": "period_return", "mean": "expectancy_mean"})
            )
            pieces.append(piece)
        frames.append(pd.concat(pieces, ignore_index=True))
    return frames[0], frames[1]


def random_baseline(
    panel: pd.DataFrame,
    top_n: int,
    runs: int,
    seed: int,
    lookup: tuple[pd.DataFrame, dict[pd.Timestamp, int]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    summary_rows = []
    sample_trades = []
    random_spec = StrategySpec("random_liquid_trend_baseline", "random", "score")
    for run_id in range(1, runs + 1):
        signals = random_signals(panel, run_id, rng)
        trades = simulate_strategy(panel, signals, random_spec, top_n, lookup=lookup)
        if trades.empty:
            continue
        trades["random_run_id"] = run_id
        if run_id == 1:
            sample_trades.append(trades)
        for block in ["all"] + [name for name, _ in BLOCKS]:
            subset = trades if block == "all" else trades[trades["temporal_block"].eq(block)]
            for cost_name in COST_SCENARIOS:
                summary_rows.append(
                    summarize_values(
                        subset[f"return_{cost_name}"],
                        {
                            "strategy_name": "random_liquid_trend_baseline",
                            "random_run_id": run_id,
                            "temporal_block": block,
                            "cost_scenario": cost_name,
                        },
                    )
                )
    summary = pd.DataFrame(summary_rows)
    sample = pd.concat(sample_trades, ignore_index=True) if sample_trades else pd.DataFrame()
    return summary, sample


def compare_random(main_summary: pd.DataFrame, random_summary: pd.DataFrame) -> pd.DataFrame:
    target = main_summary[
        main_summary["strategy_name"].eq("relative_strength_continuation")
        & main_summary["temporal_block"].eq("all")
        & main_summary["cost_scenario"].eq("realistic_cost_15bps")
    ]
    random_rows = random_summary[
        random_summary["temporal_block"].eq("all")
        & random_summary["cost_scenario"].eq("realistic_cost_15bps")
    ]
    if target.empty or random_rows.empty:
        return pd.DataFrame()
    target_mean = float(target.iloc[0]["expectancy_mean"])
    target_total = float(target.iloc[0]["cumulative_return"])
    means = random_rows["expectancy_mean"].dropna()
    totals = random_rows["cumulative_return"].dropna()
    return pd.DataFrame(
        [
            {
                "target_expectancy_mean": target_mean,
                "random_expectancy_mean_median": float(means.median()) if len(means) else np.nan,
                "random_expectancy_mean_p75": float(means.quantile(0.75)) if len(means) else np.nan,
                "random_expectancy_mean_p90": float(means.quantile(0.90)) if len(means) else np.nan,
                "target_beats_random_median": bool(target_mean > means.median()) if len(means) else False,
                "target_beats_random_p75": bool(target_mean > means.quantile(0.75)) if len(means) else False,
                "target_beats_random_p90": bool(target_mean > means.quantile(0.90)) if len(means) else False,
                "target_cumulative_return": target_total,
                "random_cumulative_return_median": float(totals.median()) if len(totals) else np.nan,
                "random_cumulative_return_p75": float(totals.quantile(0.75)) if len(totals) else np.nan,
                "random_cumulative_return_p90": float(totals.quantile(0.90)) if len(totals) else np.nan,
            }
        ]
    )


def get_summary_row(summary: pd.DataFrame, strategy: str, block: str, cost: str) -> pd.Series | None:
    row = summary[
        summary["strategy_name"].eq(strategy)
        & summary["temporal_block"].eq(block)
        & summary["cost_scenario"].eq(cost)
    ]
    if row.empty:
        return None
    return row.iloc[0]


def decide(summary: pd.DataFrame, relative_alpha: pd.DataFrame, random_cmp: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    strategy = "relative_strength_continuation"
    cost = "realistic_cost_15bps"
    all_row = get_summary_row(summary, strategy, "all", cost)
    holdout = get_summary_row(summary, strategy, "final_holdout", cost)
    validation_a = get_summary_row(summary, strategy, "validation_a", cost)
    validation_b = get_summary_row(summary, strategy, "validation_b", cost)
    stress = get_summary_row(summary, strategy, "all", "stress_cost_30bps")

    if all_row is None or holdout is None or validation_a is None or validation_b is None:
        add("has_required_summary_rows", False, "missing strategy summary")
        return "REJEITADO COMO EDGE EXPLORAVEL", pd.DataFrame(checks)

    add("minimum_total_trades", all_row["trades"] >= MIN_TOTAL_TRADES, f"trades={all_row['trades']}")
    add("minimum_final_holdout_trades", holdout["trades"] >= MIN_FINAL_HOLDOUT_TRADES, f"trades={holdout['trades']}")
    add("positive_realistic_expectancy", all_row["expectancy_mean"] > 0, f"mean={all_row['expectancy_mean']:.6g}")
    add("positive_realistic_median", all_row["expectancy_median"] > 0, f"median={all_row['expectancy_median']:.6g}")
    add("profit_factor_above_1p10", all_row["profit_factor"] > 1.10, f"pf={all_row['profit_factor']:.6g}")
    add(
        "validation_blocks_positive",
        validation_a["expectancy_mean"] > 0 and validation_b["expectancy_mean"] > 0,
        f"validation_a={validation_a['expectancy_mean']:.6g}, validation_b={validation_b['expectancy_mean']:.6g}",
    )
    add("final_holdout_positive", holdout["expectancy_mean"] > 0, f"holdout={holdout['expectancy_mean']:.6g}")
    add("not_top5_dominated", all_row["top5_profit_share"] < 0.25, f"top5_share={all_row['top5_profit_share']:.6g}")
    if stress is not None:
        add("stress_cost_not_catastrophic", stress["expectancy_mean"] > -0.001, f"stress_mean={stress['expectancy_mean']:.6g}")

    for baseline in ["absolute_high_atr_baseline", "simple_trend_baseline", "low_atr_relative_baseline"]:
        base = get_summary_row(summary, baseline, "all", cost)
        if base is None:
            add(f"beats_{baseline}", False, "missing baseline")
        else:
            add(
                f"beats_{baseline}",
                all_row["expectancy_mean"] > base["expectancy_mean"],
                f"target={all_row['expectancy_mean']:.6g}, baseline={base['expectancy_mean']:.6g}",
            )

    alpha_rows = relative_alpha[
        relative_alpha["strategy_name"].eq(strategy)
        & relative_alpha["temporal_block"].eq("all")
        & relative_alpha["relative_metric"].isin(["excess_vs_btc", "excess_vs_eth", "excess_vs_basket"])
    ]
    for metric, row in alpha_rows.groupby("relative_metric"):
        value = float(row.iloc[0]["expectancy_mean"])
        add(f"positive_{metric}", value > 0, f"mean={value:.6g}")

    if random_cmp.empty:
        add("beats_random_p75", False, "missing random comparison")
    else:
        row = random_cmp.iloc[0]
        add("beats_random_p75", bool(row["target_beats_random_p75"]), f"p75={row['random_expectancy_mean_p75']:.6g}")
        add("beats_random_p90", bool(row["target_beats_random_p90"]), f"p90={row['random_expectancy_mean_p90']:.6g}")

    checks_df = pd.DataFrame(checks)
    passed = {row["check"]: bool(row["passed"]) for _, row in checks_df.iterrows()}
    hard_fail = not (
        passed.get("minimum_total_trades", False)
        and passed.get("positive_realistic_expectancy", False)
        and passed.get("validation_blocks_positive", False)
        and passed.get("final_holdout_positive", False)
        and passed.get("beats_random_p75", False)
    )
    full_pass = bool(checks_df["passed"].all())
    if full_pass:
        decision = "PASSA PARA PAPER TEST"
    elif hard_fail:
        decision = "REJEITADO COMO EDGE EXPLORAVEL"
    else:
        decision = "PROMISSOR MAS PRECISA DE NOVA VALIDACAO"
    return decision, checks_df


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    view = df[[c for c in cols if c in df.columns]].head(max_rows).copy()
    if view.empty:
        return "_No rows._"

    def fmt(value) -> str:
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            if math.isinf(float(value)):
                return "inf"
            return f"{float(value):.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [[fmt(x) for x in row] for row in view.to_numpy()]
    headers = list(view.columns)
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows)
    return "\n".join(lines)


def write_report(
    symbols: list[str],
    thresholds: pd.DataFrame,
    summary: pd.DataFrame,
    relative_alpha: pd.DataFrame,
    random_cmp: pd.DataFrame,
    checks: pd.DataFrame,
    decision: str,
) -> None:
    main_realistic = summary[
        summary["strategy_name"].eq("relative_strength_continuation")
        & summary["cost_scenario"].eq("realistic_cost_15bps")
    ].copy()
    all_realistic = summary[
        summary["temporal_block"].eq("all")
        & summary["cost_scenario"].eq("realistic_cost_15bps")
    ].copy()
    alpha_main = relative_alpha[relative_alpha["strategy_name"].eq("relative_strength_continuation")].copy()
    lines = [
        "# Relative Strength Continuation Strategy Report",
        "",
        "## Resumo executivo",
        "",
        f"Decisao final: **{decision}**.",
        "",
        "Este estagio testa uma unica familia congelada: long-only em altcoins USDC liquidas, 30m, uma posicao por vez, entrada no open do proximo candle, saida por 240 minutos, stop de 1.25 ATR20 ou desligamento do gate BTC/ETH.",
        "",
        "A mudanca economica versus o pocket rejeitado na etapa 71 e que a entrada exige lideranca relativa: o ativo precisa superar BTC, ETH e o basket top-20 nos 240 minutos anteriores.",
        "",
        "## Configuracao congelada",
        "",
        f"- Timeframe: {TIMEFRAME}",
        f"- Symbols carregados: {', '.join(symbols)}",
        f"- Universo liquido: top {TOP_N} por volume dolarizado rolling 30d, com BTC/ETH sempre como referencias",
        f"- Gate de mercado: BTC close > EMA48 e ETH close > EMA48",
        f"- Gate do ativo: close > EMA48 e ATR20_pct >= q80 congelado no discovery",
        f"- Ranking: maior retorno 240m excedente versus max(BTC, ETH, basket)",
        f"- Exit: 8 candles, stop 1.25 ATR20 de entrada, ou gate de mercado desligado",
        "",
        "## Custos",
        "",
        "| scenario | round-trip cost |",
        "|---|---:|",
    ]
    for name, cost in COST_SCENARIOS.items():
        lines.append(f"| {name} | {cost * 100:.4f}% |")

    lines.extend(
        [
            "",
            "## Resultado por bloco - estrategia alvo",
            "",
            md_table(
                main_realistic,
                [
                    "temporal_block",
                    "trades",
                    "expectancy_mean",
                    "expectancy_median",
                    "win_rate",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "top5_profit_share",
                ],
                max_rows=10,
            ),
            "",
            "## Comparacao com baselines",
            "",
            md_table(
                all_realistic.sort_values("expectancy_mean", ascending=False),
                [
                    "strategy_name",
                    "trades",
                    "expectancy_mean",
                    "expectancy_median",
                    "win_rate",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "top5_profit_share",
                ],
                max_rows=20,
            ),
            "",
            "## Alpha relativo",
            "",
            md_table(
                alpha_main[alpha_main["temporal_block"].eq("all")],
                [
                    "relative_metric",
                    "trades",
                    "expectancy_mean",
                    "expectancy_median",
                    "win_rate",
                    "profit_factor",
                    "cumulative_return",
                ],
                max_rows=10,
            ),
            "",
            "## Random baseline",
            "",
            md_table(
                random_cmp,
                [
                    "target_expectancy_mean",
                    "random_expectancy_mean_median",
                    "random_expectancy_mean_p75",
                    "random_expectancy_mean_p90",
                    "target_beats_random_median",
                    "target_beats_random_p75",
                    "target_beats_random_p90",
                ],
                max_rows=10,
            ),
            "",
            "## Checks de decisao",
            "",
            md_table(checks, ["check", "passed", "detail"], max_rows=50),
            "",
            "## Thresholds ATR congelados",
            "",
            md_table(thresholds.sort_values("symbol"), ["symbol", "atr_low_q20", "atr_high_q80", "discovery_rows"], max_rows=50),
            "",
            "## Arquivos gerados",
            "",
            "- `data/relative_strength_continuation/reports/trades.csv`",
            "- `data/relative_strength_continuation/reports/summary_by_strategy.csv`",
            "- `data/relative_strength_continuation/reports/relative_alpha_summary.csv`",
            "- `data/relative_strength_continuation/reports/random_baseline_summary.csv`",
            "- `data/relative_strength_continuation/reports/decision_checks.csv`",
            "- `data/relative_strength_continuation/reports/atr_thresholds.csv`",
            "- `data/relative_strength_continuation/reports/weekly_summary.csv`",
            "- `data/relative_strength_continuation/reports/monthly_summary.csv`",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen relative-strength continuation validation.")
    parser.add_argument("--timeframe", default=TIMEFRAME, help="Feature timeframe to use. Default: 30m.")
    parser.add_argument("--symbols", default=None, help="Optional comma-separated symbols. BTCUSDC and ETHUSDC are always included.")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="Rolling liquid universe size.")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS, help="Random baseline runs.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random baseline seed.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if args.timeframe != "30m":
        raise SystemExit("This frozen stage is specified for 30m bars only.")
    ensure_dir(REPORT_DIR)

    symbols = discover_symbols(args.timeframe, args.symbols)
    logging.info("Loading %d symbols: %s", len(symbols), ", ".join(symbols))
    panel = build_panel(symbols, args.timeframe)
    panel = add_cross_sectional_features(panel, args.top_n)
    thresholds = frozen_atr_thresholds(panel)
    panel = add_signal_flags(panel, thresholds)
    lookup = make_lookup(panel)

    trades_parts = []
    for spec in STRATEGIES:
        signals = best_signal_by_time(panel, spec)
        logging.info("%s signals: %d", spec.name, len(signals))
        trades = simulate_strategy(panel, signals, spec, args.top_n, lookup=lookup)
        logging.info("%s trades: %d", spec.name, len(trades))
        trades_parts.append(trades)
    non_empty_trades = [x for x in trades_parts if not x.empty]
    trades_all = pd.concat(non_empty_trades, ignore_index=True) if non_empty_trades else pd.DataFrame()

    random_summary, random_sample = random_baseline(panel, args.top_n, args.random_runs, args.seed, lookup=lookup)
    summary = summarize_trades(trades_all)
    relative_alpha = summarize_relative_alpha(trades_all)
    random_cmp = compare_random(summary, random_summary)
    decision, checks = decide(summary, relative_alpha, random_cmp)
    weekly, monthly = period_summaries(trades_all)

    thresholds.to_csv(REPORT_DIR / "atr_thresholds.csv", index=False)
    panel[[
        "open_time",
        "symbol",
        "temporal_block",
        "volume_rank",
        "in_liquid_universe",
        "market_gate",
        "atr20_pct",
        "atr_low_q20",
        "atr_high_q80",
        "ret_4h",
        "basket_ret_4h",
        "relscore",
        "flag_relative_high_atr",
        "flag_absolute_high_atr",
        "flag_simple_trend",
        "flag_relative_low_atr",
    ]].to_parquet(REPORT_DIR / "signal_matrix.parquet", index=False)
    trades_all.to_csv(REPORT_DIR / "trades.csv", index=False)
    summary.to_csv(REPORT_DIR / "summary_by_strategy.csv", index=False)
    relative_alpha.to_csv(REPORT_DIR / "relative_alpha_summary.csv", index=False)
    random_summary.to_csv(REPORT_DIR / "random_baseline_summary.csv", index=False)
    random_sample.to_csv(REPORT_DIR / "random_baseline_sample_trades.csv", index=False)
    random_cmp.to_csv(REPORT_DIR / "random_comparison.csv", index=False)
    checks.to_csv(REPORT_DIR / "decision_checks.csv", index=False)
    weekly.to_csv(REPORT_DIR / "weekly_summary.csv", index=False)
    monthly.to_csv(REPORT_DIR / "monthly_summary.csv", index=False)
    write_json(
        REPORT_DIR / "strategy_config.json",
        {
            "timeframe": args.timeframe,
            "top_n": args.top_n,
            "symbols": symbols,
            "lookback_bars_4h": LOOKBACK_BARS_4H,
            "ema_span": EMA_SPAN,
            "atr_window": ATR_WINDOW,
            "atr_high_q": ATR_HIGH_Q,
            "atr_low_q": ATR_LOW_Q,
            "stop_atr_multiple": STOP_ATR_MULTIPLE,
            "cost_scenarios": COST_SCENARIOS,
            "decision": decision,
        },
    )
    write_report(symbols, thresholds, summary, relative_alpha, random_cmp, checks, decision)
    logging.info("Decision: %s", decision)
    logging.info("Report written to %s", REPORT_PATH)


if __name__ == "__main__":
    main()
