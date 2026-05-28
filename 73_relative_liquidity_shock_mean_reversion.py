#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 73: relative liquidity shock mean reversion.

This is a new hypothesis family, separate from stage 72 continuation. It tests
short-horizon long mean reversion in liquid altcoins after idiosyncratic
negative shocks versus BTC, ETH and the top liquid basket.

Frozen main rule:
- 15m bars by default.
- Long next candle in the alt with the lowest 1h relative-return z-score.
- No aggTrades, meta-labeling, momentum continuation, or threshold search.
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
REPORT_DIR = ROOT / "data/relative_liquidity_shock_mr/reports"
REPORT_PATH = ROOT / "RELATIVE_LIQUIDITY_SHOCK_MEAN_REVERSION_REPORT.md"

DEFAULT_TIMEFRAME = "15m"
TOP_N = 20
REFERENCE_SYMBOLS = {"BTCUSDC", "ETHUSDC"}
MAIN_STRATEGY = "relative_liquidity_shock_mean_reversion"
STAGE72_SUMMARY = ROOT / "data/relative_strength_continuation/reports/summary_by_strategy.csv"

ROLLING_DAYS = 30
MIN_ROLLING_DAYS = 7
ATR_WINDOW = 20
TIME_STOP_MINUTES = 120
RANDOM_RUNS = 50
RANDOM_SEED = 73
MIN_FINAL_HOLDOUT_TRADES = 25

COST_SCENARIOS = {
    "gross_no_cost": 0.0,
    "low_cost": 0.0008,
    "realistic_cost": 0.0015,
    "stress_cost": 0.0030,
}

BLOCKS = [
    ("discovery_reference", 0.50),
    ("validation_A", 0.15),
    ("validation_B", 0.15),
    ("final_holdout", 0.20),
]


@dataclass(frozen=True)
class StrategySpec:
    name: str
    signal_type: str
    rank_col: str
    ascending: bool = True


STRATEGIES = [
    StrategySpec(MAIN_STRATEGY, "main", "rel_z_1h", True),
    StrategySpec("absolute_extreme_drop_baseline", "absolute_extreme_drop", "return_1h", True),
    StrategySpec("rel_z_no_btc_eth_baseline", "rel_z_no_btc_eth", "rel_z_1h", True),
    StrategySpec("simple_dip_buying_baseline", "simple_dip", "return_1h", True),
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def timeframe_minutes(timeframe: str) -> int:
    match = re.fullmatch(r"(\d+)(m|h)", timeframe)
    if not match:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    value = int(match.group(1))
    return value if match.group(2) == "m" else value * 60


def bars_for_minutes(minutes: int, timeframe: str) -> int:
    tf = timeframe_minutes(timeframe)
    if minutes % tf != 0:
        raise ValueError(f"{minutes} minutes is not divisible by timeframe {timeframe}")
    return minutes // tf


def symbol_from_path(path: Path, timeframe: str) -> str:
    match = re.match(r"([a-z0-9]+)_" + re.escape(timeframe) + r"_cross_market_features\.parquet$", path.name)
    if not match:
        raise ValueError(f"Could not parse symbol from {path}")
    return match.group(1).upper()


def to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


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


def add_symbol_features(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    out = df.copy()
    bars_1h = bars_for_minutes(60, timeframe)
    bars_2h = bars_for_minutes(120, timeframe)
    bars_30d = bars_for_minutes(60 * 24 * ROLLING_DAYS, timeframe)
    min_roll = bars_for_minutes(60 * 24 * MIN_ROLLING_DAYS, timeframe)

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    prev_close = close.shift(1)
    true_range = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)

    out["return_15m"] = close / close.shift(1) - 1.0
    out["return_1h"] = close / close.shift(bars_1h) - 1.0
    out["return_2h"] = close / close.shift(bars_2h) - 1.0
    out["atr20_abs"] = true_range.rolling(ATR_WINDOW, min_periods=ATR_WINDOW).mean()
    out["atr20_pct"] = out["atr20_abs"] / close
    out["realized_vol_1h"] = out["return_15m"].rolling(bars_1h, min_periods=bars_1h).std()
    out["rolling_quote_volume_30d"] = out["quote_volume"].rolling(bars_30d, min_periods=min_roll).sum().shift(1)
    out["rolling_median_volume_15m"] = out["volume"].rolling(bars_30d, min_periods=min_roll).median().shift(1)
    out["volume_spike"] = out["volume"] / out["rolling_median_volume_15m"]
    return out.replace([np.inf, -np.inf], np.nan)


def build_panel(symbols: list[str], timeframe: str) -> pd.DataFrame:
    frames = []
    for symbol in symbols:
        try:
            frame = load_symbol_frame(symbol, timeframe)
        except FileNotFoundError:
            logging.warning("Skipping missing symbol file: %s", symbol)
            continue
        if len(frame) < 1000:
            logging.warning("Skipping %s because it has only %d rows", symbol, len(frame))
            continue
        if frame["quote_volume"].median(skipna=True) <= 0:
            logging.warning("Skipping %s because median quote volume is not positive", symbol)
            continue
        frames.append(add_symbol_features(frame, timeframe))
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


def add_cross_market_features(panel: pd.DataFrame, top_n: int, timeframe: str) -> pd.DataFrame:
    out = panel.copy()
    bars_30d = bars_for_minutes(60 * 24 * ROLLING_DAYS, timeframe)
    min_roll = bars_for_minutes(60 * 24 * MIN_ROLLING_DAYS, timeframe)

    out["temporal_block"] = assign_time_blocks(out["open_time"])
    out["volume_rank"] = out.groupby("open_time")["rolling_quote_volume_30d"].rank(method="first", ascending=False)
    out["in_liquid_universe"] = out["volume_rank"].le(top_n) | out["symbol"].isin(REFERENCE_SYMBOLS)

    liquid = out[out["in_liquid_universe"].fillna(False)].copy()
    basket_1h = liquid.groupby("open_time")["return_1h"].mean().rename("basket_return_1h")
    basket_2h = liquid.groupby("open_time")["return_2h"].mean().rename("basket_return_2h")
    out = out.merge(basket_1h, on="open_time", how="left").merge(basket_2h, on="open_time", how="left")

    ref = out[out["symbol"].isin(REFERENCE_SYMBOLS)][["open_time", "symbol", "return_1h", "return_2h"]].copy()
    ref_wide = ref.pivot(index="open_time", columns="symbol", values=["return_1h", "return_2h"])
    ref_wide.columns = [f"{symbol.lower()}_{field}" for field, symbol in ref_wide.columns]
    ref_wide = ref_wide.reset_index()
    out = out.merge(ref_wide, on="open_time", how="left")

    out["btc_return_1h"] = out["btcusdc_return_1h"]
    out["eth_return_1h"] = out["ethusdc_return_1h"]
    out["btc_return_2h"] = out["btcusdc_return_2h"]
    out["eth_return_2h"] = out["ethusdc_return_2h"]
    out["rel_return_1h"] = out["return_1h"] - out["basket_return_1h"]
    out["rel_return_2h"] = out["return_2h"] - out["basket_return_2h"]
    out["rel_return_vs_btc_1h"] = out["return_1h"] - out["btc_return_1h"]
    out["rel_return_vs_eth_1h"] = out["return_1h"] - out["eth_return_1h"]

    out = out.sort_values(["symbol", "open_time"])
    grouped = out.groupby("symbol", group_keys=False)["rel_return_1h"]
    out["rel_return_1h_mean_30d"] = grouped.transform(lambda s: s.rolling(bars_30d, min_periods=min_roll).mean().shift(1))
    out["rel_return_1h_std_30d"] = grouped.transform(lambda s: s.rolling(bars_30d, min_periods=min_roll).std().shift(1))
    out["rel_z_1h"] = (out["rel_return_1h"] - out["rel_return_1h_mean_30d"]) / out["rel_return_1h_std_30d"]

    out["btc_eth_regime"] = np.select(
        [
            (out["btc_return_1h"] > 0) & (out["eth_return_1h"] > 0),
            (out["btc_return_1h"] <= -0.015) | (out["eth_return_1h"] <= -0.015) | (out["basket_return_1h"] <= -0.018),
            (out["btc_return_1h"] < 0) & (out["eth_return_1h"] < 0),
        ],
        ["risk_on", "crash_pressure", "risk_off"],
        default="mixed",
    )
    return out.sort_values(["open_time", "symbol"]).replace([np.inf, -np.inf], np.nan)


def add_signal_flags(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    tradable = ~out["symbol"].isin(REFERENCE_SYMBOLS)
    common = (
        tradable
        & out["in_liquid_universe"].fillna(False)
        & out["atr20_abs"].gt(0)
        & out["rel_z_1h"].notna()
        & out["return_1h"].notna()
        & out["basket_return_1h"].notna()
        & out["btc_return_1h"].notna()
        & out["eth_return_1h"].notna()
        & out["volume_spike"].ge(1.0)
    )
    market_not_confirmed_crash = (
        out["btc_return_1h"].gt(-0.015)
        & out["eth_return_1h"].gt(-0.015)
        & out["basket_return_1h"].gt(-0.018)
    )
    out["flag_main"] = (
        common
        & out["rel_z_1h"].le(-2.0)
        & out["return_1h"].lt(0)
        & out["return_1h"].lt(out["basket_return_1h"])
        & market_not_confirmed_crash
    )
    out["flag_absolute_extreme_drop"] = (
        common
        & out["return_1h"].le(-0.03)
        & market_not_confirmed_crash
    )
    out["flag_rel_z_no_btc_eth"] = (
        common
        & out["rel_z_1h"].le(-2.0)
        & out["return_1h"].lt(0)
        & out["return_1h"].lt(out["basket_return_1h"])
    )
    out["flag_simple_dip"] = common & out["return_1h"].le(-0.02)
    return out


def best_signal_by_time(panel: pd.DataFrame, spec: StrategySpec) -> pd.DataFrame:
    subset = panel[panel[f"flag_{spec.signal_type}"].fillna(False)].copy()
    if subset.empty:
        return subset
    subset["score"] = pd.to_numeric(subset[spec.rank_col], errors="coerce")
    subset = subset.dropna(subset=["score"])
    if subset.empty:
        return subset
    idx = subset.groupby("open_time")["score"].idxmin() if spec.ascending else subset.groupby("open_time")["score"].idxmax()
    return subset.loc[idx].sort_values("open_time").reset_index(drop=True)


def make_lookup(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[pd.Timestamp], dict[pd.Timestamp, int]]:
    wide = panel.pivot(
        index="open_time",
        columns="symbol",
        values=[
            "open",
            "high",
            "low",
            "close",
            "rel_z_1h",
            "return_1h",
            "basket_return_1h",
            "btc_return_1h",
            "eth_return_1h",
            "atr20_abs",
        ],
    ).sort_index()
    times = [pd.Timestamp(ts) for ts in wide.index]
    time_index = {time: idx for idx, time in enumerate(times)}
    return wide, times, time_index


def wide_value(wide: pd.DataFrame, field: str, symbol: str, time: pd.Timestamp) -> float:
    try:
        return float(wide.loc[time, (field, symbol)])
    except KeyError:
        return np.nan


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
    universe = panel[(panel["open_time"].eq(entry_time)) & (panel["in_liquid_universe"].fillna(False))].copy()
    universe = universe.sort_values("volume_rank").head(top_n)
    rets = []
    for symbol in universe["symbol"].astype(str):
        value = benchmark_return(wide, symbol, entry_time, exit_time)
        if np.isfinite(value):
            rets.append(value)
    return float(np.mean(rets)) if rets else np.nan


def signal_attr(signal, name: str, default=np.nan):
    return getattr(signal, name, default) if hasattr(signal, name) else default


def simulate_strategy(
    panel: pd.DataFrame,
    signals: pd.DataFrame,
    spec: StrategySpec,
    top_n: int,
    timeframe: str,
    lookup: tuple[pd.DataFrame, list[pd.Timestamp], dict[pd.Timestamp, int]] | None = None,
) -> pd.DataFrame:
    if signals.empty:
        return pd.DataFrame()
    wide, times, _ = lookup if lookup is not None else make_lookup(panel)
    signal_map = {pd.Timestamp(row.open_time): row for row in signals.itertuples(index=False)}
    timeout_bars = bars_for_minutes(TIME_STOP_MINUTES, timeframe)
    rows = []
    i = 0
    while i < len(times) - 1:
        signal_time = times[i]
        signal = signal_map.get(signal_time)
        if signal is None:
            i += 1
            continue

        entry_i = i + 1
        if entry_i >= len(times):
            break
        entry_time = times[entry_i]
        symbol = str(signal.symbol)
        entry_price = wide_value(wide, "open", symbol, entry_time)
        atr_entry = float(signal_attr(signal, "atr20_abs"))
        if not np.isfinite(entry_price) or not np.isfinite(atr_entry) or entry_price <= 0 or atr_entry <= 0:
            i += 1
            continue

        stop_price = entry_price - atr_entry
        timeout_i = min(entry_i + timeout_bars - 1, len(times) - 1)
        exit_i = timeout_i
        exit_reason = f"time_stop_{TIME_STOP_MINUTES}m"
        exit_price = wide_value(wide, "close", symbol, times[timeout_i])

        for j in range(entry_i, timeout_i + 1):
            current_time = times[j]
            low_j = wide_value(wide, "low", symbol, current_time)
            close_j = wide_value(wide, "close", symbol, current_time)
            rel_z_j = wide_value(wide, "rel_z_1h", symbol, current_time)
            if np.isfinite(low_j) and low_j <= stop_price:
                exit_i = j
                exit_reason = "entry_atr_stop"
                exit_price = stop_price
                break
            if np.isfinite(rel_z_j) and rel_z_j <= -3.0:
                exit_i = j
                exit_reason = "rel_z_invalidation"
                exit_price = close_j
                break
            if np.isfinite(rel_z_j) and rel_z_j >= -0.5:
                exit_i = j
                exit_reason = "relative_reversion_take_profit"
                exit_price = close_j
                break

        exit_time = times[exit_i]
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
            "score": float(signal_attr(signal, "score")),
            "rel_z_1h": float(signal_attr(signal, "rel_z_1h")),
            "rel_return_1h": float(signal_attr(signal, "rel_return_1h")),
            "rel_return_2h": float(signal_attr(signal, "rel_return_2h")),
            "return_15m": float(signal_attr(signal, "return_15m")),
            "return_1h": float(signal_attr(signal, "return_1h")),
            "return_2h": float(signal_attr(signal, "return_2h")),
            "basket_return_1h": float(signal_attr(signal, "basket_return_1h")),
            "basket_return_2h": float(signal_attr(signal, "basket_return_2h")),
            "btc_return_1h": float(signal_attr(signal, "btc_return_1h")),
            "eth_return_1h": float(signal_attr(signal, "eth_return_1h")),
            "rel_return_vs_btc_1h": float(signal_attr(signal, "rel_return_vs_btc_1h")),
            "rel_return_vs_eth_1h": float(signal_attr(signal, "rel_return_vs_eth_1h")),
            "volume_spike": float(signal_attr(signal, "volume_spike")),
            "atr20_abs": atr_entry,
            "atr20_pct": float(signal_attr(signal, "atr20_pct")),
            "realized_vol_1h": float(signal_attr(signal, "realized_vol_1h")),
            "volume_rank": float(signal_attr(signal, "volume_rank")),
            "temporal_block": str(signal_attr(signal, "temporal_block")),
            "hour_utc": int(pd.Timestamp(entry_time).hour),
            "btc_eth_regime": str(signal_attr(signal, "btc_eth_regime")),
        }
        for cost_name, cost in COST_SCENARIOS.items():
            row[f"return_{cost_name}"] = gross - cost
        rows.append(row)
        i = max(exit_i + 1, i + 1)
    return pd.DataFrame(rows)


def random_matched_baseline(
    panel: pd.DataFrame,
    main_trades: pd.DataFrame,
    top_n: int,
    timeframe: str,
    runs: int,
    seed: int,
    lookup: tuple[pd.DataFrame, list[pd.Timestamp], dict[pd.Timestamp, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if main_trades.empty:
        return pd.DataFrame(), pd.DataFrame()
    rng = np.random.default_rng(seed)
    wide, times, time_index = lookup
    timeout_bars = bars_for_minutes(TIME_STOP_MINUTES, timeframe)
    candidates = panel[
        (~panel["symbol"].isin(REFERENCE_SYMBOLS))
        & panel["in_liquid_universe"].fillna(False)
        & panel["atr20_abs"].gt(0)
        & panel["rel_z_1h"].notna()
        & panel["volume_spike"].notna()
    ].copy()
    by_time = {pd.Timestamp(t): g for t, g in candidates.groupby("open_time")}
    summaries = []
    sample = []

    for run_id in range(1, runs + 1):
        trade_rows = []
        for trade in main_trades.itertuples(index=False):
            signal_time = pd.Timestamp(trade.signal_time)
            group = by_time.get(signal_time)
            if group is None or group.empty:
                continue
            pick = group.iloc[int(rng.integers(0, len(group)))].copy()
            symbol = str(pick["symbol"])
            signal_i = time_index.get(signal_time)
            if signal_i is None or signal_i + 1 >= len(times):
                continue
            entry_i = signal_i + 1
            entry_time = times[entry_i]
            entry_price = wide_value(wide, "open", symbol, entry_time)
            atr_entry = float(pick["atr20_abs"])
            if not np.isfinite(entry_price) or not np.isfinite(atr_entry) or entry_price <= 0 or atr_entry <= 0:
                continue
            stop_price = entry_price - atr_entry
            timeout_i = min(entry_i + timeout_bars - 1, len(times) - 1)
            exit_i = timeout_i
            exit_reason = f"time_stop_{TIME_STOP_MINUTES}m"
            exit_price = wide_value(wide, "close", symbol, times[timeout_i])
            for j in range(entry_i, timeout_i + 1):
                current_time = times[j]
                low_j = wide_value(wide, "low", symbol, current_time)
                close_j = wide_value(wide, "close", symbol, current_time)
                rel_z_j = wide_value(wide, "rel_z_1h", symbol, current_time)
                if np.isfinite(low_j) and low_j <= stop_price:
                    exit_i = j
                    exit_reason = "entry_atr_stop"
                    exit_price = stop_price
                    break
                if np.isfinite(rel_z_j) and rel_z_j <= -3.0:
                    exit_i = j
                    exit_reason = "rel_z_invalidation"
                    exit_price = close_j
                    break
                if np.isfinite(rel_z_j) and rel_z_j >= -0.5:
                    exit_i = j
                    exit_reason = "relative_reversion_take_profit"
                    exit_price = close_j
                    break
            exit_time = times[exit_i]
            if not np.isfinite(exit_price) or exit_price <= 0:
                continue
            gross = exit_price / entry_price - 1.0
            row = {
                "strategy_name": "random_matched_entries_baseline",
                "symbol": symbol,
                "signal_time": signal_time,
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "bars_held": int(exit_i - entry_i + 1),
                "gross_return": gross,
                "temporal_block": str(pick["temporal_block"]),
                "hour_utc": int(pd.Timestamp(entry_time).hour),
                "btc_eth_regime": str(pick["btc_eth_regime"]),
                "random_run_id": run_id,
            }
            for cost_name, cost in COST_SCENARIOS.items():
                row[f"return_{cost_name}"] = gross - cost
            trade_rows.append(row)
        trades = pd.DataFrame(trade_rows)
        if trades.empty:
            continue
        if run_id == 1:
            sample.append(trades)
        for block in ["all"] + [name for name, _ in BLOCKS]:
            subset = trades if block == "all" else trades[trades["temporal_block"].eq(block)]
            for cost_name in COST_SCENARIOS:
                summaries.append(
                    summarize_values(
                        subset[f"return_{cost_name}"],
                        {
                            "strategy_name": "random_matched_entries_baseline",
                            "random_run_id": run_id,
                            "temporal_block": block,
                            "cost_scenario": cost_name,
                        },
                    )
                )
    summary = pd.DataFrame(summaries)
    sample_df = pd.concat(sample, ignore_index=True) if sample else pd.DataFrame()
    return summary, sample_df


def add_basket_matched_trades(
    main_trades: pd.DataFrame,
) -> pd.DataFrame:
    if main_trades.empty:
        return pd.DataFrame()
    rows = []
    for trade in main_trades.itertuples(index=False):
        gross = float(trade.basket_trade_return)
        if not np.isfinite(gross):
            continue
        row = {
            "strategy_name": "buy_and_hold_basket_matched_windows",
            "symbol": "TOP_LIQUID_BASKET",
            "signal_time": pd.Timestamp(trade.signal_time),
            "entry_time": pd.Timestamp(trade.entry_time),
            "exit_time": pd.Timestamp(trade.exit_time),
            "entry_price": np.nan,
            "exit_price": np.nan,
            "exit_reason": "matched_main_window",
            "bars_held": int(trade.bars_held),
            "gross_return": gross,
            "btc_trade_return": float(trade.btc_trade_return),
            "eth_trade_return": float(trade.eth_trade_return),
            "basket_trade_return": gross,
            "excess_vs_btc": gross - float(trade.btc_trade_return) if np.isfinite(trade.btc_trade_return) else np.nan,
            "excess_vs_eth": gross - float(trade.eth_trade_return) if np.isfinite(trade.eth_trade_return) else np.nan,
            "excess_vs_basket": 0.0,
            "score": np.nan,
            "rel_z_1h": np.nan,
            "rel_return_1h": np.nan,
            "rel_return_2h": np.nan,
            "return_15m": np.nan,
            "return_1h": np.nan,
            "return_2h": np.nan,
            "basket_return_1h": np.nan,
            "basket_return_2h": np.nan,
            "btc_return_1h": float(trade.btc_return_1h),
            "eth_return_1h": float(trade.eth_return_1h),
            "rel_return_vs_btc_1h": np.nan,
            "rel_return_vs_eth_1h": np.nan,
            "volume_spike": np.nan,
            "atr20_abs": np.nan,
            "atr20_pct": np.nan,
            "realized_vol_1h": np.nan,
            "volume_rank": np.nan,
            "temporal_block": str(trade.temporal_block),
            "hour_utc": int(trade.hour_utc),
            "btc_eth_regime": str(trade.btc_eth_regime),
        }
        for cost_name, cost in COST_SCENARIOS.items():
            row[f"return_{cost_name}"] = gross - cost
        rows.append(row)
    return pd.DataFrame(rows)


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


def contribution_share(values: np.ndarray, n: int, side: str) -> float:
    if len(values) == 0:
        return np.nan
    if side == "best":
        positives = values[values > 0]
        total = positives.sum()
        if total <= 0:
            return np.nan
        return float(np.sort(positives)[::-1][:n].sum() / total)
    losses = values[values < 0]
    total = abs(losses.sum())
    if total <= 0:
        return np.nan
    return float(abs(np.sort(losses)[:n].sum()) / total)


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
        "avg_winner": float(wins.mean()) if len(wins) else np.nan,
        "avg_loser": float(losses.mean()) if len(losses) else np.nan,
        "best5_profit_share": contribution_share(clean, 5, "best"),
        "best10_profit_share": contribution_share(clean, 10, "best"),
        "best20_profit_share": contribution_share(clean, 20, "best"),
        "worst5_loss_share": contribution_share(clean, 5, "worst"),
        "worst10_loss_share": contribution_share(clean, 10, "worst"),
        "worst20_loss_share": contribution_share(clean, 20, "worst"),
    }


def summarize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for strategy, group in trades.groupby("strategy_name"):
        for block in ["all"] + [name for name, _ in BLOCKS]:
            subset = group if block == "all" else group[group["temporal_block"].eq(block)]
            for cost_name in COST_SCENARIOS:
                rows.append(
                    summarize_values(
                        subset[f"return_{cost_name}"],
                        {"strategy_name": strategy, "temporal_block": block, "cost_scenario": cost_name},
                    )
                )
    return pd.DataFrame(rows)


def period_summaries(trades: pd.DataFrame, period_col: str, cost_name: str = "realistic_cost") -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    tmp = trades.copy()
    tmp[period_col] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("W-MON" if period_col == "week" else "M").astype(str)
    return (
        tmp.groupby(["strategy_name", period_col], dropna=False)[f"return_{cost_name}"]
        .agg(trades="count", period_return="sum", expectancy_mean="mean", median="median")
        .reset_index()
    )


def grouped_summary(trades: pd.DataFrame, group_col: str, cost_name: str = "realistic_cost") -> pd.DataFrame:
    if trades.empty or group_col not in trades.columns:
        return pd.DataFrame()
    rows = []
    for keys, group in trades.groupby(["strategy_name", group_col], dropna=False):
        strategy, value = keys
        rows.append(summarize_values(group[f"return_{cost_name}"], {"strategy_name": strategy, group_col: value, "cost_scenario": cost_name}))
    return pd.DataFrame(rows)


def cost_sensitivity(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    return summary[summary["temporal_block"].eq("all")].copy()


def concentration_audit(trades: pd.DataFrame, cost_name: str = "realistic_cost") -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for strategy, group in trades.groupby("strategy_name"):
        values = pd.to_numeric(group[f"return_{cost_name}"], errors="coerce").dropna().to_numpy(float)
        row = summarize_values(values, {"strategy_name": strategy, "cost_scenario": cost_name})
        top = group.sort_values(f"return_{cost_name}", ascending=False).head(20)
        bottom = group.sort_values(f"return_{cost_name}", ascending=True).head(20)
        row.update(
            {
                "top5_trades": ";".join(top.head(5)["symbol"].astype(str).tolist()),
                "worst5_trades": ";".join(bottom.head(5)["symbol"].astype(str).tolist()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def random_comparison(main_summary: pd.DataFrame, random_summary: pd.DataFrame) -> pd.DataFrame:
    target = main_summary[
        main_summary["strategy_name"].eq(MAIN_STRATEGY)
        & main_summary["temporal_block"].eq("all")
        & main_summary["cost_scenario"].eq("realistic_cost")
    ]
    random_rows = random_summary[
        random_summary["temporal_block"].eq("all")
        & random_summary["cost_scenario"].eq("realistic_cost")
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
                "strategy_name": "random_matched_entries_baseline",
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


def stage72_benchmark_row() -> pd.DataFrame:
    if not STAGE72_SUMMARY.exists():
        return pd.DataFrame()
    try:
        old = pd.read_csv(STAGE72_SUMMARY)
    except Exception as exc:
        logging.warning("Could not read stage 72 summary: %s", exc)
        return pd.DataFrame()
    row = old[
        old["strategy_name"].eq("relative_strength_continuation")
        & old["temporal_block"].eq("all")
        & old["cost_scenario"].isin(["realistic_cost_15bps", "realistic_cost"])
    ].copy()
    if row.empty:
        return pd.DataFrame()
    row = row.head(1)
    row["strategy_name"] = "stage72_relative_strength_continuation_benchmark"
    row["benchmark_note"] = "External 30m rejected continuation benchmark from data/relative_strength_continuation/reports."
    return row


def baseline_comparison(summary: pd.DataFrame, random_cmp: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    rows = summary[
        summary["temporal_block"].eq("all")
        & summary["cost_scenario"].eq("realistic_cost")
    ].copy()
    stage72 = stage72_benchmark_row()
    if not stage72.empty:
        aligned = pd.DataFrame(columns=rows.columns)
        for col in rows.columns:
            aligned.loc[0, col] = stage72.iloc[0][col] if col in stage72.columns else np.nan
        rows = pd.concat([rows, aligned], ignore_index=True)
    if not random_cmp.empty:
        row = {
            "strategy_name": "random_matched_entries_baseline_median_run",
            "temporal_block": "all",
            "cost_scenario": "realistic_cost",
            "trades": np.nan,
            "expectancy_mean": float(random_cmp.iloc[0]["random_expectancy_mean_median"]),
            "cumulative_return": float(random_cmp.iloc[0]["random_cumulative_return_median"]),
        }
        rows = pd.concat([rows, pd.DataFrame([row])], ignore_index=True)
    return rows.sort_values("expectancy_mean", ascending=False, na_position="last")


def get_summary_row(summary: pd.DataFrame, strategy: str, block: str, cost: str) -> pd.Series | None:
    row = summary[
        summary["strategy_name"].eq(strategy)
        & summary["temporal_block"].eq(block)
        & summary["cost_scenario"].eq(cost)
    ]
    if row.empty:
        return None
    return row.iloc[0]


def decide(summary: pd.DataFrame, baseline_cmp: pd.DataFrame, random_cmp: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    all_row = get_summary_row(summary, MAIN_STRATEGY, "all", "realistic_cost")
    val_a = get_summary_row(summary, MAIN_STRATEGY, "validation_A", "realistic_cost")
    val_b = get_summary_row(summary, MAIN_STRATEGY, "validation_B", "realistic_cost")
    holdout = get_summary_row(summary, MAIN_STRATEGY, "final_holdout", "realistic_cost")
    if all_row is None or val_a is None or val_b is None or holdout is None:
        add("has_required_summary_rows", False, "missing main summary rows")
        return "REJEITADO COMO EDGE EXPLORAVEL", pd.DataFrame(checks)

    add("positive_realistic_expectancy_total", all_row["expectancy_mean"] > 0, f"mean={all_row['expectancy_mean']:.6g}")
    add("positive_validation_A", val_a["expectancy_mean"] > 0, f"mean={val_a['expectancy_mean']:.6g}")
    add("positive_validation_B", val_b["expectancy_mean"] > 0, f"mean={val_b['expectancy_mean']:.6g}")
    add("positive_final_holdout", holdout["expectancy_mean"] > 0, f"mean={holdout['expectancy_mean']:.6g}")
    add("profit_factor_total_gt_1p10", all_row["profit_factor"] > 1.10, f"pf={all_row['profit_factor']:.6g}")
    add(
        "profit_factor_oos_gt_1p03",
        val_a["profit_factor"] > 1.03 and val_b["profit_factor"] > 1.03 and holdout["profit_factor"] > 1.03,
        f"validation_A={val_a['profit_factor']:.6g}, validation_B={val_b['profit_factor']:.6g}, holdout={holdout['profit_factor']:.6g}",
    )
    add("median_not_strongly_negative", all_row["expectancy_median"] > -0.001, f"median={all_row['expectancy_median']:.6g}")
    add("top5_not_dominant", all_row["best5_profit_share"] < 0.25, f"share={all_row['best5_profit_share']:.6g}")
    add("minimum_holdout_trades", holdout["trades"] >= MIN_FINAL_HOLDOUT_TRADES, f"trades={holdout['trades']}")

    for baseline in ["simple_dip_buying_baseline", "absolute_extreme_drop_baseline", "rel_z_no_btc_eth_baseline"]:
        base = get_summary_row(summary, baseline, "all", "realistic_cost")
        if base is None:
            add(f"beats_{baseline}", False, "missing baseline")
        else:
            add(
                f"beats_{baseline}",
                all_row["expectancy_mean"] > base["expectancy_mean"],
                f"target={all_row['expectancy_mean']:.6g}, baseline={base['expectancy_mean']:.6g}",
            )

    if random_cmp.empty:
        add("beats_random_matched_median", False, "missing random comparison")
        add("beats_random_matched_p75", False, "missing random comparison")
    else:
        row = random_cmp.iloc[0]
        add("beats_random_matched_median", bool(row["target_beats_random_median"]), f"median={row['random_expectancy_mean_median']:.6g}")
        add("beats_random_matched_p75", bool(row["target_beats_random_p75"]), f"p75={row['random_expectancy_mean_p75']:.6g}")

    checks_df = pd.DataFrame(checks)
    passed = {row["check"]: bool(row["passed"]) for _, row in checks_df.iterrows()}
    hard_pass = bool(checks_df["passed"].all())
    hard_fail = not (
        passed.get("positive_realistic_expectancy_total", False)
        and passed.get("positive_validation_A", False)
        and passed.get("positive_validation_B", False)
        and passed.get("positive_final_holdout", False)
        and passed.get("profit_factor_total_gt_1p10", False)
        and passed.get("beats_random_matched_median", False)
        and passed.get("beats_simple_dip_buying_baseline", False)
    )
    if hard_pass:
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


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_report(
    symbols: list[str],
    timeframe: str,
    summary: pd.DataFrame,
    baseline_cmp: pd.DataFrame,
    asset_summary: pd.DataFrame,
    hour_summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    concentration: pd.DataFrame,
    random_cmp: pd.DataFrame,
    checks: pd.DataFrame,
    decision: str,
) -> None:
    main_realistic = summary[
        summary["strategy_name"].eq(MAIN_STRATEGY)
        & summary["cost_scenario"].eq("realistic_cost")
    ].copy()
    lines = [
        "# Relative Liquidity Shock Mean Reversion Report",
        "",
        "## Resumo executivo",
        "",
        f"Decisao final: **{decision}**.",
        "",
        "Esta etapa testa uma familia nova: reversao relativa de curto prazo apos choque negativo idiossincratico em altcoins liquidas. Nao usa momentum/continuation, aggTrades, meta-labeling ou otimizacao livre de thresholds.",
        "",
        "## Configuracao congelada",
        "",
        f"- Timeframe principal: {timeframe}",
        f"- Universo: top {TOP_N} pares liquidos disponiveis, com BTC/ETH como benchmarks e fora da selecao principal",
        f"- Simbolos carregados: {', '.join(symbols)}",
        "- Entrada long no proximo candle quando rel_z_1h <= -2.0, asset_return_1h < 0, asset_return_1h < basket_return_1h, BTC/ETH/basket sem crash confirmado e volume_spike >= 1.0",
        "- Ranking quando ha multiplos sinais: menor rel_z_1h",
        "- Uma posicao por vez, sem trades sobrepostos",
        "- Take profit: rel_z_1h >= -0.5",
        "- Stop: rel_z_1h <= -3.0 ou queda intrabar de 1.0 ATR20 da entrada",
        f"- Time stop: {TIME_STOP_MINUTES} minutos",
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
            "## Resultado por bloco - regra principal",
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
                    "best5_profit_share",
                ],
                max_rows=10,
            ),
            "",
            "## Comparacao contra baselines",
            "",
            md_table(
                baseline_cmp,
                [
                    "strategy_name",
                    "trades",
                    "expectancy_mean",
                    "expectancy_median",
                    "win_rate",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "best5_profit_share",
                ],
                max_rows=20,
            ),
            "",
            "## Random matched baseline",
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
            "## Auditoria de concentracao",
            "",
            md_table(
                concentration[concentration["strategy_name"].eq(MAIN_STRATEGY)],
                [
                    "trades",
                    "cumulative_return",
                    "best5_profit_share",
                    "best10_profit_share",
                    "best20_profit_share",
                    "worst5_loss_share",
                    "worst10_loss_share",
                    "worst20_loss_share",
                ],
                max_rows=5,
            ),
            "",
            "## Performance por ativo",
            "",
            md_table(
                asset_summary[asset_summary["strategy_name"].eq(MAIN_STRATEGY)].sort_values("cumulative_return", ascending=False),
                ["symbol", "trades", "expectancy_mean", "expectancy_median", "win_rate", "profit_factor", "cumulative_return"],
                max_rows=20,
            ),
            "",
            "## Performance por hora UTC",
            "",
            md_table(
                hour_summary[hour_summary["strategy_name"].eq(MAIN_STRATEGY)].sort_values("hour_utc"),
                ["hour_utc", "trades", "expectancy_mean", "win_rate", "profit_factor", "cumulative_return"],
                max_rows=24,
            ),
            "",
            "## Performance por regime BTC/ETH",
            "",
            md_table(
                regime_summary[regime_summary["strategy_name"].eq(MAIN_STRATEGY)],
                ["btc_eth_regime", "trades", "expectancy_mean", "expectancy_median", "win_rate", "profit_factor", "cumulative_return"],
                max_rows=10,
            ),
            "",
            "## Checks de decisao",
            "",
            md_table(checks, ["check", "passed", "detail"], max_rows=50),
            "",
            "## Arquivos gerados",
            "",
            "- `data/relative_liquidity_shock_mr/reports/trades.csv`",
            "- `data/relative_liquidity_shock_mr/reports/split_summary.csv`",
            "- `data/relative_liquidity_shock_mr/reports/baseline_comparison.csv`",
            "- `data/relative_liquidity_shock_mr/reports/asset_summary.csv`",
            "- `data/relative_liquidity_shock_mr/reports/monthly_summary.csv`",
            "- `data/relative_liquidity_shock_mr/reports/cost_sensitivity.csv`",
            "- `data/relative_liquidity_shock_mr/reports/concentration_audit.csv`",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run relative liquidity shock mean-reversion validation.")
    parser.add_argument("--timeframe", default=DEFAULT_TIMEFRAME, choices=["15m", "30m"], help="15m main test or 30m diagnostic.")
    parser.add_argument("--symbols", default=None, help="Optional comma-separated symbols. BTCUSDC and ETHUSDC are always included.")
    parser.add_argument("--top-n", type=int, default=TOP_N, help="Rolling liquid universe size.")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS, help="Random matched baseline runs.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random matched baseline seed.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(REPORT_DIR)

    symbols = discover_symbols(args.timeframe, args.symbols)
    logging.info("Loading %d symbols on %s: %s", len(symbols), args.timeframe, ", ".join(symbols))
    panel = build_panel(symbols, args.timeframe)
    panel = add_cross_market_features(panel, args.top_n, args.timeframe)
    panel = add_signal_flags(panel)
    lookup = make_lookup(panel)

    trades_parts = []
    for spec in STRATEGIES:
        signals = best_signal_by_time(panel, spec)
        logging.info("%s signals: %d", spec.name, len(signals))
        trades = simulate_strategy(panel, signals, spec, args.top_n, args.timeframe, lookup=lookup)
        logging.info("%s trades: %d", spec.name, len(trades))
        if not trades.empty:
            trades_parts.append(trades)

    base_trades = pd.concat(trades_parts, ignore_index=True) if trades_parts else pd.DataFrame()
    main_trades = base_trades[base_trades["strategy_name"].eq(MAIN_STRATEGY)].copy() if not base_trades.empty else pd.DataFrame()
    basket_trades = add_basket_matched_trades(main_trades)
    all_deterministic_trades = pd.concat([base_trades, basket_trades], ignore_index=True) if not basket_trades.empty else base_trades

    random_summary, random_sample = random_matched_baseline(
        panel,
        main_trades,
        args.top_n,
        args.timeframe,
        args.random_runs,
        args.seed,
        lookup=lookup,
    )

    split_summary = summarize_trades(all_deterministic_trades)
    random_cmp = random_comparison(split_summary, random_summary)
    baseline_cmp = baseline_comparison(split_summary, random_cmp)
    decision, checks = decide(split_summary, baseline_cmp, random_cmp)
    weekly = period_summaries(all_deterministic_trades, "week")
    monthly = period_summaries(all_deterministic_trades, "month")
    asset_summary = grouped_summary(all_deterministic_trades, "symbol")
    hour_summary = grouped_summary(all_deterministic_trades, "hour_utc")
    regime_summary = grouped_summary(all_deterministic_trades, "btc_eth_regime")
    cost_summary = cost_sensitivity(split_summary)
    concentration = concentration_audit(all_deterministic_trades)
    anchored_walk_forward = split_summary[
        split_summary["strategy_name"].eq(MAIN_STRATEGY)
        & split_summary["cost_scenario"].eq("realistic_cost")
    ].copy()

    main_trades.to_csv(REPORT_DIR / "trades.csv", index=False)
    all_deterministic_trades.to_csv(REPORT_DIR / "all_strategy_trades.csv", index=False)
    split_summary.to_csv(REPORT_DIR / "split_summary.csv", index=False)
    baseline_cmp.to_csv(REPORT_DIR / "baseline_comparison.csv", index=False)
    asset_summary.to_csv(REPORT_DIR / "asset_summary.csv", index=False)
    monthly.to_csv(REPORT_DIR / "monthly_summary.csv", index=False)
    weekly.to_csv(REPORT_DIR / "weekly_summary.csv", index=False)
    cost_summary.to_csv(REPORT_DIR / "cost_sensitivity.csv", index=False)
    concentration.to_csv(REPORT_DIR / "concentration_audit.csv", index=False)
    hour_summary.to_csv(REPORT_DIR / "hour_summary.csv", index=False)
    regime_summary.to_csv(REPORT_DIR / "regime_summary.csv", index=False)
    random_summary.to_csv(REPORT_DIR / "random_matched_summary.csv", index=False)
    random_sample.to_csv(REPORT_DIR / "random_matched_sample_trades.csv", index=False)
    random_cmp.to_csv(REPORT_DIR / "random_matched_comparison.csv", index=False)
    checks.to_csv(REPORT_DIR / "decision_checks.csv", index=False)
    anchored_walk_forward.to_csv(REPORT_DIR / "anchored_walk_forward.csv", index=False)
    panel[
        [
            "open_time",
            "symbol",
            "temporal_block",
            "volume_rank",
            "in_liquid_universe",
            "return_15m",
            "return_1h",
            "return_2h",
            "basket_return_1h",
            "basket_return_2h",
            "btc_return_1h",
            "eth_return_1h",
            "rel_return_1h",
            "rel_return_2h",
            "rel_return_vs_btc_1h",
            "rel_return_vs_eth_1h",
            "rel_return_1h_mean_30d",
            "rel_return_1h_std_30d",
            "rel_z_1h",
            "rolling_median_volume_15m",
            "volume_spike",
            "atr20_pct",
            "realized_vol_1h",
            "btc_eth_regime",
            "flag_main",
            "flag_absolute_extreme_drop",
            "flag_rel_z_no_btc_eth",
            "flag_simple_dip",
        ]
    ].to_parquet(REPORT_DIR / "signal_matrix.parquet", index=False)
    write_json(
        REPORT_DIR / "strategy_config.json",
        {
            "timeframe": args.timeframe,
            "top_n": args.top_n,
            "symbols": symbols,
            "rolling_days": ROLLING_DAYS,
            "atr_window": ATR_WINDOW,
            "time_stop_minutes": TIME_STOP_MINUTES,
            "cost_scenarios": COST_SCENARIOS,
            "blocks": BLOCKS,
            "random_runs": args.random_runs,
            "random_seed": args.seed,
            "decision": decision,
        },
    )
    write_report(
        symbols,
        args.timeframe,
        split_summary,
        baseline_cmp,
        asset_summary,
        hour_summary,
        regime_summary,
        concentration,
        random_cmp,
        checks,
        decision,
    )
    logging.info("Decision: %s", decision)
    logging.info("Report written to %s", REPORT_PATH)


if __name__ == "__main__":
    main()
