#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Freeze one manually selected event-study candidate from stage 71.

This script intentionally does not re-optimize. It filters the stage-71 full
event-response table to one supplied event/symbol/window/horizon/regime/threshold
and writes a simple frozen trade ledger plus summary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


INPUT = Path("data/aggtrade_event_study/reports/event_response_full.csv")
OUT_DIR = Path("data/aggtrade_event_study/reports/frozen_event_strategy")


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--agg-window", required=True)
    parser.add_argument("--horizon", required=True)
    parser.add_argument("--threshold", required=True)
    parser.add_argument("--regime", default=None, help="Optional own_vol_regime filter, e.g. high_vol")
    parser.add_argument("--cost-scenario", default="realistic_cost")
    args = parser.parse_args()

    df = pd.read_csv(INPUT, parse_dates=["event_time", "entry_time", "exit_time"])
    mask = (
        df["baseline_type"].eq("event")
        & df["event_name"].eq(args.event)
        & df["symbol"].str.upper().eq(args.symbol.upper())
        & df["agg_window"].eq(args.agg_window)
        & df["horizon"].eq(args.horizon)
        & df["threshold"].eq(args.threshold)
        & df["cost_scenario"].eq(args.cost_scenario)
    )
    if args.regime:
        mask &= df["own_vol_regime"].eq(args.regime)
    trades = df.loc[mask].sort_values("event_time").copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"{args.symbol.upper()}_{args.agg_window}_{args.event}_{args.threshold}_{args.horizon}_{args.cost_scenario}"
    trades.to_csv(OUT_DIR / f"{suffix}_trades.csv", index=False)
    returns = trades["net_return"].to_numpy(float)
    summary = pd.DataFrame([
        {
            "event": args.event,
            "symbol": args.symbol.upper(),
            "agg_window": args.agg_window,
            "horizon": args.horizon,
            "threshold": args.threshold,
            "regime": args.regime or "ALL",
            "cost_scenario": args.cost_scenario,
            "n_trades": len(trades),
            "expectancy": float(np.nanmean(returns)) if len(returns) else np.nan,
            "hit_rate": float((returns > 0).mean()) if len(returns) else np.nan,
            "cumulative_return_simple": float(np.nansum(returns)) if len(returns) else 0.0,
            "max_drawdown": max_drawdown(returns),
        }
    ])
    summary.to_csv(OUT_DIR / f"{suffix}_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
