#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test dynamic exits on prior candidate entry signals."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from conditional_edge_utils import (
    REPORT_DIR,
    candidate_trades,
    conservative_status,
    label_path,
    load_candidate_specs,
    metrics_from_trade_frame,
    normalize_time_index,
    write_report,
)
from edge_research_utils import ensure_dir, setup_logging


def exit_variants() -> list[dict[str, object]]:
    return [
        {"name": "fixed_reference", "mode": "fixed", "tp": 0.010, "sl": 0.005, "hold": 18},
        {"name": "atr_1p5_0p8", "mode": "atr", "tp_atr": 1.5, "sl_atr": 0.8, "hold": 18},
        {"name": "atr_2p0_1p0", "mode": "atr", "tp_atr": 2.0, "sl_atr": 1.0, "hold": 24},
        {"name": "trailing_1atr", "mode": "trailing", "trail_atr": 1.0, "hold": 24},
        {"name": "time_exit_6", "mode": "time", "hold": 6},
        {"name": "time_exit_12", "mode": "time", "hold": 12},
        {"name": "breakeven_after_0p5pct", "mode": "breakeven", "tp": 0.010, "sl": 0.005, "be_trigger": 0.005, "hold": 18},
        {"name": "momentum_loss", "mode": "momentum_loss", "tp": 0.010, "sl": 0.005, "hold": 24},
        {"name": "partial_tp_trailing", "mode": "partial_trail", "tp": 0.008, "trail_atr": 1.0, "hold": 24},
    ]


def simulate_entry(df: pd.DataFrame, loc: int, variant: dict[str, object], cost: float) -> tuple[float, str, int]:
    entry_idx = loc + 1
    hold = int(variant.get("hold", 18))
    if entry_idx >= len(df) - 1:
        return np.nan, "no_future", 0
    last = min(len(df) - 1, entry_idx + hold)
    entry = float(df["open"].iloc[entry_idx])
    if not np.isfinite(entry) or entry <= 0:
        return np.nan, "bad_entry", 0
    atr_pct = float(df.get("atr_pct_14", pd.Series(0.005, index=df.index)).iloc[loc])
    atr_pct = max(0.0015, min(0.04, atr_pct if np.isfinite(atr_pct) else 0.005))
    mode = str(variant["mode"])

    tp = float(variant.get("tp", float(variant.get("tp_atr", 1.5)) * atr_pct))
    sl = float(variant.get("sl", float(variant.get("sl_atr", 1.0)) * atr_pct))
    stop = entry * (1.0 - sl)
    target = entry * (1.0 + tp)
    high_water = entry
    half_taken = False
    half_return = 0.0
    for step, i in enumerate(range(entry_idx, last + 1), start=1):
        hi = float(df["high"].iloc[i])
        lo = float(df["low"].iloc[i])
        close = float(df["close"].iloc[i])
        high_water = max(high_water, hi)
        if mode == "time":
            continue
        if mode == "trailing":
            stop = max(stop, high_water * (1.0 - float(variant["trail_atr"]) * atr_pct))
        elif mode == "breakeven" and high_water >= entry * (1.0 + float(variant["be_trigger"])):
            stop = max(stop, entry)
        elif mode == "momentum_loss":
            recent = close / float(df["close"].iloc[max(entry_idx, i - 3)]) - 1.0
            if step >= 3 and recent < 0:
                return close / entry - 1.0 - cost, "momentum_loss", step
        elif mode == "partial_trail":
            if not half_taken and hi >= target:
                half_taken = True
                half_return = 0.5 * (target / entry - 1.0)
                stop = max(stop, high_water * (1.0 - float(variant["trail_atr"]) * atr_pct))
            if half_taken:
                stop = max(stop, high_water * (1.0 - float(variant["trail_atr"]) * atr_pct))

        if lo <= stop:
            ret = stop / entry - 1.0
            if half_taken:
                ret = half_return + 0.5 * ret
            return ret - cost, "stop", step
        if mode in {"fixed", "atr", "breakeven", "momentum_loss"} and hi >= target:
            return target / entry - 1.0 - cost, "target", step

    exit_price = float(df["close"].iloc[last])
    ret = exit_price / entry - 1.0
    if half_taken:
        ret = half_return + 0.5 * ret
    return ret - cost, "time", max(1, last - entry_idx + 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=160)
    parser.add_argument("--cost", type=float, default=0.002)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    base = candidate_trades(load_candidate_specs(), max_candidates=args.max_candidates)
    if base.empty:
        raise SystemExit("No candidate entries reconstructed.")
    entries = base[["timestamp", "candidate_id", "symbol", "timeframe", "family", "hypothesis_id"]].drop_duplicates()
    all_rows = []
    for (symbol, timeframe), group in entries.groupby(["symbol", "timeframe"]):
        df = normalize_time_index(pd.read_parquet(label_path(symbol, timeframe)))
        indexer = pd.Series(np.arange(len(df)), index=df.index)
        for _, entry in group.iterrows():
            if entry["timestamp"] not in indexer.index:
                continue
            loc = int(indexer.loc[entry["timestamp"]])
            for variant in exit_variants():
                ret, reason, bars = simulate_entry(df, loc, variant, args.cost)
                if not np.isfinite(ret):
                    continue
                all_rows.append(
                    {
                        **entry.to_dict(),
                        "exit_variant": variant["name"],
                        "net_return": ret,
                        "exit_reason": reason,
                        "holding_bars": bars,
                    }
                )
    trades = pd.DataFrame(all_rows)
    if trades.empty:
        raise SystemExit("No dynamic exit trades simulated.")
    trades["month"] = pd.to_datetime(trades["timestamp"], utc=True).dt.to_period("M").astype(str)
    trades["date"] = pd.to_datetime(trades["timestamp"], utc=True).dt.date.astype(str)
    trades.to_csv(REPORT_DIR / "dynamic_exit_trades.csv", index=False)

    rows = []
    for keys, group in trades.groupby(["exit_variant", "symbol", "timeframe"]):
        metrics = metrics_from_trade_frame(group)
        rows.append({"exit_variant": keys[0], "symbol": keys[1], "timeframe": keys[2], **metrics, "status": conservative_status(metrics)})
    results = pd.DataFrame(rows).sort_values(["status", "expectancy", "profit_factor"], ascending=[True, False, False])
    results.to_csv(REPORT_DIR / "dynamic_exit_results.csv", index=False)
    top = results[results["status"].isin(["CONDITIONAL_GO", "CONDITIONAL_WATCH"])].head(15)
    lines = [
        "Conditional Edge Discovery - Dynamic Exit Report",
        "",
        f"Entry signals tested: {entries.shape[0]:,}",
        f"Dynamic exit trades simulated: {len(trades):,}",
        "",
        "Promising dynamic exits:",
    ]
    if top.empty:
        lines.append("No dynamic exit variant survived conservative filters.")
    else:
        for _, row in top.iterrows():
            lines.append(f"{row['status']} | {row['symbol']} {row['timeframe']} {row['exit_variant']} | trades={int(row['n_trades'])} exp={row['expectancy']:.6f} pf={row['profit_factor']:.3f} dd={row['max_drawdown']:.4f}")
    write_report(REPORT_DIR / "DYNAMIC_EXIT_REPORT.txt", lines)


if __name__ == "__main__":
    main()
