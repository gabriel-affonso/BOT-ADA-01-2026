#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Search for cross-sectional ranking edges across the available symbols."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from conditional_edge_utils import REPORT_DIR, conservative_status, load_regime_dataset, metrics_from_trade_frame, write_report
from edge_research_utils import ensure_dir, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeframe", default="5m")
    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument("--cost", type=float, default=0.002)
    parser.add_argument("--max-trade-rows", type=int, default=250_000)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    regimes = load_regime_dataset()
    df = regimes[regimes["timeframe"] == args.timeframe].copy()
    if df.empty:
        raise SystemExit(f"No regime rows for timeframe={args.timeframe}.")
    df = df.sort_values(["symbol", "timestamp"])
    df["future_return"] = df.groupby("symbol")["close"].shift(-args.horizon_bars) / df["close"] - 1.0 - args.cost
    df["target_top20_return"] = df.groupby("timestamp")["future_return"].rank(pct=True) >= 0.80
    rank_inputs = {
        "momentum": "recent_return_60m",
        "volume": "volume_relative",
        "volatility": "realized_vol",
        "relative_strength": "relative_strength_universe_60",
        "return_vs_btc": "relative_strength_btc_60",
        "ema_distance": "ema_distance",
        "compression_expansion": "vol_compression",
    }
    for name, col in rank_inputs.items():
        if col in df.columns:
            df[f"rank_{name}"] = df.groupby("timestamp")[col].rank(pct=True)
    rank_cols = [c for c in df.columns if c.startswith("rank_")]
    df["cross_sectional_score"] = df[rank_cols].mean(axis=1)
    df["score_rank"] = df.groupby("timestamp")["cross_sectional_score"].rank(ascending=False, method="first")
    top_two = df.sort_values(["timestamp", "cross_sectional_score"], ascending=[True, False]).groupby("timestamp").head(2)
    margins = top_two.groupby("timestamp")["cross_sectional_score"].max() - top_two.groupby("timestamp")["cross_sectional_score"].min()
    df["top_margin"] = df["timestamp"].map(margins).fillna(0.0)

    rows = []
    trades = []
    saved_trade_rows = 0
    for top_n in [1, 3, 5]:
        for margin in [0.0, 0.05, 0.10]:
            sub = df[(df["score_rank"] <= top_n) & (df["top_margin"] >= margin)].copy()
            sub["strategy"] = f"top_{top_n}_margin_{margin:.2f}"
            if saved_trade_rows < args.max_trade_rows:
                remaining = args.max_trade_rows - saved_trade_rows
                save_part = sub[["timestamp", "symbol", "timeframe", "strategy", "future_return", "cross_sectional_score", "score_rank", "top_margin"]].head(remaining)
                trades.append(save_part)
                saved_trade_rows += len(save_part)
            mdf = sub.rename(columns={"future_return": "net_return"})
            mdf["month"] = mdf["timestamp"].dt.to_period("M").astype(str)
            mdf["date"] = mdf["timestamp"].dt.date.astype(str)
            metrics = metrics_from_trade_frame(mdf)
            rows.append({"strategy": f"top_{top_n}_margin_{margin:.2f}", **metrics, "status": conservative_status(metrics, min_trades=120, min_months=4)})

    result = pd.DataFrame(rows).sort_values(["status", "expectancy", "profit_factor"], ascending=[True, False, False])
    trade_df = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    trade_df.to_csv(REPORT_DIR / "cross_sectional_trades.csv", index=False)
    result.to_csv(REPORT_DIR / "cross_sectional_results.csv", index=False)
    top = result[result["status"].isin(["CONDITIONAL_GO", "CONDITIONAL_WATCH"])].head(10)
    lines = [
        "Conditional Edge Discovery - Cross-Sectional Ranking Report",
        "",
        f"Timeframe: {args.timeframe}",
        f"Symbols: {df['symbol'].nunique()}",
        f"Rank columns: {', '.join(rank_cols)}",
        "",
        "Promising ranking strategies:",
    ]
    if top.empty:
        lines.append("No cross-sectional ranking strategy survived conservative filters.")
    else:
        for _, row in top.iterrows():
            lines.append(f"{row['status']} | {row['strategy']} | trades={int(row['n_trades'])} exp={row['expectancy']:.6f} pf={row['profit_factor']:.3f} dd={row['max_drawdown']:.4f}")
    write_report(REPORT_DIR / "CROSS_SECTIONAL_EDGE_REPORT.txt", lines)


if __name__ == "__main__":
    main()
