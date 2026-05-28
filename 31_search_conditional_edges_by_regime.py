#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-evaluate prior strategy candidates inside market regimes."""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from conditional_edge_utils import (
    REPORT_DIR,
    candidate_trades,
    conservative_status,
    load_candidate_specs,
    load_regime_dataset,
    metrics_from_trade_frame,
    write_report,
)
from edge_research_utils import ensure_dir, setup_logging


REGIME_COLUMNS = [
    "volatility_bucket",
    "atr_bucket",
    "volume_bucket",
    "btc_trend_bucket",
    "eth_trend_bucket",
    "corr_btc_bucket",
    "rs_btc_bucket",
    "rs_universe_bucket",
    "vol_state",
    "liquidity_bucket",
    "ema_distance_bucket",
    "rsi_bucket",
    "drawdown_bucket",
    "breakout_range_condition",
    "hour_utc",
    "day_of_week",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=220)
    parser.add_argument("--min-trades", type=int, default=80)
    parser.add_argument("--min-months", type=int, default=4)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    regimes = load_regime_dataset()
    candidates = load_candidate_specs()
    logging.info("Loaded %s candidate specs", len(candidates))
    trades = candidate_trades(candidates, max_candidates=args.max_candidates)
    if trades.empty:
        raise SystemExit("No candidate trades could be reconstructed.")

    regime_cols = ["timestamp", "symbol", "timeframe"] + [c for c in REGIME_COLUMNS if c in regimes.columns]
    merged = trades.merge(regimes[regime_cols], on=["timestamp", "symbol", "timeframe"], how="left")
    merged.to_csv(REPORT_DIR / "conditional_edge_trades.csv", index=False)

    result_rows = []
    for keys, group in merged.groupby(["candidate_id", "symbol", "timeframe"], dropna=False):
        base = metrics_from_trade_frame(group)
        result_rows.append(
            {
                "candidate_id": keys[0],
                "symbol": keys[1],
                "timeframe": keys[2],
                "regime": "ALL",
                **base,
                "threshold_specificity_penalty": 0.0,
                "status": conservative_status(base, args.min_trades, args.min_months).replace("CONDITIONAL_", ""),
            }
        )
        for col in REGIME_COLUMNS:
            if col not in group.columns:
                continue
            for value, sub in group.groupby(col, dropna=False):
                if str(value) == "nan":
                    continue
                metrics = metrics_from_trade_frame(sub)
                specificity = 1.0 - min(1.0, metrics["n_trades"] / max(1, base["n_trades"]))
                status = conservative_status(metrics, args.min_trades, args.min_months)
                if specificity > 0.85:
                    status = "REJECT"
                result_rows.append(
                    {
                        "candidate_id": keys[0],
                        "symbol": keys[1],
                        "timeframe": keys[2],
                        "regime": f"{col}={value}",
                        **metrics,
                        "threshold_specificity_penalty": specificity,
                        "status": status,
                    }
                )

    results = pd.DataFrame(result_rows).sort_values(
        ["status", "expectancy", "profit_factor", "n_trades"], ascending=[True, False, False, False]
    )
    results.to_csv(REPORT_DIR / "conditional_edge_results.csv", index=False)

    top = results[results["status"].isin(["CONDITIONAL_GO", "CONDITIONAL_WATCH"])].head(20)
    lines = [
        "Conditional Edge Discovery - Regime Re-evaluation Report",
        "",
        f"Candidates reconstructed: {merged['candidate_id'].nunique()}",
        f"Trades reconstructed: {len(merged):,}",
        f"Regime tests: {len(results):,}",
        "",
        "Decision rules: reject tiny regimes, penalize profit concentration, require expectancy after removing best 5% trades, require active months, and penalize very narrow regimes.",
        "",
        "Promising conditional rows:",
    ]
    if top.empty:
        lines.append("No CONDITIONAL_GO or CONDITIONAL_WATCH rows survived conservative filters.")
    else:
        for _, row in top.iterrows():
            lines.append(
                f"{row['status']} | {row['symbol']} {row['timeframe']} | {row['regime']} | trades={int(row['n_trades'])} exp={row['expectancy']:.6f} pf={row['profit_factor']:.3f} dd={row['max_drawdown']:.4f}"
            )
    write_report(REPORT_DIR / "CONDITIONAL_EDGE_REPORT.txt", lines)


if __name__ == "__main__":
    main()
