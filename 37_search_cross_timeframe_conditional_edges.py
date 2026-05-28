#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Search whether prior candidate trades improve under 1h/4h context filters."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from conditional_edge_utils import REPORT_DIR, candidate_trades, conservative_status, load_candidate_specs, metrics_from_trade_frame, write_report
from edge_research_utils import ensure_dir, setup_logging


def load_htf_context() -> pd.DataFrame:
    path = REPORT_DIR / "htf_context_dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run 36_build_higher_timeframe_context.py first.")
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def bucketize_context(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for htf in ["1h", "4h"]:
        trend = f"pair_{htf}_trend_score"
        btc_trend = f"btc_{htf}_trend_score"
        ret = f"pair_{htf}_ret_3"
        rs_btc = f"{htf}_pair_minus_btc_ret3"
        vol = f"pair_{htf}_realized_vol_12"
        comp = f"pair_{htf}_bb_width20_pct120"
        rsi = f"pair_{htf}_rsi14"
        if trend in out.columns:
            out[f"{htf}_pair_trend_bucket"] = np.select([out[trend] <= -1, out[trend] >= 1], [f"{htf}_downtrend", f"{htf}_uptrend"], default=f"{htf}_mixed")
        if btc_trend in out.columns:
            out[f"{htf}_btc_trend_bucket"] = np.select([out[btc_trend] <= -1, out[btc_trend] >= 1], [f"{htf}_btc_down", f"{htf}_btc_up"], default=f"{htf}_btc_mixed")
        if ret in out.columns:
            out[f"{htf}_momentum_bucket"] = np.select([out[ret] <= -0.005, out[ret] >= 0.005], [f"{htf}_negative_momo", f"{htf}_positive_momo"], default=f"{htf}_flat_momo")
        if rs_btc in out.columns:
            out[f"{htf}_rs_btc_bucket"] = np.select([out[rs_btc] <= -0.003, out[rs_btc] >= 0.003], [f"{htf}_weak_vs_btc", f"{htf}_strong_vs_btc"], default=f"{htf}_neutral_vs_btc")
        if vol in out.columns:
            out[f"{htf}_vol_bucket"] = out.groupby(["symbol", "timeframe"])[vol].transform(lambda s: pd.qcut(s, 3, labels=[f"{htf}_low_vol", f"{htf}_mid_vol", f"{htf}_high_vol"], duplicates="drop")).astype("object")
        if comp in out.columns:
            out[f"{htf}_compression_bucket"] = np.select([out[comp] <= 0.25, out[comp] >= 0.75], [f"{htf}_compression", f"{htf}_expansion"], default=f"{htf}_normal_width")
        if rsi in out.columns:
            out[f"{htf}_rsi_bucket"] = pd.cut(out[rsi], bins=[-np.inf, 35, 50, 65, np.inf], labels=[f"{htf}_rsi_low", f"{htf}_rsi_mid_low", f"{htf}_rsi_mid_high", f"{htf}_rsi_high"]).astype("object")
    if "pair_1h_4h_trend_alignment" in out.columns:
        out["pair_1h_4h_alignment_bucket"] = np.where(out["pair_1h_4h_trend_alignment"] == 1, "1h_4h_aligned", "1h_4h_diverged")
    if "pair_15m_1h_momentum_divergence" in out.columns:
        out["pair_15m_1h_divergence_bucket"] = np.where(out["pair_15m_1h_momentum_divergence"] == 1, "15m_1h_diverged", "15m_1h_same_sign")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=220)
    parser.add_argument("--min-trades", type=int, default=80)
    parser.add_argument("--min-months", type=int, default=4)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    context = bucketize_context(load_htf_context())
    candidates = load_candidate_specs()
    logging.info("Reconstructing candidate trades for HTF filters.")
    trades = candidate_trades(candidates, max_candidates=args.max_candidates)
    if trades.empty:
        raise SystemExit("No candidate trades reconstructed.")
    context_cols = [
        "timestamp",
        "symbol",
        "timeframe",
        "pair_1h_4h_trend_alignment",
        "pair_15m_1h_momentum_divergence",
    ] + [c for c in context.columns if c.endswith("_bucket") or c.endswith("_rank_pct")]
    context_cols = list(dict.fromkeys([c for c in context_cols if c in context.columns]))
    merged = trades.merge(context[context_cols], on=["timestamp", "symbol", "timeframe"], how="left")
    merged.to_csv(REPORT_DIR / "cross_timeframe_conditional_trades.csv", index=False)

    test_cols = [c for c in merged.columns if c.endswith("_bucket")]
    result_rows = []
    for keys, group in merged.groupby(["candidate_id", "symbol", "timeframe"], dropna=False):
        base = metrics_from_trade_frame(group)
        result_rows.append({"candidate_id": keys[0], "symbol": keys[1], "timeframe": keys[2], "context_filter": "ALL", **base, "status": conservative_status(base, args.min_trades, args.min_months)})
        for col in test_cols:
            for value, sub in group.groupby(col, dropna=False):
                if pd.isna(value):
                    continue
                metrics = metrics_from_trade_frame(sub)
                specificity = 1.0 - metrics["n_trades"] / max(1, base["n_trades"])
                status = conservative_status(metrics, args.min_trades, args.min_months)
                if specificity > 0.88:
                    status = "REJECT"
                result_rows.append(
                    {
                        "candidate_id": keys[0],
                        "symbol": keys[1],
                        "timeframe": keys[2],
                        "context_filter": f"{col}={value}",
                        **metrics,
                        "specificity_penalty": specificity,
                        "base_expectancy": base["expectancy"],
                        "base_profit_factor": base["profit_factor"],
                        "status": status,
                    }
                )

    results = pd.DataFrame(result_rows).sort_values(["status", "expectancy", "profit_factor", "n_trades"], ascending=[True, False, False, False])
    results.to_csv(REPORT_DIR / "cross_timeframe_conditional_results.csv", index=False)
    top = results[results["status"].isin(["CONDITIONAL_GO", "CONDITIONAL_WATCH"])].head(20)
    lines = [
        "Conditional Edge Discovery - Cross-Timeframe Conditional Edge Report",
        "",
        f"Candidates reconstructed: {merged['candidate_id'].nunique()}",
        f"Trades reconstructed: {len(merged):,}",
        f"HTF context filters tested: {len(test_cols)}",
        "",
        "Promising cross-timeframe filters:",
    ]
    if top.empty:
        lines.append("No 1h/4h context filter survived conservative GO/WATCH criteria.")
    else:
        for _, row in top.iterrows():
            lines.append(
                f"{row['status']} | {row['symbol']} {row['timeframe']} | {row['context_filter']} | trades={int(row['n_trades'])} exp={row['expectancy']:.6f} pf={row['profit_factor']:.3f} dd={row['max_drawdown']:.4f}"
            )
    write_report(REPORT_DIR / "CROSS_TIMEFRAME_CONDITIONAL_EDGE_REPORT.txt", lines)


if __name__ == "__main__":
    main()
