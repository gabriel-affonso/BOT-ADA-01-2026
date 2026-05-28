#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
46_build_cross_market_interpretability.py

Summarize feature importance and regime/timeframe/BTC-context breakdowns for
the best cross_market_intraday_edge_research candidates.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from cross_market_intraday_utils import ensure_dir, label_path, setup_logging


def load_results(path: Path, top_n: int) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "passes_candidate_filter" in df.columns and df["passes_candidate_filter"].any():
        df = df[df["passes_candidate_filter"].astype(bool)]
    sort_cols = [c for c in ["profit_factor", "net_profit", "total_trades"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, ascending=[False] * len(sort_cols))
    return df.head(top_n)


def collect_importance(candidates: pd.DataFrame, models_dir: Path) -> pd.DataFrame:
    rows = []
    for _, cand in candidates.iterrows():
        name = cand.get("name")
        if not isinstance(name, str):
            name = f"{cand['block']}_{str(cand['symbol']).lower()}_{cand['timeframe']}_{cand['feature_set']}_{str(cand['target']).replace('target_', '')}_{str(cand.get('regime_filter', '') or 'nofilter')}"
        for path in (models_dir / name).glob("fold_*/feature_importance.csv"):
            imp = pd.read_csv(path)
            imp["candidate"] = name
            imp["symbol"] = cand.get("symbol")
            imp["timeframe"] = cand.get("timeframe")
            imp["block"] = cand.get("block")
            imp["fold"] = path.parent.name
            rows.append(imp)
    if not rows:
        return pd.DataFrame()
    all_imp = pd.concat(rows, ignore_index=True)
    return (
        all_imp.groupby(["candidate", "symbol", "timeframe", "block", "feature"], as_index=False)
        .agg(mean_gain=("gain", "mean"), mean_weight=("weight", "mean"), folds_present=("fold", "nunique"))
        .sort_values(["candidate", "mean_gain"], ascending=[True, False])
    )


def predictions_with_context(cand: pd.Series, labels_dir: Path, models_dir: Path) -> pd.DataFrame:
    symbol = str(cand["symbol"])
    timeframe = str(cand["timeframe"])
    target = str(cand["target"])
    name = cand.get("name")
    if not isinstance(name, str):
        name = f"{cand['block']}_{symbol.lower()}_{timeframe}_{cand['feature_set']}_{target.replace('target_', '')}_{str(cand.get('regime_filter', '') or 'nofilter')}"
    pred_path = models_dir / name / "all_fold_predictions.parquet"
    if not pred_path.exists():
        return pd.DataFrame()
    preds = pd.read_parquet(pred_path)
    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)
    labeled = pd.read_parquet(label_path(labels_dir, symbol, timeframe))
    labeled["open_time"] = pd.to_datetime(labeled["open_time"], utc=True)
    context_cols = [
        "open_time",
        "hour_utc",
        "day_of_week",
        "is_weekend",
        "momentum_regime",
        "vol_regime",
        "liquidity_regime",
        "reversal_risk_flag",
        "btc_trend_regime",
        "btc_vol_regime",
        "btc_stable_flag",
        "btc_adverse_jump_flag",
        "market_risk_on_flag",
        "market_risk_off_flag",
        "market_chop_flag",
        "market_positive_ratio_5",
    ]
    context_cols = [c for c in context_cols if c in labeled.columns]
    merged = preds.merge(labeled[context_cols], left_on="timestamp", right_on="open_time", how="left")
    merged["candidate"] = name
    merged["symbol"] = symbol
    merged["timeframe"] = timeframe
    merged["trade"] = merged["y_prob"] >= merged["threshold"]
    return merged


def breakdown(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty or any(c not in df.columns for c in group_cols):
        return pd.DataFrame()
    traded = df[df["trade"]].copy()
    if traded.empty:
        return pd.DataFrame()
    base_cols = ["candidate", "symbol", "timeframe"]
    effective_group_cols = [c for c in group_cols if c not in base_cols]
    return (
        traded.groupby(base_cols + effective_group_cols, dropna=False)
        .agg(trades=("trade", "size"), win_rate=("y_true", "mean"), avg_probability=("y_prob", "mean"))
        .reset_index()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build interpretability summaries for best candidates.")
    parser.add_argument("--results", type=Path, default=Path("reports/cross_market_intraday_edge_research/cross_market_edge_search_results.csv"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models/cross_market_intraday_edge_research"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels_intraday"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/interpretability"))
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    candidates = load_results(args.results, args.top_n)
    importance = collect_importance(candidates, args.models_dir)
    importance.to_csv(args.output_dir / "best_candidates_feature_importance.csv", index=False)

    contexts = [predictions_with_context(c, args.labels_dir, args.models_dir) for _, c in candidates.iterrows()]
    ctx = pd.concat([x for x in contexts if not x.empty], ignore_index=True) if any(not x.empty for x in contexts) else pd.DataFrame()
    breakdown(ctx, ["momentum_regime", "vol_regime", "liquidity_regime", "reversal_risk_flag"]).to_csv(
        args.output_dir / "best_candidates_regime_breakdown.csv", index=False
    )
    breakdown(ctx, ["timeframe"]).to_csv(args.output_dir / "best_candidates_timeframe_breakdown.csv", index=False)
    breakdown(ctx, ["btc_trend_regime", "btc_vol_regime", "btc_stable_flag", "btc_adverse_jump_flag"]).to_csv(
        args.output_dir / "best_candidates_btc_context_breakdown.csv", index=False
    )
    logging.info("Saved interpretability outputs to %s", args.output_dir)


if __name__ == "__main__":
    main()
