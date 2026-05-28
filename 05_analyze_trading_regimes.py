#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
05_analyze_trading_regimes.py

Regime analysis for ADAUSDC XGBoost walk-forward predictions.

Inputs:
    data/labels/adausdc_1m_labeled.parquet
    data/models/xgboost_walkforward/all_fold_predictions.parquet
    or:
    data/models/xgboost_walkforward/fold_XX/predictions.parquet

Outputs:
    data/reports/regime_analysis/
        regime_overall_metrics.csv
        regime_single_feature_metrics.csv
        regime_pair_feature_metrics.csv
        regime_quantile_feature_metrics.csv
        regime_candidate_filters.csv
        regime_analysis_metadata.json

Default target/economics are aligned with the best candidate so far:
    target_tp030_sl020_h15
    TP = 0.003
    SL = 0.002
    roundtrip_fee = 0.0010
    slippage = 0.0002
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


DEFAULT_REGIME_COLUMNS = [
    "ada_trend_regime_fast",
    "ada_trend_regime_slow",
    "ada_vol_regime",
    "ada_compression_regime",
    "btc_trend_regime",
    "ada_btc_same_direction_5m",
    "ada_btc_same_direction_15m",
    "hour",
    "dayofweek",
]

DEFAULT_NUMERIC_COLUMNS = [
    "realized_vol_15",
    "realized_vol_30",
    "realized_vol_60",
    "atr_pct_14",
    "bb_width_20",
    "rel_volume_15",
    "rel_volume_30",
    "rel_quote_volume_30",
    "taker_buy_ratio",
    "taker_buy_imbalance",
    "taker_buy_pressure_15",
    "taker_buy_pressure_30",
    "ret_5m",
    "ret_15m",
    "ret_30m",
    "roc_10",
    "roc_15",
    "rsi_14",
    "dist_ema_21",
    "dist_ema_50",
    "ema_9_21_spread",
    "ema_21_50_spread",
    "directional_persistence_15",
    "efficiency_ratio_15",
    "btc_ret_5m",
    "btc_ret_15m",
    "btc_realized_vol_30",
    "btc_dist_ema_50",
    "ada_btc_corr_60",
    "ada_btc_beta_60",
    "ret_15m_minus_btc_ret_15m",
]


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_csv_arg(raw: str) -> List[str]:
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def normalize_timestamp(df: pd.DataFrame, name: str = "timestamp") -> pd.DataFrame:
    if name in df.columns:
        out = df.copy()
        out[name] = pd.to_datetime(out[name], utc=True)
        return out

    if isinstance(df.index, pd.DatetimeIndex):
        out = df.copy()
        out[name] = pd.to_datetime(out.index, utc=True)
        return out

    raise ValueError("DataFrame must have a timestamp column or a DatetimeIndex.")


def load_predictions(model_dir: Path, split: str) -> pd.DataFrame:
    all_path = model_dir / "all_fold_predictions.parquet"

    if all_path.exists():
        logging.info("Reading predictions from %s", all_path)
        preds = pd.read_parquet(all_path)
    else:
        logging.info("Reading fold prediction files from %s", model_dir)
        frames = []
        for path in sorted(model_dir.glob("fold_*/predictions.parquet")):
            tmp = pd.read_parquet(path)
            try:
                tmp["fold_id"] = int(path.parent.name.split("_")[-1])
            except Exception:
                tmp["fold_id"] = -1
            frames.append(tmp)

        if not frames:
            raise FileNotFoundError(
                f"No prediction files found in {model_dir}. Run 04_train_xgboost_walkforward.py first."
            )

        preds = pd.concat(frames, axis=0, ignore_index=True)

    required = ["timestamp", "split", "y_true", "y_prob", "threshold", "y_pred"]
    missing = [c for c in required if c not in preds.columns]
    if missing:
        raise ValueError(f"Prediction dataframe missing columns: {missing}")

    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)

    if split != "all":
        preds = preds[preds["split"] == split].copy()

    preds = preds.sort_values("timestamp").reset_index(drop=True)

    logging.info(
        "Predictions rows=%d split=%s range=[%s, %s]",
        len(preds), split, preds["timestamp"].min(), preds["timestamp"].max()
    )

    return preds


def load_labeled(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Labeled dataset not found: {path}")

    logging.info("Reading labeled dataset from %s", path)
    df = pd.read_parquet(path)
    df = normalize_timestamp(df)
    df = df.sort_values("timestamp")

    logging.info(
        "Labeled dataset rows=%d columns=%d range=[%s, %s]",
        len(df), len(df.columns), df["timestamp"].min(), df["timestamp"].max()
    )

    return df


def breakeven_win_rate(tp_return: float, sl_return: float, roundtrip_fee: float, slippage: float) -> float:
    win_net = tp_return - roundtrip_fee - slippage
    loss_abs = sl_return + roundtrip_fee + slippage
    if win_net <= 0:
        return float("inf")
    return loss_abs / (loss_abs + win_net)


def max_drawdown(pnl: np.ndarray) -> float:
    if len(pnl) == 0:
        return 0.0
    equity = np.cumsum(pnl)
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    return float(dd.min())


def evaluate_subset(
    df: pd.DataFrame,
    mask: np.ndarray,
    threshold: float,
    tp_return: float,
    sl_return: float,
    roundtrip_fee: float,
    slippage: float,
    filter_name: str,
    filter_value: str,
) -> Dict[str, object]:
    mask = np.asarray(mask, dtype=bool)
    n_rows = int(mask.sum())

    if n_rows == 0:
        return {}

    sub = df.loc[mask]
    y = sub["y_true"].to_numpy(dtype=int)
    p = sub["y_prob"].to_numpy(dtype=float)
    trade_mask = p >= threshold
    n_trades = int(trade_mask.sum())

    out = {
        "filter": filter_name,
        "value": str(filter_value),
        "prob_threshold": float(threshold),
        "n_rows": n_rows,
        "base_pos_rate_in_subset": float(np.mean(y)) if len(y) else np.nan,
        "n_trades": n_trades,
        "trade_rate_in_subset": float(n_trades / n_rows) if n_rows else 0.0,
        "trade_rate_global": float(n_trades / len(df)) if len(df) else 0.0,
    }

    if n_trades == 0:
        out.update({
            "win_rate": 0.0,
            "expectancy": 0.0,
            "total_net_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "avg_y_prob_traded": np.nan,
            "median_y_prob_traded": np.nan,
        })
        return out

    y_trade = y[trade_mask]
    p_trade = p[trade_mask]

    win_net = tp_return - roundtrip_fee - slippage
    loss_net = -sl_return - roundtrip_fee - slippage
    pnl = np.where(y_trade == 1, win_net, loss_net).astype(float)

    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    pf = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    out.update({
        "win_rate": float(np.mean(y_trade)),
        "expectancy": float(np.mean(pnl)),
        "total_net_pnl": float(np.sum(pnl)),
        "profit_factor": float(pf),
        "max_drawdown": max_drawdown(pnl),
        "avg_y_prob_traded": float(np.mean(p_trade)),
        "median_y_prob_traded": float(np.median(p_trade)),
    })
    return out


def select_base_threshold(df: pd.DataFrame, mode: str, fixed: Optional[float], quantile: float) -> float:
    if mode == "fixed":
        if fixed is None:
            raise ValueError("--prob-threshold is required with --threshold-mode fixed")
        return float(fixed)

    if mode == "model":
        return float(pd.to_numeric(df["threshold"], errors="coerce").median())

    if mode == "quantile":
        return float(df["y_prob"].quantile(quantile))

    raise ValueError(f"Unknown threshold mode: {mode}")


def analyze_overall(df: pd.DataFrame, thresholds: List[float], args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    mask = np.ones(len(df), dtype=bool)

    for th in thresholds:
        rows.append(evaluate_subset(
            df, mask, th,
            args.tp_return, args.sl_return, args.roundtrip_fee, args.slippage,
            "ALL", "ALL"
        ))

    return pd.DataFrame(rows)


def analyze_single_categorical(df: pd.DataFrame, cols: List[str], thresholds: List[float], args: argparse.Namespace) -> pd.DataFrame:
    rows = []

    for col in cols:
        if col not in df.columns:
            continue

        values = sorted(df[col].dropna().unique().tolist())
        for value in values:
            mask = (df[col] == value).to_numpy()
            if mask.sum() < args.min_rows:
                continue

            for th in thresholds:
                res = evaluate_subset(
                    df, mask, th,
                    args.tp_return, args.sl_return, args.roundtrip_fee, args.slippage,
                    col, value
                )
                if res:
                    rows.append(res)

    return pd.DataFrame(rows)


def analyze_pair_categorical(df: pd.DataFrame, cols: List[str], thresholds: List[float], args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    available = [c for c in cols if c in df.columns]

    for c1, c2 in combinations(available, 2):
        groups = df[[c1, c2]].dropna().drop_duplicates()

        for _, g in groups.iterrows():
            v1, v2 = g[c1], g[c2]
            mask = ((df[c1] == v1) & (df[c2] == v2)).to_numpy()
            if mask.sum() < args.min_rows:
                continue

            label = f"{c1} AND {c2}"
            value = f"{c1}={v1} & {c2}={v2}"

            for th in thresholds:
                res = evaluate_subset(
                    df, mask, th,
                    args.tp_return, args.sl_return, args.roundtrip_fee, args.slippage,
                    label, value
                )
                if res:
                    rows.append(res)

    return pd.DataFrame(rows)


def analyze_numeric_quantiles(df: pd.DataFrame, cols: List[str], thresholds: List[float], args: argparse.Namespace) -> pd.DataFrame:
    rows = []

    for col in cols:
        if col not in df.columns:
            continue

        s = pd.to_numeric(df[col], errors="coerce")

        try:
            bins = pd.qcut(s, q=args.quantile_bins, duplicates="drop")
        except ValueError:
            continue

        bin_values = pd.Series(bins.astype(str), index=df.index)

        for value in sorted(bin_values.dropna().unique().tolist()):
            if value == "nan":
                continue

            mask = (bin_values == value).to_numpy()
            if mask.sum() < args.min_rows:
                continue

            for th in thresholds:
                res = evaluate_subset(
                    df, mask, th,
                    args.tp_return, args.sl_return, args.roundtrip_fee, args.slippage,
                    f"{col}_quantile", value
                )
                if res:
                    rows.append(res)

    return pd.DataFrame(rows)


def build_candidates(tables: List[pd.DataFrame], args: argparse.Namespace, br_wr: float) -> pd.DataFrame:
    frames = [t for t in tables if t is not None and not t.empty]
    if not frames:
        return pd.DataFrame()

    all_rows = pd.concat(frames, axis=0, ignore_index=True)

    candidates = all_rows[
        (all_rows["n_trades"] >= args.min_trades)
        & (all_rows["n_rows"] >= args.min_rows)
        & (all_rows["expectancy"] > args.min_expectancy)
        & (all_rows["win_rate"] >= max(args.min_win_rate, br_wr))
    ].copy()

    if candidates.empty:
        candidates = all_rows[
            (all_rows["n_trades"] >= args.min_trades)
            & (all_rows["n_rows"] >= args.min_rows)
        ].copy()
        candidates["candidate_note"] = "near_candidate_no_positive_expectancy_filter"
    else:
        candidates["candidate_note"] = "positive_expectancy_candidate"

    candidates = candidates.sort_values(
        ["expectancy", "profit_factor", "total_net_pnl", "n_trades"],
        ascending=[False, False, False, False],
    )

    return candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze trading regimes for ADAUSDC XGBoost predictions.")

    parser.add_argument("--labeled-data", type=Path, default=Path("data/labels/adausdc_1m_labeled.parquet"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/xgboost_walkforward"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/reports/regime_analysis"))

    parser.add_argument("--target", type=str, default="target_tp030_sl020_h15")
    parser.add_argument("--valid-col", type=str, default="label_valid_tp030_sl020_h15")
    parser.add_argument("--split", type=str, default="test", choices=["test", "valid", "all"])

    parser.add_argument("--threshold-mode", type=str, default="model", choices=["model", "fixed", "quantile"])
    parser.add_argument("--prob-threshold", type=float, default=None)
    parser.add_argument("--prob-quantile", type=float, default=0.995)
    parser.add_argument("--extra-thresholds", type=str, default="0.70,0.75,0.80,0.85,0.90")

    parser.add_argument("--tp-return", type=float, default=0.003)
    parser.add_argument("--sl-return", type=float, default=0.002)
    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)

    parser.add_argument("--min-rows", type=int, default=500)
    parser.add_argument("--min-trades", type=int, default=20)
    parser.add_argument("--min-win-rate", type=float, default=0.0)
    parser.add_argument("--min-expectancy", type=float, default=0.0)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--quantile-bins", type=int, default=5)

    parser.add_argument("--categorical-cols", type=str, default="")
    parser.add_argument("--numeric-cols", type=str, default="")

    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)

    preds = load_predictions(args.model_dir, args.split)
    labeled = load_labeled(args.labeled_data)

    categorical_cols = list(dict.fromkeys(DEFAULT_REGIME_COLUMNS + parse_csv_arg(args.categorical_cols)))
    numeric_cols = list(dict.fromkeys(DEFAULT_NUMERIC_COLUMNS + parse_csv_arg(args.numeric_cols)))
    needed_cols = ["timestamp", args.target, args.valid_col] + categorical_cols + numeric_cols
    needed_cols = [c for c in needed_cols if c in labeled.columns]

    missing_default = [c for c in categorical_cols + numeric_cols if c not in labeled.columns]
    if missing_default:
        logging.warning("Missing requested regime columns, skipped: %s", missing_default[:40])

    merged = preds.merge(labeled[needed_cols], on="timestamp", how="left", validate="many_to_one")
    before = len(merged)
    merged = merged[merged[args.valid_col].astype(bool)].copy()
    merged = merged.dropna(subset=["y_true", "y_prob"])
    logging.info("Merged rows=%d; dropped=%d", len(merged), before - len(merged))

    base_threshold = select_base_threshold(merged, args.threshold_mode, args.prob_threshold, args.prob_quantile)
    thresholds = [base_threshold] + [float(x) for x in parse_csv_arg(args.extra_thresholds)]
    thresholds = sorted(set(round(float(t), 6) for t in thresholds))

    br_wr = breakeven_win_rate(args.tp_return, args.sl_return, args.roundtrip_fee, args.slippage)

    logging.info("Thresholds to analyze: %s", thresholds)
    logging.info(
        "Economics: TP=%.4f SL=%.4f fee=%.4f slippage=%.4f breakeven_wr=%.4f",
        args.tp_return, args.sl_return, args.roundtrip_fee, args.slippage, br_wr
    )

    available_cat = [c for c in categorical_cols if c in merged.columns]
    available_num = [c for c in numeric_cols if c in merged.columns]

    overall = analyze_overall(merged, thresholds, args)
    single = analyze_single_categorical(merged, available_cat, thresholds, args)
    pair = analyze_pair_categorical(merged, available_cat, thresholds, args)
    quant = analyze_numeric_quantiles(merged, available_num, thresholds, args)

    overall.to_csv(args.output_dir / "regime_overall_metrics.csv", index=False)
    single.to_csv(args.output_dir / "regime_single_feature_metrics.csv", index=False)
    pair.to_csv(args.output_dir / "regime_pair_feature_metrics.csv", index=False)
    quant.to_csv(args.output_dir / "regime_quantile_feature_metrics.csv", index=False)

    candidates = build_candidates([single, pair, quant], args, br_wr)
    candidates.to_csv(args.output_dir / "regime_candidate_filters.csv", index=False)

    metadata = {
        "script": "05_analyze_trading_regimes.py",
        "target": args.target,
        "valid_col": args.valid_col,
        "split": args.split,
        "rows_analyzed": int(len(merged)),
        "thresholds": thresholds,
        "economics": {
            "tp_return": args.tp_return,
            "sl_return": args.sl_return,
            "roundtrip_fee": args.roundtrip_fee,
            "slippage": args.slippage,
            "breakeven_win_rate": br_wr,
        },
        "categorical_columns_used": available_cat,
        "numeric_columns_used": available_num,
        "warning": "Regime filters discovered on test folds are hypotheses; validate on later unseen folds.",
    }

    with open(args.output_dir / "regime_analysis_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logging.info("Saved reports to %s", args.output_dir)

    logging.info("\nOVERALL:\n%s", overall.to_string(index=False))

    if not candidates.empty:
        display_cols = [
            "filter", "value", "prob_threshold", "n_rows", "n_trades",
            "win_rate", "expectancy", "total_net_pnl", "profit_factor",
            "trade_rate_global", "candidate_note"
        ]
        display_cols = [c for c in display_cols if c in candidates.columns]
        logging.info("\nTOP CANDIDATE FILTERS:\n%s", candidates.head(args.top_n)[display_cols].to_string(index=False))
    else:
        logging.info("No candidate filters found.")

    logging.info("Done.")


if __name__ == "__main__":
    main()
