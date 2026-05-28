#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
10_train_regime_specialized_models.py

Regime-first walk-forward research.

Modes:
    global_thresholds_by_regime:
        Train one global model per fold, choose thresholds per regime on the
        validation slice, evaluate per regime on the test slice.

    separate_models:
        Train one model per regime per fold when sample-size guards pass.

Outputs:
    reports/regime_specialization_report.csv
    reports/regime_specialization_fold_metrics.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    load_numbered_module,
    normalize_datetime_index,
    parse_threshold_grid,
    profit_factor,
    setup_logging,
    sharpe_like,
    write_json,
)


def load_data(args: argparse.Namespace, train_mod) -> tuple[pd.DataFrame, List[str]]:
    df, feature_cols = train_mod.load_dataset(
        labeled_path=args.input,
        feature_columns_path=args.feature_columns,
        target_col=args.target,
        valid_col=args.valid_col,
        start=args.start,
        end=args.end,
    )
    regimes = normalize_datetime_index(pd.read_parquet(args.regimes))
    if "market_regime" not in regimes.columns:
        raise ValueError(f"{args.regimes} must contain market_regime")
    df = df.join(regimes[["market_regime"]], how="left")
    df["market_regime"] = df["market_regime"].fillna("unknown")
    return df, feature_cols


def make_model(train_mod, args: argparse.Namespace, y_train: pd.Series, fold_id: int):
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    scale_pos_weight = neg / max(pos, 1)
    if args.max_scale_pos_weight is not None:
        scale_pos_weight = min(scale_pos_weight, args.max_scale_pos_weight)
    model = train_mod.make_xgb_model(
        scale_pos_weight=scale_pos_weight,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        reg_lambda=args.reg_lambda,
        reg_alpha=args.reg_alpha,
        tree_method=args.tree_method,
        random_state=args.seed + fold_id,
        n_jobs=args.n_jobs,
    )
    return model, float(scale_pos_weight)


def evaluate_regime_slice(
    train_mod,
    frame: pd.DataFrame,
    y_prob: np.ndarray,
    threshold: float,
    target_col: str,
    args: argparse.Namespace,
) -> Dict[str, float]:
    y = frame[target_col].to_numpy(dtype=int)
    trade_mask = y_prob >= threshold
    n_trades = int(trade_mask.sum())
    auc = train_mod.safe_auc(y, y_prob)
    cls = train_mod.classification_metrics(y, y_prob, threshold)
    trade = train_mod.evaluate_threshold(
        y_true=y,
        y_prob=y_prob,
        threshold=threshold,
        tp_return=args.tp_return,
        sl_return=args.sl_return,
        roundtrip_fee=args.roundtrip_fee,
        slippage=args.slippage,
    )
    if n_trades:
        returns = np.where(
            y[trade_mask] == 1,
            args.tp_return - args.roundtrip_fee - args.slippage,
            -args.sl_return - args.roundtrip_fee - args.slippage,
        )
    else:
        returns = np.array([], dtype=float)
    return {
        "auc": float(auc),
        "precision_at_threshold": float(cls["precision"]),
        "win_rate": float(trade.win_rate),
        "net_expectancy": float(trade.expectancy),
        "profit_factor": float(trade.profit_factor),
        "max_drawdown": float(trade.max_drawdown),
        "n_trades": int(trade.n_trades),
        "total_net_pnl": float(trade.total_net_pnl),
        "median_trade_return": float(np.median(returns)) if len(returns) else 0.0,
        "sharpe_like": float(sharpe_like(returns)) if len(returns) else 0.0,
    }


def run_global_thresholds_by_regime(
    df: pd.DataFrame,
    feature_cols: List[str],
    train_mod,
    folds: List[tuple],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    thresholds = parse_threshold_grid(args.threshold_grid)

    for fold_id, window in enumerate(folds, start=1):
        train_start, train_end, valid_start, valid_end, test_start, test_end = window
        train = df[(df.index >= train_start) & (df.index < train_end)]
        valid = df[(df.index >= valid_start) & (df.index < valid_end)]
        test = df[(df.index >= test_start) & (df.index < test_end)]

        model, spw = make_model(train_mod, args, train[args.target], fold_id)
        model = train_mod.fit_model(
            model,
            train[feature_cols].astype("float32"),
            train[args.target].astype("int8"),
            valid[feature_cols].astype("float32"),
            valid[args.target].astype("int8"),
            args.early_stopping_rounds,
        )
        ensure_dir(args.output_dir / f"fold_{fold_id:02d}")
        joblib.dump(model, args.output_dir / f"fold_{fold_id:02d}" / "global_xgb_model.joblib")
        valid_prob = train_mod.predict_proba_positive(model, valid[feature_cols].astype("float32"))
        test_prob = train_mod.predict_proba_positive(model, test[feature_cols].astype("float32"))

        for regime in sorted(valid["market_regime"].dropna().unique()):
            vmask = valid["market_regime"].eq(regime).to_numpy()
            tmask = test["market_regime"].eq(regime).to_numpy()
            vreg = valid.loc[vmask]
            treg = test.loc[tmask]
            if len(vreg) < args.min_regime_train_candles or len(treg) == 0:
                continue
            if int(vreg[args.target].sum()) < args.min_positive_opportunities:
                continue

            best, _ = train_mod.find_best_threshold(
                y_true=vreg[args.target].to_numpy(dtype=int),
                y_prob=valid_prob[vmask],
                thresholds=thresholds,
                tp_return=args.tp_return,
                sl_return=args.sl_return,
                roundtrip_fee=args.roundtrip_fee,
                slippage=args.slippage,
                min_trades=args.min_valid_trades,
                min_trade_rate=0.0,
                objective="expectancy",
            )
            metrics = evaluate_regime_slice(train_mod, treg, test_prob[tmask], best.threshold, args.target, args)
            rows.append(
                {
                    "mode": args.mode,
                    "fold_id": fold_id,
                    "regime": regime,
                    "threshold": float(best.threshold),
                    "n_train_candles": int((train["market_regime"] == regime).sum()),
                    "n_valid_candles": int(len(vreg)),
                    "n_test_candles": int(len(treg)),
                    "train_positive": int(train.loc[train["market_regime"] == regime, args.target].sum()),
                    "scale_pos_weight": spw,
                    **metrics,
                }
            )
    return rows


def run_separate_models(
    df: pd.DataFrame,
    feature_cols: List[str],
    train_mod,
    folds: List[tuple],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    thresholds = parse_threshold_grid(args.threshold_grid)

    for fold_id, window in enumerate(folds, start=1):
        train_start, train_end, valid_start, valid_end, test_start, test_end = window
        fold_train = df[(df.index >= train_start) & (df.index < train_end)]
        fold_valid = df[(df.index >= valid_start) & (df.index < valid_end)]
        fold_test = df[(df.index >= test_start) & (df.index < test_end)]

        for regime in sorted(fold_train["market_regime"].dropna().unique()):
            train = fold_train[fold_train["market_regime"] == regime]
            valid = fold_valid[fold_valid["market_regime"] == regime]
            test = fold_test[fold_test["market_regime"] == regime]
            if len(train) < args.min_regime_train_candles or len(valid) < args.min_valid_rows or len(test) == 0:
                continue
            if int(train[args.target].sum()) < args.min_positive_opportunities:
                continue
            if len(train[args.target].unique()) < 2 or len(valid[args.target].unique()) < 2:
                continue

            model, spw = make_model(train_mod, args, train[args.target], fold_id)
            model = train_mod.fit_model(
                model,
                train[feature_cols].astype("float32"),
                train[args.target].astype("int8"),
                valid[feature_cols].astype("float32"),
                valid[args.target].astype("int8"),
                args.early_stopping_rounds,
            )
            fold_dir = args.output_dir / f"fold_{fold_id:02d}" / f"regime_{regime}"
            ensure_dir(fold_dir)
            joblib.dump(model, fold_dir / "xgb_model.joblib")
            valid_prob = train_mod.predict_proba_positive(model, valid[feature_cols].astype("float32"))
            test_prob = train_mod.predict_proba_positive(model, test[feature_cols].astype("float32"))
            best, _ = train_mod.find_best_threshold(
                y_true=valid[args.target].to_numpy(dtype=int),
                y_prob=valid_prob,
                thresholds=thresholds,
                tp_return=args.tp_return,
                sl_return=args.sl_return,
                roundtrip_fee=args.roundtrip_fee,
                slippage=args.slippage,
                min_trades=args.min_valid_trades,
                min_trade_rate=0.0,
                objective="expectancy",
            )
            metrics = evaluate_regime_slice(train_mod, test, test_prob, best.threshold, args.target, args)
            rows.append(
                {
                    "mode": args.mode,
                    "fold_id": fold_id,
                    "regime": regime,
                    "threshold": float(best.threshold),
                    "n_train_candles": int(len(train)),
                    "n_valid_candles": int(len(valid)),
                    "n_test_candles": int(len(test)),
                    "train_positive": int(train[args.target].sum()),
                    "scale_pos_weight": spw,
                    **metrics,
                }
            )
    return rows


def aggregate_report(fold_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if fold_df.empty:
        return fold_df
    rows = []
    for (mode, regime), g in fold_df.groupby(["mode", "regime"], dropna=False):
        total_trades = int(g["n_trades"].sum())
        folds_total = int(g["fold_id"].nunique())
        folds_positive = int((g["net_expectancy"] > 0).sum())
        weighted_expectancy = (
            float(np.average(g["net_expectancy"], weights=np.maximum(g["n_trades"], 1)))
            if total_trades
            else float(g["net_expectancy"].mean())
        )
        row = {
            "mode": mode,
            "regime": regime,
            "folds_total": folds_total,
            "folds_positive": folds_positive,
            "positive_fold_rate": folds_positive / max(folds_total, 1),
            "n_candles_train_mean": float(g["n_train_candles"].mean()),
            "n_candles_test_sum": int(g["n_test_candles"].sum()),
            "positive_opportunities_train_sum": int(g["train_positive"].sum()),
            "auc_mean": float(g["auc"].mean()),
            "precision_at_threshold_mean": float(g["precision_at_threshold"].mean()),
            "win_rate_weighted": float(np.average(g["win_rate"], weights=np.maximum(g["n_trades"], 1))) if total_trades else 0.0,
            "net_expectancy": weighted_expectancy,
            "profit_factor_mean": float(pd.to_numeric(g["profit_factor"], errors="coerce").replace([np.inf, -np.inf], np.nan).mean()),
            "max_drawdown_sum": float(g["max_drawdown"].sum()),
            "n_trades": total_trades,
            "threshold_median": float(g["threshold"].median()),
            "threshold_max": float(g["threshold"].max()),
            "stability_score": float((folds_positive / max(folds_total, 1)) * np.log1p(total_trades)),
        }
        row["tradeable"] = bool(
            row["net_expectancy"] > 0
            and row["profit_factor_mean"] > 1.1
            and row["n_trades"] >= 50
            and row["positive_fold_rate"] >= 0.40
            and row["threshold_median"] < 0.85
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["tradeable", "net_expectancy", "stability_score"], ascending=[False, False, False])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate regime-specialized models.")
    parser.add_argument("--input", type=Path, default=Path("data/labels/ADAUSDC_1m_with_15m_1h_context_labeled.parquet"))
    parser.add_argument("--fallback-input", type=Path, default=Path("data/labels/adausdc_1m_labeled.parquet"))
    parser.add_argument("--feature-columns", type=Path, default=Path("data/labels/ADAUSDC_1m_with_15m_1h_context_model_columns.txt"))
    parser.add_argument("--fallback-feature-columns", type=Path, default=Path("data/labels/adausdc_1m_model_columns.txt"))
    parser.add_argument("--regimes", type=Path, default=Path("data/regimes/ADAUSDC_regimes.parquet"))
    parser.add_argument("--train-module", type=Path, default=Path("04_train_xgboost_walkforward.py"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/regime_specialized"))
    parser.add_argument("--report", type=Path, default=Path("reports/regime_specialization_report.csv"))
    parser.add_argument("--fold-report", type=Path, default=Path("reports/regime_specialization_fold_metrics.csv"))
    parser.add_argument("--mode", choices=["global_thresholds_by_regime", "separate_models"], default="global_thresholds_by_regime")
    parser.add_argument("--target", type=str, default="target_tp030_sl020_h15")
    parser.add_argument("--valid-col", type=str, default="label_valid_tp030_sl020_h15")
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--valid-days", type=int, default=30)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--step-days", type=int, default=30)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--min-train-rows", type=int, default=100_000)
    parser.add_argument("--min-valid-rows", type=int, default=5_000)
    parser.add_argument("--min-test-rows", type=int, default=5_000)
    parser.add_argument("--min-regime-train-candles", type=int, default=5_000)
    parser.add_argument("--min-positive-opportunities", type=int, default=100)
    parser.add_argument("--min-valid-trades", type=int, default=20)
    parser.add_argument("--threshold-grid", type=str, default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90")
    parser.add_argument("--tp-return", type=float, default=0.003)
    parser.add_argument("--sl-return", type=float, default=0.002)
    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--n-estimators", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-child-weight", type=float, default=20.0)
    parser.add_argument("--subsample", type=float, default=0.80)
    parser.add_argument("--colsample-bytree", type=float, default=0.75)
    parser.add_argument("--reg-lambda", type=float, default=5.0)
    parser.add_argument("--reg-alpha", type=float, default=0.5)
    parser.add_argument("--early-stopping-rounds", type=int, default=75)
    parser.add_argument("--tree-method", type=str, default="hist")
    parser.add_argument("--max-scale-pos-weight", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if not args.input.exists():
        args.input = args.fallback_input
    if not args.feature_columns.exists():
        args.feature_columns = args.fallback_feature_columns
    ensure_dir(args.output_dir)
    ensure_dir(args.report.parent)

    train_mod = load_numbered_module(args.train_module, "train_mod_04")
    df, feature_cols = load_data(args, train_mod)
    folds = train_mod.generate_walkforward_folds(
        df=df,
        train_days=args.train_days,
        valid_days=args.valid_days,
        test_days=args.test_days,
        step_days=args.step_days,
        min_train_rows=args.min_train_rows,
        min_valid_rows=args.min_valid_rows,
        min_test_rows=args.min_test_rows,
        max_folds=args.max_folds,
    )
    logging.info("Generated %d folds for regime-first mode=%s.", len(folds), args.mode)

    if args.mode == "global_thresholds_by_regime":
        rows = run_global_thresholds_by_regime(df, feature_cols, train_mod, folds, args)
    else:
        rows = run_separate_models(df, feature_cols, train_mod, folds, args)

    fold_df = pd.DataFrame(rows)
    fold_df.to_csv(args.fold_report, index=False)
    report = aggregate_report(fold_df, args)
    report.to_csv(args.report, index=False)
    write_json(
        args.output_dir / "run_config.json",
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    )
    logging.info("Saved fold metrics to %s", args.fold_report)
    logging.info("Saved aggregate report to %s", args.report)
    if not report.empty:
        logging.info("\n%s", report.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
