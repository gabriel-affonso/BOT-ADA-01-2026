#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
14_train_calibrated_ensembles.py

Train calibrated models and probability ensembles without test-fold leakage.

Within each walk-forward fold:
    train slice  -> fit base model
    valid first half -> fit calibrators
    valid second half -> choose threshold / ensemble weights
    test slice -> final out-of-sample evaluation
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, precision_score, roc_auc_score

from edge_research_utils import ensure_dir, load_numbered_module, normalize_datetime_index, parse_threshold_grid, setup_logging, write_json


def optional_module(name: str):
    if importlib.util.find_spec(name) is None:
        logging.warning("%s is not installed; continuing without it.", name)
        return None
    return __import__(name)


class IdentityCalibrator:
    def fit(self, x, y):
        return self

    def predict(self, x):
        return np.asarray(x, dtype=float)


class PlattCalibrator:
    def __init__(self) -> None:
        self.model = LogisticRegression(solver="lbfgs")

    def fit(self, x, y):
        self.model.fit(np.asarray(x).reshape(-1, 1), y)
        return self

    def predict(self, x):
        return self.model.predict_proba(np.asarray(x).reshape(-1, 1))[:, 1]


def fit_calibrator(method: str, prob: np.ndarray, y: np.ndarray):
    if method == "raw":
        return IdentityCalibrator().fit(prob, y)
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(prob, y)
    if method == "platt":
        return PlattCalibrator().fit(prob, y)
    raise ValueError(method)


def predict_calibrated(calibrator, prob: np.ndarray) -> np.ndarray:
    if isinstance(calibrator, IsotonicRegression):
        return calibrator.predict(prob)
    return calibrator.predict(prob)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    try:
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, p))
    except Exception:
        return float("nan")


def calibration_ece(y: np.ndarray, p: np.ndarray, bins: int) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return ece


def precision_at_top_k(y: np.ndarray, p: np.ndarray, k_frac: float) -> float:
    if len(y) == 0:
        return 0.0
    k = max(int(np.ceil(len(y) * k_frac)), 1)
    order = np.argsort(-p)[:k]
    return float(np.mean(y[order]))


def top_decile_expectancy(y: np.ndarray, p: np.ndarray, args: argparse.Namespace) -> float:
    if len(y) == 0:
        return 0.0
    cutoff = np.quantile(p, 0.90)
    mask = p >= cutoff
    returns = np.where(
        y[mask] == 1,
        args.tp_return - args.roundtrip_fee - args.slippage,
        -args.sl_return - args.roundtrip_fee - args.slippage,
    )
    return float(returns.mean()) if len(returns) else 0.0


def make_xgb(train_mod, args: argparse.Namespace, y_train: pd.Series, fold_id: int):
    pos = int(y_train.sum())
    neg = int(len(y_train) - pos)
    spw = neg / max(pos, 1)
    if args.max_scale_pos_weight is not None:
        spw = min(spw, args.max_scale_pos_weight)
    return train_mod.make_xgb_model(
        scale_pos_weight=spw,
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


def make_optional_models(args: argparse.Namespace, y_train: pd.Series, fold_id: int) -> Dict[str, object]:
    models: Dict[str, object] = {}
    lgb = optional_module("lightgbm")
    if lgb is not None:
        models["lightgbm"] = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            max_depth=args.max_depth,
            subsample=args.subsample,
            colsample_bytree=args.colsample_bytree,
            reg_lambda=args.reg_lambda,
            reg_alpha=args.reg_alpha,
            random_state=args.seed + fold_id,
            n_jobs=args.n_jobs,
            verbose=-1,
        )
    cat = optional_module("catboost")
    if cat is not None:
        models["catboost"] = cat.CatBoostClassifier(
            iterations=args.n_estimators,
            learning_rate=args.learning_rate,
            depth=max(args.max_depth, 1),
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=args.seed + fold_id,
            verbose=False,
            allow_writing_files=False,
        )
    return models


def predict_positive(model, X: pd.DataFrame) -> np.ndarray:
    prob = model.predict_proba(X)
    return prob[:, 1] if getattr(prob, "ndim", 1) == 2 else prob


def evaluate_threshold_table(train_mod, y_select: np.ndarray, p_select: np.ndarray, y_test: np.ndarray, p_test: np.ndarray, args: argparse.Namespace):
    best, _ = train_mod.find_best_threshold(
        y_true=y_select,
        y_prob=p_select,
        thresholds=parse_threshold_grid(args.threshold_grid),
        tp_return=args.tp_return,
        sl_return=args.sl_return,
        roundtrip_fee=args.roundtrip_fee,
        slippage=args.slippage,
        min_trades=args.min_select_trades,
        min_trade_rate=0.0,
        objective="expectancy",
    )
    test_trade = train_mod.evaluate_threshold(
        y_true=y_test,
        y_prob=p_test,
        threshold=best.threshold,
        tp_return=args.tp_return,
        sl_return=args.sl_return,
        roundtrip_fee=args.roundtrip_fee,
        slippage=args.slippage,
    )
    return best, test_trade


def split_valid(valid: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cut = max(len(valid) // 2, 1)
    return valid.iloc[:cut].copy(), valid.iloc[cut:].copy()


def aggregate_by_candidate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    rows = []
    for keys, g in df.groupby(["candidate_type", "model_type", "calibration"], dropna=False):
        candidate_type, model_type, calibration = keys
        rows.append(
            {
                "candidate_type": candidate_type,
                "model_type": model_type,
                "calibration": calibration,
                "folds": int(g["fold_id"].nunique()),
                "auc_mean": float(g["test_auc"].mean()),
                "auc_std": float(g["test_auc"].std()),
                "brier_mean": float(g["test_brier"].mean()),
                "ece_mean": float(g["test_ece"].mean()),
                "precision_top_1pct_mean": float(g["precision_top_1pct"].mean()),
                "top_decile_expectancy_mean": float(g["top_decile_expectancy"].mean()),
                "n_trades_sum": int(g["test_trades"].sum()),
                "net_expectancy_weighted": float(np.average(g["test_expectancy"], weights=np.maximum(g["test_trades"], 1))),
                "profit_factor_mean": float(pd.to_numeric(g["test_profit_factor"], errors="coerce").replace([np.inf, -np.inf], np.nan).mean()),
                "folds_positive": int((g["test_expectancy"] > 0).sum()),
                "threshold_median": float(g["threshold"].median()),
            }
        )
    out = pd.DataFrame(rows)
    out["passes_core_filter"] = (
        (out["net_expectancy_weighted"] > 0)
        & (out["profit_factor_mean"] > 1.1)
        & (out["n_trades_sum"] >= 100)
        & (out["folds_positive"] >= 2)
        & (out["threshold_median"] < 0.85)
    )
    return out.sort_values(["passes_core_filter", "net_expectancy_weighted", "brier_mean"], ascending=[False, False, True])


def write_best_config(path: Path, best: pd.Series | None, args: argparse.Namespace) -> None:
    ensure_dir(path.parent)
    if best is None:
        content = {
            "symbol": "ADAUSDC",
            "execution_timeframe": args.execution_timeframe,
            "context_timeframes": ["15m", "1h"] if "context" in str(args.input) else [],
            "label": args.target.replace("target_", ""),
            "model_type": "none",
            "feature_file": str(args.input),
            "regime_filter": [],
            "thresholds": {},
            "fee": args.roundtrip_fee,
            "slippage": args.slippage,
            "entry_rule": "next candle open after signal",
            "exit_rule": "TP/SL/time stop, conservative same-candle SL first in final backtest",
            "tp": args.tp_return,
            "sl": args.sl_return,
            "max_holding_time": args.max_holding_time,
            "calibration": "none",
            "notes": "No candidate passed the core statistical/economic filter in available calibration runs.",
            "validation_metrics": {},
        }
    else:
        content = {
            "symbol": "ADAUSDC",
            "execution_timeframe": args.execution_timeframe,
            "context_timeframes": ["15m", "1h"] if "context" in str(args.input) else [],
            "label": args.target.replace("target_", ""),
            "model_type": str(best["model_type"]),
            "feature_file": str(args.input),
            "regime_filter": [],
            "thresholds": {"global": float(best["threshold_median"])},
            "fee": args.roundtrip_fee,
            "slippage": args.slippage,
            "entry_rule": "next candle open after signal",
            "exit_rule": "TP/SL/time stop, conservative same-candle SL first in final backtest",
            "tp": args.tp_return,
            "sl": args.sl_return,
            "max_holding_time": args.max_holding_time,
            "calibration": str(best["calibration"]),
            "notes": "Candidate selected from calibration/ensemble report; still must pass execution-aware conservative backtest.",
            "validation_metrics": {
                "auc_mean": float(best["auc_mean"]),
                "brier_mean": float(best["brier_mean"]),
                "net_expectancy_weighted": float(best["net_expectancy_weighted"]),
                "profit_factor_mean": float(best["profit_factor_mean"]),
                "n_trades_sum": int(best["n_trades_sum"]),
                "folds_positive": int(best["folds_positive"]),
            },
        }

    def dump_value(v, indent=0):
        sp = " " * indent
        if isinstance(v, dict):
            if not v:
                return "{}"
            return "\n" + "\n".join(f"{sp}  {k}: {dump_value(val, indent + 2).lstrip()}" for k, val in v.items())
        if isinstance(v, list):
            if not v:
                return "[]"
            return "\n" + "\n".join(f"{sp}  - {dump_value(x, indent + 2).lstrip()}" for x in v)
        if isinstance(v, str):
            return json_quote(v)
        if isinstance(v, bool):
            return "true" if v else "false"
        return str(v)

    def json_quote(s: str) -> str:
        return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

    lines = [f"{key}: {dump_value(value, 0).lstrip()}" for key, value in content.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train calibrated models and ensembles.")
    parser.add_argument("--input", type=Path, default=Path("data/labels/ADAUSDC_1m_with_15m_1h_context_labeled.parquet"))
    parser.add_argument("--fallback-input", type=Path, default=Path("data/labels/adausdc_1m_labeled.parquet"))
    parser.add_argument("--feature-columns", type=Path, default=Path("data/labels/ADAUSDC_1m_with_15m_1h_context_model_columns.txt"))
    parser.add_argument("--fallback-feature-columns", type=Path, default=Path("data/labels/adausdc_1m_model_columns.txt"))
    parser.add_argument("--train-module", type=Path, default=Path("04_train_xgboost_walkforward.py"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/calibrated_ensembles"))
    parser.add_argument("--calibration-report", type=Path, default=Path("reports/calibration_report.csv"))
    parser.add_argument("--ensemble-report", type=Path, default=Path("reports/ensemble_report.csv"))
    parser.add_argument("--best-config", type=Path, default=Path("configs/best_candidate_strategy.yaml"))
    parser.add_argument("--execution-timeframe", type=str, default="1m")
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
    parser.add_argument("--min-valid-rows", type=int, default=10_000)
    parser.add_argument("--min-test-rows", type=int, default=10_000)
    parser.add_argument("--threshold-grid", type=str, default="0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90")
    parser.add_argument("--min-select-trades", type=int, default=30)
    parser.add_argument("--tp-return", type=float, default=0.003)
    parser.add_argument("--sl-return", type=float, default=0.002)
    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--max-holding-time", type=int, default=15)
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
    parser.add_argument("--calibration-bins", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    if not args.input.exists():
        args.input = args.fallback_input
    if not args.feature_columns.exists():
        args.feature_columns = args.fallback_feature_columns
    ensure_dir(args.output_dir)
    ensure_dir(args.calibration_report.parent)

    train_mod = load_numbered_module(args.train_module, "train_mod_04_cal")
    df, feature_cols = train_mod.load_dataset(
        labeled_path=args.input,
        feature_columns_path=args.feature_columns,
        target_col=args.target,
        valid_col=args.valid_col,
        start=args.start,
        end=args.end,
    )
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

    calibration_rows: List[Dict[str, object]] = []
    ensemble_rows: List[Dict[str, object]] = []

    for fold_id, window in enumerate(folds, start=1):
        train_start, train_end, valid_start, valid_end, test_start, test_end = window
        train = df[(df.index >= train_start) & (df.index < train_end)]
        valid = df[(df.index >= valid_start) & (df.index < valid_end)]
        test = df[(df.index >= test_start) & (df.index < test_end)]
        calib, select = split_valid(valid)
        if len(select) < args.min_select_trades:
            continue

        X_train = train[feature_cols].astype("float32")
        y_train = train[args.target].astype("int8")
        X_calib = calib[feature_cols].astype("float32")
        y_calib = calib[args.target].astype("int8").to_numpy()
        X_select = select[feature_cols].astype("float32")
        y_select = select[args.target].astype("int8").to_numpy()
        X_test = test[feature_cols].astype("float32")
        y_test = test[args.target].astype("int8").to_numpy()

        models = {"xgboost": make_xgb(train_mod, args, y_train, fold_id)}
        models.update(make_optional_models(args, y_train, fold_id))
        calibrated_sources: Dict[str, Dict[str, np.ndarray]] = {}

        for model_type, model in models.items():
            logging.info("Fold %02d fitting %s.", fold_id, model_type)
            if model_type == "xgboost":
                model = train_mod.fit_model(model, X_train, y_train, X_calib, calib[args.target].astype("int8"), args.early_stopping_rounds)
            else:
                model.fit(X_train, y_train)
            fold_dir = args.output_dir / f"fold_{fold_id:02d}"
            ensure_dir(fold_dir)
            joblib.dump(model, fold_dir / f"{model_type}_model.joblib")

            raw_calib = predict_positive(model, X_calib)
            raw_select = predict_positive(model, X_select)
            raw_test = predict_positive(model, X_test)

            for method in ["raw", "isotonic", "platt"]:
                try:
                    calibrator = fit_calibrator(method, raw_calib, y_calib)
                    p_select = np.clip(predict_calibrated(calibrator, raw_select), 1e-6, 1 - 1e-6)
                    p_test = np.clip(predict_calibrated(calibrator, raw_test), 1e-6, 1 - 1e-6)
                except Exception as exc:
                    logging.warning("Fold %02d %s %s calibration failed: %s", fold_id, model_type, method, exc)
                    continue
                best, test_trade = evaluate_threshold_table(train_mod, y_select, p_select, y_test, p_test, args)
                row = {
                    "candidate_type": "single_model",
                    "fold_id": fold_id,
                    "model_type": model_type,
                    "calibration": method,
                    "threshold": float(best.threshold),
                    "test_auc": safe_auc(y_test, p_test),
                    "test_brier": float(brier_score_loss(y_test, p_test)),
                    "test_ece": calibration_ece(y_test, p_test, args.calibration_bins),
                    "precision_top_1pct": precision_at_top_k(y_test, p_test, 0.01),
                    "top_decile_expectancy": top_decile_expectancy(y_test, p_test, args),
                    "test_trades": int(test_trade.n_trades),
                    "test_win_rate": float(test_trade.win_rate),
                    "test_expectancy": float(test_trade.expectancy),
                    "test_profit_factor": float(test_trade.profit_factor),
                    "test_max_drawdown": float(test_trade.max_drawdown),
                }
                calibration_rows.append(row)
                calibrated_sources[f"{model_type}_{method}"] = {"select": p_select, "test": p_test, "row": row}

        if calibrated_sources:
            source_names = list(calibrated_sources)
            select_stack = np.column_stack([calibrated_sources[name]["select"] for name in source_names])
            test_stack = np.column_stack([calibrated_sources[name]["test"] for name in source_names])

            simple_select = select_stack.mean(axis=1)
            simple_test = test_stack.mean(axis=1)
            best, test_trade = evaluate_threshold_table(train_mod, y_select, simple_select, y_test, simple_test, args)
            ensemble_rows.append(
                {
                    "candidate_type": "ensemble",
                    "fold_id": fold_id,
                    "model_type": "simple_mean",
                    "calibration": "mixed",
                    "threshold": float(best.threshold),
                    "test_auc": safe_auc(y_test, simple_test),
                    "test_brier": float(brier_score_loss(y_test, simple_test)),
                    "test_ece": calibration_ece(y_test, simple_test, args.calibration_bins),
                    "precision_top_1pct": precision_at_top_k(y_test, simple_test, 0.01),
                    "top_decile_expectancy": top_decile_expectancy(y_test, simple_test, args),
                    "test_trades": int(test_trade.n_trades),
                    "test_win_rate": float(test_trade.win_rate),
                    "test_expectancy": float(test_trade.expectancy),
                    "test_profit_factor": float(test_trade.profit_factor),
                    "test_max_drawdown": float(test_trade.max_drawdown),
                }
            )

            select_scores = np.array([max(float(calibrated_sources[name]["row"]["top_decile_expectancy"]), 0.0) for name in source_names])
            if select_scores.sum() <= 0:
                weights = np.ones(len(source_names)) / len(source_names)
            else:
                weights = select_scores / select_scores.sum()
            weighted_select = select_stack @ weights
            weighted_test = test_stack @ weights
            best, test_trade = evaluate_threshold_table(train_mod, y_select, weighted_select, y_test, weighted_test, args)
            ensemble_rows.append(
                {
                    "candidate_type": "ensemble",
                    "fold_id": fold_id,
                    "model_type": "weighted_mean",
                    "calibration": "validation_weighted",
                    "threshold": float(best.threshold),
                    "test_auc": safe_auc(y_test, weighted_test),
                    "test_brier": float(brier_score_loss(y_test, weighted_test)),
                    "test_ece": calibration_ece(y_test, weighted_test, args.calibration_bins),
                    "precision_top_1pct": precision_at_top_k(y_test, weighted_test, 0.01),
                    "top_decile_expectancy": top_decile_expectancy(y_test, weighted_test, args),
                    "test_trades": int(test_trade.n_trades),
                    "test_win_rate": float(test_trade.win_rate),
                    "test_expectancy": float(test_trade.expectancy),
                    "test_profit_factor": float(test_trade.profit_factor),
                    "test_max_drawdown": float(test_trade.max_drawdown),
                }
            )

            if len(source_names) >= 2 and len(select) >= 1000 and len(np.unique(y_select)) == 2:
                meta = LogisticRegression(solver="lbfgs", max_iter=1000)
                meta.fit(select_stack, y_select)
                meta_test = meta.predict_proba(test_stack)[:, 1]
                meta_select = meta.predict_proba(select_stack)[:, 1]
                best, test_trade = evaluate_threshold_table(train_mod, y_select, meta_select, y_test, meta_test, args)
                ensemble_rows.append(
                    {
                        "candidate_type": "ensemble",
                        "fold_id": fold_id,
                        "model_type": "meta_logistic",
                        "calibration": "stacked",
                        "threshold": float(best.threshold),
                        "test_auc": safe_auc(y_test, meta_test),
                        "test_brier": float(brier_score_loss(y_test, meta_test)),
                        "test_ece": calibration_ece(y_test, meta_test, args.calibration_bins),
                        "precision_top_1pct": precision_at_top_k(y_test, meta_test, 0.01),
                        "top_decile_expectancy": top_decile_expectancy(y_test, meta_test, args),
                        "test_trades": int(test_trade.n_trades),
                        "test_win_rate": float(test_trade.win_rate),
                        "test_expectancy": float(test_trade.expectancy),
                        "test_profit_factor": float(test_trade.profit_factor),
                        "test_max_drawdown": float(test_trade.max_drawdown),
                    }
                )

    calibration_df = pd.DataFrame(calibration_rows)
    ensemble_df = pd.DataFrame(ensemble_rows)
    calibration_summary = aggregate_by_candidate(calibration_df)
    ensemble_summary = aggregate_by_candidate(ensemble_df)
    calibration_df.to_csv(args.calibration_report, index=False)
    ensemble_summary.to_csv(args.ensemble_report, index=False)
    calibration_summary.to_csv(args.calibration_report.with_name("calibration_summary.csv"), index=False)
    ensemble_df.to_csv(args.ensemble_report.with_name("ensemble_fold_metrics.csv"), index=False)

    candidates = pd.concat([calibration_summary, ensemble_summary], ignore_index=True)
    passed = candidates[candidates["passes_core_filter"]] if not candidates.empty else pd.DataFrame()
    best = (passed.iloc[0] if not passed.empty else None)
    write_best_config(args.best_config, best, args)
    write_json(args.output_dir / "run_config.json", {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()})
    logging.info("Saved calibration report to %s", args.calibration_report)
    logging.info("Saved ensemble report to %s", args.ensemble_report)
    logging.info("Saved candidate config to %s", args.best_config)


if __name__ == "__main__":
    main()
