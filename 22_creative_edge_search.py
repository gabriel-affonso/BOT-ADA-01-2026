#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
22_creative_edge_search.py

Creative edge search with runtime-safe defaults for top20 crypto datasets.
"""

from __future__ import annotations

import argparse
import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ==================== CONFIG ====================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

TOP20_SYMBOLS = [
    "BTCUSDC", "ETHUSDC", "SOLUSDC", "BNBUSDC", "XRPUSDC", "DOGEUSDC", "ADAUSDC",
    "AVAXUSDC", "LINKUSDC", "TRXUSDC", "DOTUSDC", "LTCUSDC", "BCHUSDC", "UNIUSDC",
    "ATOMUSDC", "ETCUSDC", "FILUSDC", "ICPUSDC", "NEARUSDC", "APTUSDC",
]

logger = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


setup_logging()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Creative edge search.")
    parser.add_argument("--symbols", type=str, default=",".join(TOP20_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default="5m,15m")
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--max-datasets", type=int, default=40)
    parser.add_argument("--max-rows", type=int, default=120_000)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--n-models", type=int, default=3)
    parser.add_argument("--output", type=str, default=str(REPORTS_DIR / "creative_edge_search_results.csv"))
    return parser.parse_args()


# ==================== UTILS ====================

def parse_label_tp_sl(label_config: str) -> tuple[float, float]:
    m = re.match(r"tp(\d+)_sl(\d+)_h\d+", label_config)
    if not m:
        return 0.0080, 0.0050
    tp = int(m.group(1)) / 10000.0
    sl = int(m.group(2)) / 10000.0
    return tp, sl


def extract_label_configs(df: pd.DataFrame) -> List[str]:
    target_cfgs = {c.replace("target_", "") for c in df.columns if c.startswith("target_")}
    valid_cfgs = {c.replace("label_valid_", "") for c in df.columns if c.startswith("label_valid_")}
    return sorted(target_cfgs.intersection(valid_cfgs))


def parse_dataset_name(path: Path) -> tuple[Optional[str], Optional[str], bool]:
    name = path.name
    lower = name.lower()
    is_context = "context" in lower or "with_15m_1h_context" in lower
    m = re.match(r"([a-z0-9]+)_(1m|3m|5m|15m)_", lower)
    if m:
        return m.group(1).upper(), m.group(2), is_context
    m2 = re.match(r"([A-Z0-9]+)_(1m|3m|5m|15m)_", name)
    if m2:
        return m2.group(1).upper(), m2.group(2), is_context
    return None, None, is_context


def discover_datasets(
    symbols: List[str],
    timeframes: List[str],
    include_context: bool,
    max_datasets: int,
) -> List[Path]:
    datasets = []
    symbol_set = {s.upper() for s in symbols}
    timeframe_set = {tf.lower() for tf in timeframes}

    for path in sorted((DATA_DIR / "labels").glob("*_labeled.parquet")):
        symbol, timeframe, is_context = parse_dataset_name(path)
        if symbol is None or timeframe is None:
            continue
        if symbol not in symbol_set:
            continue
        if timeframe not in timeframe_set:
            continue
        if is_context and not include_context:
            continue
        model_cols_path = path.parent / path.name.replace("_labeled.parquet", "_model_columns.txt")
        if not model_cols_path.exists():
            continue
        datasets.append(path)

    return datasets[:max_datasets] if max_datasets > 0 else datasets


def load_feature_columns(dataset_path: Path) -> List[str]:
    model_cols_file = dataset_path.parent / dataset_path.name.replace("_labeled.parquet", "_model_columns.txt")
    with open(model_cols_file, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def walk_forward_predictions(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    model_params: Dict,
) -> Optional[np.ndarray]:
    if len(X) < max(300, n_folds * 50):
        return None

    fold_size = len(X) // n_folds
    if fold_size <= 0:
        return None

    preds = np.full(len(y), np.nan, dtype=float)

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = (fold + 1) * fold_size if fold < n_folds - 1 else len(y)
        test_idx = np.arange(test_start, test_end)
        train_idx = np.arange(0, test_start)

        if len(test_idx) == 0 or len(train_idx) < 500:
            continue
        y_train = y[train_idx]
        if np.unique(y_train).size < 2:
            continue

        model = XGBClassifier(**model_params, verbosity=0)
        model.fit(X[train_idx], y_train)
        preds[test_idx] = model.predict_proba(X[test_idx])[:, 1]

    valid_pred = ~np.isnan(preds)
    if valid_pred.sum() < 100:
        return None

    if valid_pred.sum() < len(preds):
        fill_val = float(np.nanmedian(preds[valid_pred]))
        preds[~valid_pred] = fill_val

    return preds


def compute_stats(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float,
    tp_pct: float,
    sl_pct: float,
    fee_pct: float = 0.0020,
) -> tuple[float, float, float, int]:
    y_pred = (y_pred_proba >= threshold).astype(int)
    wins = ((y_pred == 1) & (y_true == 1)).sum()
    losses = ((y_pred == 1) & (y_true == 0)).sum()
    trades = int(wins + losses)
    if trades == 0:
        return 0.0, 0.0, 0.0, 0
    wr = wins / trades
    exp = wr * (tp_pct - fee_pct) + (1 - wr) * (-sl_pct - fee_pct)
    pf = wins / max(losses, 1)
    return exp, pf, wr, trades


class ThresholdSelector:
    @staticmethod
    def by_expectancy(y_true: np.ndarray, y_pred_proba: np.ndarray, tp_pct: float, sl_pct: float) -> float:
        best_thresh = 0.5
        best_exp = -np.inf
        for thresh in np.linspace(0.05, 0.95, 50):
            exp, _, _, trades = compute_stats(y_true, y_pred_proba, thresh, tp_pct, sl_pct)
            if trades == 0:
                continue
            if exp > best_exp:
                best_exp = exp
                best_thresh = thresh
        return best_thresh

    @staticmethod
    def by_sharpe(y_true: np.ndarray, y_pred_proba: np.ndarray, tp_pct: float, sl_pct: float) -> float:
        best_thresh = 0.5
        best_sharpe = -np.inf
        for thresh in np.linspace(0.05, 0.95, 50):
            y_pred = (y_pred_proba >= thresh).astype(int)
            pnl = np.where(y_pred == 1, np.where(y_true == 1, tp_pct - 0.0020, -sl_pct - 0.0020), 0.0)
            if pnl.std() <= 1e-12:
                continue
            sharpe = pnl.mean() / pnl.std()
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_thresh = thresh
        return best_thresh

    @staticmethod
    def by_precision(y_true: np.ndarray, y_pred_proba: np.ndarray, min_precision: float = 0.55) -> float:
        best_thresh = 0.5
        best_recall = 0.0
        for thresh in np.linspace(0.05, 0.95, 50):
            y_pred = (y_pred_proba >= thresh).astype(int)
            tp = ((y_pred == 1) & (y_true == 1)).sum()
            fp = ((y_pred == 1) & (y_true == 0)).sum()
            fn = ((y_pred == 0) & (y_true == 1)).sum()
            if tp + fp == 0:
                continue
            precision = tp / (tp + fp)
            if precision < min_precision:
                continue
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            if recall > best_recall:
                best_recall = recall
                best_thresh = thresh
        return best_thresh


@dataclass
class EnsembleResult:
    n_models: int = 0
    ensemble_exp: float = 0.0
    ensemble_pf: float = 0.0
    ensemble_wr: float = 0.0
    ensemble_auc: float = 0.5
    consistency: float = 0.0
    recommendations: str = "REJECT"
    trades: int = 0


def test_ensemble_strategy(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int,
    n_models: int,
    tp_pct: float,
    sl_pct: float,
) -> EnsembleResult:
    result = EnsembleResult(n_models=n_models)

    configs = [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 120, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 100, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 43},
        {"max_depth": 5, "learning_rate": 0.10, "n_estimators": 80, "subsample": 0.7, "colsample_bytree": 0.7, "random_state": 44},
        {"max_depth": 6, "learning_rate": 0.10, "n_estimators": 70, "subsample": 0.7, "colsample_bytree": 0.7, "random_state": 45},
        {"max_depth": 4, "learning_rate": 0.12, "n_estimators": 90, "subsample": 0.9, "colsample_bytree": 0.9, "random_state": 46},
    ][: max(1, n_models)]

    all_probs = []
    all_votes = []

    for cfg in configs:
        preds = walk_forward_predictions(X, y, n_folds=n_folds, model_params=cfg)
        if preds is None:
            continue
        all_probs.append(preds)
        all_votes.append((preds >= 0.5).astype(int))

    if not all_probs:
        return result

    probs_mat = np.vstack(all_probs)
    votes_mat = np.vstack(all_votes)
    ensemble_probs = probs_mat.mean(axis=0)
    threshold = ThresholdSelector.by_expectancy(y, ensemble_probs, tp_pct, sl_pct)
    exp, pf, wr, trades = compute_stats(y, ensemble_probs, threshold, tp_pct, sl_pct)

    result.ensemble_exp = exp
    result.ensemble_pf = pf
    result.ensemble_wr = wr
    result.trades = trades
    result.consistency = float(
        ((votes_mat.mean(axis=0) >= 0.8).sum() + (votes_mat.mean(axis=0) <= 0.2).sum()) / len(y)
    )

    try:
        result.ensemble_auc = roc_auc_score(y, ensemble_probs)
    except Exception:
        result.ensemble_auc = 0.5

    if result.trades >= 60 and result.ensemble_exp > 0.0002 and result.ensemble_pf >= 1.05:
        result.recommendations = "POTENTIAL"
    elif result.trades >= 40 and result.ensemble_exp > 0.00005 and result.ensemble_pf >= 1.00:
        result.recommendations = "BORDERLINE"
    else:
        result.recommendations = "REJECT"

    return result


def recommend_from_stats(exp: float, pf: float, trades: int) -> str:
    if trades >= 60 and exp > 0.0002 and pf >= 1.05:
        return "POTENTIAL"
    if trades >= 40 and exp > 0.00005 and pf >= 1.00:
        return "BORDERLINE"
    return "REJECT"


def save_results(results: List[Dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        pd.DataFrame(columns=[
            "dataset", "symbol", "timeframe", "label_config", "strategy",
            "expectancy", "profit_factor", "win_rate", "trades", "recommendation",
        ]).to_csv(output_path, index=False)
        return
    df = pd.DataFrame(results).sort_values("expectancy", ascending=False)
    df.to_csv(output_path, index=False)


def search_creative_edge(args: argparse.Namespace):
    logger.info("=" * 80)
    logger.info("CREATIVE EDGE SEARCH")
    logger.info("=" * 80)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    timeframes = [t.strip().lower() for t in args.timeframes.split(",") if t.strip()]
    output_path = Path(args.output)

    datasets = discover_datasets(
        symbols=symbols,
        timeframes=timeframes,
        include_context=args.include_context,
        max_datasets=args.max_datasets,
    )
    logger.info("Found %d datasets to analyze", len(datasets))

    results_list: List[Dict] = []

    base_model_params = {
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }

    for i, dataset_path in enumerate(datasets, 1):
        symbol, timeframe, _ = parse_dataset_name(dataset_path)
        logger.info("\n[%d/%d] %s", i, len(datasets), dataset_path.name)

        try:
            df = pd.read_parquet(dataset_path)
        except Exception as exc:
            logger.warning("Could not read %s: %s", dataset_path.name, exc)
            continue

        if args.max_rows > 0 and len(df) > args.max_rows:
            df = df.tail(args.max_rows).copy()
            logger.info("  Row cap applied: using last %d rows", len(df))

        feature_cols = load_feature_columns(dataset_path)
        label_configs = extract_label_configs(df)
        if not label_configs:
            logger.warning("  No label configs found in dataset columns.")
            save_results(results_list, output_path)
            continue

        for label_config in label_configs:
            target_col = f"target_{label_config}"
            valid_col = f"label_valid_{label_config}"
            if target_col not in df.columns or valid_col not in df.columns:
                continue

            mask = df[valid_col].fillna(False) == True
            df_valid = df.loc[mask].copy()
            if len(df_valid) < 400:
                continue

            X = df_valid[feature_cols].fillna(0.0).values
            y = df_valid[target_col].fillna(0.0).astype(int).values
            if np.unique(y).size < 2:
                continue

            tp_pct, sl_pct = parse_label_tp_sl(label_config)
            preds = walk_forward_predictions(
                X, y, n_folds=args.n_folds, model_params=base_model_params
            )
            if preds is None:
                continue

            logger.info("  %s | samples=%d", label_config, len(y))

            for selector_name, selector in [
                ("expectancy", lambda yt, yp: ThresholdSelector.by_expectancy(yt, yp, tp_pct, sl_pct)),
                ("sharpe", lambda yt, yp: ThresholdSelector.by_sharpe(yt, yp, tp_pct, sl_pct)),
                ("precision_55", lambda yt, yp: ThresholdSelector.by_precision(yt, yp, 0.55)),
            ]:
                threshold = selector(y, preds)
                exp, pf, wr, trades = compute_stats(y, preds, threshold, tp_pct, sl_pct)
                rec = recommend_from_stats(exp, pf, trades)
                logger.info(
                    "    threshold_%s: exp=%.6f pf=%.2f wr=%.3f trades=%d rec=%s",
                    selector_name, exp, pf, wr, trades, rec
                )
                results_list.append({
                    "dataset": dataset_path.stem,
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "label_config": label_config,
                    "strategy": f"threshold_{selector_name}",
                    "expectancy": exp,
                    "profit_factor": pf,
                    "win_rate": wr,
                    "trades": trades,
                    "recommendation": rec,
                })

            ens = test_ensemble_strategy(
                X, y, n_folds=args.n_folds, n_models=args.n_models, tp_pct=tp_pct, sl_pct=sl_pct
            )
            logger.info(
                "    ensemble: exp=%.6f pf=%.2f wr=%.3f trades=%d consistency=%.2f rec=%s",
                ens.ensemble_exp, ens.ensemble_pf, ens.ensemble_wr, ens.trades, ens.consistency, ens.recommendations
            )
            results_list.append({
                "dataset": dataset_path.stem,
                "symbol": symbol,
                "timeframe": timeframe,
                "label_config": label_config,
                "strategy": "ensemble",
                "expectancy": ens.ensemble_exp,
                "profit_factor": ens.ensemble_pf,
                "win_rate": ens.ensemble_wr,
                "trades": ens.trades,
                "recommendation": ens.recommendations,
            })

            # Incremental checkpoint to survive orchestrator timeouts
            save_results(results_list, output_path)

    save_results(results_list, output_path)

    logger.info("\n" + "=" * 80)
    logger.info("CREATIVE SEARCH COMPLETE")
    logger.info("=" * 80)
    logger.info("Saved: %s", output_path)


def main():
    args = parse_args()
    search_creative_edge(args)


if __name__ == "__main__":
    main()
