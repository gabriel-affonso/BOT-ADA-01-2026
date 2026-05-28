#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
21_find_edge_rigorous_multitimeframe.py

Rigorous walk-forward validation over top20 labeled datasets.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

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
    parser = argparse.ArgumentParser(description="Rigorous multitimeframe edge validation.")
    parser.add_argument("--symbols", type=str, default=",".join(TOP20_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default="5m,15m")
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--max-datasets", type=int, default=40)
    parser.add_argument("--max-rows", type=int, default=130_000)
    parser.add_argument("--n-folds", type=int, default=8)
    parser.add_argument("--min-trades", type=int, default=60)
    parser.add_argument("--output", type=str, default=str(REPORTS_DIR / "edge_search_rigorous_results.csv"))
    return parser.parse_args()


HARSH_CRITERIA = {
    "min_net_expectancy": 0.0001,
    "min_profit_factor": 1.05,
    "min_win_rate": 0.50,
    "max_max_drawdown_pct": 0.15,
    "min_folds_positive": 0.60,
    "min_oos_auc": 0.52,
}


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


def parse_label_tp_sl(label_config: str) -> tuple[float, float]:
    m = re.match(r"tp(\d+)_sl(\d+)_h\d+", label_config)
    if not m:
        return 0.0080, 0.0050
    return int(m.group(1)) / 10000.0, int(m.group(2)) / 10000.0


def extract_label_configs(df: pd.DataFrame) -> List[str]:
    target_cfgs = {c.replace("target_", "") for c in df.columns if c.startswith("target_")}
    valid_cfgs = {c.replace("label_valid_", "") for c in df.columns if c.startswith("label_valid_")}
    return sorted(target_cfgs.intersection(valid_cfgs))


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
    with open(dataset_path.parent / dataset_path.name.replace("_labeled.parquet", "_model_columns.txt"), encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


@dataclass
class TradeMetrics:
    num_trades: int = 0
    num_wins: int = 0
    num_losses: int = 0
    win_rate: float = 0.0
    net_expectancy: float = 0.0
    profit_factor: float = 0.0
    max_drawdown_pct: float = 0.0
    auc: float = 0.5


def calculate_trade_metrics(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float,
    tp_pct: float,
    sl_pct: float,
    fee_pct: float = 0.0020,
    slippage_pct: float = 0.0005,
) -> TradeMetrics:
    y_pred = (y_pred_proba >= threshold).astype(int)
    wins = ((y_pred == 1) & (y_true == 1)).sum()
    losses = ((y_pred == 1) & (y_true == 0)).sum()
    trades = int(wins + losses)
    if trades == 0:
        return TradeMetrics()

    win_rate = wins / trades
    win_pnl = tp_pct - fee_pct - slippage_pct
    loss_pnl = -sl_pct - fee_pct - slippage_pct
    net_expectancy = win_rate * win_pnl + (1 - win_rate) * loss_pnl
    pf = wins / max(losses, 1)

    pnl_series = np.where(y_pred == 1, np.where(y_true == 1, win_pnl, loss_pnl), 0.0)
    cum = np.cumsum(np.concatenate([[0.0], pnl_series]))
    dd = cum - np.maximum.accumulate(cum)
    max_dd = float(abs(dd.min())) if len(dd) else 0.0

    try:
        auc = float(roc_auc_score(y_true, y_pred_proba))
    except Exception:
        auc = 0.5

    return TradeMetrics(
        num_trades=trades,
        num_wins=int(wins),
        num_losses=int(losses),
        win_rate=float(win_rate),
        net_expectancy=float(net_expectancy),
        profit_factor=float(pf),
        max_drawdown_pct=max_dd,
        auc=auc,
    )


def best_threshold(y_true: np.ndarray, y_pred_proba: np.ndarray, tp_pct: float, sl_pct: float) -> float:
    best_t = 0.5
    best_exp = -np.inf
    for t in np.linspace(0.05, 0.95, 35):
        m = calculate_trade_metrics(y_true, y_pred_proba, t, tp_pct, sl_pct)
        if m.net_expectancy > best_exp:
            best_exp = m.net_expectancy
            best_t = float(t)
    return best_t


def walk_forward_validate(
    df_valid: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    tp_pct: float,
    sl_pct: float,
    n_folds: int,
) -> Tuple[List[TradeMetrics], TradeMetrics, TradeMetrics]:
    X = df_valid[feature_cols].fillna(0.0).values
    y = df_valid[target_col].fillna(0.0).astype(int).values

    fold_size = len(X) // n_folds
    preds = np.full(len(y), np.nan, dtype=float)
    fold_metrics: List[TradeMetrics] = []

    params = {
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 100,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }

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
        model = XGBClassifier(**params, verbosity=0)
        model.fit(X[train_idx], y_train)
        fold_pred = model.predict_proba(X[test_idx])[:, 1]
        preds[test_idx] = fold_pred

        t = best_threshold(y[test_idx], fold_pred, tp_pct, sl_pct)
        fold_metrics.append(calculate_trade_metrics(y[test_idx], fold_pred, t, tp_pct, sl_pct))

    valid_pred = ~np.isnan(preds)
    if valid_pred.sum() < 100:
        return fold_metrics, TradeMetrics(), TradeMetrics()
    preds[~valid_pred] = float(np.nanmedian(preds[valid_pred]))

    t_global = best_threshold(y, preds, tp_pct, sl_pct)
    oos_metrics = calculate_trade_metrics(y, preds, t_global, tp_pct, sl_pct)

    # In-sample quick proxy
    train_idx = np.arange(len(y) // 10, len(y))
    in_model = XGBClassifier(**params, verbosity=0)
    if np.unique(y[train_idx]).size >= 2:
        in_model.fit(X[train_idx], y[train_idx])
        in_pred = in_model.predict_proba(X[train_idx])[:, 1]
        in_metrics = calculate_trade_metrics(y[train_idx], in_pred, t_global, tp_pct, sl_pct)
    else:
        in_metrics = TradeMetrics()

    return fold_metrics, in_metrics, oos_metrics


def candidate_recommendation(
    oos: TradeMetrics,
    fold_pass_rate: float,
    min_trades: int,
) -> tuple[str, List[str]]:
    reasons = []
    if oos.num_trades < min_trades:
        reasons.append(f"Too few trades: {oos.num_trades} < {min_trades}")
    if oos.net_expectancy < HARSH_CRITERIA["min_net_expectancy"]:
        reasons.append(f"Expectancy too low: {oos.net_expectancy:.6f}")
    if oos.profit_factor < HARSH_CRITERIA["min_profit_factor"]:
        reasons.append(f"PF too low: {oos.profit_factor:.3f}")
    if oos.win_rate < HARSH_CRITERIA["min_win_rate"]:
        reasons.append(f"Win rate too low: {oos.win_rate:.3f}")
    if oos.max_drawdown_pct > HARSH_CRITERIA["max_max_drawdown_pct"]:
        reasons.append(f"Drawdown too high: {oos.max_drawdown_pct:.3f}")
    if oos.auc < HARSH_CRITERIA["min_oos_auc"]:
        reasons.append(f"AUC too low: {oos.auc:.3f}")
    if fold_pass_rate < HARSH_CRITERIA["min_folds_positive"]:
        reasons.append(f"Fold pass rate too low: {fold_pass_rate:.2f}")

    if reasons:
        return "REJECT", reasons
    if oos.net_expectancy > 0.0005:
        return "PASS", reasons
    return "WATCH", reasons


def save_results(rows: List[Dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame(columns=[
            "dataset_id", "pair", "timeframe", "label_name",
            "in_sample_expectancy", "oos_expectancy", "in_sample_pf", "oos_pf",
            "oos_auc", "fold_pass_rate", "stability_score", "threshold_stability",
            "oos_trades", "oos_win_rate", "oos_max_dd_pct",
            "recommendation", "reasons",
        ]).to_csv(output_path, index=False)
        return
    df = pd.DataFrame(rows).sort_values("oos_expectancy", ascending=False)
    df.to_csv(output_path, index=False)


def main():
    args = parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    timeframes = [t.strip().lower() for t in args.timeframes.split(",") if t.strip()]
    output_path = Path(args.output)

    logger.info("=" * 80)
    logger.info("RIGOROUS MULTITIMEFRAME EDGE FINDING")
    logger.info("=" * 80)

    datasets = discover_datasets(
        symbols=symbols,
        timeframes=timeframes,
        include_context=args.include_context,
        max_datasets=args.max_datasets,
    )
    logger.info("Datasets selected: %d", len(datasets))

    rows: List[Dict] = []

    for i, dataset_path in enumerate(datasets, 1):
        pair, timeframe, _ = parse_dataset_name(dataset_path)
        logger.info("\n[%d/%d] %s", i, len(datasets), dataset_path.name)

        try:
            df = pd.read_parquet(dataset_path)
        except Exception as exc:
            logger.warning("  Read failed: %s", exc)
            continue

        if args.max_rows > 0 and len(df) > args.max_rows:
            df = df.tail(args.max_rows).copy()
            logger.info("  Row cap applied: %d rows", len(df))

        feature_cols = load_feature_columns(dataset_path)
        label_configs = extract_label_configs(df)
        if not label_configs:
            logger.warning("  No valid label configs")
            save_results(rows, output_path)
            continue

        for label_cfg in label_configs:
            target_col = f"target_{label_cfg}"
            valid_col = f"label_valid_{label_cfg}"
            mask = df[valid_col].fillna(False) == True
            df_valid = df.loc[mask].copy()
            if len(df_valid) < max(500, args.n_folds * 80):
                continue

            tp_pct, sl_pct = parse_label_tp_sl(label_cfg)
            fold_metrics, in_sample, oos = walk_forward_validate(
                df_valid=df_valid,
                feature_cols=feature_cols,
                target_col=target_col,
                tp_pct=tp_pct,
                sl_pct=sl_pct,
                n_folds=args.n_folds,
            )

            if not fold_metrics:
                continue

            fold_exps = np.array([m.net_expectancy for m in fold_metrics], dtype=float)
            fold_pass_rate = float((fold_exps > 0).mean()) if len(fold_exps) else 0.0
            stability = float(1.0 - (fold_exps.std() / max(abs(fold_exps.mean()), 1e-6)))
            rec, reasons = candidate_recommendation(oos, fold_pass_rate, args.min_trades)

            logger.info(
                "  %s: exp=%.6f pf=%.2f auc=%.3f trades=%d fold_pass=%.2f rec=%s",
                label_cfg, oos.net_expectancy, oos.profit_factor, oos.auc,
                oos.num_trades, fold_pass_rate, rec
            )

            rows.append({
                "dataset_id": f"{pair}_{timeframe}_{label_cfg}",
                "pair": pair,
                "timeframe": timeframe,
                "label_name": label_cfg,
                "context_flag": False,
                "context_tf": None,
                "motif_name": None,
                "in_sample_expectancy": in_sample.net_expectancy,
                "oos_expectancy": oos.net_expectancy,
                "in_sample_pf": in_sample.profit_factor,
                "oos_pf": oos.profit_factor,
                "oos_auc": oos.auc,
                "fold_pass_rate": fold_pass_rate,
                "stability_score": stability,
                "threshold_stability": 0.0,
                "oos_trades": oos.num_trades,
                "oos_win_rate": oos.win_rate,
                "oos_max_dd_pct": oos.max_drawdown_pct,
                "recommendation": rec,
                "reasons": "; ".join(reasons),
            })

            # Incremental checkpoint
            save_results(rows, output_path)

    save_results(rows, output_path)

    if rows:
        df = pd.DataFrame(rows)
        logger.info("\nPASS: %d", int((df["recommendation"] == "PASS").sum()))
        logger.info("WATCH: %d", int((df["recommendation"] == "WATCH").sum()))
        logger.info("REJECT: %d", int((df["recommendation"] == "REJECT").sum()))
    logger.info("Saved: %s", output_path)


if __name__ == "__main__":
    main()
