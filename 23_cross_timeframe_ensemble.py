#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
23_cross_timeframe_ensemble.py

Cross-timeframe ensemble search with robust dataset/label compatibility checks.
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
    parser = argparse.ArgumentParser(description="Cross-timeframe ensemble edge search.")
    parser.add_argument("--symbols", type=str, default=",".join(TOP20_SYMBOLS))
    parser.add_argument("--timeframe-combos", type=str, default="5m,15m")
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--max-rows", type=int, default=120_000)
    parser.add_argument("--n-folds", type=int, default=4)
    parser.add_argument("--min-aligned-samples", type=int, default=1500)
    parser.add_argument("--output", type=str, default=str(REPORTS_DIR / "cross_timeframe_ensemble_results.csv"))
    parser.add_argument("--skips-output", type=str, default=str(REPORTS_DIR / "cross_timeframe_ensemble_skips.csv"))
    return parser.parse_args()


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


def label_family(label_config: str) -> Optional[str]:
    m = re.match(r"(tp\d+_sl\d+)_h\d+", label_config)
    return m.group(1) if m else None


def label_horizon(label_config: str) -> int:
    m = re.match(r"tp\d+_sl\d+_h(\d+)", label_config)
    return int(m.group(1)) if m else 0


def extract_label_configs(df: pd.DataFrame) -> set[str]:
    target_cfgs = {c.replace("target_", "") for c in df.columns if c.startswith("target_")}
    valid_cfgs = {c.replace("label_valid_", "") for c in df.columns if c.startswith("label_valid_")}
    return target_cfgs.intersection(valid_cfgs)


def build_catalog(symbols: List[str], include_context: bool) -> Dict[str, Dict[str, Path]]:
    symbol_set = {s.upper() for s in symbols}
    catalog: Dict[str, Dict[str, Path]] = {}
    for path in sorted((DATA_DIR / "labels").glob("*_labeled.parquet")):
        symbol, timeframe, is_context = parse_dataset_name(path)
        if symbol is None or timeframe is None:
            continue
        if symbol not in symbol_set:
            continue
        if is_context and not include_context:
            continue
        model_cols_path = path.parent / path.name.replace("_labeled.parquet", "_model_columns.txt")
        if not model_cols_path.exists():
            continue
        if symbol not in catalog:
            catalog[symbol] = {}
        catalog[symbol][timeframe] = path
    return catalog


def load_timeframe_data(
    dataset_path: Path,
    max_rows: int,
) -> Optional[Tuple[pd.DataFrame, List[str], set[str]]]:
    try:
        df = pd.read_parquet(dataset_path)
        if max_rows > 0 and len(df) > max_rows:
            df = df.tail(max_rows).copy()
        with open(dataset_path.parent / dataset_path.name.replace("_labeled.parquet", "_model_columns.txt"), encoding="utf-8") as f:
            feature_cols = [line.strip() for line in f if line.strip()]
        label_configs = extract_label_configs(df)
        return df, feature_cols, label_configs
    except Exception:
        return None


def align_indices_across_timeframes(
    dfs: Dict[str, pd.DataFrame],
    valid_cols: Dict[str, str],
) -> Optional[Dict[str, pd.DataFrame]]:
    valid_indices = None
    for tf, df in dfs.items():
        valid_col = valid_cols[tf]
        mask = (df[valid_col].fillna(False) == True)
        tf_indices = set(df[mask].index)
        if valid_indices is None:
            valid_indices = tf_indices
        else:
            valid_indices = valid_indices.intersection(tf_indices)

    if not valid_indices:
        return None

    aligned = {}
    idx = list(valid_indices)
    for tf, df in dfs.items():
        aligned[tf] = df.loc[idx].sort_index()
    return aligned


def train_single_timeframe_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    y_target: np.ndarray,
    n_folds: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    X = df[feature_cols].fillna(0.0).values
    y = y_target.astype(int)

    if len(X) < max(300, n_folds * 50) or np.unique(y).size < 2:
        return None, None

    fold_size = len(X) // n_folds
    if fold_size == 0:
        return None, None

    preds = np.full(len(y), np.nan, dtype=float)
    params = {
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 90,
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
        preds[test_idx] = model.predict_proba(X[test_idx])[:, 1]

    valid_pred = ~np.isnan(preds)
    if valid_pred.sum() < 100:
        return None, None

    if valid_pred.sum() < len(preds):
        fill_val = float(np.nanmedian(preds[valid_pred]))
        preds[~valid_pred] = fill_val

    return preds, y


def calculate_metrics_from_predictions(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float,
    tp_pct: float,
    sl_pct: float,
    fee_pct: float = 0.0020,
) -> Tuple[float, float, float, float, int]:
    y_pred = (y_pred_proba >= threshold).astype(int)
    wins = ((y_pred == 1) & (y_true == 1)).sum()
    losses = ((y_pred == 1) & (y_true == 0)).sum()
    trades = wins + losses
    if trades == 0:
        return 0.0, 0.0, 0.5, 0.0, 0

    wr = wins / trades
    exp = wr * (tp_pct - fee_pct) + (1 - wr) * (-sl_pct - fee_pct)
    pf = wins / max(losses, 1)
    try:
        auc = roc_auc_score(y_true, y_pred_proba)
    except Exception:
        auc = 0.5
    return exp, pf, auc, wr, int(trades)


def find_best_threshold(y_true: np.ndarray, y_pred_proba: np.ndarray, tp_pct: float, sl_pct: float) -> float:
    best_thresh = 0.5
    best_exp = -np.inf
    for thresh in np.linspace(0.05, 0.95, 30):
        exp, _, _, _, _ = calculate_metrics_from_predictions(y_true, y_pred_proba, thresh, tp_pct, sl_pct)
        if exp > best_exp:
            best_exp = exp
            best_thresh = thresh
    return best_thresh


@dataclass
class CrossTimeframeResult:
    pair: str
    timeframes: List[str]
    label_config: str
    individual_exps: Dict[str, float]
    individual_pfs: Dict[str, float]
    individual_aucs: Dict[str, float]
    ensemble_exp: float
    ensemble_pf: float
    ensemble_auc: float
    ensemble_wr: float
    consensus_strength: float
    recommendation: str
    strategy_name: str
    n_samples: int
    ensemble_trades: int


def evaluate_combo(
    pair: str,
    timeframes: List[str],
    datasets_by_tf: Dict[str, Path],
    max_rows: int,
    n_folds: int,
    min_aligned_samples: int,
) -> Tuple[List[CrossTimeframeResult], List[Dict]]:
    results: List[CrossTimeframeResult] = []
    skips: List[Dict] = []

    timeframe_data: Dict[str, Dict] = {}
    for tf in timeframes:
        if tf not in datasets_by_tf:
            skips.append({"pair": pair, "timeframes": ",".join(timeframes), "label_config": None, "reason": f"missing_dataset_{tf}"})
            return results, skips
        loaded = load_timeframe_data(datasets_by_tf[tf], max_rows=max_rows)
        if loaded is None:
            skips.append({"pair": pair, "timeframes": ",".join(timeframes), "label_config": None, "reason": f"load_failed_{tf}"})
            return results, skips
        df, feature_cols, label_cfgs = loaded
        timeframe_data[tf] = {"df": df, "feature_cols": feature_cols, "label_cfgs": label_cfgs}

    # Preferred mode: exact label intersection.
    label_tasks: List[Tuple[str, Dict[str, str]]] = []
    common_labels = None
    for tf in timeframes:
        cfgs = timeframe_data[tf]["label_cfgs"]
        common_labels = set(cfgs) if common_labels is None else common_labels.intersection(cfgs)
    if common_labels:
        for cfg in sorted(common_labels):
            label_tasks.append((cfg, {tf: cfg for tf in timeframes}))
    else:
        # Fallback: match by label family (same TP/SL, different horizon names).
        family_maps: Dict[str, Dict[str, str]] = {}
        for tf in timeframes:
            fam_map: Dict[str, str] = {}
            for cfg in timeframe_data[tf]["label_cfgs"]:
                fam = label_family(cfg)
                if fam is None:
                    continue
                if fam not in fam_map or label_horizon(cfg) < label_horizon(fam_map[fam]):
                    fam_map[fam] = cfg
            family_maps[tf] = fam_map

        common_families = None
        for tf in timeframes:
            fam_keys = set(family_maps[tf].keys())
            common_families = fam_keys if common_families is None else common_families.intersection(fam_keys)

        if common_families:
            for fam in sorted(common_families):
                label_tasks.append((f"family_{fam}", {tf: family_maps[tf][fam] for tf in timeframes}))

    if not label_tasks:
        skips.append({"pair": pair, "timeframes": ",".join(timeframes), "label_config": None, "reason": "no_common_label_or_family"})
        return results, skips

    anchor_tf = timeframes[0]

    for label_tag, label_map in label_tasks:
        valid_cols = {tf: f"label_valid_{label_map[tf]}" for tf in timeframes}
        dfs_dict = {tf: timeframe_data[tf]["df"] for tf in timeframes}
        aligned_dfs = align_indices_across_timeframes(dfs_dict, valid_cols)
        if not aligned_dfs:
            skips.append({"pair": pair, "timeframes": ",".join(timeframes), "label_config": label_tag, "reason": "no_aligned_indices"})
            continue

        n_samples = len(next(iter(aligned_dfs.values())))
        if n_samples < min_aligned_samples:
            skips.append({
                "pair": pair,
                "timeframes": ",".join(timeframes),
                "label_config": label_tag,
                "reason": f"aligned_samples_too_small_{n_samples}",
            })
            continue

        anchor_target_col = f"target_{label_map[anchor_tf]}"
        y_true = aligned_dfs[anchor_tf][anchor_target_col].fillna(0.0).astype(int).values
        if np.unique(y_true).size < 2:
            skips.append({"pair": pair, "timeframes": ",".join(timeframes), "label_config": label_tag, "reason": "anchor_target_single_class"})
            continue

        tp_pct, sl_pct = parse_label_tp_sl(label_map[anchor_tf])
        predictions = {}
        individual_exps = {}
        individual_pfs = {}
        individual_aucs = {}
        failed = False

        for tf in timeframes:
            pred, _ = train_single_timeframe_model(
                aligned_dfs[tf],
                timeframe_data[tf]["feature_cols"],
                y_true,
                n_folds=n_folds,
            )
            if pred is None:
                failed = True
                skips.append({"pair": pair, "timeframes": ",".join(timeframes), "label_config": label_tag, "reason": f"train_failed_{tf}"})
                break
            predictions[tf] = pred

            thresh = find_best_threshold(y_true, pred, tp_pct, sl_pct)
            exp, pf, auc, _, _ = calculate_metrics_from_predictions(y_true, pred, thresh, tp_pct, sl_pct)
            individual_exps[tf] = exp
            individual_pfs[tf] = pf
            individual_aucs[tf] = auc

        if failed:
            continue

        ensemble_avg = np.mean([predictions[tf] for tf in timeframes], axis=0)
        thr_avg = find_best_threshold(y_true, ensemble_avg, tp_pct, sl_pct)
        exp_avg, pf_avg, auc_avg, wr_avg, trades_avg = calculate_metrics_from_predictions(y_true, ensemble_avg, thr_avg, tp_pct, sl_pct)

        ensemble_votes = np.mean([(predictions[tf] >= 0.5).astype(float) for tf in timeframes], axis=0)
        thr_votes = find_best_threshold(y_true, ensemble_votes, tp_pct, sl_pct)
        exp_votes, pf_votes, auc_votes, wr_votes, trades_votes = calculate_metrics_from_predictions(y_true, ensemble_votes, thr_votes, tp_pct, sl_pct)

        weights = np.array([max(individual_aucs[tf], 1e-6) for tf in timeframes], dtype=float)
        weights = weights / weights.sum()
        ensemble_weighted = sum(w * predictions[tf] for w, tf in zip(weights, timeframes))
        thr_w = find_best_threshold(y_true, ensemble_weighted, tp_pct, sl_pct)
        exp_w, pf_w, auc_w, wr_w, trades_w = calculate_metrics_from_predictions(y_true, ensemble_weighted, thr_w, tp_pct, sl_pct)

        strategy_rows = [
            ("averaging", exp_avg, pf_avg, auc_avg, wr_avg, trades_avg),
            ("voting", exp_votes, pf_votes, auc_votes, wr_votes, trades_votes),
            ("weighted", exp_w, pf_w, auc_w, wr_w, trades_w),
        ]
        strategy_name, ens_exp, ens_pf, ens_auc, ens_wr, ens_trades = max(strategy_rows, key=lambda x: x[1])

        all_votes = np.array([(predictions[tf] >= 0.5).astype(int) for tf in timeframes])
        unanimous = ((all_votes.sum(axis=0) == len(timeframes)) | (all_votes.sum(axis=0) == 0)).astype(float)
        consensus = float(unanimous.mean())

        if ens_trades >= 80 and ens_exp > 0.0002 and ens_pf > 1.05 and ens_auc > 0.52:
            rec = "PASS"
        elif ens_trades >= 50 and ens_exp > 0.0001 and ens_pf > 1.02:
            rec = "WATCH"
        else:
            rec = "REJECT"

        results.append(
            CrossTimeframeResult(
                pair=pair,
                timeframes=timeframes,
                label_config=label_tag,
                individual_exps=individual_exps,
                individual_pfs=individual_pfs,
                individual_aucs=individual_aucs,
                ensemble_exp=ens_exp,
                ensemble_pf=ens_pf,
                ensemble_auc=ens_auc,
                ensemble_wr=ens_wr,
                consensus_strength=consensus,
                recommendation=rec,
                strategy_name=strategy_name,
                n_samples=n_samples,
                ensemble_trades=ens_trades,
            )
        )

    return results, skips


def save_outputs(results: List[CrossTimeframeResult], skips: List[Dict], output: Path, skips_output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        rows.append({
            "pair": r.pair,
            "timeframes": ",".join(r.timeframes),
            "label_config": r.label_config,
            "strategy_name": r.strategy_name,
            "n_samples": r.n_samples,
            "ensemble_trades": r.ensemble_trades,
            "ensemble_exp": r.ensemble_exp,
            "ensemble_pf": r.ensemble_pf,
            "ensemble_auc": r.ensemble_auc,
            "ensemble_wr": r.ensemble_wr,
            "consensus_strength": r.consensus_strength,
            "recommendation": r.recommendation,
            "individual_1m_exp": r.individual_exps.get("1m", np.nan),
            "individual_5m_exp": r.individual_exps.get("5m", np.nan),
            "individual_15m_exp": r.individual_exps.get("15m", np.nan),
        })
    pd.DataFrame(rows, columns=[
        "pair", "timeframes", "label_config", "strategy_name", "n_samples", "ensemble_trades",
        "ensemble_exp", "ensemble_pf", "ensemble_auc", "ensemble_wr",
        "consensus_strength", "recommendation", "individual_1m_exp",
        "individual_5m_exp", "individual_15m_exp",
    ]).to_csv(output, index=False)
    pd.DataFrame(skips).to_csv(skips_output, index=False)


def parse_timeframe_combos(raw: str) -> List[List[str]]:
    combos = []
    for combo in [c.strip() for c in raw.split(";") if c.strip()]:
        tfs = [x.strip().lower() for x in combo.split(",") if x.strip()]
        if len(tfs) >= 2:
            combos.append(tfs)
    if not combos:
        combos = [["5m", "15m"]]
    return combos


def main():
    args = parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    combos = parse_timeframe_combos(args.timeframe_combos)
    output = Path(args.output)
    skips_output = Path(args.skips_output)

    logger.info("=" * 80)
    logger.info("CROSS-TIMEFRAME ENSEMBLE EDGE SEARCH")
    logger.info("=" * 80)

    catalog = build_catalog(symbols, include_context=args.include_context)
    logger.info("Catalog symbols: %d", len(catalog))

    all_results: List[CrossTimeframeResult] = []
    all_skips: List[Dict] = []

    for symbol in sorted(catalog.keys()):
        for combo in combos:
            logger.info("\nTesting %s with %s", symbol, combo)
            results, skips = evaluate_combo(
                pair=symbol,
                timeframes=combo,
                datasets_by_tf=catalog[symbol],
                max_rows=args.max_rows,
                n_folds=args.n_folds,
                min_aligned_samples=args.min_aligned_samples,
            )
            all_results.extend(results)
            all_skips.extend(skips)

            # Incremental checkpoint
            save_outputs(all_results, all_skips, output, skips_output)

    save_outputs(all_results, all_skips, output, skips_output)

    logger.info("\n" + "=" * 80)
    logger.info("CROSS-TIMEFRAME SEARCH COMPLETE")
    logger.info("=" * 80)
    logger.info("Results saved: %s", output)
    logger.info("Skips saved: %s", skips_output)
    logger.info("Total combinations accepted: %d", len(all_results))


if __name__ == "__main__":
    main()
