#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
28_freeze_xrp_watch_candidate.py

Freeze the current best WATCH candidate for forward testing:
XRPUSDC 5m,15m family_tp100_sl050 weighted.

The script rebuilds the validated ensemble threshold from OOS walk-forward
predictions, trains final full-history models for 5m and 15m, and writes a
frozen spec, config, model artifacts, and latest TRADE/NO_TRADE signal.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from edge_research_utils import ensure_dir, load_numbered_module, setup_logging


PROJECT_ROOT = Path(__file__).parent
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR = REPORTS_DIR / "xrp_forward_candidate"

SYMBOL = "XRPUSDC"
TIMEFRAMES = ["5m", "15m"]
LABEL_CONFIG = "family_tp100_sl050"
STRATEGY = "weighted"
ANCHOR_TF = "5m"
MAX_ROWS = 160_000
N_FOLDS = 5

logger = logging.getLogger(__name__)

deep_mod = load_numbered_module(PROJECT_ROOT / "26_deep_validate_edge_candidates.py", "deep_edge_validation_mod_for_freeze")
ensemble_mod = deep_mod.ensemble_mod


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Freeze XRP WATCH candidate for forward testing.")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--max-rows", type=int, default=MAX_ROWS)
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument("--fee-roundtrip", type=float, default=0.0020)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--allow-overlap", action="store_true")
    return parser.parse_args()


def build_candidate() -> deep_mod.Candidate:
    return deep_mod.Candidate(
        candidate_id=f"ensemble|{SYMBOL}|{','.join(TIMEFRAMES)}|{LABEL_CONFIG}|{STRATEGY}",
        source="ensemble",
        symbol=SYMBOL,
        timeframe=",".join(TIMEFRAMES),
        label_config=LABEL_CONFIG,
        strategy=STRATEGY,
        dataset=f"{SYMBOL}_{','.join(TIMEFRAMES)}",
        original_recommendation="WATCH",
        original_expectancy=0.00515,
    )


def load_aligned_context(max_rows: int) -> Dict[str, object]:
    catalog = ensemble_mod.build_catalog([SYMBOL], include_context=False)
    if SYMBOL not in catalog:
        raise FileNotFoundError(f"{SYMBOL} datasets not found")

    timeframe_data: Dict[str, Dict[str, object]] = {}
    for tf in TIMEFRAMES:
        loaded = ensemble_mod.load_timeframe_data(catalog[SYMBOL][tf], max_rows=max_rows)
        if loaded is None:
            raise RuntimeError(f"Could not load {SYMBOL} {tf}")
        df, feature_cols, label_cfgs = loaded
        timeframe_data[tf] = {"df": df, "feature_cols": feature_cols, "label_cfgs": label_cfgs}

    label_map = deep_mod.resolve_label_map(LABEL_CONFIG, TIMEFRAMES, timeframe_data)
    valid_cols = {tf: f"label_valid_{label_map[tf]}" for tf in TIMEFRAMES}
    aligned = ensemble_mod.align_indices_across_timeframes(
        {tf: timeframe_data[tf]["df"] for tf in TIMEFRAMES},
        valid_cols,
    )
    if not aligned:
        raise RuntimeError("Could not align 5m/15m datasets")

    anchor_target_col = f"target_{label_map[ANCHOR_TF]}"
    y = aligned[ANCHOR_TF][anchor_target_col].fillna(0.0).astype(int).to_numpy()
    tp, sl = ensemble_mod.parse_label_tp_sl(label_map[ANCHOR_TF])

    return {
        "catalog": catalog,
        "timeframe_data": timeframe_data,
        "label_map": label_map,
        "aligned": aligned,
        "y": y,
        "tp": tp,
        "sl": sl,
    }


def rebuild_validated_threshold(context: Dict[str, object], n_folds: int) -> Dict[str, object]:
    aligned = context["aligned"]
    timeframe_data = context["timeframe_data"]
    y = context["y"]
    tp = context["tp"]
    sl = context["sl"]

    predictions = {}
    aucs = {}
    for tf in TIMEFRAMES:
        pred, _ = ensemble_mod.train_single_timeframe_model(
            aligned[tf],
            timeframe_data[tf]["feature_cols"],
            y,
            n_folds=n_folds,
        )
        if pred is None:
            raise RuntimeError(f"Could not rebuild OOS predictions for {tf}")
        predictions[tf] = pred
        aucs[tf] = float(roc_auc_score(y, pred))

    weights = np.array([max(aucs[tf], 1e-6) for tf in TIMEFRAMES], dtype=float)
    weights = weights / weights.sum()
    weighted_probs = sum(w * predictions[tf] for w, tf in zip(weights, TIMEFRAMES))
    threshold = ensemble_mod.find_best_threshold(y, weighted_probs, tp, sl)
    exp, pf, auc, wr, trades = ensemble_mod.calculate_metrics_from_predictions(y, weighted_probs, threshold, tp, sl)

    return {
        "threshold": float(threshold),
        "weights": {tf: float(w) for tf, w in zip(TIMEFRAMES, weights)},
        "oos_auc_by_timeframe": aucs,
        "oos_expectancy": float(exp),
        "oos_profit_factor": float(pf),
        "oos_auc": float(auc),
        "oos_win_rate": float(wr),
        "oos_trades": int(trades),
    }


def train_final_models(context: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    aligned = context["aligned"]
    timeframe_data = context["timeframe_data"]
    y = context["y"]
    model_dir = output_dir / "model_artifacts"
    ensure_dir(model_dir)

    params = {
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 90,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }

    artifacts = {}
    for tf in TIMEFRAMES:
        feature_cols = timeframe_data[tf]["feature_cols"]
        X = aligned[tf][feature_cols].fillna(0.0).to_numpy()
        model = XGBClassifier(**params, verbosity=0)
        model.fit(X, y)
        model_path = model_dir / f"{SYMBOL.lower()}_{tf}_weighted_xgb.json"
        features_path = model_dir / f"{SYMBOL.lower()}_{tf}_features.txt"
        model.save_model(model_path)
        features_path.write_text("\n".join(feature_cols) + "\n", encoding="utf-8")
        artifacts[tf] = {
            "model_path": str(model_path),
            "features_path": str(features_path),
            "n_features": len(feature_cols),
            "train_rows": int(len(X)),
        }
    return artifacts


def latest_signal(context: Dict[str, object], validation: Dict[str, object], output_dir: Path) -> pd.DataFrame:
    model_dir = output_dir / "model_artifacts"
    aligned = context["aligned"]
    timeframe_data = context["timeframe_data"]
    common_index = aligned[ANCHOR_TF].index
    latest_ts = common_index.max()

    probs = []
    for tf in TIMEFRAMES:
        model_path = model_dir / f"{SYMBOL.lower()}_{tf}_weighted_xgb.json"
        model = XGBClassifier()
        model.load_model(model_path)
        feature_cols = timeframe_data[tf]["feature_cols"]
        row = aligned[tf].loc[[latest_ts], feature_cols].fillna(0.0)
        prob = float(model.predict_proba(row.to_numpy())[:, 1][0])
        probs.append(prob)

    weights = validation["weights"]
    weighted_probability = float(sum(weights[tf] * prob for tf, prob in zip(TIMEFRAMES, probs)))
    threshold = float(validation["threshold"])
    action = "TRADE" if weighted_probability >= threshold else "NO_TRADE"

    return pd.DataFrame(
        [
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "candidate_id": f"ensemble|{SYMBOL}|{','.join(TIMEFRAMES)}|{LABEL_CONFIG}|{STRATEGY}",
                "symbol": SYMBOL,
                "anchor_timeframe": ANCHOR_TF,
                "signal_timestamp": pd.Timestamp(latest_ts).isoformat(),
                "probability_5m": probs[0],
                "probability_15m": probs[1],
                "weighted_probability": weighted_probability,
                "threshold": threshold,
                "action": action,
                "tp": context["tp"],
                "sl": context["sl"],
                "entry_delay": 1,
            }
        ]
    )


def write_config(
    output_dir: Path,
    args: argparse.Namespace,
    context: Dict[str, object],
    validation: Dict[str, object],
    artifacts: Dict[str, object],
) -> Dict[str, object]:
    config = {
        "candidate_id": f"ensemble|{SYMBOL}|{','.join(TIMEFRAMES)}|{LABEL_CONFIG}|{STRATEGY}",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": SYMBOL,
        "timeframes": TIMEFRAMES,
        "anchor_timeframe": ANCHOR_TF,
        "label_config": LABEL_CONFIG,
        "resolved_label_map": context["label_map"],
        "strategy": STRATEGY,
        "max_rows": args.max_rows,
        "n_folds_for_threshold_validation": args.n_folds,
        "threshold": validation["threshold"],
        "weights": validation["weights"],
        "tp": context["tp"],
        "sl": context["sl"],
        "execution": {
            "entry_delay": args.entry_delay,
            "allow_overlap": bool(args.allow_overlap),
            "fee_roundtrip": args.fee_roundtrip,
            "slippage": args.slippage,
            "same_candle_rule": "sl_first",
        },
        "validation": validation,
        "artifacts": artifacts,
        "forward_test_rules": {
            "do_not_retrain_during_test": True,
            "minimum_forward_trades_before_judgment": 30,
            "preferred_forward_trades": 50,
            "stop_if_20_trade_expectancy_negative": True,
            "stop_if_cost_or_latency_exceeds_validated_scenario": True,
        },
    }
    (output_dir / "xrp_candidate_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def write_spec(output_dir: Path, config: Dict[str, object], signal: pd.DataFrame) -> None:
    latest = signal.iloc[0].to_dict()
    lines = [
        "# XRP Forward Candidate Frozen Spec",
        "",
        "## Candidate",
        f"- Candidate ID: `{config['candidate_id']}`",
        f"- Symbol: `{config['symbol']}`",
        f"- Timeframes: `{','.join(config['timeframes'])}`",
        f"- Anchor timeframe: `{config['anchor_timeframe']}`",
        f"- Label: `{config['label_config']}`",
        f"- Resolved labels: `{config['resolved_label_map']}`",
        f"- Strategy: `{config['strategy']}`",
        "",
        "## Frozen Signal Rule",
        f"- Weighted probability threshold: `{config['threshold']:.12f}`",
        f"- Weights: `{config['weights']}`",
        f"- TP: `{config['tp']:.6f}`",
        f"- SL: `{config['sl']:.6f}`",
        f"- Entry: next `{config['anchor_timeframe']}` candle open",
        f"- Same-candle TP/SL collision rule: `sl_first`",
        f"- Overlap allowed: `{config['execution']['allow_overlap']}`",
        "",
        "## Execution Assumptions",
        f"- Fee roundtrip: `{config['execution']['fee_roundtrip']:.6f}`",
        f"- Slippage per side proxy: `{config['execution']['slippage']:.6f}`",
        f"- Entry delay: `{config['execution']['entry_delay']}`",
        "",
        "## Validation Snapshot",
        f"- OOS trades: `{config['validation']['oos_trades']}`",
        f"- OOS expectancy: `{config['validation']['oos_expectancy']:.6f}`",
        f"- OOS PF: `{config['validation']['oos_profit_factor']:.3f}`",
        f"- OOS AUC: `{config['validation']['oos_auc']:.3f}`",
        f"- OOS win rate: `{config['validation']['oos_win_rate']:.3f}`",
        "",
        "## Latest Signal",
        f"- Generated at UTC: `{latest['generated_at_utc']}`",
        f"- Signal timestamp: `{latest['signal_timestamp']}`",
        f"- Weighted probability: `{latest['weighted_probability']:.12f}`",
        f"- Action: `{latest['action']}`",
        "",
        "## Forward Test Guardrails",
        "- Do not retrain or retune during the forward test.",
        "- Wait for at least 30 forward trades before judging the candidate.",
        "- Prefer 50 forward trades before considering capital.",
        "- Stop the test if the first 20 forward trades have negative expectancy.",
        "- Stop if real latency, spread, fee, or slippage exceeds the validated scenario.",
    ]
    (output_dir / "FROZEN_SPEC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_logging()
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    candidate = build_candidate()
    logger.info("Freezing candidate: %s", candidate.candidate_id)
    context = load_aligned_context(args.max_rows)
    validation = rebuild_validated_threshold(context, args.n_folds)
    logger.info(
        "Validated threshold %.6f | exp=%.6f pf=%.3f trades=%d",
        validation["threshold"],
        validation["oos_expectancy"],
        validation["oos_profit_factor"],
        validation["oos_trades"],
    )
    artifacts = train_final_models(context, output_dir)
    config = write_config(output_dir, args, context, validation, artifacts)
    signal = latest_signal(context, validation, output_dir)
    signal.to_csv(output_dir / "latest_signal.csv", index=False)
    write_spec(output_dir, config, signal)
    logger.info("Latest action: %s", signal.iloc[0]["action"])
    logger.info("Saved frozen candidate under %s", output_dir)


if __name__ == "__main__":
    main()
