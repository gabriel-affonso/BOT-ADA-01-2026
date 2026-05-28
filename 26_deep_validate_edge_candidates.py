#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
26_deep_validate_edge_candidates.py

Deep validation for actionable edge candidates from the exploratory pipeline.
It rebuilds the candidate signals, then checks stability by month, recent
holdout, cost sensitivity, and return concentration.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from edge_research_utils import ensure_dir, load_numbered_module, profit_factor, setup_logging


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT_DIR = REPORTS_DIR / "deep_edge_validation"

logger = logging.getLogger(__name__)


creative_mod = load_numbered_module(PROJECT_ROOT / "22_creative_edge_search.py", "creative_edge_search_mod")
ensemble_mod = load_numbered_module(PROJECT_ROOT / "23_cross_timeframe_ensemble.py", "cross_timeframe_ensemble_mod")


@dataclass
class Candidate:
    candidate_id: str
    source: str
    symbol: str
    timeframe: str
    label_config: str
    strategy: str
    dataset: str
    original_recommendation: str
    original_expectancy: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep validate edge candidates.")
    parser.add_argument("--reports-dir", type=str, default=str(REPORTS_DIR))
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--max-rows", type=int, default=160_000)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-models", type=int, default=5)
    parser.add_argument("--min-trades-watch", type=int, default=60)
    parser.add_argument("--min-trades-go", type=int, default=200)
    parser.add_argument("--recent-fraction", type=float, default=0.25)
    parser.add_argument("--cost-grid", type=str, default="0.0020,0.0030,0.0040")
    parser.add_argument("--include-borderline", action="store_true", default=True)
    return parser.parse_args()


def safe_float(value: object, default: float = 0.0) -> float:
    try:
        if pd.isna(value):
            return default
        return float(value)
    except Exception:
        return default


def parse_cost_grid(raw: str) -> List[float]:
    values = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    return values or [0.0020]


def discover_candidates(reports_dir: Path, include_borderline: bool) -> List[Candidate]:
    candidates: List[Candidate] = []

    creative_path = reports_dir / "creative_edge_search_results.csv"
    if creative_path.exists() and creative_path.stat().st_size > 0:
        creative = pd.read_csv(creative_path)
        recs = ["POTENTIAL"]
        if include_borderline:
            recs.append("BORDERLINE")
        creative = creative[creative["recommendation"].isin(recs)].copy()
        for _, row in creative.iterrows():
            symbol = str(row["symbol"]).upper()
            timeframe = str(row["timeframe"]).lower()
            label_config = str(row["label_config"])
            strategy = str(row["strategy"])
            candidate_id = f"creative|{symbol}|{timeframe}|{label_config}|{strategy}"
            candidates.append(
                Candidate(
                    candidate_id=candidate_id,
                    source="creative",
                    symbol=symbol,
                    timeframe=timeframe,
                    label_config=label_config,
                    strategy=strategy,
                    dataset=str(row["dataset"]),
                    original_recommendation=str(row["recommendation"]),
                    original_expectancy=safe_float(row.get("expectancy")),
                )
            )

    ensemble_path = reports_dir / "cross_timeframe_ensemble_results.csv"
    if ensemble_path.exists() and ensemble_path.stat().st_size > 0:
        ensemble = pd.read_csv(ensemble_path)
        ensemble = ensemble[ensemble["recommendation"].isin(["PASS", "WATCH"])].copy()
        for _, row in ensemble.iterrows():
            symbol = str(row["pair"]).upper()
            label_config = str(row["label_config"])
            strategy = str(row["strategy_name"])
            timeframe = str(row["timeframes"]).lower()
            candidate_id = f"ensemble|{symbol}|{timeframe}|{label_config}|{strategy}"
            candidates.append(
                Candidate(
                    candidate_id=candidate_id,
                    source="ensemble",
                    symbol=symbol,
                    timeframe=timeframe,
                    label_config=label_config,
                    strategy=strategy,
                    dataset=f"{symbol}_{timeframe}",
                    original_recommendation=str(row["recommendation"]),
                    original_expectancy=safe_float(row.get("ensemble_exp")),
                )
            )

    # Keep the best source/strategy variants while preserving all materially
    # different candidate definitions.
    dedup: Dict[str, Candidate] = {}
    for candidate in sorted(candidates, key=lambda c: c.original_expectancy, reverse=True):
        if candidate.candidate_id not in dedup:
            dedup[candidate.candidate_id] = candidate
    return list(dedup.values())


def dataset_path(symbol: str, timeframe: str) -> Path:
    return DATA_DIR / "labels" / f"{symbol.lower()}_{timeframe.lower()}_labeled.parquet"


def load_candidate_frame(candidate: Candidate, max_rows: int) -> tuple[pd.DataFrame, List[str]]:
    path = dataset_path(candidate.symbol, candidate.timeframe)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if max_rows > 0 and len(df) > max_rows:
        df = df.tail(max_rows).copy()
    feature_cols = creative_mod.load_feature_columns(path)
    return df, feature_cols


def selected_threshold(strategy: str, y: np.ndarray, preds: np.ndarray, tp: float, sl: float) -> float:
    if strategy == "threshold_sharpe":
        return creative_mod.ThresholdSelector.by_sharpe(y, preds, tp, sl)
    if strategy == "threshold_precision_55":
        return creative_mod.ThresholdSelector.by_precision(y, preds, 0.55)
    return creative_mod.ThresholdSelector.by_expectancy(y, preds, tp, sl)


def build_creative_signal(candidate: Candidate, args: argparse.Namespace) -> pd.DataFrame:
    df, feature_cols = load_candidate_frame(candidate, args.max_rows)
    target_col = f"target_{candidate.label_config}"
    valid_col = f"label_valid_{candidate.label_config}"
    if target_col not in df.columns or valid_col not in df.columns:
        raise ValueError(f"{candidate.candidate_id}: missing label columns")

    df_valid = df.loc[df[valid_col].fillna(False) == True].copy()
    if len(df_valid) < 400:
        raise ValueError(f"{candidate.candidate_id}: too few valid rows")
    X = df_valid[feature_cols].fillna(0.0).values
    y = df_valid[target_col].fillna(0.0).astype(int).values
    tp, sl = creative_mod.parse_label_tp_sl(candidate.label_config)

    if candidate.strategy == "ensemble":
        ens = build_creative_ensemble_probs(X, y, args.n_folds, args.n_models)
        preds = ens["probs"]
        threshold = creative_mod.ThresholdSelector.by_expectancy(y, preds, tp, sl)
    else:
        base_model_params = {
            "max_depth": 5,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        }
        preds = creative_mod.walk_forward_predictions(X, y, n_folds=args.n_folds, model_params=base_model_params)
        if preds is None:
            raise ValueError(f"{candidate.candidate_id}: could not build predictions")
        threshold = selected_threshold(candidate.strategy, y, preds, tp, sl)

    return signal_frame(candidate, df_valid.index, y, preds, threshold, tp, sl)


def build_creative_ensemble_probs(X: np.ndarray, y: np.ndarray, n_folds: int, n_models: int) -> Dict[str, np.ndarray]:
    configs = [
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 120, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
        {"max_depth": 4, "learning_rate": 0.08, "n_estimators": 100, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 43},
        {"max_depth": 5, "learning_rate": 0.10, "n_estimators": 80, "subsample": 0.7, "colsample_bytree": 0.7, "random_state": 44},
        {"max_depth": 6, "learning_rate": 0.10, "n_estimators": 70, "subsample": 0.7, "colsample_bytree": 0.7, "random_state": 45},
        {"max_depth": 4, "learning_rate": 0.12, "n_estimators": 90, "subsample": 0.9, "colsample_bytree": 0.9, "random_state": 46},
    ][: max(1, n_models)]
    all_probs = []
    for cfg in configs:
        preds = creative_mod.walk_forward_predictions(X, y, n_folds=n_folds, model_params=cfg)
        if preds is not None:
            all_probs.append(preds)
    if not all_probs:
        raise ValueError("could not build creative ensemble predictions")
    return {"probs": np.vstack(all_probs).mean(axis=0)}


def build_ensemble_signal(candidate: Candidate, args: argparse.Namespace) -> pd.DataFrame:
    timeframes = [x.strip() for x in candidate.timeframe.split(",") if x.strip()]
    catalog = ensemble_mod.build_catalog([candidate.symbol], include_context=False)
    if candidate.symbol not in catalog:
        raise ValueError(f"{candidate.candidate_id}: symbol not found in catalog")

    results, skips = evaluate_specific_ensemble(
        pair=candidate.symbol,
        timeframes=timeframes,
        datasets_by_tf=catalog[candidate.symbol],
        label_tag=candidate.label_config,
        strategy_name=candidate.strategy,
        max_rows=args.max_rows,
        n_folds=args.n_folds,
    )
    if results is None:
        raise ValueError(f"{candidate.candidate_id}: ensemble rebuild failed: {skips}")
    idx, y, preds, threshold, tp, sl = results
    return signal_frame(candidate, idx, y, preds, threshold, tp, sl)


def evaluate_specific_ensemble(
    pair: str,
    timeframes: List[str],
    datasets_by_tf: Dict[str, Path],
    label_tag: str,
    strategy_name: str,
    max_rows: int,
    n_folds: int,
) -> tuple[Optional[tuple[pd.Index, np.ndarray, np.ndarray, float, float, float]], List[Dict]]:
    skips: List[Dict] = []
    timeframe_data: Dict[str, Dict] = {}
    for tf in timeframes:
        loaded = ensemble_mod.load_timeframe_data(datasets_by_tf[tf], max_rows=max_rows)
        if loaded is None:
            skips.append({"pair": pair, "reason": f"load_failed_{tf}"})
            return None, skips
        df, feature_cols, label_cfgs = loaded
        timeframe_data[tf] = {"df": df, "feature_cols": feature_cols, "label_cfgs": label_cfgs}

    label_map = resolve_label_map(label_tag, timeframes, timeframe_data)
    valid_cols = {tf: f"label_valid_{label_map[tf]}" for tf in timeframes}
    dfs_dict = {tf: timeframe_data[tf]["df"] for tf in timeframes}
    aligned_dfs = ensemble_mod.align_indices_across_timeframes(dfs_dict, valid_cols)
    if not aligned_dfs:
        return None, [{"pair": pair, "reason": "no_aligned_indices"}]

    anchor_tf = timeframes[0]
    anchor_target_col = f"target_{label_map[anchor_tf]}"
    y_true = aligned_dfs[anchor_tf][anchor_target_col].fillna(0.0).astype(int).values
    tp, sl = ensemble_mod.parse_label_tp_sl(label_map[anchor_tf])

    predictions = {}
    individual_aucs = {}
    for tf in timeframes:
        pred, _ = ensemble_mod.train_single_timeframe_model(
            aligned_dfs[tf],
            timeframe_data[tf]["feature_cols"],
            y_true,
            n_folds=n_folds,
        )
        if pred is None:
            return None, [{"pair": pair, "reason": f"train_failed_{tf}"}]
        predictions[tf] = pred
        try:
            individual_aucs[tf] = float(roc_auc_score(y_true, pred))
        except Exception:
            individual_aucs[tf] = 0.5

    if strategy_name == "averaging":
        probs = np.mean([predictions[tf] for tf in timeframes], axis=0)
    elif strategy_name == "voting":
        probs = np.mean([(predictions[tf] >= 0.5).astype(float) for tf in timeframes], axis=0)
    else:
        weights = np.array([max(individual_aucs[tf], 1e-6) for tf in timeframes], dtype=float)
        weights = weights / weights.sum()
        probs = sum(w * predictions[tf] for w, tf in zip(weights, timeframes))

    threshold = ensemble_mod.find_best_threshold(y_true, probs, tp, sl)
    return (aligned_dfs[anchor_tf].index, y_true, probs, threshold, tp, sl), skips


def resolve_label_map(label_tag: str, timeframes: List[str], timeframe_data: Dict[str, Dict]) -> Dict[str, str]:
    if label_tag.startswith("family_"):
        family = label_tag.replace("family_", "", 1)
        label_map = {}
        for tf in timeframes:
            options = [cfg for cfg in timeframe_data[tf]["label_cfgs"] if ensemble_mod.label_family(cfg) == family]
            if not options:
                raise ValueError(f"No label in {tf} for {family}")
            label_map[tf] = sorted(options, key=ensemble_mod.label_horizon)[0]
        return label_map
    return {tf: label_tag for tf in timeframes}


def signal_frame(
    candidate: Candidate,
    index: pd.Index,
    y: np.ndarray,
    preds: np.ndarray,
    threshold: float,
    tp: float,
    sl: float,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(index, utc=True),
            "candidate_id": candidate.candidate_id,
            "source": candidate.source,
            "symbol": candidate.symbol,
            "timeframe": candidate.timeframe,
            "label_config": candidate.label_config,
            "strategy": candidate.strategy,
            "target": y.astype(int),
            "probability": preds.astype(float),
            "threshold": float(threshold),
            "tp": float(tp),
            "sl": float(sl),
        }
    )
    out["signal"] = out["probability"] >= out["threshold"]
    return out


def trade_returns(signals: pd.DataFrame, fee: float) -> pd.DataFrame:
    trades = signals[signals["signal"]].copy()
    if trades.empty:
        trades["net_return"] = []
        return trades
    trades["net_return"] = np.where(
        trades["target"].to_numpy(int) == 1,
        trades["tp"].to_numpy(float) - fee,
        -trades["sl"].to_numpy(float) - fee,
    )
    trades["month"] = trades["timestamp"].dt.to_period("M").astype(str)
    return trades


def summarize_returns(candidate: Candidate, signals: pd.DataFrame, cost_grid: List[float], recent_fraction: float) -> Dict[str, object]:
    fee = cost_grid[0]
    stress_fee = cost_grid[-1]
    trades = trade_returns(signals, fee)
    returns = trades["net_return"].to_numpy(float) if not trades.empty else np.array([], dtype=float)
    wins = returns > 0
    recent_cut = int(max(0, math.floor(len(signals) * (1.0 - recent_fraction))))
    recent_trades = trade_returns(signals.iloc[recent_cut:].copy(), fee)
    recent_returns = recent_trades["net_return"].to_numpy(float) if not recent_trades.empty else np.array([], dtype=float)
    stress_trades = trade_returns(signals, stress_fee)
    stress_returns = stress_trades["net_return"].to_numpy(float) if not stress_trades.empty else np.array([], dtype=float)
    monthly = monthly_summary(trades)
    positive_month_ratio = float((monthly["expectancy"] > 0).mean()) if len(monthly) else 0.0
    top5_concentration = 0.0
    if returns[returns > 0].sum() > 0:
        top5_concentration = float(np.sort(returns[returns > 0])[-5:].sum() / returns[returns > 0].sum())

    pf = profit_factor(returns)
    rec, reasons = classify_candidate(
        trades=len(returns),
        expectancy=float(returns.mean()) if len(returns) else 0.0,
        pf=pf,
        recent_expectancy=float(recent_returns.mean()) if len(recent_returns) else 0.0,
        recent_trades=len(recent_returns),
        stress_expectancy=float(stress_returns.mean()) if len(stress_returns) else 0.0,
        stress_pf=profit_factor(stress_returns),
        positive_month_ratio=positive_month_ratio,
        top5_concentration=top5_concentration,
    )

    return {
        "candidate_id": candidate.candidate_id,
        "source": candidate.source,
        "symbol": candidate.symbol,
        "timeframe": candidate.timeframe,
        "label_config": candidate.label_config,
        "strategy": candidate.strategy,
        "original_recommendation": candidate.original_recommendation,
        "original_expectancy": candidate.original_expectancy,
        "threshold": safe_float(signals["threshold"].iloc[0]) if len(signals) else 0.0,
        "samples": len(signals),
        "trades": len(returns),
        "win_rate": float(wins.mean()) if len(returns) else 0.0,
        "expectancy": float(returns.mean()) if len(returns) else 0.0,
        "profit_factor": pf,
        "total_return_units": float(returns.sum()) if len(returns) else 0.0,
        "max_drawdown_units": max_drawdown_units(returns),
        "months": int(len(monthly)),
        "positive_month_ratio": positive_month_ratio,
        "recent_trades": len(recent_returns),
        "recent_expectancy": float(recent_returns.mean()) if len(recent_returns) else 0.0,
        "recent_profit_factor": profit_factor(recent_returns),
        "stress_fee_roundtrip": stress_fee,
        "stress_expectancy": float(stress_returns.mean()) if len(stress_returns) else 0.0,
        "stress_profit_factor": profit_factor(stress_returns),
        "top5_profit_concentration": top5_concentration,
        "decision": rec,
        "reasons": "; ".join(reasons),
    }


def max_drawdown_units(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def monthly_summary(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["month", "trades", "win_rate", "expectancy", "profit_factor", "total_return_units"])
    rows = []
    for month, group in trades.groupby("month"):
        returns = group["net_return"].to_numpy(float)
        rows.append(
            {
                "month": month,
                "trades": len(returns),
                "win_rate": float((returns > 0).mean()) if len(returns) else 0.0,
                "expectancy": float(returns.mean()) if len(returns) else 0.0,
                "profit_factor": profit_factor(returns),
                "total_return_units": float(returns.sum()) if len(returns) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def classify_candidate(
    trades: int,
    expectancy: float,
    pf: float,
    recent_expectancy: float,
    recent_trades: int,
    stress_expectancy: float,
    stress_pf: float,
    positive_month_ratio: float,
    top5_concentration: float,
) -> tuple[str, List[str]]:
    reasons = []
    if trades < 60:
        reasons.append(f"too few trades: {trades} < 60")
    if expectancy <= 0:
        reasons.append(f"non-positive expectancy: {expectancy:.6f}")
    if pf < 1.05:
        reasons.append(f"PF below watch threshold: {pf:.3f}")
    recent_cautions = []
    if recent_trades == 0:
        reasons.append("no recent trades")
    elif recent_trades < 10:
        recent_cautions.append(f"thin recent activity: {recent_trades} < 10")
    if recent_trades > 0 and recent_expectancy <= 0:
        reasons.append(f"recent expectancy not positive: {recent_expectancy:.6f}")
    if stress_expectancy <= 0 or stress_pf < 1.02:
        reasons.append(f"cost stress failed: exp={stress_expectancy:.6f}, pf={stress_pf:.3f}")
    if positive_month_ratio < 0.45:
        reasons.append(f"positive month ratio too low: {positive_month_ratio:.2f}")
    if top5_concentration > 0.55:
        reasons.append(f"profit concentration too high: {top5_concentration:.2f}")

    if reasons:
        return "REJECT", reasons
    if (
        trades >= 200
        and recent_trades >= 10
        and expectancy > 0.0002
        and pf >= 1.10
        and stress_expectancy > 0
        and stress_pf >= 1.05
        and positive_month_ratio >= 0.55
        and top5_concentration <= 0.35
    ):
        return "GO", ["passes deep validation thresholds"]
    return "WATCH", ["passes minimum deep validation filters, but not GO thresholds", *recent_cautions]


def cost_sensitivity(candidate: Candidate, signals: pd.DataFrame, cost_grid: List[float]) -> pd.DataFrame:
    rows = []
    for fee in cost_grid:
        trades = trade_returns(signals, fee)
        returns = trades["net_return"].to_numpy(float) if not trades.empty else np.array([], dtype=float)
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "fee_roundtrip": fee,
                "trades": len(returns),
                "win_rate": float((returns > 0).mean()) if len(returns) else 0.0,
                "expectancy": float(returns.mean()) if len(returns) else 0.0,
                "profit_factor": profit_factor(returns),
                "total_return_units": float(returns.sum()) if len(returns) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def render_report(summary: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "=" * 80,
        "DEEP EDGE VALIDATION REPORT",
        "=" * 80,
        "",
        f"Candidates tested: {len(summary)}",
        f"GO: {int((summary['decision'] == 'GO').sum())}",
        f"WATCH: {int((summary['decision'] == 'WATCH').sum())}",
        f"REJECT: {int((summary['decision'] == 'REJECT').sum())}",
        "",
        "TOP CANDIDATES",
        "-" * 80,
    ]
    decision_rank = {"GO": 0, "WATCH": 1, "REJECT": 2, "ERROR": 3}
    ordered = summary.copy()
    ordered["_decision_rank"] = ordered["decision"].map(decision_rank).fillna(9)
    ordered = ordered.sort_values(["_decision_rank", "expectancy"], ascending=[True, False])
    for _, row in ordered.iterrows():
        lines.append(
            f"{row['decision']:6s} | {row['candidate_id']} | "
            f"trades={int(row['trades'])} exp={row['expectancy']:.6f} "
            f"pf={row['profit_factor']:.3f} recent_exp={row['recent_expectancy']:.6f} "
            f"stress_exp={row['stress_expectancy']:.6f} pos_months={row['positive_month_ratio']:.2f}"
        )
        lines.append(f"         reasons: {row['reasons']}")
    (output_dir / "DEEP_EDGE_VALIDATION_REPORT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    setup_logging()
    reports_dir = Path(args.reports_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    candidates = discover_candidates(reports_dir, include_borderline=args.include_borderline)
    logger.info("Candidates selected: %d", len(candidates))
    if not candidates:
        raise SystemExit("No actionable candidates found.")

    all_summary = []
    all_trades = []
    all_monthly = []
    all_costs = []
    cost_grid = parse_cost_grid(args.cost_grid)

    for idx, candidate in enumerate(candidates, 1):
        logger.info("[%d/%d] %s", idx, len(candidates), candidate.candidate_id)
        try:
            signals = build_ensemble_signal(candidate, args) if candidate.source == "ensemble" else build_creative_signal(candidate, args)
            summary = summarize_returns(candidate, signals, cost_grid=cost_grid, recent_fraction=args.recent_fraction)
            trades = trade_returns(signals, fee=cost_grid[0])
            monthly = monthly_summary(trades)
            monthly.insert(0, "candidate_id", candidate.candidate_id)
            all_summary.append(summary)
            all_trades.append(trades)
            all_monthly.append(monthly)
            all_costs.append(cost_sensitivity(candidate, signals, cost_grid))
            logger.info(
                "  %s trades=%d exp=%.6f pf=%.3f",
                summary["decision"],
                summary["trades"],
                summary["expectancy"],
                summary["profit_factor"],
            )
        except Exception as exc:
            logger.warning("  failed: %s", exc)
            all_summary.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "source": candidate.source,
                    "symbol": candidate.symbol,
                    "timeframe": candidate.timeframe,
                    "label_config": candidate.label_config,
                    "strategy": candidate.strategy,
                    "original_recommendation": candidate.original_recommendation,
                    "original_expectancy": candidate.original_expectancy,
                    "decision": "ERROR",
                    "reasons": str(exc),
                }
            )

    summary_df = pd.DataFrame(all_summary)
    summary_df.to_csv(output_dir / "deep_edge_validation_summary.csv", index=False)
    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(output_dir / "deep_edge_validation_trades.csv", index=False)
    if all_monthly:
        pd.concat(all_monthly, ignore_index=True).to_csv(output_dir / "deep_edge_validation_monthly.csv", index=False)
    if all_costs:
        pd.concat(all_costs, ignore_index=True).to_csv(output_dir / "deep_edge_validation_cost_sensitivity.csv", index=False)
    render_report(summary_df, output_dir)
    logger.info("Saved outputs under %s", output_dir)


if __name__ == "__main__":
    main()
