#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train meta-labeling models on setup event tables only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    from xgboost import XGBClassifier
except Exception:
    xgb = None
    XGBClassifier = None

from cross_market_intraday_utils import ensure_dir, max_drawdown, profit_factor


OUTCOME_COLUMNS = {
    "event_timestamp",
    "setup_name",
    "event_symbol",
    "event_timeframe",
    "target_col",
    "tp_before_sl",
    "event_future_return",
    "event_mfe",
    "event_mae",
    "event_realized_rr",
    "estimated_cost",
    "event_net_return",
    "meta_label",
}
OUTCOME_PREFIXES = (
    "target_",
    "label_valid_",
    "tp_first_",
    "sl_first_",
    "neither_",
    "ambiguous_",
    "time_to_event_",
    "future_return_",
    "max_favorable_excursion_",
    "max_adverse_excursion_",
    "realized_rr_",
)


def load_events(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], utc=True)
    return df.sort_values("event_timestamp").reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in OUTCOME_COLUMNS or col.startswith(OUTCOME_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def temporal_folds(df: pd.DataFrame, max_folds: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    n = len(df)
    folds = []
    if n < 150:
        return folds
    for test_end_frac in np.linspace(0.70, 1.0, max_folds):
        test_end = int(n * test_end_frac)
        test_start = int(test_end - n * 0.15)
        valid_start = int(test_start - n * 0.15)
        if valid_start < 50 or test_start <= valid_start or test_end <= test_start:
            continue
        folds.append((np.arange(0, valid_start), np.arange(valid_start, test_start), np.arange(test_start, test_end)))
    return folds


def threshold_search(y: np.ndarray, prob: np.ndarray, net_ret: np.ndarray, thresholds: np.ndarray, min_trades: int) -> tuple[float, pd.DataFrame]:
    rows = []
    for th in thresholds:
        m = prob >= th
        pnl = net_ret[m]
        rows.append(
            {
                "threshold": float(th),
                "trades": int(m.sum()),
                "precision": float(precision_score(y[m], np.ones(m.sum()), zero_division=0)) if m.sum() else 0.0,
                "net_profit": float(pnl.sum()) if len(pnl) else 0.0,
                "expectancy": float(pnl.mean()) if len(pnl) else 0.0,
                "profit_factor": profit_factor(pnl) if len(pnl) else 0.0,
            }
        )
    table = pd.DataFrame(rows)
    eligible = table[table["trades"] >= min_trades].copy()
    if eligible.empty:
        eligible = table.copy()
    eligible = eligible.sort_values(["expectancy", "net_profit", "trades"], ascending=[False, False, False])
    return float(eligible.iloc[0]["threshold"]), table


def build_model(model_type: str, seed: int, n_estimators: int):
    if model_type == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed))
    if model_type == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=min(n_estimators, 400),
            max_depth=5,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if model_type == "xgboost":
        if XGBClassifier is None:
            return None
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric=["logloss", "aucpr"],
            n_estimators=n_estimators,
            learning_rate=0.03,
            max_depth=3,
            min_child_weight=30.0,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_lambda=8.0,
            reg_alpha=1.0,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
    raise ValueError(model_type)


def fit_predict(model, model_type: str, X_train, y_train, X_valid, y_valid, X_test) -> tuple[np.ndarray, np.ndarray, dict]:
    meta = {"early_stopping_active": False, "best_iteration": -1, "xgboost_version": getattr(xgb, "__version__", None) if xgb else None}
    if model_type == "xgboost":
        try:
            model.set_params(early_stopping_rounds=50)
            model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
            best_iteration = getattr(model, "best_iteration", None)
            meta["early_stopping_active"] = best_iteration is not None and best_iteration >= 0
            meta["best_iteration"] = int(best_iteration if meta["early_stopping_active"] else -1)
        except Exception:
            model.set_params(early_stopping_rounds=None, n_estimators=min(model.get_params()["n_estimators"], 250), max_depth=3, min_child_weight=50.0)
            model.fit(X_train, y_train)
        return model.predict_proba(X_valid)[:, 1], model.predict_proba(X_test)[:, 1], meta
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1], model.predict_proba(X_test)[:, 1], meta


def evaluate_selected(y: np.ndarray, prob: np.ndarray, net_ret: np.ndarray, threshold: float, base_slippage: float, stress_mult: float) -> dict:
    m = prob >= threshold
    pnl = net_ret[m] - base_slippage * (stress_mult - 1.0)
    gross_profit = float(pnl[pnl > 0].sum()) if len(pnl) else 0.0
    gross_loss = float(-pnl[pnl < 0].sum()) if len(pnl) else 0.0
    return {
        "trades_selected": int(m.sum()),
        "precision": float(precision_score(y[m], np.ones(m.sum()), zero_division=0)) if m.sum() else 0.0,
        "recall": float(recall_score(y, m.astype(int), zero_division=0)),
        "win_rate": float((pnl > 0).mean()) if len(pnl) else 0.0,
        "net_profit": float(pnl.sum()) if len(pnl) else 0.0,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "profit_factor": profit_factor(pnl) if len(pnl) else 0.0,
        "expectancy_per_trade": float(pnl.mean()) if len(pnl) else 0.0,
        "max_drawdown": max_drawdown(pnl) if len(pnl) else 0.0,
    }


def train_one_file(path: Path, args: argparse.Namespace) -> list[dict]:
    df = load_events(path)
    cols = feature_columns(df)
    if len(df) < args.min_events or len(cols) == 0 or df["meta_label"].nunique() < 2:
        return [{"event_file": str(path), "status": "insufficient_events_or_classes", "n_events": len(df), "feature_count": len(cols)}]
    rows = []
    folds = temporal_folds(df, args.max_folds)
    if not folds:
        return [{"event_file": str(path), "status": "no_valid_folds", "n_events": len(df), "feature_count": len(cols)}]
    for model_type in args.models:
        fold_metrics = []
        saved_model = None
        for fold_id, (tr, va, te) in enumerate(folds, start=1):
            model = build_model(model_type, args.seed + fold_id, args.n_estimators)
            if model is None:
                continue
            train = df.iloc[tr].dropna(subset=cols + ["meta_label"])
            valid = df.iloc[va].dropna(subset=cols + ["meta_label"])
            test = df.iloc[te].dropna(subset=cols + ["meta_label"])
            if len(train) < 50 or len(valid) < 20 or len(test) < 20 or train["meta_label"].nunique() < 2:
                continue
            valid_prob, test_prob, es_meta = fit_predict(
                model,
                model_type,
                train[cols].astype("float32"),
                train["meta_label"].astype("int8"),
                valid[cols].astype("float32"),
                valid["meta_label"].astype("int8"),
                test[cols].astype("float32"),
            )
            th, _ = threshold_search(
                valid["meta_label"].to_numpy(),
                valid_prob,
                valid["event_net_return"].to_numpy(dtype=float),
                np.arange(args.threshold_min, args.threshold_max + args.threshold_step / 2, args.threshold_step),
                args.min_valid_trades,
            )
            test_eval = evaluate_selected(
                test["meta_label"].to_numpy(),
                test_prob,
                test["event_net_return"].to_numpy(dtype=float),
                th,
                args.slippage,
                1.0,
            )
            stress = {
                f"slippage_{int(mult)}x_net_profit": evaluate_selected(
                    test["meta_label"].to_numpy(),
                    test_prob,
                    test["event_net_return"].to_numpy(dtype=float),
                    th,
                    args.slippage,
                    float(mult),
                )["net_profit"]
                for mult in args.stress_slippage_multipliers
            }
            fold_metrics.append({"fold_id": fold_id, "threshold": th, **test_eval, **stress, **es_meta})
            saved_model = model
        if not fold_metrics:
            rows.append({"event_file": str(path), "model_type": model_type, "status": "no_completed_folds", "n_events": len(df)})
            continue
        fm = pd.DataFrame(fold_metrics)
        setup = str(df["setup_name"].iloc[0])
        symbol = str(df["event_symbol"].iloc[0])
        timeframe = str(df["event_timeframe"].iloc[0])
        row = {
            "event_file": str(path),
            "setup_name": setup,
            "symbol": symbol,
            "timeframe": timeframe,
            "target": str(df["target_col"].iloc[0]),
            "model_type": model_type,
            "status": "ok",
            "n_events": int(len(df)),
            "feature_count": int(len(cols)),
            "folds": int(len(fm)),
            "trades_selected": int(fm["trades_selected"].sum()),
            "precision": float(fm["precision"].mean()),
            "recall": float(fm["recall"].mean()),
            "win_rate": float(fm["win_rate"].mean()),
            "net_profit": float(fm["net_profit"].sum()),
            "gross_profit": float(fm["gross_profit"].sum()),
            "gross_loss": float(fm["gross_loss"].sum()),
            "profit_factor": float(fm["gross_profit"].sum() / fm["gross_loss"].sum()) if float(fm["gross_loss"].sum()) > 0 else (float("inf") if float(fm["gross_profit"].sum()) > 0 else 0.0),
            "expectancy_per_trade": float(fm["expectancy_per_trade"].mean()),
            "positive_folds": int((fm["net_profit"] > 0).sum()),
            "worst_fold": float(fm["net_profit"].min()),
            "max_drawdown": float(fm["max_drawdown"].min()),
            "threshold_mean": float(fm["threshold"].mean()),
            "threshold_std": float(fm["threshold"].std(ddof=0)),
            "early_stopping_active_folds": int(fm.get("early_stopping_active", pd.Series(False)).sum()),
        }
        for mult in args.stress_slippage_multipliers:
            col = f"slippage_{int(mult)}x_net_profit"
            row[col] = float(fm[col].sum()) if col in fm else np.nan
        row["promising_candidate"] = bool(
            row["trades_selected"] >= args.min_total_trades
            and row["profit_factor"] > 1.10
            and row["positive_folds"] >= max(2, int(np.ceil(row["folds"] * 0.50)))
            and row["worst_fold"] > -0.05
            and row.get("slippage_2x_net_profit", -999) > -0.02
            and row["threshold_std"] <= 0.20
        )
        rows.append(row)
        if saved_model is not None:
            model_dir = args.output_dir / f"{setup}_{symbol.lower()}_{timeframe}_{model_type}"
            ensure_dir(model_dir)
            joblib.dump(saved_model, model_dir / "model.joblib")
            (model_dir / "feature_columns.txt").write_text("\n".join(cols) + "\n", encoding="utf-8")
    return rows


def write_report(results: pd.DataFrame, reports_dir: Path, output_dir: Path) -> None:
    ok = results[results.get("status", "") == "ok"].copy() if not results.empty else pd.DataFrame()
    promising = ok[ok.get("promising_candidate", False) == True].copy() if not ok.empty else pd.DataFrame()
    lines = ["# Meta-Labeling Results", "", "Modelos treinados apenas nos eventos dos setups interpretaveis.", ""]
    if promising.empty:
        lines.append("Nenhum candidato passou no criterio promissor.")
    else:
        promising = promising.copy()
        promising["robust_score"] = (
            promising["positive_folds"] * 10
            + promising["trades_selected"].clip(upper=300) / 30
            + promising["net_profit"] * 5
            + promising["profit_factor"].clip(upper=3)
            - promising["threshold_std"] * 2
        )
        best = promising.sort_values(["robust_score", "net_profit", "trades_selected"], ascending=[False, False, False]).iloc[0]
        lines.append(f"Candidato promissor: `{best['setup_name']}` {best['symbol']} {best['timeframe']} com modelo `{best['model_type']}`.")
        ensure_dir(output_dir)
        candidate = {
            "setup_name": best["setup_name"],
            "symbol": best["symbol"],
            "timeframe": best["timeframe"],
            "target": best["target"],
            "model_type": best["model_type"],
            "feature_set": "cross_market_regime",
            "threshold": float(best["threshold_mean"]),
            "filters": "setup entry_conditions from config/meta_labeling_setups.yaml",
            "expected_trade_frequency": int(best["trades_selected"]),
            "validation_metrics": {},
            "test_metrics": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else str(v)) for k, v in best.items() if k in ["profit_factor", "net_profit", "worst_fold", "positive_folds", "trades_selected"]},
            "slippage_stress_metrics": {k: float(best[k]) for k in best.index if k.startswith("slippage_")},
            "start_date": "",
            "end_date": "",
            "rationale": "Promoted by diagnostic meta-labeling criteria; paper trading only.",
            "risks": ["limited OHLCV/cross-market data", "threshold instability risk", "execution/slippage risk"],
            "forward_test_plan": "Paper trade with identical setup filter, fixed threshold, logged decisions and no live capital.",
        }
        (output_dir / "best_meta_labeling_candidate.yaml").write_text(json.dumps(candidate, indent=2), encoding="utf-8")
    if not ok.empty:
        top = ok.sort_values(["promising_candidate", "profit_factor", "net_profit"], ascending=[False, False, False]).head(20)
        headers = list(top.columns)
        lines.extend(["", "## Top resultados", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        for row in top.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(str(x).replace("|", "/")[:120] for x in row) + " |")
    lines.extend(
        [
            "",
            "## Diagnostico",
            "",
            "- Se nenhum candidato passou, as causas provaveis estao em `status`, poucos eventos, folds negativos, custo/slippage ou threshold instavel.",
            "- Threshold foi escolhido na validacao de cada fold; teste ficou separado temporalmente.",
            "- `future_return`, MFE, MAE e realized_rr foram usados apenas como outcomes, nao como features.",
        ]
    )
    (reports_dir / "META_LABELING_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train meta-labeling models.")
    parser.add_argument("--events-dir", type=Path, default=Path("data/meta_labeling_events"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/meta_labeling"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--roundtrip-fee", type=float, default=0.001)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--stress-slippage-multipliers", nargs="+", type=float, default=[1, 2, 3])
    parser.add_argument("--models", nargs="+", default=["logistic_regression", "extra_trees", "xgboost"])
    parser.add_argument("--max-folds", type=int, default=4)
    parser.add_argument("--min-events", type=int, default=150)
    parser.add_argument("--min-valid-trades", type=int, default=10)
    parser.add_argument("--min-total-trades", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=400)
    parser.add_argument("--threshold-min", type=float, default=0.45)
    parser.add_argument("--threshold-max", type=float, default=0.90)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    rows = []
    for path in sorted(args.events_dir.glob("*.parquet")):
        rows.extend(train_one_file(path, args))
    results = pd.DataFrame(rows)
    results.to_csv(args.reports_dir / "meta_labeling_results.csv", index=False)
    write_report(results, args.reports_dir, args.output_dir)


if __name__ == "__main__":
    main()
