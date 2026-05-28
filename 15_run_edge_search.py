#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
15_run_edge_search.py

Controlled experiment orchestrator for ADA/USDC edge research.

This script intentionally does not brute-force arbitrary combinations.  It runs
a bounded matrix of explicit hypotheses, skips completed runs, ranks candidates
by economic/stability criteria, and only sends promising candidates to the
execution-aware backtest.

Example:
    /Users/gabriel.affonso/Documents/BOT/venv/bin/python 15_run_edge_search.py

Useful smoke run:
    /Users/gabriel.affonso/Documents/BOT/venv/bin/python 15_run_edge_search.py --max-folds 2 --n-estimators 100
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd


LABELS_BY_TIMEFRAME = {
    "1m": [
        {"label": "tp030_sl020_h15", "tp": 0.0030, "sl": 0.0020, "horizon_bars": 15},
    ],
    "5m": [
        {"label": "tp050_sl025_h30", "tp": 0.0050, "sl": 0.0025, "horizon_bars": 6},
        {"label": "tp060_sl030_h60", "tp": 0.0060, "sl": 0.0030, "horizon_bars": 12},
        {"label": "tp080_sl040_h60", "tp": 0.0080, "sl": 0.0040, "horizon_bars": 12},
        {"label": "tp100_sl050_h90", "tp": 0.0100, "sl": 0.0050, "horizon_bars": 18},
    ],
    "15m": [
        {"label": "tp080_sl040_h90", "tp": 0.0080, "sl": 0.0040, "horizon_bars": 6},
        {"label": "tp100_sl050_h120", "tp": 0.0100, "sl": 0.0050, "horizon_bars": 8},
        {"label": "tp120_sl060_h180", "tp": 0.0120, "sl": 0.0060, "horizon_bars": 12},
    ],
}


MIN_ROWS_BY_TIMEFRAME = {
    "1m": {"train": 100_000, "valid": 10_000, "test": 10_000},
    "5m": {"train": 30_000, "valid": 5_000, "test": 5_000},
    "15m": {"train": 10_000, "valid": 1_500, "test": 1_500},
}


@dataclass(frozen=True)
class Experiment:
    name: str
    timeframe: str
    feature_set: str
    label: str
    target: str
    valid_col: str
    input_path: Path
    feature_columns: Path
    output_dir: Path
    ohlc_path: Path
    tp_return: float
    sl_return: float
    horizon_bars: int
    min_train_rows: int
    min_valid_rows: int
    min_test_rows: int


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_csv(raw: str | None) -> List[str]:
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def bool_arg(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def profit_factor(returns: np.ndarray) -> float:
    gross_profit = float(returns[returns > 0].sum())
    gross_loss = float(-returns[returns < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def sharpe_like(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    if sd <= 0:
        return 0.0
    return float(np.mean(returns) / sd * np.sqrt(len(returns)))


def pure_paths(timeframe: str) -> tuple[Path, Path]:
    return (
        Path(f"data/labels/adausdc_{timeframe}_labeled.parquet"),
        Path(f"data/labels/adausdc_{timeframe}_model_columns.txt"),
    )


def context_paths(timeframe: str) -> tuple[Path, Path]:
    return (
        Path(f"data/labels/ADAUSDC_{timeframe}_with_15m_1h_context_labeled.parquet"),
        Path(f"data/labels/ADAUSDC_{timeframe}_with_15m_1h_context_model_columns.txt"),
    )


def ohlc_path(timeframe: str) -> Path:
    return Path(f"data/raw/binance/spot/ADAUSDC/{timeframe}/ADAUSDC_{timeframe}_klines.parquet")


def maybe_reuse_external_output(exp_name: str, timeframe: str, label: str, feature_set: str, default_dir: Path, args: argparse.Namespace) -> Path:
    if not args.reuse_existing:
        return default_dir
    if feature_set != "pure":
        return default_dir

    candidates = [
        Path(f"data/models/wf_{timeframe}_{label}"),
        Path(f"data/models/smoke_{timeframe}_{label}"),
    ]
    for path in candidates:
        if (path / "walkforward_summary.csv").exists() and (path / "all_fold_predictions.parquet").exists():
            logging.info("Reusing existing output for %s from %s", exp_name, path)
            return path
    return default_dir


def build_experiments(args: argparse.Namespace) -> List[Experiment]:
    timeframes = parse_csv(args.timeframes)
    feature_sets = parse_csv(args.feature_sets)
    label_filter = set(parse_csv(args.labels))
    experiments: List[Experiment] = []

    for timeframe in timeframes:
        if timeframe not in LABELS_BY_TIMEFRAME:
            logging.warning("Skipping unsupported timeframe: %s", timeframe)
            continue
        if timeframe == "1m" and not args.include_1m:
            logging.info("Skipping 1m because --include-1m was not passed.")
            continue

        mins = MIN_ROWS_BY_TIMEFRAME[timeframe]
        for label_cfg in LABELS_BY_TIMEFRAME[timeframe]:
            label = label_cfg["label"]
            if label_filter and label not in label_filter:
                continue

            for feature_set in feature_sets:
                if feature_set == "pure":
                    input_path, feature_cols = pure_paths(timeframe)
                elif feature_set == "context":
                    if timeframe not in {"1m", "5m"}:
                        logging.info("Skipping context feature set for %s; only 1m/5m context datasets exist.", timeframe)
                        continue
                    input_path, feature_cols = context_paths(timeframe)
                else:
                    logging.warning("Skipping unsupported feature set: %s", feature_set)
                    continue

                if not input_path.exists() or not feature_cols.exists():
                    logging.warning("Skipping missing dataset for %s %s %s: %s / %s", feature_set, timeframe, label, input_path, feature_cols)
                    continue

                name = f"{feature_set}_{timeframe}_{label}"
                default_output = args.models_dir / name
                output_dir = maybe_reuse_external_output(name, timeframe, label, feature_set, default_output, args)

                experiments.append(
                    Experiment(
                        name=name,
                        timeframe=timeframe,
                        feature_set=feature_set,
                        label=label,
                        target=f"target_{label}",
                        valid_col=f"label_valid_{label}",
                        input_path=input_path,
                        feature_columns=feature_cols,
                        output_dir=output_dir,
                        ohlc_path=ohlc_path(timeframe),
                        tp_return=float(label_cfg["tp"]),
                        sl_return=float(label_cfg["sl"]),
                        horizon_bars=int(label_cfg["horizon_bars"]),
                        min_train_rows=int(args.min_train_rows or mins["train"]),
                        min_valid_rows=int(args.min_valid_rows or mins["valid"]),
                        min_test_rows=int(args.min_test_rows or mins["test"]),
                    )
                )

    if args.max_experiments is not None:
        experiments = experiments[: args.max_experiments]
    return experiments


def append_if_present(cmd: List[str], flag: str, value: object | None) -> None:
    if value is None:
        return
    cmd.extend([flag, str(value)])


def train_command(exp: Experiment, args: argparse.Namespace) -> List[str]:
    cmd = [
        args.python,
        str(args.train_script),
        "--input",
        str(exp.input_path),
        "--feature-columns",
        str(exp.feature_columns),
        "--output-dir",
        str(exp.output_dir),
        "--target",
        exp.target,
        "--valid-col",
        exp.valid_col,
        "--tp-return",
        str(exp.tp_return),
        "--sl-return",
        str(exp.sl_return),
        "--roundtrip-fee",
        str(args.roundtrip_fee),
        "--slippage",
        str(args.slippage),
        "--threshold-min",
        str(args.threshold_min),
        "--threshold-max",
        str(args.threshold_max),
        "--threshold-step",
        str(args.threshold_step),
        "--min-train-rows",
        str(exp.min_train_rows),
        "--min-valid-rows",
        str(exp.min_valid_rows),
        "--min-test-rows",
        str(exp.min_test_rows),
        "--min-valid-trades",
        str(args.min_valid_trades),
        "--n-jobs",
        str(args.n_jobs),
    ]

    append_if_present(cmd, "--start", args.start)
    append_if_present(cmd, "--end", args.search_end)
    append_if_present(cmd, "--max-folds", args.max_folds)
    append_if_present(cmd, "--n-estimators", args.n_estimators)
    append_if_present(cmd, "--learning-rate", args.learning_rate)
    append_if_present(cmd, "--max-depth", args.max_depth)
    append_if_present(cmd, "--min-child-weight", args.min_child_weight)
    append_if_present(cmd, "--subsample", args.subsample)
    append_if_present(cmd, "--colsample-bytree", args.colsample_bytree)
    append_if_present(cmd, "--reg-lambda", args.reg_lambda)
    append_if_present(cmd, "--reg-alpha", args.reg_alpha)
    append_if_present(cmd, "--early-stopping-rounds", args.early_stopping_rounds)
    append_if_present(cmd, "--tree-method", args.tree_method)
    append_if_present(cmd, "--max-scale-pos-weight", args.max_scale_pos_weight)
    return cmd


def run_command(cmd: List[str], dry_run: bool) -> int:
    logging.info("Command: %s", " ".join(cmd))
    if dry_run:
        return 0
    completed = subprocess.run(cmd, check=False)
    return int(completed.returncode)


def is_complete(output_dir: Path) -> bool:
    return (output_dir / "walkforward_summary.csv").exists() and (output_dir / "all_fold_predictions.parquet").exists()


def run_training(exp: Experiment, args: argparse.Namespace) -> str:
    if is_complete(exp.output_dir) and not args.force:
        logging.info("Skipping completed experiment: %s", exp.name)
        return "completed_existing"
    if args.dry_run:
        run_command(train_command(exp, args), dry_run=True)
        return "dry_run"
    ensure_dir(exp.output_dir)
    code = run_command(train_command(exp, args), dry_run=False)
    if code != 0:
        logging.error("Experiment failed: %s returncode=%d", exp.name, code)
        return "failed"
    if not is_complete(exp.output_dir):
        logging.error("Experiment ended without expected summary/prediction files: %s", exp.name)
        return "missing_outputs"
    return "completed_new"


def aggregate_experiment(exp: Experiment, status: str, args: argparse.Namespace) -> Dict[str, object]:
    row: Dict[str, object] = {
        **asdict(exp),
        "input_path": str(exp.input_path),
        "feature_columns": str(exp.feature_columns),
        "output_dir": str(exp.output_dir),
        "ohlc_path": str(exp.ohlc_path),
        "status": status,
    }

    summary_path = exp.output_dir / "walkforward_summary.csv"
    preds_path = exp.output_dir / "all_fold_predictions.parquet"
    if not summary_path.exists() or not preds_path.exists():
        row.update({"passes_core_filter": False, "failure_reason": "missing_outputs"})
        return row

    summary = pd.read_csv(summary_path)
    preds = pd.read_parquet(preds_path)
    if "split" in preds.columns:
        preds = preds[preds["split"] == "test"].copy()

    trade_mask = preds["y_prob"].to_numpy(float) >= preds["threshold"].to_numpy(float)
    y_trade = preds.loc[trade_mask, "y_true"].astype(int).to_numpy()
    returns = np.where(
        y_trade == 1,
        exp.tp_return - args.roundtrip_fee - args.slippage,
        -exp.sl_return - args.roundtrip_fee - args.slippage,
    )

    n_trades = int(len(returns))
    win_rate = float((y_trade == 1).mean()) if n_trades else 0.0
    gross_expectancy = float(win_rate * exp.tp_return - (1.0 - win_rate) * exp.sl_return) if n_trades else 0.0
    net_expectancy = float(np.mean(returns)) if n_trades else 0.0
    folds_total = int(len(summary))
    folds_positive = int((pd.to_numeric(summary["test_expectancy"], errors="coerce") > 0).sum())
    positive_fold_rate = folds_positive / max(folds_total, 1)
    threshold_median = float(pd.to_numeric(summary["threshold"], errors="coerce").median())

    row.update(
        {
            "n_trades": n_trades,
            "win_rate": win_rate,
            "gross_expectancy": gross_expectancy,
            "net_expectancy": net_expectancy,
            "profit_factor": profit_factor(returns),
            "max_drawdown": max_drawdown(returns),
            "sharpe_like": sharpe_like(returns),
            "median_trade_return": float(np.median(returns)) if n_trades else 0.0,
            "auc_mean": float(pd.to_numeric(summary["test_auc"], errors="coerce").mean()),
            "auc_std": float(pd.to_numeric(summary["test_auc"], errors="coerce").std()),
            "best_threshold": threshold_median,
            "threshold_mean": float(pd.to_numeric(summary["threshold"], errors="coerce").mean()),
            "folds_positive": folds_positive,
            "folds_total": folds_total,
            "positive_fold_rate": positive_fold_rate,
            "stability_score": float(positive_fold_rate * np.log1p(n_trades)),
            "total_net_pnl": float(returns.sum()) if n_trades else 0.0,
            "breakeven_win_rate": (exp.sl_return + args.roundtrip_fee + args.slippage)
            / ((exp.tp_return - args.roundtrip_fee - args.slippage) + (exp.sl_return + args.roundtrip_fee + args.slippage))
            if exp.tp_return > args.roundtrip_fee + args.slippage
            else float("inf"),
        }
    )

    reasons: List[str] = []
    if net_expectancy <= args.min_net_expectancy:
        reasons.append("net_expectancy")
    if row["profit_factor"] <= args.min_profit_factor:
        reasons.append("profit_factor")
    if n_trades < args.min_trades:
        reasons.append("n_trades")
    if positive_fold_rate < args.min_positive_fold_rate:
        reasons.append("positive_fold_rate")
    if threshold_median >= args.max_threshold_median:
        reasons.append("threshold_median")
    if args.max_abs_drawdown is not None and abs(row["max_drawdown"]) > args.max_abs_drawdown:
        reasons.append("max_drawdown")

    row["passes_core_filter"] = len(reasons) == 0
    row["failure_reason"] = ",".join(reasons)
    return row


def sort_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    for col in ["passes_core_filter", "net_expectancy", "profit_factor", "stability_score", "n_trades"]:
        if col not in df.columns:
            df[col] = np.nan
    return df.sort_values(
        ["passes_core_filter", "net_expectancy", "profit_factor", "stability_score", "n_trades"],
        ascending=[False, False, False, False, False],
    )


def backtest_command(exp: Experiment, args: argparse.Namespace, summary_output: Path, trades_output: Path) -> List[str]:
    return [
        args.python,
        str(args.backtest_script),
        "--model-dir",
        str(exp.output_dir),
        "--ohlc",
        str(exp.ohlc_path),
        "--split",
        "test",
        "--timeframe",
        exp.timeframe,
        "--scenario",
        "conservative",
        "--fee-roundtrip",
        str(args.roundtrip_fee),
        "--slippage",
        str(args.slippage),
        "--spread-proxy",
        str(args.spread_proxy),
        "--entry-delay",
        str(args.entry_delay),
        "--exit-delay",
        str(args.exit_delay),
        "--max-holding-time",
        str(exp.horizon_bars),
        "--tp",
        str(exp.tp_return),
        "--sl",
        str(exp.sl_return),
        "--summary-output",
        str(summary_output),
        "--trades-output",
        str(trades_output),
    ]


def run_candidate_backtests(results: pd.DataFrame, experiments: List[Experiment], args: argparse.Namespace) -> pd.DataFrame:
    if args.no_backtest or results.empty:
        return pd.DataFrame()

    candidates = results[results["passes_core_filter"].map(bool)].head(args.max_backtests).copy()
    if candidates.empty:
        logging.info("No candidates passed core filters; skipping execution-aware backtests.")
        return pd.DataFrame()

    by_name = {e.name: e for e in experiments}
    rows = []
    ensure_dir(args.backtest_dir)

    for _, candidate in candidates.iterrows():
        exp = by_name.get(str(candidate["name"]))
        if exp is None:
            continue
        summary_output = args.backtest_dir / f"{exp.name}_summary.csv"
        trades_output = args.backtest_dir / f"{exp.name}_trades.parquet"
        if summary_output.exists() and trades_output.exists() and not args.force:
            logging.info("Skipping completed backtest: %s", exp.name)
        else:
            code = run_command(backtest_command(exp, args, summary_output, trades_output), args.dry_run)
            if code != 0:
                rows.append({"name": exp.name, "backtest_status": "failed", "returncode": code})
                continue
        if summary_output.exists():
            summary = pd.read_csv(summary_output)
            overall = summary[(summary["scenario"] == "conservative") & (summary["scope"] == "overall")]
            if not overall.empty:
                r = overall.iloc[0].to_dict()
                rows.append(
                    {
                        "name": exp.name,
                        "backtest_status": "completed",
                        "execution_trades": int(r.get("total_trades", 0)),
                        "execution_win_rate": float(r.get("win_rate", 0.0)),
                        "execution_net_expectancy": float(r.get("net_expectancy", 0.0)),
                        "execution_profit_factor": float(r.get("profit_factor", 0.0)),
                        "execution_max_drawdown": float(r.get("max_drawdown", 0.0)),
                        "passes_execution_conservative": bool(
                            float(r.get("net_expectancy", 0.0)) > 0
                            and float(r.get("profit_factor", 0.0)) > args.min_profit_factor
                            and int(r.get("total_trades", 0)) >= args.min_trades
                        ),
                    }
                )
    return pd.DataFrame(rows)


def write_run_config(args: argparse.Namespace, experiments: Iterable[Experiment]) -> None:
    payload = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "experiments": [
            {k: str(v) if isinstance(v, Path) else v for k, v in asdict(exp).items()}
            for exp in experiments
        ],
        "selection_warning": (
            "This orchestrator ranks research candidates. Reserve a final untouched holdout "
            "with --search-end and validate only the selected candidate after the search."
        ),
    }
    ensure_dir(args.report_dir)
    (args.report_dir / "edge_search_run_config.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a controlled ADAUSDC edge-search matrix.")

    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--train-script", type=Path, default=Path("04_train_xgboost_walkforward.py"))
    parser.add_argument("--backtest-script", type=Path, default=Path("13_execution_aware_backtest.py"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models/edge_search"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--results-output", type=Path, default=Path("reports/edge_search_results.csv"))
    parser.add_argument("--candidates-output", type=Path, default=Path("reports/edge_search_candidates.csv"))
    parser.add_argument("--backtest-dir", type=Path, default=Path("reports/edge_search_backtests"))

    parser.add_argument("--timeframes", type=str, default="5m,15m")
    parser.add_argument("--feature-sets", type=str, default="pure,context")
    parser.add_argument("--labels", type=str, default="", help="Optional comma-separated label subset.")
    parser.add_argument("--include-1m", action="store_true", help="Include 1m experiments. Disabled by default to avoid repeating known baseline.")

    parser.add_argument("--start", type=str, default=None)
    parser.add_argument(
        "--search-end",
        type=str,
        default=None,
        help="Optional UTC cutoff for search folds, e.g. 2026-02-01, to preserve later data as untouched holdout.",
    )
    parser.add_argument("--max-experiments", type=int, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--reuse-existing", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--threshold-min", type=float, default=0.50)
    parser.add_argument("--threshold-max", type=float, default=0.90)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    parser.add_argument("--min-valid-trades", type=int, default=50)

    parser.add_argument("--min-train-rows", type=int, default=None, help="Override timeframe-specific default.")
    parser.add_argument("--min-valid-rows", type=int, default=None, help="Override timeframe-specific default.")
    parser.add_argument("--min-test-rows", type=int, default=None, help="Override timeframe-specific default.")

    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-child-weight", type=float, default=None)
    parser.add_argument("--subsample", type=float, default=None)
    parser.add_argument("--colsample-bytree", type=float, default=None)
    parser.add_argument("--reg-lambda", type=float, default=None)
    parser.add_argument("--reg-alpha", type=float, default=None)
    parser.add_argument("--early-stopping-rounds", type=int, default=None)
    parser.add_argument("--tree-method", type=str, default=None)
    parser.add_argument("--max-scale-pos-weight", type=float, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)

    parser.add_argument("--min-net-expectancy", type=float, default=0.0)
    parser.add_argument("--min-profit-factor", type=float, default=1.10)
    parser.add_argument("--min-trades", type=int, default=100)
    parser.add_argument("--min-positive-fold-rate", type=float, default=0.40)
    parser.add_argument("--max-threshold-median", type=float, default=0.85)
    parser.add_argument("--max-abs-drawdown", type=float, default=None)

    parser.add_argument("--no-backtest", action="store_true")
    parser.add_argument("--max-backtests", type=int, default=5)
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delay", type=int, default=1)
    parser.add_argument("--exit-delay", type=int, default=0)

    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.models_dir)
    ensure_dir(args.report_dir)

    experiments = build_experiments(args)
    write_run_config(args, experiments)

    if not experiments:
        raise SystemExit("No experiments to run. Check --timeframes, --feature-sets, and generated datasets.")

    logging.info("Prepared %d experiments.", len(experiments))
    rows: List[Dict[str, object]] = []

    for idx, exp in enumerate(experiments, start=1):
        logging.info("Experiment %d/%d: %s", idx, len(experiments), exp.name)
        status = run_training(exp, args)
        rows.append(aggregate_experiment(exp, status, args))

    results = sort_results(pd.DataFrame(rows))
    results.to_csv(args.results_output, index=False)
    candidates = results[results["passes_core_filter"].map(bool)].copy() if not results.empty else pd.DataFrame()
    candidates.to_csv(args.candidates_output, index=False)

    backtests = run_candidate_backtests(results, experiments, args)
    if not backtests.empty:
        backtests.to_csv(args.report_dir / "edge_search_execution_backtests.csv", index=False)
        results = results.merge(backtests, on="name", how="left")
        results.to_csv(args.results_output, index=False)

    logging.info("Saved results to %s", args.results_output)
    logging.info("Saved candidates to %s", args.candidates_output)

    display_cols = [
        "name",
        "status",
        "passes_core_filter",
        "failure_reason",
        "n_trades",
        "win_rate",
        "net_expectancy",
        "profit_factor",
        "folds_positive",
        "folds_total",
        "best_threshold",
        "auc_mean",
    ]
    display_cols = [c for c in display_cols if c in results.columns]
    logging.info("\n%s", results.head(20)[display_cols].to_string(index=False))

    if candidates.empty:
        logging.info("No candidate passed the core filters. That is a valid result, not a failure.")
    else:
        logging.info("%d candidates passed core filters; inspect %s.", len(candidates), args.candidates_output)


if __name__ == "__main__":
    main()
