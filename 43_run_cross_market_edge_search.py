#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
43_run_cross_market_edge_search.py

Controlled orchestrator for cross_market_intraday_edge_research.

It reuses 04_train_xgboost_walkforward.py for the actual XGBoost walk-forward
modeling, then applies stability and cost-sensitivity filters across the
resulting fold summaries.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cross_market_intraday_utils import ensure_dir, label_path, profit_factor, setup_logging

BASELINE_EXACT_COLUMNS = {
    "true_range",
    "atr_14",
    "atr_pct",
    "dollar_volume",
    "dollar_volume_zscore_20",
    "taker_buy_ratio",
    "taker_buy_ratio_zscore_20",
    "spread_proxy",
    "hour_utc",
    "day_of_week",
    "is_weekend",
    "sin_hour",
    "cos_hour",
    "sin_dayofweek",
    "cos_dayofweek",
}
BASELINE_PREFIXES = (
    "log_return_",
    "cumulative_return_",
    "rolling_vol_",
    "volatility_zscore_",
    "volume_zscore_",
)
CONTEXT_PREFIXES = (
    "btc_",
    "eth_",
    "market_",
    "rel_return_vs_btc_",
    "rel_return_vs_eth_",
    "rolling_corr_with_btc_",
    "rolling_corr_with_eth_",
    "rolling_beta_to_btc_",
    "rolling_beta_to_eth_",
)
FEATURE_SET_FILES = {
    "baseline_ohlcv": Path("data/feature_sets/feature_columns_baseline.txt"),
    "intraday_parlike": Path("data/feature_sets/feature_columns_intraday_parlike.txt"),
    "cross_market": Path("data/feature_sets/feature_columns_cross_market.txt"),
    "cross_market_regime": Path("data/feature_sets/feature_columns_cross_market_regime.txt"),
}


@dataclass(frozen=True)
class Experiment:
    block: str
    symbol: str
    timeframe: str
    feature_set: str
    target: str
    tp: float
    sl: float
    regime_filter: str = ""

    @property
    def name(self) -> str:
        filt = self.regime_filter.replace(" == ", "eq").replace(" ", "").replace("&", "_") or "nofilter"
        return f"{self.block}_{self.symbol.lower()}_{self.timeframe}_{self.feature_set}_{self.target.replace('target_', '')}_{filt}"


def default_experiments() -> list[Experiment]:
    rows: list[Experiment] = []
    diagnostic_symbols = ["XRPUSDC", "ADAUSDC", "SOLUSDC", "DOGEUSDC"]
    primary_tfs = ["15m", "31m", "43m", "61m"]
    target_short = ("target_tp050_sl025_h20", 0.0050, 0.0025)
    target_large = ("target_tp080_sl040_h8", 0.0080, 0.0040)
    for symbol in diagnostic_symbols:
        for tf in primary_tfs:
            target, tp, sl = target_large if tf in {"31m", "61m"} else target_short
            rows.append(Experiment("A_baseline_ohlcv", symbol, tf, "baseline_ohlcv", target, tp, sl))
            rows.append(Experiment("B_intraday_parlike", symbol, tf, "intraday_parlike", target, tp, sl))
            rows.append(Experiment("C_cross_market", symbol, tf, "cross_market", target, tp, sl))
    for filt in ["btc_stable_flag == 1", "market_risk_on_flag == 1", "market_risk_off_flag == 0", "reversal_risk_flag == 0"]:
        for symbol in ["XRPUSDC", "ADAUSDC"]:
            for tf in primary_tfs:
                target, tp, sl = target_large if tf in {"31m", "61m"} else target_short
                rows.append(Experiment("D_regime_filters", symbol, tf, "cross_market_regime", target, tp, sl, filt))
    return rows


def timeframe_region_experiments() -> list[Experiment]:
    rows: list[Experiment] = []
    target_short = ("target_tp050_sl025_h20", 0.0050, 0.0025)
    target_large = ("target_tp080_sl040_h8", 0.0080, 0.0040)
    for symbol in ["XRPUSDC", "ADAUSDC"]:
        primary_tfs = ["15m", "17m", "30m", "31m", "43m", "53m", "60m", "61m", "67m"]
        for tf in primary_tfs:
            target, tp, sl = target_large if tf in {"31m", "61m"} else target_short
            rows.append(Experiment("E_timeframe_regions", symbol, tf, "cross_market", target, tp, sl))
    return rows


def read_columns(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]


def write_columns(path: Path, cols: list[str]) -> None:
    ensure_dir(path.parent)
    path.write_text("\n".join(cols) + "\n", encoding="utf-8")


def is_context_column(col: str) -> bool:
    return col.startswith(CONTEXT_PREFIXES)


def is_baseline_column(col: str) -> bool:
    return col in BASELINE_EXACT_COLUMNS or col.startswith(BASELINE_PREFIXES)


def computed_feature_columns_for_set(feature_set: str, all_cols: list[str]) -> list[str]:
    if feature_set == "baseline_ohlcv":
        cols = [c for c in all_cols if is_baseline_column(c) and not is_context_column(c)]
    elif feature_set == "intraday_parlike":
        cols = [c for c in all_cols if not is_context_column(c)]
    elif feature_set in {"cross_market", "cross_market_regime"}:
        cols = list(all_cols)
    else:
        raise ValueError(f"Unknown feature set: {feature_set}")
    return cols


def feature_columns_for_experiment(exp: Experiment, all_cols: list[str]) -> list[str]:
    configured_path = FEATURE_SET_FILES.get(exp.feature_set)
    if configured_path and configured_path.exists():
        configured = read_columns(configured_path)
        cols = [c for c in configured if c in all_cols]
    else:
        cols = computed_feature_columns_for_set(exp.feature_set, all_cols)
    if not cols:
        raise ValueError(f"No feature columns selected for {exp.name}")
    return cols


def write_clean_feature_sets(labels_dir: Path, output_dir: Path = Path("data/feature_sets")) -> dict[str, int]:
    ensure_dir(output_dir)
    source_files = sorted(labels_dir.glob("*_model_columns.txt"))
    if not source_files:
        raise FileNotFoundError(f"No model column files found in {labels_dir}")
    all_union: set[str] = set()
    for path in source_files:
        all_union.update(read_columns(path))
    all_cols = sorted(all_union)
    counts = {}
    for feature_set, path in FEATURE_SET_FILES.items():
        cols = computed_feature_columns_for_set(feature_set, all_cols)
        write_columns(path, cols)
        counts[feature_set] = len(cols)
    return counts


def experiment_matrix_row(exp: Experiment, labels_dir: Path) -> dict:
    row = asdict(exp) | {"name": exp.name}
    cols = labels_dir / f"{exp.symbol.lower()}_{exp.timeframe}_model_columns.txt"
    try:
        all_cols = read_columns(cols)
        selected = feature_columns_for_experiment(exp, all_cols)
        row["source_feature_count"] = len(all_cols)
        row["selected_feature_count"] = len(selected)
    except Exception as exc:
        row["source_feature_count"] = np.nan
        row["selected_feature_count"] = np.nan
        row["feature_selection_error"] = str(exc)
    return row


def dataset_for_experiment(exp: Experiment, labels_dir: Path, temp_dir: Path) -> tuple[Path, Path]:
    src = label_path(labels_dir, exp.symbol, exp.timeframe)
    cols = labels_dir / f"{exp.symbol.lower()}_{exp.timeframe}_model_columns.txt"
    if not src.exists() or not cols.exists():
        raise FileNotFoundError(f"Missing labeled dataset or model columns for {exp.symbol} {exp.timeframe}")
    selected_cols = feature_columns_for_experiment(exp, read_columns(cols))
    selected_cols_path = temp_dir / f"{exp.name}_feature_columns.txt"
    write_columns(selected_cols_path, selected_cols)
    if not exp.regime_filter:
        return src, selected_cols_path
    df = pd.read_parquet(src)
    filtered = df.query(exp.regime_filter).copy()
    out = temp_dir / f"{exp.name}.parquet"
    filtered.to_parquet(out, index=False)
    return out, selected_cols_path


def train_command(exp: Experiment, input_path: Path, feature_columns: Path, output_dir: Path, args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "04_train_xgboost_walkforward.py",
        "--input",
        str(input_path),
        "--feature-columns",
        str(feature_columns),
        "--output-dir",
        str(output_dir / exp.name),
        "--target",
        exp.target,
        "--valid-col",
        exp.target.replace("target_", "label_valid_"),
        "--tp-return",
        str(exp.tp),
        "--sl-return",
        str(exp.sl),
        "--roundtrip-fee",
        str(args.roundtrip_fee),
        "--slippage",
        str(args.slippage),
        "--train-days",
        str(args.train_days),
        "--valid-days",
        str(args.valid_days),
        "--test-days",
        str(args.test_days),
        "--step-days",
        str(args.step_days),
        "--max-folds",
        str(args.max_folds),
        "--min-train-rows",
        str(args.min_train_rows),
        "--min-valid-rows",
        str(args.min_valid_rows),
        "--min-test-rows",
        str(args.min_test_rows),
        "--n-estimators",
        str(args.n_estimators),
        "--threshold-min",
        str(args.threshold_min),
        "--threshold-max",
        str(args.threshold_max),
        "--threshold-step",
        str(args.threshold_step),
        "--min-valid-trades",
        str(args.min_valid_trades),
        "--n-jobs",
        str(args.n_jobs),
    ]


def aggregate_experiment(exp: Experiment, model_dir: Path, args: argparse.Namespace) -> dict:
    summary_path = model_dir / exp.name / "walkforward_summary.csv"
    if not summary_path.exists():
        return {**asdict(exp), "name": exp.name, "status": "missing_summary"}
    summary = pd.read_csv(summary_path)
    if summary.empty:
        return {**asdict(exp), "name": exp.name, "status": "empty_summary"}
    test_trades = pd.to_numeric(summary["test_trades"], errors="coerce").fillna(0)
    test_net = pd.to_numeric(summary["test_total_net_pnl"], errors="coerce").fillna(0)
    thresholds = pd.to_numeric(summary["threshold"], errors="coerce")
    total_trades = int(test_trades.sum())
    positive_folds = int((test_net > 0).sum())
    total_folds = int(len(summary))
    returns = []
    win_net = exp.tp - args.roundtrip_fee - args.slippage
    loss_net = -exp.sl - args.roundtrip_fee - args.slippage
    for _, row in summary.iterrows():
        n = int(row.get("test_trades", 0) or 0)
        wr = float(row.get("test_win_rate", 0) or 0)
        wins = int(round(n * wr))
        returns.extend([win_net] * wins)
        returns.extend([loss_net] * max(n - wins, 0))

    def net_at_slippage(mult: float) -> float:
        w = exp.tp - args.roundtrip_fee - args.slippage * mult
        l = -exp.sl - args.roundtrip_fee - args.slippage * mult
        total = 0.0
        for _, row in summary.iterrows():
            n = int(row.get("test_trades", 0) or 0)
            wr = float(row.get("test_win_rate", 0) or 0)
            wins = int(round(n * wr))
            total += wins * w + max(n - wins, 0) * l
        return float(total)

    pf = profit_factor(returns)
    stable = (
        total_trades >= args.min_total_trades
        and positive_folds >= max(2, int(np.ceil(total_folds * 0.45)))
        and float(test_net.median()) > 0
        and pf > args.min_profit_factor
        and net_at_slippage(2.0) > args.min_slippage2_net
        and float(thresholds.std(ddof=0) if len(thresholds.dropna()) else 999) <= args.max_threshold_std
    )
    return {
        **asdict(exp),
        "name": exp.name,
        "status": "ok",
        "folds": total_folds,
        "total_trades": total_trades,
        "positive_folds": positive_folds,
        "positive_fold_ratio": positive_folds / max(total_folds, 1),
        "net_profit": float(test_net.sum()),
        "median_net_profit_fold": float(test_net.median()),
        "mean_net_profit_fold": float(test_net.mean()),
        "worst_fold": float(test_net.min()),
        "profit_factor": pf,
        "threshold_mean": float(thresholds.mean()),
        "threshold_std": float(thresholds.std(ddof=0)),
        "trade_count_cv": float(test_trades.std(ddof=0) / max(test_trades.mean(), 1)),
        "net_profit_slippage_2x": net_at_slippage(2.0),
        "net_profit_slippage_3x": net_at_slippage(3.0),
        "passes_candidate_filter": stable,
    }


def write_investigation_report(results: pd.DataFrame, out_path: Path) -> None:
    ensure_dir(out_path.parent)
    ok = results[results.get("status", "") == "ok"].copy()
    candidates = ok[ok.get("passes_candidate_filter", False) == True].copy()
    top = ok.sort_values(["passes_candidate_filter", "profit_factor", "net_profit", "total_trades"], ascending=[False, False, False, False]).head(20)
    rejected = ok[ok.get("passes_candidate_filter", False) != True].head(30)

    def table(df: pd.DataFrame, cols: list[str]) -> str:
        if df.empty:
            return "_Nenhum registro._"
        view = df[[c for c in cols if c in df.columns]].copy()
        for col in view.columns:
            if pd.api.types.is_float_dtype(view[col]):
                view[col] = view[col].map(lambda x: "" if pd.isna(x) else f"{x:.6g}")
            else:
                view[col] = view[col].fillna("").astype(str)
        headers = list(view.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in view.itertuples(index=False, name=None):
            escaped = [str(cell).replace("|", "\\|") for cell in row]
            lines.append("| " + " | ".join(escaped) + " |")
        return "\n".join(lines)

    text = f"""# Invisible Edge Investigation

Este relatorio e gerado por `43_run_cross_market_edge_search.py`. Ele deve ser
interpretado como triagem quantitativa, nao como aprovacao para operar.

## Melhores candidatos

{table(top, ["block", "symbol", "timeframe", "feature_set", "target", "regime_filter", "total_trades", "positive_folds", "folds", "net_profit", "profit_factor", "net_profit_slippage_2x", "passes_candidate_filter"])}

## Rejeicoes principais

{table(rejected, ["block", "symbol", "timeframe", "feature_set", "target", "regime_filter", "total_trades", "positive_folds", "folds", "net_profit", "profit_factor", "threshold_std"])}

## Respostas objetivas

1. Momentum versus reversao: comparar blocos B/C com `momentum_regime`, `reversal_risk_flag` e importance nos arquivos de interpretabilidade.
2. BTC estavel: verificar candidatos com filtro `btc_stable_flag == 1`.
3. BTC em alta: verificar `market_risk_on_flag == 1` e contexto BTC positivo.
4. BTC jump: rejeitar candidatos onde `btc_adverse_jump_flag` domine ou o filtro de estabilidade seja necessario demais.
5. XRP versus ADA: comparar `symbol == XRPUSDC` contra `ADAUSDC` por bloco e timeframe.
6. Timeframes nao convencionais: exigir vizinhos estaveis, nao um unico pico isolado.
7. Regiao 43m-67m: comparar 43m, 53m, 60m, 61m e 67m em conjunto.
8. Aceleracao/curvatura: comparar bloco B contra A.
9. Cross-market: comparar bloco C contra B com mesmo simbolo/timeframe/target.
10. Numero de trades: candidatos precisam passar `total_trades` minimo.
11. Custos: `net_profit` ja inclui fee e slippage configurados.
12. Slippage 2x: usar `net_profit_slippage_2x`.
13. Overfitting: suspeitar de threshold instavel, poucos folds positivos e lucro concentrado.
14. Forward test: somente candidatos com `passes_candidate_filter == True` e racional economico interpretavel.
15. Hipoteses refutadas: linhas rejeitadas por trades baixos, PF baixo, slippage fragil ou fold unico positivo.

## Criterio aplicado

O filtro exige lucro liquido positivo apos custos, profit factor minimo, trades
agregados suficientes, multiplos folds positivos, mediana de fold positiva,
threshold relativamente estavel e resistencia basica a slippage 2x.
"""
    out_path.write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled cross-market intraday edge search.")
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels_intraday"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/models/cross_market_intraday_edge_research"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports/cross_market_intraday_edge_research"))
    parser.add_argument("--dry-run", action="store_true", help="Only write experiment matrix; do not train.")
    parser.add_argument("--include-timeframe-region-scan", action="store_true", help="Also run the broader E timeframe-neighborhood scan.")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--valid-days", type=int, default=30)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--step-days", type=int, default=30)
    parser.add_argument("--max-folds", type=int, default=8)
    parser.add_argument("--min-train-rows", type=int, default=1500)
    parser.add_argument("--min-valid-rows", type=int, default=150)
    parser.add_argument("--min-test-rows", type=int, default=150)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--threshold-min", type=float, default=0.45)
    parser.add_argument("--threshold-max", type=float, default=0.90)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    parser.add_argument("--min-valid-trades", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--min-total-trades", type=int, default=60)
    parser.add_argument("--min-profit-factor", type=float, default=1.10)
    parser.add_argument("--min-slippage2-net", type=float, default=-0.02)
    parser.add_argument("--max-threshold-std", type=float, default=0.18)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    feature_set_counts = write_clean_feature_sets(args.labels_dir)
    temp_dir = args.output_dir / "_filtered_inputs"
    ensure_dir(temp_dir)
    experiments = default_experiments()
    if args.include_timeframe_region_scan:
        experiments.extend(timeframe_region_experiments())
    if args.limit:
        experiments = experiments[: args.limit]
    matrix = pd.DataFrame([experiment_matrix_row(e, args.labels_dir) for e in experiments])
    matrix.to_csv(args.reports_dir / "experiment_matrix.csv", index=False)
    run_config = vars(args).copy()
    run_config["feature_set_files"] = {k: str(v) for k, v in FEATURE_SET_FILES.items()}
    run_config["feature_set_counts"] = feature_set_counts
    (args.reports_dir / "run_config.json").write_text(json.dumps(run_config, default=str, indent=2), encoding="utf-8")

    if args.dry_run:
        logging.info("Dry run wrote %d planned experiments.", len(experiments))
        return

    rows = []
    for exp in experiments:
        try:
            input_path, cols_path = dataset_for_experiment(exp, args.labels_dir, temp_dir)
        except Exception as exc:
            logging.warning("Skipping %s: %s", exp.name, exc)
            rows.append({**asdict(exp), "name": exp.name, "status": "missing_input", "error": str(exc)})
            continue
        out_dir = args.output_dir / exp.name
        if not (out_dir / "walkforward_summary.csv").exists():
            cmd = train_command(exp, input_path, cols_path, args.output_dir, args)
            logging.info("Running %s", exp.name)
            proc = subprocess.run(cmd, text=True)
            if proc.returncode != 0:
                rows.append({**asdict(exp), "name": exp.name, "status": "train_failed", "returncode": proc.returncode})
                continue
        rows.append(aggregate_experiment(exp, args.output_dir, args))

    results = pd.DataFrame(rows)
    results.to_csv(args.reports_dir / "cross_market_edge_search_results.csv", index=False)
    write_investigation_report(results, Path("reports/INVISIBLE_EDGE_INVESTIGATION.md"))
    logging.info("Saved results to %s", args.reports_dir / "cross_market_edge_search_results.csv")


if __name__ == "__main__":
    main()
