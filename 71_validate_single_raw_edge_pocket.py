#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 71: minimal temporal validation of one raw edge pocket.

Frozen hypothesis:
- XRPUSDC
- 5m feature frame
- atr_pct high bucket q5 from stage 70
- long-only spot
- enter on signal candle close
- exit on close after 240 minutes
- one open position at a time

This stage does not search for new thresholds, exits, models or candidates.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(".")
REPORT_DIR = ROOT / "data/single_pocket_validation/reports"
REPORT_PATH = ROOT / "SINGLE_POCKET_TEMPORAL_VALIDATION_REPORT.md"

SYMBOL = "XRPUSDC"
TIMEFRAME = "5m"
FEATURE = "atr_pct"
BUCKET = "q5"
HORIZON_MINUTES = 240

COSTS = {
    "gross_no_cost": 0.0,
    "low_cost": 0.0004,
    "realistic_cost": 0.0024,
}

BLOCKS = ["discovery_reference", "validation_1", "validation_2", "final_holdout"]
MIN_TOTAL_TRADES = 100
MIN_VALIDATION_TRADES = 20
RANDOM_RUNS = 300
RANDOM_SEED = 71


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def timeframe_minutes(timeframe: str) -> int:
    if timeframe.lower().endswith("m"):
        return int(timeframe[:-1])
    if timeframe.lower().endswith("h"):
        return int(timeframe[:-1]) * 60
    raise ValueError(f"Unsupported timeframe: {timeframe}")


def to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.as_unit("ns")


def load_stage70_bucket() -> dict:
    path = ROOT / "data/raw_edge_diagnostics/reports/raw_edge_by_feature_bucket.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing stage 70 bucket file: {path}")
    df = pd.read_csv(path)
    row = df[
        (df["symbol"] == SYMBOL)
        & (df["timeframe"] == TIMEFRAME)
        & (df["feature"] == FEATURE)
        & (df["bucket"] == BUCKET)
        & (df["requested_horizon_minutes"] == HORIZON_MINUTES)
    ]
    if row.empty:
        raise SystemExit("Frozen bucket not found in stage 70 output.")
    selected = row.sort_values(["low_cost_mean", "events"], ascending=[False, False]).iloc[0].to_dict()
    return selected


def load_low_bucket() -> dict:
    path = ROOT / "data/raw_edge_diagnostics/reports/raw_edge_by_feature_bucket.csv"
    df = pd.read_csv(path)
    row = df[
        (df["symbol"] == SYMBOL)
        & (df["timeframe"] == TIMEFRAME)
        & (df["feature"] == FEATURE)
        & (df["bucket"] == "q1")
        & (df["requested_horizon_minutes"] == HORIZON_MINUTES)
    ]
    if row.empty:
        raise SystemExit("Low atr_pct bucket q1 not found in stage 70 output.")
    return row.iloc[0].to_dict()


def load_features() -> pd.DataFrame:
    path = ROOT / f"data/features_cross_market/{SYMBOL.lower()}_{TIMEFRAME}_cross_market_features.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df["open_time"] = to_utc(df["open_time"])
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)
    df["row_index"] = np.arange(len(df), dtype=int)
    return df.replace([np.inf, -np.inf], np.nan)


def add_blocks(df: pd.DataFrame, exit_bars: int) -> pd.DataFrame:
    out = df.copy()
    out["temporal_block"] = pd.NA
    eligible_n = max(0, len(out) - exit_bars)
    edges = np.linspace(0, eligible_n, len(BLOCKS) + 1).round().astype(int)
    for idx, label in enumerate(BLOCKS):
        start = edges[idx]
        end = edges[idx + 1]
        out.loc[start:end - 1, "temporal_block"] = label
    out["temporal_block"] = out["temporal_block"].astype("object")
    return out


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min()) if len(equity) else 0.0


def max_loss_streak(values: np.ndarray) -> int:
    streak = 0
    best = 0
    for value in values:
        if value < 0:
            streak += 1
            best = max(best, streak)
        else:
            streak = 0
    return best


def profit_factor(values: np.ndarray) -> float:
    gains = values[values > 0].sum()
    losses = values[values < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else np.nan
    return float(gains / abs(losses))


def top_profit_share(values: np.ndarray, n: int = 5) -> float:
    positives = values[values > 0]
    total = positives.sum()
    if total <= 0:
        return np.nan
    return float(np.sort(positives)[::-1][:n].sum() / total)


def summarize_returns(df: pd.DataFrame, return_col: str, meta: dict) -> dict:
    values = pd.to_numeric(df[return_col], errors="coerce").dropna().to_numpy(float) if len(df) else np.array([], dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    return {
        **meta,
        "trades": int(len(values)),
        "expectancy_mean": float(values.mean()) if len(values) else np.nan,
        "expectancy_median": float(np.median(values)) if len(values) else np.nan,
        "win_rate": float((values > 0).mean()) if len(values) else np.nan,
        "profit_factor": profit_factor(values),
        "cumulative_return": float(values.sum()) if len(values) else 0.0,
        "max_drawdown": max_drawdown(values),
        "max_loss_streak": max_loss_streak(values),
        "avg_gain": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "payoff_ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan,
        "top5_profit_share": top_profit_share(values, 5),
    }


def build_trades_from_indices(
    df: pd.DataFrame,
    indices: Iterable[int],
    exit_bars: int,
    strategy_name: str,
    bucket_name: str,
    threshold_min: float | None,
    threshold_max: float | None,
) -> pd.DataFrame:
    rows = []
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(float)
    atr = pd.to_numeric(df[FEATURE], errors="coerce").to_numpy(float)
    ts = df["open_time"].to_numpy()
    blocks = df["temporal_block"].to_numpy()
    n = len(df)
    last_exit_i = -1
    for raw_i in sorted(int(i) for i in indices):
        if raw_i <= last_exit_i:
            continue
        exit_i = raw_i + exit_bars
        if exit_i >= n:
            continue
        if pd.isna(blocks[raw_i]):
            continue
        entry_price = close[raw_i]
        exit_price = close[exit_i]
        if not np.isfinite(entry_price) or not np.isfinite(exit_price) or entry_price <= 0:
            continue
        gross = exit_price / entry_price - 1.0
        row = {
            "strategy_name": strategy_name,
            "symbol": SYMBOL,
            "timeframe": TIMEFRAME,
            "entry_index": raw_i,
            "exit_index": exit_i,
            "entry_time": pd.Timestamp(ts[raw_i]),
            "exit_time": pd.Timestamp(ts[exit_i]),
            "entry_price": entry_price,
            "exit_price": exit_price,
            "gross_return": gross,
            FEATURE: atr[raw_i],
            "bucket": bucket_name,
            "threshold_min": threshold_min,
            "threshold_max": threshold_max,
            "temporal_block": blocks[raw_i],
            "holding_minutes": exit_bars * timeframe_minutes(TIMEFRAME),
        }
        for name, cost in COSTS.items():
            row[f"return_{name}"] = gross - cost
        rows.append(row)
        last_exit_i = exit_i
    return pd.DataFrame(rows)


def condition_indices(df: pd.DataFrame, threshold_min: float, threshold_max: float) -> np.ndarray:
    values = pd.to_numeric(df[FEATURE], errors="coerce")
    mask = values.ge(threshold_min) & values.le(threshold_max)
    mask &= df["temporal_block"].notna()
    return df.loc[mask, "row_index"].to_numpy(int)


def random_nonoverlap_indices(candidates: np.ndarray, target_count: int, exit_bars: int, rng: np.random.Generator) -> np.ndarray:
    if target_count <= 0 or len(candidates) == 0:
        return np.array([], dtype=int)
    shuffled = rng.permutation(np.asarray(candidates, dtype=int))
    chosen: list[int] = []
    max_idx = int(np.max(shuffled)) + exit_bars + 2
    blocked = np.zeros(max_idx + 1, dtype=bool)
    for idx in shuffled:
        idx = int(idx)
        if idx >= len(blocked) or blocked[idx]:
            continue
        chosen.append(idx)
        # Block entries whose holding window would overlap this position.
        start = max(0, idx - exit_bars)
        end = min(len(blocked), idx + exit_bars + 1)
        blocked[start:end] = True
        if len(chosen) >= target_count:
            break
    return np.array(sorted(chosen), dtype=int)


def random_baseline_runs(df: pd.DataFrame, target_trades: pd.DataFrame, exit_bars: int, runs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = df[df["temporal_block"].notna()].copy()
    eligible = eligible[eligible["row_index"] + exit_bars < len(df)]
    all_candidates = eligible["row_index"].to_numpy(int)
    block_counts = target_trades["temporal_block"].value_counts().to_dict()
    target_total = len(target_trades)
    rng = np.random.default_rng(RANDOM_SEED)
    summary_rows = []
    first_run_trades = []
    for run_id in range(1, runs + 1):
        for mode in ["random_same_count_global", "random_same_block_counts"]:
            if mode == "random_same_count_global":
                selected = random_nonoverlap_indices(all_candidates, target_total, exit_bars, rng)
            else:
                parts = []
                for block in BLOCKS:
                    count = int(block_counts.get(block, 0))
                    block_candidates = eligible.loc[eligible["temporal_block"].eq(block), "row_index"].to_numpy(int)
                    parts.append(random_nonoverlap_indices(block_candidates, count, exit_bars, rng))
                selected = np.concatenate(parts) if parts else np.array([], dtype=int)
            trades = build_trades_from_indices(
                df,
                selected,
                exit_bars,
                mode,
                "random",
                None,
                None,
            )
            trades["random_run_id"] = run_id
            if run_id == 1:
                first_run_trades.append(trades)
            for cost_name in COSTS:
                summary_rows.append(
                    summarize_returns(
                        trades,
                        f"return_{cost_name}",
                        {
                            "baseline_name": mode,
                            "random_run_id": run_id,
                            "cost_scenario": cost_name,
                            "temporal_block": "all",
                        },
                    )
                )
    summary = pd.DataFrame(summary_rows)
    sample = pd.concat(first_run_trades, ignore_index=True) if first_run_trades else pd.DataFrame()
    return summary, sample


def buy_and_hold_summary(df: pd.DataFrame, target_trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if target_trades.empty:
        return pd.DataFrame()
    for block in ["all"] + BLOCKS:
        subset = target_trades if block == "all" else target_trades[target_trades["temporal_block"].eq(block)]
        if subset.empty:
            continue
        start_i = int(subset["entry_index"].min())
        end_i = int(subset["exit_index"].max())
        entry = float(df.loc[start_i, "close"])
        exit_ = float(df.loc[end_i, "close"])
        gross = exit_ / entry - 1.0
        for cost_name, cost in COSTS.items():
            rows.append(
                {
                    "baseline_name": "buy_and_hold_same_window",
                    "cost_scenario": cost_name,
                    "temporal_block": block,
                    "trades": 1,
                    "expectancy_mean": gross - cost,
                    "expectancy_median": gross - cost,
                    "win_rate": float(gross - cost > 0),
                    "profit_factor": float("inf") if gross - cost > 0 else 0.0,
                    "cumulative_return": gross - cost,
                    "max_drawdown": min(0.0, gross - cost),
                    "max_loss_streak": int(gross - cost < 0),
                    "top5_profit_share": 1.0 if gross - cost > 0 else np.nan,
                    "entry_time": df.loc[start_i, "open_time"],
                    "exit_time": df.loc[end_i, "open_time"],
                }
            )
    return pd.DataFrame(rows)


def summarize_strategy(trades: pd.DataFrame, strategy_name: str) -> pd.DataFrame:
    rows = []
    for block in ["all"] + BLOCKS:
        subset = trades if block == "all" else trades[trades["temporal_block"].eq(block)]
        for cost_name in COSTS:
            rows.append(
                summarize_returns(
                    subset,
                    f"return_{cost_name}",
                    {
                        "strategy_name": strategy_name,
                        "temporal_block": block,
                        "cost_scenario": cost_name,
                    },
                )
            )
    return pd.DataFrame(rows)


def period_returns(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if trades.empty:
        return pd.DataFrame(), pd.DataFrame()
    tmp = trades.copy()
    tmp["week"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("W-MON").astype(str)
    tmp["month"] = pd.to_datetime(tmp["entry_time"], utc=True).dt.to_period("M").astype(str)
    frames = []
    for period_col in ["week", "month"]:
        pieces = []
        for cost_name in COSTS:
            value_col = f"return_{cost_name}"
            piece = (
                tmp.assign(cost_scenario=cost_name)
                .groupby(["strategy_name", "cost_scenario", period_col], dropna=False)[value_col]
                .agg(["count", "sum", "mean", "median"])
                .reset_index()
                .rename(columns={"count": "trades", "sum": "period_return", "mean": "expectancy_mean"})
            )
            pieces.append(piece)
        frames.append(pd.concat(pieces, ignore_index=True))
    return frames[0], frames[1]


def random_comparison(target_summary: pd.DataFrame, random_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    target = target_summary[
        (target_summary["temporal_block"] == "all")
        & (target_summary["cost_scenario"] == "realistic_cost")
    ]
    if target.empty or random_summary.empty:
        return pd.DataFrame()
    target_mean = float(target.iloc[0]["expectancy_mean"])
    target_total = float(target.iloc[0]["cumulative_return"])
    for baseline_name, group in random_summary[random_summary["cost_scenario"].eq("realistic_cost")].groupby("baseline_name"):
        means = group["expectancy_mean"].dropna()
        totals = group["cumulative_return"].dropna()
        rows.append(
            {
                "baseline_name": baseline_name,
                "target_expectancy_mean": target_mean,
                "random_expectancy_mean_median": float(means.median()) if len(means) else np.nan,
                "random_expectancy_mean_p75": float(means.quantile(0.75)) if len(means) else np.nan,
                "random_expectancy_mean_p90": float(means.quantile(0.90)) if len(means) else np.nan,
                "target_beats_random_median": bool(target_mean > means.median()) if len(means) else False,
                "target_beats_random_p75": bool(target_mean > means.quantile(0.75)) if len(means) else False,
                "target_beats_random_p90": bool(target_mean > means.quantile(0.90)) if len(means) else False,
                "target_cumulative_return": target_total,
                "random_cumulative_return_median": float(totals.median()) if len(totals) else np.nan,
                "random_cumulative_return_p75": float(totals.quantile(0.75)) if len(totals) else np.nan,
                "random_cumulative_return_p90": float(totals.quantile(0.90)) if len(totals) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def decide(target_summary: pd.DataFrame, low_summary: pd.DataFrame, comparison: pd.DataFrame) -> tuple[str, list[dict]]:
    checks = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    realistic = target_summary[target_summary["cost_scenario"].eq("realistic_cost")]
    all_row = realistic[realistic["temporal_block"].eq("all")].iloc[0]
    v1 = realistic[realistic["temporal_block"].eq("validation_1")].iloc[0]
    v2 = realistic[realistic["temporal_block"].eq("validation_2")].iloc[0]
    holdout = realistic[realistic["temporal_block"].eq("final_holdout")].iloc[0]
    low_all = low_summary[
        (low_summary["cost_scenario"].eq("realistic_cost"))
        & (low_summary["temporal_block"].eq("all"))
    ].iloc[0]

    add("minimum_total_trades", all_row["trades"] >= MIN_TOTAL_TRADES, f"trades={all_row['trades']}")
    add(
        "minimum_validation_trades",
        (v1["trades"] >= MIN_VALIDATION_TRADES) and (v2["trades"] >= MIN_VALIDATION_TRADES),
        f"validation_1={v1['trades']}, validation_2={v2['trades']}",
    )
    add("positive_realistic_expectancy", all_row["expectancy_mean"] > 0, f"mean={all_row['expectancy_mean']:.6g}")
    add("realistic_profit_factor_above_1p10", all_row["profit_factor"] > 1.10, f"pf={all_row['profit_factor']:.6g}")
    add(
        "validation_1_and_2_same_positive_sign",
        (v1["expectancy_mean"] > 0) and (v2["expectancy_mean"] > 0),
        f"v1={v1['expectancy_mean']:.6g}, v2={v2['expectancy_mean']:.6g}",
    )
    add("final_holdout_positive", holdout["expectancy_mean"] > 0, f"holdout={holdout['expectancy_mean']:.6g}")
    add("not_top5_dominated", all_row["top5_profit_share"] < 0.40, f"top5_profit_share={all_row['top5_profit_share']:.6g}")
    add(
        "beats_low_atr_baseline",
        all_row["expectancy_mean"] > low_all["expectancy_mean"],
        f"target={all_row['expectancy_mean']:.6g}, low_atr={low_all['expectancy_mean']:.6g}",
    )

    block_random = comparison[comparison["baseline_name"].eq("random_same_block_counts")]
    if block_random.empty:
        add("beats_random_same_block_p75", False, "missing random baseline")
        add("beats_random_same_block_p90", False, "missing random baseline")
    else:
        row = block_random.iloc[0]
        add("beats_random_same_block_p75", bool(row["target_beats_random_p75"]), f"p75={row['random_expectancy_mean_p75']:.6g}")
        add("beats_random_same_block_p90", bool(row["target_beats_random_p90"]), f"p90={row['random_expectancy_mean_p90']:.6g}")

    passed = {row["check"]: row["passed"] for row in checks}
    hard_fail = not (
        passed["minimum_total_trades"]
        and passed["minimum_validation_trades"]
        and passed["positive_realistic_expectancy"]
        and passed["validation_1_and_2_same_positive_sign"]
        and passed["beats_random_same_block_p75"]
    )
    pass_paper = (
        not hard_fail
        and passed["realistic_profit_factor_above_1p10"]
        and passed["final_holdout_positive"]
        and passed["not_top5_dominated"]
        and passed["beats_low_atr_baseline"]
        and passed["beats_random_same_block_p90"]
    )
    if pass_paper:
        decision = "PASSA PARA PAPER TEST"
    elif hard_fail:
        decision = "REJEITADO COMO EDGE EXPLORAVEL"
    else:
        decision = "PROMISSOR MAS PRECISA DE NOVA VALIDACAO"
    return decision, checks


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    view = df[[c for c in cols if c in df.columns]].head(max_rows).copy()
    if view.empty:
        return "_No rows._"

    def fmt(value) -> str:
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            if math.isinf(float(value)):
                return "inf"
            return f"{float(value):.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [[fmt(x) for x in row] for row in view.to_numpy()]
    headers = list(view.columns)
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows)
    return "\n".join(lines)


def write_report(
    bucket: dict,
    low_bucket: dict,
    target_summary: pd.DataFrame,
    low_summary: pd.DataFrame,
    random_comparison_df: pd.DataFrame,
    buy_hold: pd.DataFrame,
    checks: list[dict],
    decision: str,
) -> None:
    target_realistic = target_summary[target_summary["cost_scenario"].eq("realistic_cost")].copy()
    low_realistic = low_summary[low_summary["cost_scenario"].eq("realistic_cost")].copy()
    buy_hold_realistic = buy_hold[buy_hold["cost_scenario"].eq("realistic_cost")].copy()
    checks_df = pd.DataFrame(checks)

    lines = [
        "# Single Pocket Temporal Validation Report",
        "",
        "## Resumo executivo",
        "",
        "Esta etapa valida uma unica hipotese congelada: XRPUSDC, atr_pct no bucket alto q5 da etapa 70, entrada no close e saida 240 minutos depois.",
        "",
        f"Decisao final: **{decision}**.",
        "",
        "## Hipotese congelada",
        "",
        f"- Symbol: {SYMBOL}",
        f"- Timeframe: {TIMEFRAME}",
        f"- Feature: {FEATURE}",
        f"- Bucket alto: {BUCKET}",
        f"- Threshold min reconstruido da etapa 70: {float(bucket['feature_min']):.10f}",
        f"- Threshold max reconstruido da etapa 70: {float(bucket['feature_max']):.10f}",
        f"- Baseline bucket baixo q1: {float(low_bucket['feature_min']):.10f} a {float(low_bucket['feature_max']):.10f}",
        f"- Horizonte: {HORIZON_MINUTES} minutos",
        "- Entrada: close do candle do sinal.",
        "- Saida: close apos 240 minutos.",
        "- Restricao: uma posicao aberta por vez.",
        "- Sem aggTrades, meta-labeling, busca de threshold ou busca de exits.",
        "",
        "## Custos",
        "",
        "| scenario | round-trip cost |",
        "|---|---:|",
    ]
    for name, cost in COSTS.items():
        lines.append(f"| {name} | {cost * 100:.4f}% |")

    lines.extend(
        [
            "",
            "## Resultado por bloco - alvo",
            "",
            md_table(
                target_realistic,
                [
                    "temporal_block",
                    "trades",
                    "expectancy_mean",
                    "expectancy_median",
                    "win_rate",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "max_loss_streak",
                    "top5_profit_share",
                ],
                max_rows=10,
            ),
            "",
            "## Baseline atr_pct baixo",
            "",
            md_table(
                low_realistic,
                [
                    "temporal_block",
                    "trades",
                    "expectancy_mean",
                    "win_rate",
                    "profit_factor",
                    "cumulative_return",
                    "max_drawdown",
                    "top5_profit_share",
                ],
                max_rows=10,
            ),
            "",
            "## Baseline buy-and-hold",
            "",
            md_table(
                buy_hold_realistic,
                [
                    "temporal_block",
                    "trades",
                    "expectancy_mean",
                    "cumulative_return",
                    "entry_time",
                    "exit_time",
                ],
                max_rows=10,
            ),
            "",
            "## Comparacao com entradas aleatorias",
            "",
            md_table(
                random_comparison_df,
                [
                    "baseline_name",
                    "target_expectancy_mean",
                    "random_expectancy_mean_median",
                    "random_expectancy_mean_p75",
                    "random_expectancy_mean_p90",
                    "target_beats_random_median",
                    "target_beats_random_p75",
                    "target_beats_random_p90",
                    "target_cumulative_return",
                    "random_cumulative_return_p75",
                ],
                max_rows=10,
            ),
            "",
            "## Checks conservadores",
            "",
            md_table(checks_df, ["check", "passed", "detail"], max_rows=20),
            "",
            "## Interpretacao",
            "",
        ]
    )
    if decision == "PASSA PARA PAPER TEST":
        lines.append("O bolso passou os filtros conservadores definidos nesta etapa. Ainda assim, paper test deve ser congelado e sem capital real.")
    elif decision == "PROMISSOR MAS PRECISA DE NOVA VALIDACAO":
        lines.append("O bolso tem sinal suficiente para estudo adicional, mas falhou em algum criterio conservador necessario para paper test.")
    else:
        lines.append("O bolso nao demonstrou edge exploravel sob os criterios temporais, custos e baselines desta etapa.")
    lines.extend(
        [
            "",
            "A conclusao nao reabre busca horizontal. Se a linha continuar, o proximo passo deve ser uma unica variante pre-registrada ou migrar para relative strength/volatilidade.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate one frozen raw edge pocket.")
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(REPORT_DIR)

    bucket = load_stage70_bucket()
    low_bucket = load_low_bucket()
    exit_bars = math.ceil(HORIZON_MINUTES / timeframe_minutes(TIMEFRAME))
    df = add_blocks(load_features(), exit_bars)

    high_indices = condition_indices(df, float(bucket["feature_min"]), float(bucket["feature_max"]))
    low_indices = condition_indices(df, float(low_bucket["feature_min"]), float(low_bucket["feature_max"]))

    target_trades = build_trades_from_indices(
        df,
        high_indices,
        exit_bars,
        "single_pocket_atr_pct_q5",
        BUCKET,
        float(bucket["feature_min"]),
        float(bucket["feature_max"]),
    )
    low_trades = build_trades_from_indices(
        df,
        low_indices,
        exit_bars,
        "baseline_atr_pct_q1",
        "q1",
        float(low_bucket["feature_min"]),
        float(low_bucket["feature_max"]),
    )

    logging.info("Target trades=%d low_atr_trades=%d", len(target_trades), len(low_trades))
    random_summary, random_sample = random_baseline_runs(df, target_trades, exit_bars, args.random_runs)
    target_summary = summarize_strategy(target_trades, "single_pocket_atr_pct_q5")
    low_summary = summarize_strategy(low_trades, "baseline_atr_pct_q1")
    weekly, monthly = period_returns(target_trades)
    buy_hold = buy_and_hold_summary(df, target_trades)
    comparison = random_comparison(target_summary, random_summary)
    decision, checks = decide(target_summary, low_summary, comparison)

    outputs = {
        "single_pocket_trades.csv": target_trades,
        "baseline_low_atr_trades.csv": low_trades,
        "random_baseline_runs.csv": random_summary,
        "random_baseline_trade_sample_run1.csv": random_sample,
        "validation_summary_by_block.csv": target_summary,
        "low_atr_summary_by_block.csv": low_summary,
        "weekly_returns.csv": weekly,
        "monthly_returns.csv": monthly,
        "buy_and_hold_summary.csv": buy_hold,
        "baseline_comparison.csv": comparison,
        "decision_checks.csv": pd.DataFrame(checks),
    }
    for name, out_df in outputs.items():
        path = REPORT_DIR / name
        out_df.to_csv(path, index=False)
        logging.info("Saved %s rows=%d", path, len(out_df))

    metadata = {
        "symbol": SYMBOL,
        "timeframe": TIMEFRAME,
        "feature": FEATURE,
        "bucket": BUCKET,
        "horizon_minutes": HORIZON_MINUTES,
        "exit_bars": exit_bars,
        "stage70_bucket": bucket,
        "stage70_low_bucket": low_bucket,
        "costs": COSTS,
        "decision": decision,
        "checks": checks,
    }
    (REPORT_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")

    write_report(bucket, low_bucket, target_summary, low_summary, comparison, buy_hold, checks, decision)
    logging.info("Saved report %s", REPORT_PATH)


if __name__ == "__main__":
    main()
