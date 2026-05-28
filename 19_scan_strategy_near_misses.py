#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
19_scan_strategy_near_misses.py

Exploratory near-miss scanner for the strategy-family research outputs.

The strict scanner already writes full hypothesis results, not just passing
candidates.  This script mines those full results for near misses: hypotheses
that are not strong enough to become candidates directly, but are plausible
enough to enter the realistic validation queue.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from edge_research_utils import ensure_dir, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export exploratory near misses from strategy-family scans.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--scan-dir-glob", default="strategy_family_scan_net_cross_temporal_top20_*")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/exploratory_near_misses"))
    parser.add_argument("--min-folds", type=int, default=3)
    parser.add_argument("--min-total-trades", type=int, default=25)
    parser.add_argument("--min-positive-fold-ratio", type=float, default=0.33)
    parser.add_argument("--min-aggregate-profit-factor", type=float, default=0.95)
    parser.add_argument("--min-median-fold-expectancy", type=float, default=-0.00050)
    parser.add_argument("--min-validation-trades", type=int, default=75)
    parser.add_argument("--score-trade-scale", type=int, default=150)
    parser.add_argument("--top-per-family", type=int, default=5)
    parser.add_argument("--top-per-regime", type=int, default=3)
    parser.add_argument("--global-top", type=int, default=250)
    parser.add_argument("--include-core-candidates", action="store_true", default=True)
    parser.add_argument("--exclude-core-candidates", action="store_false", dest="include_core_candidates")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        logging.warning("Could not parse %s: %s", path, exc)
        return {}


def parse_scan_dir_name(scan_dir: Path) -> Dict[str, str]:
    name = scan_dir.name
    prefix = "strategy_family_scan_"
    if not name.startswith(prefix):
        return {"scan_profile": "", "symbol": "", "timeframe": ""}
    parts = name[len(prefix) :].split("_")
    if len(parts) < 3:
        return {"scan_profile": "_".join(parts), "symbol": "", "timeframe": ""}
    timeframe = parts[-1]
    symbol = parts[-2].upper()
    scan_profile = "_".join(parts[:-2])
    return {"scan_profile": scan_profile, "symbol": symbol, "timeframe": timeframe}


def parse_meta(scan_dir: Path) -> Dict[str, object]:
    meta = parse_scan_dir_name(scan_dir)
    config = read_json(scan_dir / "strategy_family_scan_config.json")
    args = config.get("args", {}) if isinstance(config.get("args"), dict) else {}
    features = str(args.get("features", ""))
    if args.get("timeframe"):
        meta["timeframe"] = str(args["timeframe"])
    if features:
        stem = Path(features).stem
        pieces = stem.split("_")
        if len(pieces) >= 2:
            meta["symbol"] = pieces[0].upper()
            if not meta.get("timeframe"):
                meta["timeframe"] = pieces[1]
    meta["features"] = features
    meta["input_rows"] = config.get("input_rows")
    meta["input_start"] = config.get("input_start")
    meta["input_end"] = config.get("input_end")
    meta["folds_configured"] = len(config.get("folds", [])) if isinstance(config.get("folds"), list) else np.nan
    return meta


def numeric(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").fillna(default)


def bool_series(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    raw = df[col]
    if raw.dtype == bool:
        return raw.fillna(False)
    return raw.astype(str).str.lower().isin(["true", "1", "yes"])


def safe_profit_factor(series: pd.Series) -> pd.Series:
    out = pd.to_numeric(series, errors="coerce")
    out = out.replace([np.inf, -np.inf], np.nan)
    return out.fillna(0.0)


def load_fold_extras(scan_dir: Path) -> pd.DataFrame:
    path = scan_dir / "strategy_family_fold_metrics.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        fold = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        logging.warning("Could not read fold metrics %s: %s", path, exc)
        return pd.DataFrame()
    if fold.empty or "hypothesis_id" not in fold.columns:
        return pd.DataFrame()
    test = fold[fold.get("split", "") == "test"].copy()
    if test.empty:
        return pd.DataFrame()

    def count_positive_pf(values: pd.Series) -> int:
        vals = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
        return int((vals > 1.0).sum())

    grouped = test.groupby("hypothesis_id", as_index=False).agg(
        min_fold_expectancy=("net_expectancy", "min"),
        max_fold_expectancy=("net_expectancy", "max"),
        std_fold_expectancy=("net_expectancy", "std"),
        min_fold_trades=("n_trades", "min"),
        max_fold_trades=("n_trades", "max"),
        folds_with_pf_gt_1=("profit_factor", count_positive_pf),
        median_test_drawdown=("max_drawdown", "median"),
        worst_test_drawdown=("max_drawdown", "min"),
    )
    grouped["std_fold_expectancy"] = grouped["std_fold_expectancy"].fillna(0.0)
    return grouped


def parse_params(raw: object) -> dict:
    if pd.isna(raw):
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def setup_tag(family: str, params: dict) -> str:
    for key in ["setup", "trigger", "mode", "pullback_mode", "session"]:
        if key in params:
            return str(params[key])
    if family == "breakout_volatility":
        return str(params.get("breakout_col", "breakout"))
    return "generic"


def regime_bucket(family: str, params: dict, rule: str) -> str:
    bits = [f"family={family}", f"setup={setup_tag(family, params)}"]
    for key in ["btc_filter", "session", "vol_regime", "vol_regime_col", "compression_col", "compression_max"]:
        if key in params:
            bits.append(f"{key}={params[key]}")
    if "asset_vol_regime" in rule:
        bits.append("rule_has_asset_vol_regime")
    if "bb_width" in rule or "compression" in rule:
        bits.append("compression")
    return "|".join(bits)


def near_miss_reason(row: pd.Series) -> str:
    reasons: List[str] = []
    if bool(row.get("passes_core_filter", False)):
        reasons.append("core_candidate")
    if float(row.get("median_fold_expectancy", 0.0)) > 0:
        reasons.append("median_expectancy_positive")
    if float(row.get("aggregate_profit_factor", 0.0)) >= 1.0:
        reasons.append("aggregate_pf_ge_1")
    if float(row.get("positive_fold_ratio", 0.0)) >= 0.50:
        reasons.append("positive_half_or_more")
    if int(row.get("total_trades", 0)) < int(row.get("strict_min_trades_reference", 100)):
        reasons.append("low_sample")
    if not reasons:
        reasons.append("relative_rank_only")
    return ",".join(reasons)


def validation_tier(row: pd.Series, min_validation_trades: int) -> str:
    trades = int(row.get("total_trades", 0))
    pf = float(row.get("aggregate_profit_factor", 0.0))
    med = float(row.get("median_fold_expectancy", 0.0))
    pos = float(row.get("positive_fold_ratio", 0.0))
    if bool(row.get("passes_core_filter", False)):
        return "A_core_candidate"
    if trades >= min_validation_trades and med > 0 and pf >= 1.05 and pos >= 0.50:
        return "B_retest_first"
    if trades >= min_validation_trades and med >= -0.00020 and pf >= 0.98 and pos >= 0.40:
        return "C_near_miss"
    if trades < min_validation_trades and med > 0 and pf >= 1.05:
        return "D_low_sample_positive"
    return "E_exploratory"


def score_near_misses(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()
    pf = safe_profit_factor(out["aggregate_profit_factor"])
    median_exp = numeric(out, "median_fold_expectancy")
    mean_exp = numeric(out, "mean_fold_expectancy")
    positive_ratio = numeric(out, "positive_fold_ratio")
    trades = numeric(out, "total_trades")
    drawdown = numeric(out, "worst_fold_drawdown")
    fold_std = numeric(out, "std_fold_expectancy")

    trade_score = np.minimum(1.0, trades / max(args.score_trade_scale, 1))
    drawdown_penalty = np.minimum(1.0, np.abs(drawdown) / 0.20)
    volatility_penalty = np.minimum(1.0, fold_std / 0.003)
    out["near_miss_score"] = (
        (median_exp * 10_000.0 * 0.45)
        + (mean_exp * 10_000.0 * 0.15)
        + ((pf - 1.0) * 0.70)
        + ((positive_ratio - 0.50) * 0.45)
        + (trade_score * 0.20)
        - (drawdown_penalty * 0.12)
        - (volatility_penalty * 0.08)
    )
    out["near_miss_score"] = out["near_miss_score"].replace([np.inf, -np.inf], np.nan).fillna(-999.0)
    out["validation_tier"] = out.apply(lambda row: validation_tier(row, args.min_validation_trades), axis=1)
    out["near_miss_reason"] = out.apply(near_miss_reason, axis=1)
    return out


def eligible_near_misses(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    folds = numeric(df, "folds_total")
    trades = numeric(df, "total_trades")
    pf = safe_profit_factor(df["aggregate_profit_factor"])
    med = numeric(df, "median_fold_expectancy")
    pos = numeric(df, "positive_fold_ratio")
    core = bool_series(df, "passes_core_filter")
    relaxed = (
        (folds >= args.min_folds)
        & (trades >= args.min_total_trades)
        & (pos >= args.min_positive_fold_ratio)
        & (pf >= args.min_aggregate_profit_factor)
        & (med >= args.min_median_fold_expectancy)
    )
    low_sample_positive = (folds >= args.min_folds) & (trades >= 10) & (med > 0) & (pf >= 1.05)
    selected = relaxed | low_sample_positive
    if args.include_core_candidates:
        selected |= core
    else:
        selected &= ~core
    return df[selected].copy()


def load_scan_results(reports_dir: Path, pattern: str) -> Tuple[pd.DataFrame, List[dict]]:
    frames: List[pd.DataFrame] = []
    manifest: List[dict] = []
    for scan_dir in sorted(p for p in reports_dir.glob(pattern) if p.is_dir()):
        results_path = scan_dir / "strategy_family_scan_results.csv"
        if not results_path.exists() or results_path.stat().st_size == 0:
            continue
        try:
            df = pd.read_csv(results_path)
        except Exception as exc:  # noqa: BLE001
            logging.warning("Could not read %s: %s", results_path, exc)
            continue
        if df.empty:
            continue
        meta = parse_meta(scan_dir)
        extras = load_fold_extras(scan_dir)
        if not extras.empty:
            df = df.merge(extras, on="hypothesis_id", how="left")
        df["scan_dir"] = scan_dir.name
        df["source_file"] = str(results_path)
        for key, value in meta.items():
            df[key] = value
        frames.append(df)
        manifest.append(
            {
                "scan_dir": scan_dir.name,
                "rows": int(len(df)),
                "symbol": meta.get("symbol", ""),
                "timeframe": meta.get("timeframe", ""),
                "features": meta.get("features", ""),
                "input_start": meta.get("input_start", ""),
                "input_end": meta.get("input_end", ""),
            }
        )
    if not frames:
        return pd.DataFrame(), manifest
    return pd.concat(frames, ignore_index=True), manifest


def add_tags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    params = out.get("params_json", pd.Series("", index=out.index)).map(parse_params)
    out["setup_tag"] = [setup_tag(str(family), p) for family, p in zip(out["family"], params)]
    out["regime_bucket"] = [
        regime_bucket(str(family), p, str(rule))
        for family, p, rule in zip(out["family"], params, out.get("rule", pd.Series("", index=out.index)))
    ]
    out["btc_filter"] = [str(p.get("btc_filter", "")) for p in params]
    out["session"] = [str(p.get("session", "")) for p in params]
    out["setup"] = [str(p.get("setup", p.get("trigger", p.get("mode", "")))) for p in params]
    return out


def top_by_group(df: pd.DataFrame, group_cols: List[str], n: int) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    ranked = df.sort_values(
        ["near_miss_score", "median_fold_expectancy", "aggregate_profit_factor", "total_trades"],
        ascending=[False, False, False, False],
    )
    return ranked.groupby(group_cols, dropna=False, group_keys=False).head(n).copy()


def write_report(path: Path, ranked: pd.DataFrame, queue: pd.DataFrame, manifest: List[dict], args: argparse.Namespace) -> None:
    def simple_table(frame: pd.DataFrame, cols: List[str], max_rows: int = 20) -> str:
        if frame.empty:
            return "_No rows._"
        view = frame.loc[:, cols].head(max_rows).copy()
        rows = []
        for _, row in view.iterrows():
            vals = []
            for col in cols:
                value = row[col]
                if isinstance(value, float):
                    vals.append(f"{value:.6f}")
                else:
                    vals.append(str(value))
            rows.append(vals)
        header = "| " + " | ".join(cols) + " |"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |"
        body = ["| " + " | ".join(vals) + " |" for vals in rows]
        return "\n".join([header, sep, *body])

    ensure_dir(path.parent)
    tier_counts = ranked["validation_tier"].value_counts().rename_axis("tier").reset_index(name="rows") if not ranked.empty else pd.DataFrame()
    family_counts = queue.groupby(["symbol", "timeframe", "family"], dropna=False).size().reset_index(name="queued") if not queue.empty else pd.DataFrame()
    lines = [
        "# Exploratory Near-Miss Scan",
        "",
        f"- Source scan dirs read: {len(manifest)}",
        f"- Ranked rows: {len(ranked):,}",
        f"- Validation queue rows: {len(queue):,}",
        f"- Relaxed filter: folds>={args.min_folds}, trades>={args.min_total_trades}, positive_fold_ratio>={args.min_positive_fold_ratio}, PF>={args.min_aggregate_profit_factor}, median_expectancy>={args.min_median_fold_expectancy}",
        "",
        "## Tier Counts",
        "",
        simple_table(tier_counts, ["tier", "rows"], max_rows=20) if not tier_counts.empty else "_No rows._",
        "",
        "## Global Top",
        "",
        simple_table(
            ranked,
            [
                "symbol",
                "timeframe",
                "family",
                "validation_tier",
                "hypothesis_id",
                "total_trades",
                "median_fold_expectancy",
                "positive_fold_ratio",
                "aggregate_profit_factor",
                "near_miss_score",
            ],
            max_rows=25,
        ),
        "",
        "## Queue Coverage",
        "",
        simple_table(family_counts, ["symbol", "timeframe", "family", "queued"], max_rows=40) if not family_counts.empty else "_No rows._",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    logging.info("Reading scan results from %s/%s", args.reports_dir, args.scan_dir_glob)

    raw, manifest = load_scan_results(args.reports_dir, args.scan_dir_glob)
    if raw.empty:
        logging.warning("No scan results found.")
        pd.DataFrame().to_csv(args.output_dir / "near_misses_all_ranked.csv", index=False)
        return 1

    raw = add_tags(raw)
    raw["passes_core_filter"] = bool_series(raw, "passes_core_filter")
    for col in [
        "folds_total",
        "total_trades",
        "median_fold_expectancy",
        "mean_fold_expectancy",
        "positive_fold_ratio",
        "aggregate_profit_factor",
        "worst_fold_drawdown",
        "score",
    ]:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw["strict_min_trades_reference"] = 100

    scored = score_near_misses(raw, args)
    eligible = eligible_near_misses(scored, args)
    ranked = eligible.sort_values(
        ["validation_tier", "near_miss_score", "median_fold_expectancy", "aggregate_profit_factor", "total_trades"],
        ascending=[True, False, False, False, False],
    ).copy()

    by_family = top_by_group(ranked, ["symbol", "timeframe", "family"], args.top_per_family)
    by_regime = top_by_group(ranked, ["symbol", "timeframe", "regime_bucket"], args.top_per_regime)
    global_top = ranked.head(args.global_top).copy()
    queue = pd.concat([by_family, by_regime, global_top], ignore_index=True)
    queue = queue.drop_duplicates(["scan_dir", "hypothesis_id"]).sort_values(
        ["validation_tier", "near_miss_score", "median_fold_expectancy", "aggregate_profit_factor"],
        ascending=[True, False, False, False],
    )

    columns_first = [
        "symbol",
        "timeframe",
        "scan_profile",
        "family",
        "setup_tag",
        "regime_bucket",
        "validation_tier",
        "near_miss_score",
        "near_miss_reason",
        "hypothesis_id",
        "side",
        "tp",
        "sl",
        "max_hold_bars",
        "rule",
        "total_trades",
        "median_fold_expectancy",
        "mean_fold_expectancy",
        "positive_fold_ratio",
        "aggregate_profit_factor",
        "median_fold_profit_factor",
        "worst_fold_drawdown",
        "min_fold_expectancy",
        "std_fold_expectancy",
        "folds_with_pf_gt_1",
        "score",
        "passes_core_filter",
        "params_json",
        "features",
        "scan_dir",
        "source_file",
    ]
    ordered_cols = [c for c in columns_first if c in ranked.columns] + [c for c in ranked.columns if c not in columns_first]
    ranked = ranked.reindex(columns=ordered_cols)
    queue = queue.reindex(columns=ordered_cols)
    by_family = by_family.reindex(columns=ordered_cols)
    by_regime = by_regime.reindex(columns=ordered_cols)
    global_top = global_top.reindex(columns=ordered_cols)

    ranked.to_csv(args.output_dir / "near_misses_all_ranked.csv", index=False)
    by_family.to_csv(args.output_dir / "near_misses_by_family_symbol_timeframe.csv", index=False)
    by_regime.to_csv(args.output_dir / "near_misses_by_regime_bucket.csv", index=False)
    global_top.to_csv(args.output_dir / "near_misses_global_top.csv", index=False)
    queue.to_csv(args.output_dir / "near_miss_validation_queue.csv", index=False)
    (args.output_dir / "near_miss_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(args.output_dir / "NEAR_MISS_SCAN_REPORT.md", ranked, queue, manifest, args)

    logging.info("Raw hypotheses read: %d", len(raw))
    logging.info("Ranked near misses: %d", len(ranked))
    logging.info("Validation queue rows: %d", len(queue))
    logging.info("Saved outputs to %s", args.output_dir)
    if not queue.empty:
        cols = [
            "symbol",
            "timeframe",
            "family",
            "validation_tier",
            "hypothesis_id",
            "total_trades",
            "median_fold_expectancy",
            "aggregate_profit_factor",
            "near_miss_score",
        ]
        logging.info("\nTop validation queue:\n%s", queue[cols].head(20).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
