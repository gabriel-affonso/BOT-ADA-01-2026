#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
25_orchestrate_edge_finding.py

Orchestrates scripts 21-24 and consolidates findings into one executive report.
Runtime-safe and top20-aware.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# ==================== CONFIG ====================

PROJECT_ROOT = Path(__file__).parent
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
    parser = argparse.ArgumentParser(description="Edge-finding orchestration pipeline.")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--symbols", type=str, default=",".join(TOP20_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default="5m,15m")
    parser.add_argument("--max-datasets", type=int, default=40)
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    parser.add_argument("--profile", choices=["quick", "full"], default="quick")
    parser.add_argument("--skip-rigorous", action="store_true")
    parser.add_argument("--skip-creative", action="store_true")
    parser.add_argument("--skip-ensemble", action="store_true")
    parser.add_argument("--skip-statistical", action="store_true")
    parser.add_argument("--no-seed-ingest", action="store_true")
    return parser.parse_args()


def run_script(script_name: str, script_args: List[str], python_bin: str, timeout_seconds: int) -> bool:
    script_path = PROJECT_ROOT / script_name
    if not script_path.exists():
        logger.error("Script not found: %s", script_path)
        return False

    cmd = [python_bin, str(script_path), *script_args]
    logger.info("\n%s", "=" * 80)
    logger.info("RUNNING: %s", script_name)
    logger.info("CMD: %s", " ".join(cmd))
    logger.info("%s", "=" * 80)

    try:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=False,
            timeout=timeout_seconds,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        logger.error(
            "Script %s timed out after %.1f minutes",
            script_name,
            timeout_seconds / 60.0,
        )
        return False
    except Exception as exc:
        logger.error("Error running %s: %s", script_name, exc)
        return False


def load_results(filename: str) -> Optional[pd.DataFrame]:
    path = REPORTS_DIR / filename
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
        return df if len(df) > 0 else None
    except Exception:
        return None


def normalize_key(dataset: str, label_config: Optional[str]) -> str:
    base = (dataset or "unknown").replace("_labeled", "").lower()
    if label_config and isinstance(label_config, str) and label_config.strip():
        return f"{base}|{label_config.strip().lower()}"
    return base


def new_candidate_record(dataset_key: str) -> Dict:
    return {
        "dataset": dataset_key,
        "rigorous_rec": "NONE",
        "rigorous_exp": 0.0,
        "rigorous_pf": 0.0,
        "creative_rec": None,
        "creative_exp": 0.0,
        "ensemble_rec": None,
        "ensemble_exp": 0.0,
        "statistical_rec": None,
        "statistical_exp": 0.0,
        "seed_rec": None,
        "seed_exp": 0.0,
        "methods_passed": [],
    }


def add_method(cand: Dict, method_name: str) -> None:
    if method_name not in cand["methods_passed"]:
        cand["methods_passed"].append(method_name)


def ingest_rigorous(candidates: Dict[str, Dict], df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        dataset_id = str(row.get("dataset_id", "unknown"))
        label_name = str(row.get("label_name", ""))
        key = normalize_key(dataset_id, label_name if label_name and label_name != "nan" else None)
        if key not in candidates:
            candidates[key] = new_candidate_record(key)
        rec = str(row.get("recommendation", "REJECT"))
        exp = float(row.get("oos_expectancy", 0.0))
        pf = float(row.get("oos_pf", 0.0))
        candidates[key]["rigorous_rec"] = rec
        candidates[key]["rigorous_exp"] = exp
        candidates[key]["rigorous_pf"] = pf
        if rec in ("PASS", "WATCH"):
            add_method(candidates[key], f"rigorous ({rec})")


def ingest_creative(candidates: Dict[str, Dict], df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        dataset = str(row.get("dataset", "unknown"))
        label_cfg = str(row.get("label_config", ""))
        key = normalize_key(dataset, label_cfg if label_cfg and label_cfg != "nan" else None)
        if key not in candidates:
            candidates[key] = new_candidate_record(key)
        exp = float(row.get("expectancy", 0.0))
        rec = str(row.get("recommendation", "REJECT"))
        candidates[key]["creative_exp"] = max(candidates[key]["creative_exp"], exp)
        candidates[key]["creative_rec"] = rec
        if rec in ("POTENTIAL", "BORDERLINE") and exp > 0:
            add_method(candidates[key], f"creative ({rec})")


def ingest_ensemble(candidates: Dict[str, Dict], df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        dataset = f"{row.get('pair', 'X')}_{row.get('timeframes', 'X')}"
        label_cfg = str(row.get("label_config", ""))
        key = normalize_key(dataset, label_cfg if label_cfg and label_cfg != "nan" else None)
        if key not in candidates:
            candidates[key] = new_candidate_record(key)
        rec = str(row.get("recommendation", "REJECT"))
        exp = float(row.get("ensemble_exp", 0.0))
        candidates[key]["ensemble_rec"] = rec
        candidates[key]["ensemble_exp"] = exp
        if rec in ("PASS", "WATCH"):
            add_method(candidates[key], f"ensemble ({rec})")


def ingest_statistical(candidates: Dict[str, Dict], df: pd.DataFrame) -> None:
    for _, row in df.iterrows():
        dataset = str(row.get("dataset", "unknown"))
        label_cfg = str(row.get("best_label_config", ""))
        key = normalize_key(dataset, label_cfg if label_cfg and label_cfg != "nan" else None)
        if key not in candidates:
            candidates[key] = new_candidate_record(key)
        exp = float(row.get("best_simple_exp", 0.0)) if pd.notna(row.get("best_simple_exp")) else 0.0
        if exp > candidates[key]["statistical_exp"]:
            candidates[key]["statistical_exp"] = exp
        if exp > 0.0001:
            candidates[key]["statistical_rec"] = "POTENTIAL"
            add_method(candidates[key], "statistical (POTENTIAL)")
        elif exp > 0:
            candidates[key]["statistical_rec"] = "BORDERLINE"


def ingest_seed_candidates(candidates: Dict[str, Dict]) -> None:
    seed_path = REPORTS_DIR / "top20_edge_candidates_consolidated.csv"
    if not seed_path.exists() or seed_path.stat().st_size == 0:
        return
    try:
        seed_df = pd.read_csv(seed_path)
    except Exception:
        return
    if len(seed_df) == 0:
        return

    for _, row in seed_df.iterrows():
        scan_dir = str(row.get("scan_dir", "seed"))
        hypothesis_id = str(row.get("hypothesis_id", ""))
        key = normalize_key(scan_dir, hypothesis_id)
        if key not in candidates:
            candidates[key] = new_candidate_record(key)
        exp = float(row.get("median_fold_expectancy", 0.0))
        candidates[key]["seed_exp"] = max(candidates[key]["seed_exp"], exp)
        candidates[key]["seed_rec"] = "SEED"
        if exp > 0:
            add_method(candidates[key], "top20_seed")


def consolidate_results(include_seed: bool) -> pd.DataFrame:
    logger.info("\n%s", "=" * 80)
    logger.info("CONSOLIDATING RESULTS FROM ALL METHODS")
    logger.info("%s", "=" * 80)

    candidates: Dict[str, Dict] = {}

    rigorous = load_results("edge_search_rigorous_results.csv")
    creative = load_results("creative_edge_search_results.csv")
    ensemble = load_results("cross_timeframe_ensemble_results.csv")
    statistical = load_results("statistical_edge_findings.csv")

    if rigorous is not None:
        logger.info("Loaded rigorous results: %d", len(rigorous))
        ingest_rigorous(candidates, rigorous)
    if creative is not None:
        logger.info("Loaded creative results: %d", len(creative))
        ingest_creative(candidates, creative)
    if ensemble is not None:
        logger.info("Loaded ensemble results: %d", len(ensemble))
        ingest_ensemble(candidates, ensemble)
    if statistical is not None:
        logger.info("Loaded statistical results: %d", len(statistical))
        ingest_statistical(candidates, statistical)
    if include_seed:
        ingest_seed_candidates(candidates)
        logger.info("Seed ingest enabled")

    consolidated = pd.DataFrame(list(candidates.values()))
    if len(consolidated) == 0:
        logger.warning("No candidates found from any method")
        return consolidated

    consolidated["num_methods_passed"] = consolidated["methods_passed"].apply(len)
    consolidated["max_expectancy"] = consolidated[
        ["rigorous_exp", "creative_exp", "ensemble_exp", "statistical_exp", "seed_exp"]
    ].max(axis=1)
    consolidated = consolidated.sort_values(
        ["num_methods_passed", "max_expectancy"], ascending=[False, False]
    )
    return consolidated


def generate_executive_report(consolidated_df: pd.DataFrame) -> str:
    lines = []
    lines.append("=" * 80)
    lines.append("EDGE FINDING EXECUTIVE REPORT")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    lines.append("SUMMARY")
    lines.append("-" * 80)

    if len(consolidated_df) == 0:
        lines.append("NO CANDIDATES FOUND")
        lines.append("Possible causes:")
        lines.append("  1. Scripts timed out before writing significant output")
        lines.append("  2. Dataset/label incompatibilities")
        lines.append("  3. No edge in tested period")
    else:
        total = len(consolidated_df)
        c2 = int((consolidated_df["num_methods_passed"] >= 2).sum())
        c3 = int((consolidated_df["num_methods_passed"] >= 3).sum())
        c4 = int((consolidated_df["num_methods_passed"] >= 4).sum())
        lines.append(f"Total consolidated candidates: {total}")
        lines.append(f"Candidates with 2+ methods: {c2}")
        lines.append(f"Candidates with 3+ methods: {c3}")
        lines.append(f"Candidates with 4+ methods: {c4}")
        lines.append("")
        lines.append("TOP 20")
        lines.append("-" * 80)
        for i, (_, row) in enumerate(consolidated_df.head(20).iterrows(), 1):
            lines.append(
                f"{i:02d}. {row['dataset']} | methods={row['num_methods_passed']} | "
                f"max_exp={row['max_expectancy']:.6f} | {', '.join(row['methods_passed'])}"
            )

    report_text = "\n".join(lines)
    (REPORTS_DIR / "EDGE_FINDING_EXECUTIVE_REPORT.txt").write_text(report_text, encoding="utf-8")
    print("\n" + report_text + "\n")
    logger.info("Executive report saved: reports/EDGE_FINDING_EXECUTIVE_REPORT.txt")
    return report_text


def build_script_plan(args: argparse.Namespace) -> List[tuple[str, str, List[str], bool]]:
    symbols = args.symbols
    timeframes = args.timeframes
    base_common = [
        "--symbols", symbols,
        "--timeframes", timeframes,
        "--max-datasets", str(args.max_datasets),
    ]
    if args.include_context:
        base_common.append("--include-context")

    if args.profile == "quick":
        rigorous_args = [*base_common, "--n-folds", "6", "--max-rows", "90000", "--min-trades", "50"]
        creative_args = [*base_common, "--n-folds", "4", "--n-models", "3", "--max-rows", "90000"]
        ensemble_args = [
            "--symbols", symbols,
            "--timeframe-combos", "5m,15m",
            "--n-folds", "4",
            "--max-rows", "90000",
            "--min-aligned-samples", "1200",
        ]
        if args.include_context:
            ensemble_args.append("--include-context")
        statistical_args = [*base_common, "--max-rows", "100000"]
    else:
        rigorous_args = [*base_common, "--n-folds", "10", "--max-rows", "160000", "--min-trades", "80"]
        creative_args = [*base_common, "--n-folds", "5", "--n-models", "5", "--max-rows", "160000"]
        ensemble_args = [
            "--symbols", symbols,
            "--timeframe-combos", "5m,15m",
            "--n-folds", "5",
            "--max-rows", "160000",
            "--min-aligned-samples", "2000",
        ]
        if args.include_context:
            ensemble_args.append("--include-context")
        statistical_args = [*base_common, "--max-rows", "160000"]

    return [
        ("21_find_edge_rigorous_multitimeframe.py", "Rigorous Multitimeframe Validation", rigorous_args, args.skip_rigorous),
        ("22_creative_edge_search.py", "Creative Edge Search", creative_args, args.skip_creative),
        ("23_cross_timeframe_ensemble.py", "Cross-Timeframe Ensemble", ensemble_args, args.skip_ensemble),
        ("24_statistical_edge_finder.py", "Statistical Edge Finder", statistical_args, args.skip_statistical),
    ]


def main():
    args = parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("\n%s", "=" * 80)
    logger.info("EDGE FINDING ORCHESTRATION - COMPLETE PIPELINE")
    logger.info("%s", "=" * 80)
    logger.info("Started: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Profile: %s", args.profile)
    logger.info("Python: %s", args.python_bin)
    logger.info("Timeout per script: %.1f minutes", args.timeout_seconds / 60.0)

    plan = build_script_plan(args)
    run_status = {}

    for idx, (script_name, description, script_args, skipped) in enumerate(plan, 1):
        if skipped:
            logger.warning("[%d/4] %s - SKIPPED", idx, description)
            run_status[script_name] = None
            continue
        logger.info("\n[%d/4] %s", idx, description)
        ok = run_script(
            script_name=script_name,
            script_args=script_args,
            python_bin=args.python_bin,
            timeout_seconds=args.timeout_seconds,
        )
        run_status[script_name] = ok
        if not ok:
            logger.warning("⚠ %s failed or timed out", script_name)

    logger.info("\nConsolidating results...")
    consolidated = consolidate_results(include_seed=not args.no_seed_ingest)
    consolidated.to_csv(REPORTS_DIR / "CONSOLIDATED_EDGE_CANDIDATES.csv", index=False)
    logger.info("Saved: reports/CONSOLIDATED_EDGE_CANDIDATES.csv")

    generate_executive_report(consolidated)

    logger.info("\nRun status:")
    for script_name, ok in run_status.items():
        logger.info("  %s: %s", script_name, "SKIPPED" if ok is None else ("OK" if ok else "FAILED"))

    logger.info("\nCompleted at: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()

