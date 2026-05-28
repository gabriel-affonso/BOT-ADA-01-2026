#!/usr/bin/env python3
"""
17_orchestrate_top20_edge_scan.py

Batch orchestrator for running the full Phase-1 edge scan pipeline across the top crypto pairs.

It is designed to:
- run data download / feature generation / context enrichment / labeling / family scanning per symbol;
- skip steps whose expected outputs already exist, unless --force is used;
- continue after failures;
- write per-symbol logs;
- consolidate scanner outputs into one master CSV.

Assumptions based on the current BOT ADA project structure:
- 01_download_binance_klines.py downloads klines for a symbol/timeframe.
- 02_build_features.py builds base features.
- 06_resample_timeframes.py creates 3m/5m/15m datasets.
- 07_build_multitimeframe_context.py creates context-enriched datasets.
- 08_build_labels.py or equivalent creates labeled datasets.
- 16_scan_strategy_families.py runs the Phase-1 strategy-family scanner.

Because exact argument names may differ in your local scripts, this orchestrator centralizes commands
in build_commands_for_symbol(). Adjust only that function if needed.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_TOP20 = [
    "BTCUSDC",
    "ETHUSDC",
    "SOLUSDC",
    "BNBUSDC",
    "XRPUSDC",
    "DOGEUSDC",
    "ADAUSDC",
    "AVAXUSDC",
    "LINKUSDC",
    "TRXUSDC",
    "DOTUSDC",
    "LTCUSDC",
    "BCHUSDC",
    "UNIUSDC",
    "ATOMUSDC",
    "ETCUSDC",
    "FILUSDC",
    "ICPUSDC",
    "NEARUSDC",
    "APTUSDC",
]


@dataclass(frozen=True)
class Step:
    name: str
    command: list[str]
    expected_outputs: list[Path]
    required: bool = True


@dataclass
class StepResult:
    symbol: str
    timeframe: str
    step: str
    status: str
    returncode: int | None
    seconds: float
    log_file: str
    command: str


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "orchestrator.log", encoding="utf-8"),
        ],
    )


def run_command(command: list[str], log_file: Path, cwd: Path, env: dict[str, str] | None = None) -> tuple[int, float]:
    start = time.time()
    log_file.parent.mkdir(parents=True, exist_ok=True)

    logging.info("Running: %s", " ".join(command))
    with log_file.open("w", encoding="utf-8") as f:
        f.write("COMMAND:\n")
        f.write(" ".join(command) + "\n\n")
        f.flush()

        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )

        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            f.write(line)

        returncode = proc.wait()

    seconds = time.time() - start
    return returncode, seconds


def outputs_exist(paths: Iterable[Path]) -> bool:
    paths = list(paths)
    return bool(paths) and all(p.exists() and p.stat().st_size > 0 for p in paths)


def safe_symbol(symbol: str) -> str:
    return symbol.lower()


def build_commands_for_symbol(
    *,
    project_dir: Path,
    python_bin: str,
    symbol: str,
    timeframe: str,
    start: str,
    end: str,
    fee: float,
    slippage: float,
    min_trades: int,
    scan_profile: str,
    context_symbol: str,
    families: str | None,
    train_days: int,
    valid_days: int,
    test_days: int,
    step_days: int,
    min_profit_factor: float,
    min_positive_fold_ratio: float,
    min_net_expectancy: float,
    max_folds: int | None,
    max_hypotheses: int | None,
) -> list[Step]:
    """
    Adjust this function if your local script argument names differ.

    The expected output paths are intentionally conservative. If your scripts save different filenames,
    update them here so skip/resume works correctly.
    """

    s = safe_symbol(symbol)
    context_symbol = context_symbol.upper()

    raw_1m = project_dir / "data" / "raw" / "binance" / "spot" / symbol / "1m" / f"{symbol}_1m_klines.parquet"
    raw_tf = project_dir / "data" / "raw" / "binance" / "spot" / symbol / timeframe / f"{symbol}_{timeframe}_klines.parquet"
    context_raw_tf = project_dir / "data" / "raw" / "binance" / "spot" / context_symbol / timeframe / f"{context_symbol}_{timeframe}_klines.parquet"
    features_tf = project_dir / "data" / "features" / f"{s}_{timeframe}_features.parquet"
    feature_cols_tf = project_dir / "data" / "features" / f"{s}_{timeframe}_features_feature_columns.txt"
    labeled_tf = project_dir / "data" / "labels" / f"{s}_{timeframe}_labeled.parquet"
    model_cols_tf = project_dir / "data" / "labels" / f"{s}_{timeframe}_model_columns.txt"

    # Common report directory for this symbol/timeframe/profile.
    report_dir = project_dir / "reports" / f"strategy_family_scan_{scan_profile}_{s}_{timeframe}"
    candidates_csv = report_dir / "edge_candidates.csv"
    scan_results_csv = report_dir / "strategy_family_scan_results.csv"
    nested_selection_csv = report_dir / "strategy_family_nested_selection.csv"
    family_candidates_csv = report_dir / "edge_family_candidates.csv"

    scanner_command = [
        python_bin,
        "16_scan_strategy_families.py",
        "--features",
        str(labeled_tf),
        "--timeframe",
        timeframe,
        "--output-dir",
        str(report_dir),
        "--roundtrip-fee",
        str(fee),
        "--slippage",
        str(slippage),
        "--min-trades",
        str(min_trades),
        "--min-profit-factor",
        str(min_profit_factor),
        "--min-positive-fold-ratio",
        str(min_positive_fold_ratio),
        "--min-net-expectancy",
        str(min_net_expectancy),
        "--train-days",
        str(train_days),
        "--valid-days",
        str(valid_days),
        "--test-days",
        str(test_days),
        "--step-days",
        str(step_days),
        "--end",
        end,
    ]
    if families:
        scanner_command.extend(["--families", families])
    if max_folds is not None:
        scanner_command.extend(["--max-folds", str(max_folds)])
    if max_hypotheses is not None:
        scanner_command.extend(["--max-hypotheses", str(max_hypotheses)])

    # ------------------------------------------------------------------
    # IMPORTANT:
    # If your actual scripts use different flags, modify only this block.
    # ------------------------------------------------------------------
    return [
        Step(
            name="download_1m",
            command=[
                python_bin,
                "01_download_binance_klines.py",
                "--symbol",
                symbol,
                "--interval",
                "1m",
                "--start",
                start,
                "--end",
                end,
                "--out-dir",
                str(project_dir / "data"),
            ],
            expected_outputs=[raw_1m],
        ),
        Step(
            name="resample_timeframes",
            command=[
                python_bin,
                "06_resample_timeframes.py",
                "--symbols",
                symbol,
                "--timeframes",
                "3m,5m,15m",
                "--base-dir",
                str(project_dir / "data" / "raw" / "binance" / "spot"),
            ],
            expected_outputs=[
                project_dir / "data" / "raw" / "binance" / "spot" / symbol / "3m" / f"{symbol}_3m_klines.parquet",
                project_dir / "data" / "raw" / "binance" / "spot" / symbol / "5m" / f"{symbol}_5m_klines.parquet",
                project_dir / "data" / "raw" / "binance" / "spot" / symbol / "15m" / f"{symbol}_15m_klines.parquet",
            ],
        ),
        Step(
            name="build_features_labels",
            command=[
                python_bin,
                "07_build_features_multiframe_base.py",
                "--symbols",
                symbol,
                "--context-symbol",
                context_symbol,
                "--timeframes",
                timeframe,
                "--base-dir",
                str(project_dir / "data" / "raw" / "binance" / "spot"),
                "--features-dir",
                str(project_dir / "data" / "features"),
                "--labels-dir",
                str(project_dir / "data" / "labels"),
                "--feature-module",
                str(project_dir / "02_build_features.py"),
                "--label-module",
                str(project_dir / "03_build_labels.py"),
                "--start",
                start,
                "--end",
                end,
                "--roundtrip-fee",
                str(fee),
                "--slippage",
                str(slippage),
            ],
            expected_outputs=[raw_tf, context_raw_tf, features_tf, feature_cols_tf, labeled_tf, model_cols_tf],
        ),
        Step(
            name="scan_strategy_families",
            command=scanner_command,
            expected_outputs=[scan_results_csv, candidates_csv, nested_selection_csv, family_candidates_csv],
        ),
    ]


def append_step_result(path: Path, result: StepResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "timeframe",
                "step",
                "status",
                "returncode",
                "seconds",
                "log_file",
                "command",
            ],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(result.__dict__)


def consolidate_reports(project_dir: Path, output_csv: Path, scan_profile: str | None = None) -> None:
    report_root = project_dir / "reports"
    pattern = f"strategy_family_scan_{scan_profile}_*/*edge_candidates.csv" if scan_profile else "strategy_family_scan_*/*edge_candidates.csv"
    files = sorted(report_root.glob(pattern))

    frames = []
    for file in files:
        try:
            df = pd.read_csv(file)
            if df.empty:
                continue
            df["source_file"] = str(file)
            df["scan_dir"] = file.parent.name
            frames.append(df)
        except Exception as exc:  # noqa: BLE001
            logging.warning("Could not read %s: %s", file, exc)

    if not frames:
        logging.info("No non-empty edge candidate files found to consolidate.")
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame().to_csv(output_csv, index=False)
        return

    out = pd.concat(frames, ignore_index=True)

    sort_cols = [c for c in ["median_test_expectancy", "median_fold_expectancy", "score", "profit_factor"] if c in out.columns]
    if sort_cols:
        out = out.sort_values(sort_cols, ascending=False)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    logging.info("Saved consolidated report: %s rows=%s", output_csv, len(out))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run top-pair edge scanner pipeline.")
    parser.add_argument("--project-dir", default=".", help="Project root directory.")
    parser.add_argument("--python-bin", default=sys.executable, help="Python interpreter to use.")
    parser.add_argument("--symbols", default=",".join(DEFAULT_TOP20), help="Comma-separated symbols.")
    parser.add_argument("--context-symbol", default="BTCUSDC", help="Market context symbol used for cross-asset features.")
    parser.add_argument("--timeframes", default="5m,15m", help="Comma-separated timeframes to scan.")
    parser.add_argument("--start", default="2023-12-01", help="Start date for download/build steps.")
    parser.add_argument("--end", default="2026-02-01", help="End date for scan/download.")
    parser.add_argument("--fee", type=float, default=0.0010, help="Roundtrip fee assumption.")
    parser.add_argument("--slippage", type=float, default=0.0002, help="Slippage assumption.")
    parser.add_argument("--min-trades", type=int, default=200, help="Minimum trades per hypothesis/fold rule.")
    parser.add_argument("--min-profit-factor", type=float, default=1.15, help="Minimum aggregate profit factor for candidates.")
    parser.add_argument("--min-positive-fold-ratio", type=float, default=0.50, help="Minimum positive temporal test-fold ratio.")
    parser.add_argument("--min-net-expectancy", type=float, default=0.0, help="Minimum median net expectancy per fold.")
    parser.add_argument("--families", default=None, help="Optional comma-separated strategy families for scanner.")
    parser.add_argument("--train-days", type=int, default=180, help="Temporal fold train window length.")
    parser.add_argument("--valid-days", type=int, default=30, help="Temporal fold validation window length.")
    parser.add_argument("--test-days", type=int, default=30, help="Temporal fold test window length.")
    parser.add_argument("--step-days", type=int, default=30, help="Temporal fold step length.")
    parser.add_argument("--max-folds", type=int, default=None, help="Optional cap for quick validation runs.")
    parser.add_argument("--max-hypotheses", type=int, default=None, help="Optional balanced cap for quick validation runs.")
    parser.add_argument("--scan-profile", default="net", help="Name used in output dirs.")
    parser.add_argument("--force", action="store_true", help="Re-run even when expected outputs exist.")
    parser.add_argument("--stop-on-error", action="store_true", help="Stop entire batch on first failed required step.")
    parser.add_argument("--only-scan", action="store_true", help="Skip download/features/labels and run only scanner step.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    project_dir = Path(args.project_dir).expanduser().resolve()
    log_dir = project_dir / "logs" / "top20_edge_orchestrator"
    setup_logging(log_dir)

    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    timeframes = [x.strip() for x in args.timeframes.split(",") if x.strip()]

    manifest_path = project_dir / "reports" / "top20_edge_orchestrator_manifest.csv"
    consolidated_path = project_dir / "reports" / "top20_edge_candidates_consolidated.csv"

    logging.info("Project dir: %s", project_dir)
    logging.info("Python bin: %s", args.python_bin)
    logging.info("Symbols: %s", symbols)
    logging.info("Context symbol: %s", args.context_symbol.upper())
    logging.info("Timeframes: %s", timeframes)
    logging.info("Costs: fee=%s slippage=%s", args.fee, args.slippage)
    logging.info(
        "Temporal CV: train=%sd valid=%sd test=%sd step=%sd max_folds=%s max_hypotheses=%s",
        args.train_days,
        args.valid_days,
        args.test_days,
        args.step_days,
        args.max_folds,
        args.max_hypotheses,
    )

    failures = 0

    for symbol in symbols:
        for timeframe in timeframes:
            logging.info("========== %s %s ==========" , symbol, timeframe)
            steps = build_commands_for_symbol(
                project_dir=project_dir,
                python_bin=args.python_bin,
                symbol=symbol,
                timeframe=timeframe,
                start=args.start,
                end=args.end,
                fee=args.fee,
                slippage=args.slippage,
                min_trades=args.min_trades,
                scan_profile=args.scan_profile,
                context_symbol=args.context_symbol,
                families=args.families,
                train_days=args.train_days,
                valid_days=args.valid_days,
                test_days=args.test_days,
                step_days=args.step_days,
                min_profit_factor=args.min_profit_factor,
                min_positive_fold_ratio=args.min_positive_fold_ratio,
                min_net_expectancy=args.min_net_expectancy,
                max_folds=args.max_folds,
                max_hypotheses=args.max_hypotheses,
            )

            if args.only_scan:
                steps = [s for s in steps if s.name == "scan_strategy_families"]

            for step in steps:
                log_file = log_dir / f"{symbol}_{timeframe}_{step.name}.log"
                command_str = " ".join(step.command)

                if not args.force and outputs_exist(step.expected_outputs):
                    logging.info("Skipping %s %s %s; outputs already exist.", symbol, timeframe, step.name)
                    append_step_result(
                        manifest_path,
                        StepResult(symbol, timeframe, step.name, "skipped", None, 0.0, str(log_file), command_str),
                    )
                    continue

                if args.dry_run:
                    logging.info("DRY RUN | %s", command_str)
                    append_step_result(
                        manifest_path,
                        StepResult(symbol, timeframe, step.name, "dry_run", None, 0.0, str(log_file), command_str),
                    )
                    continue

                rc, seconds = run_command(step.command, log_file, cwd=project_dir)
                # For steps with no expected outputs (skip steps), rc=0 means success
                # For steps with expected outputs, also verify outputs exist
                status = "ok" if (rc == 0 and (len(step.expected_outputs) == 0 or outputs_exist(step.expected_outputs))) else "failed"

                append_step_result(
                    manifest_path,
                    StepResult(symbol, timeframe, step.name, status, rc, seconds, str(log_file), command_str),
                )

                if status != "ok":
                    failures += 1
                    logging.error("Step failed: symbol=%s timeframe=%s step=%s rc=%s", symbol, timeframe, step.name, rc)
                    if args.stop_on_error and step.required:
                        consolidate_reports(project_dir, consolidated_path, args.scan_profile)
                        return 1
                    break

            consolidate_reports(project_dir, consolidated_path, args.scan_profile)

    logging.info("Finished. failures=%s", failures)
    consolidate_reports(project_dir, consolidated_path, args.scan_profile)
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
