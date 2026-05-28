#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
27_validate_watch_candidates_execution.py

Execution-aware validation for WATCH candidates from script 26.
It reconstructs candidate signals, joins them to anchor-timeframe OHLC, and
simulates next-candle entries with TP/SL, fees, slippage, spread, entry delays,
and conservative same-candle collision handling.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    interval_to_minutes,
    load_numbered_module,
    max_drawdown_from_returns,
    profit_factor,
    setup_logging,
)


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
INPUT_DIR = REPORTS_DIR / "deep_edge_validation"
OUTPUT_DIR = REPORTS_DIR / "watch_execution_validation"

logger = logging.getLogger(__name__)

deep_mod = load_numbered_module(PROJECT_ROOT / "26_deep_validate_edge_candidates.py", "deep_edge_validation_mod")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execution-aware validation for WATCH edge candidates.")
    parser.add_argument("--input-summary", type=str, default=str(INPUT_DIR / "deep_edge_validation_summary.csv"))
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--max-rows", type=int, default=160_000)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-models", type=int, default=5)
    parser.add_argument("--fees", type=str, default="0.0020,0.0030,0.0040,0.0050,0.0060")
    parser.add_argument("--slippages", type=str, default="0.0000,0.0002,0.0005")
    parser.add_argument("--spread-proxy", type=float, default=0.0)
    parser.add_argument("--entry-delays", type=str, default="1,2")
    parser.add_argument("--recent-fraction", type=float, default=0.25)
    parser.add_argument("--allow-overlap", action="store_true")
    return parser.parse_args()


def parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def candidate_from_summary(row: pd.Series) -> deep_mod.Candidate:
    return deep_mod.Candidate(
        candidate_id=str(row["candidate_id"]),
        source=str(row["source"]),
        symbol=str(row["symbol"]),
        timeframe=str(row["timeframe"]),
        label_config=str(row["label_config"]),
        strategy=str(row["strategy"]),
        dataset=f"{row['symbol']}_{row['timeframe']}",
        original_recommendation=str(row["original_recommendation"]),
        original_expectancy=float(row["original_expectancy"]),
    )


def anchor_timeframe(candidate: deep_mod.Candidate) -> str:
    return candidate.timeframe.split(",")[0].strip().lower()


def load_anchor_ohlc(candidate: deep_mod.Candidate, max_rows: int) -> pd.DataFrame:
    tf = anchor_timeframe(candidate)
    path = DATA_DIR / "labels" / f"{candidate.symbol.lower()}_{tf}_labeled.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if max_rows > 0 and len(df) > max_rows:
        df = df.tail(max_rows).copy()
    required = ["open", "high", "low", "close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = df[required].astype(float).copy()
    out.index = pd.to_datetime(out.index, utc=True)
    out = out.sort_index()
    return out


def resolve_execution_horizon_bars(candidate: deep_mod.Candidate) -> int:
    tf = anchor_timeframe(candidate)
    tf_minutes = interval_to_minutes(tf)
    label = candidate.label_config
    if label.startswith("family_"):
        family = label.replace("family_", "", 1)
        path = DATA_DIR / "labels" / f"{candidate.symbol.lower()}_{tf}_labeled.parquet"
        cols = pd.read_parquet(path, columns=[]).columns
        # Some parquet engines do not expose columns with columns=[] reliably.
        if len(cols) == 0:
            cols = pd.read_parquet(path).columns
        labels = []
        for col in cols:
            if not str(col).startswith("target_"):
                continue
            cfg = str(col).replace("target_", "", 1)
            if label_family(cfg) == family:
                labels.append(cfg)
        if not labels:
            raise ValueError(f"No anchor label found for {candidate.candidate_id}")
        label = sorted(labels, key=label_horizon_minutes)[0]
    horizon = label_horizon_minutes(label)
    return max(1, int(round(horizon / tf_minutes)))


def label_family(label_config: str) -> Optional[str]:
    m = re.match(r"(tp\d+_sl\d+)_h\d+", label_config)
    return m.group(1) if m else None


def label_horizon_minutes(label_config: str) -> int:
    m = re.match(r"tp\d+_sl\d+_h(\d+)", label_config)
    if not m:
        raise ValueError(f"Could not parse horizon from {label_config}")
    return int(m.group(1))


def build_execution_data(candidate: deep_mod.Candidate, args: argparse.Namespace) -> tuple[pd.DataFrame, int]:
    signals = (
        deep_mod.build_ensemble_signal(candidate, args)
        if candidate.source == "ensemble"
        else deep_mod.build_creative_signal(candidate, args)
    )
    ohlc = load_anchor_ohlc(candidate, args.max_rows)
    sig = signals.set_index("timestamp")[["probability", "threshold", "signal", "tp", "sl"]]
    data = ohlc.join(sig, how="left")
    data["has_signal"] = data["probability"].notna()
    data["signal"] = data["signal"].fillna(False).astype(bool)
    horizon_bars = resolve_execution_horizon_bars(candidate)
    return data, horizon_bars


def simulate_execution(
    candidate: deep_mod.Candidate,
    data: pd.DataFrame,
    horizon_bars: int,
    fee: float,
    slippage: float,
    spread_proxy: float,
    entry_delay: int,
    allow_overlap: bool,
) -> pd.DataFrame:
    opens = data["open"].to_numpy(float)
    highs = data["high"].to_numpy(float)
    lows = data["low"].to_numpy(float)
    closes = data["close"].to_numpy(float)
    signal_rows = np.flatnonzero(data["signal"].to_numpy(bool))
    next_available_i = 0
    trades: List[Dict[str, object]] = []

    for signal_i in signal_rows:
        if signal_i < next_available_i and not allow_overlap:
            continue
        row = data.iloc[signal_i]
        entry_i = signal_i + entry_delay
        if entry_i >= len(data):
            continue
        entry_ref = opens[entry_i]
        if not np.isfinite(entry_ref) or entry_ref <= 0:
            continue

        tp = float(row["tp"])
        sl = float(row["sl"])
        entry_price = entry_ref * (1.0 + slippage + spread_proxy / 2.0)
        tp_price = entry_price * (1.0 + tp)
        sl_price = entry_price * (1.0 - sl)

        max_exit_i = min(entry_i + horizon_bars, len(data) - 1)
        exit_i = max_exit_i
        exit_ref = closes[max_exit_i]
        exit_reason = "time_stop"

        for i in range(entry_i, max_exit_i + 1):
            tp_hit = highs[i] >= tp_price
            sl_hit = lows[i] <= sl_price
            if sl_hit:
                exit_i = i
                exit_ref = sl_price
                exit_reason = "sl_same_candle" if tp_hit else "sl"
                break
            if tp_hit:
                exit_i = i
                exit_ref = tp_price
                exit_reason = "tp"
                break

        exit_price = exit_ref * (1.0 - slippage - spread_proxy / 2.0)
        net_return = exit_price / entry_price - 1.0 - fee
        trades.append(
            {
                "candidate_id": candidate.candidate_id,
                "symbol": candidate.symbol,
                "timeframe": candidate.timeframe,
                "label_config": candidate.label_config,
                "strategy": candidate.strategy,
                "fee_roundtrip": fee,
                "slippage": slippage,
                "spread_proxy": spread_proxy,
                "entry_delay": entry_delay,
                "signal_timestamp": data.index[signal_i],
                "entry_timestamp": data.index[entry_i],
                "exit_timestamp": data.index[exit_i],
                "signal_probability": float(row["probability"]),
                "threshold": float(row["threshold"]),
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "net_return": float(net_return),
                "exit_reason": exit_reason,
                "holding_bars": int(exit_i - entry_i + 1),
                "month": str(pd.Timestamp(data.index[signal_i]).to_period("M")),
            }
        )
        if not allow_overlap:
            next_available_i = exit_i + 1

    return pd.DataFrame(trades)


def summarize(trades: pd.DataFrame, candidate: deep_mod.Candidate, data_rows: int, recent_fraction: float) -> Dict[str, object]:
    returns = trades["net_return"].to_numpy(float) if not trades.empty else np.array([], dtype=float)
    recent_cut = trades["signal_timestamp"].quantile(1.0 - recent_fraction) if not trades.empty else None
    recent = trades[trades["signal_timestamp"] >= recent_cut] if recent_cut is not None else trades
    recent_returns = recent["net_return"].to_numpy(float) if not recent.empty else np.array([], dtype=float)
    monthly = monthly_summary(trades)
    positive_month_ratio = float((monthly["expectancy"] > 0).mean()) if len(monthly) else 0.0
    top5_concentration = profit_concentration(returns)
    expectancy = float(returns.mean()) if len(returns) else 0.0
    pf = profit_factor(returns)
    recent_expectancy = float(recent_returns.mean()) if len(recent_returns) else 0.0

    decision, reasons = classify_execution(
        trades=len(returns),
        expectancy=expectancy,
        pf=pf,
        recent_trades=len(recent_returns),
        recent_expectancy=recent_expectancy,
        positive_month_ratio=positive_month_ratio,
        top5_concentration=top5_concentration,
    )

    return {
        "candidate_id": candidate.candidate_id,
        "symbol": candidate.symbol,
        "timeframe": candidate.timeframe,
        "label_config": candidate.label_config,
        "strategy": candidate.strategy,
        "fee_roundtrip": float(trades["fee_roundtrip"].iloc[0]) if not trades.empty else np.nan,
        "slippage": float(trades["slippage"].iloc[0]) if not trades.empty else np.nan,
        "entry_delay": int(trades["entry_delay"].iloc[0]) if not trades.empty else np.nan,
        "trades": len(returns),
        "win_rate": float((returns > 0).mean()) if len(returns) else 0.0,
        "expectancy": expectancy,
        "profit_factor": pf,
        "total_return_units": float(returns.sum()) if len(returns) else 0.0,
        "max_drawdown_units": max_drawdown_from_returns(returns),
        "months": int(len(monthly)),
        "positive_month_ratio": positive_month_ratio,
        "recent_trades": len(recent_returns),
        "recent_expectancy": recent_expectancy,
        "recent_profit_factor": profit_factor(recent_returns),
        "top5_profit_concentration": top5_concentration,
        "exit_tp_ratio": float((trades["exit_reason"] == "tp").mean()) if not trades.empty else 0.0,
        "exit_sl_ratio": float(trades["exit_reason"].astype(str).str.startswith("sl").mean()) if not trades.empty else 0.0,
        "exit_time_ratio": float((trades["exit_reason"] == "time_stop").mean()) if not trades.empty else 0.0,
        "decision": decision,
        "reasons": "; ".join(reasons),
        "data_rows": data_rows,
    }


def monthly_summary(trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if trades.empty:
        return pd.DataFrame(columns=["month", "trades", "expectancy", "profit_factor", "total_return_units"])
    for month, group in trades.groupby("month"):
        returns = group["net_return"].to_numpy(float)
        rows.append(
            {
                "month": month,
                "trades": len(returns),
                "expectancy": float(returns.mean()) if len(returns) else 0.0,
                "profit_factor": profit_factor(returns),
                "total_return_units": float(returns.sum()) if len(returns) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def profit_concentration(returns: np.ndarray) -> float:
    positives = returns[returns > 0]
    gross = positives.sum()
    if gross <= 0:
        return 0.0
    return float(np.sort(positives)[-5:].sum() / gross)


def classify_execution(
    trades: int,
    expectancy: float,
    pf: float,
    recent_trades: int,
    recent_expectancy: float,
    positive_month_ratio: float,
    top5_concentration: float,
) -> tuple[str, List[str]]:
    reasons = []
    if trades < 60:
        reasons.append(f"too few execution trades: {trades} < 60")
    if expectancy <= 0:
        reasons.append(f"execution expectancy not positive: {expectancy:.6f}")
    if pf < 1.05:
        reasons.append(f"execution PF below 1.05: {pf:.3f}")
    if recent_trades == 0:
        reasons.append("no recent execution trades")
    elif recent_expectancy <= 0:
        reasons.append(f"recent execution expectancy not positive: {recent_expectancy:.6f}")
    if positive_month_ratio < 0.45:
        reasons.append(f"positive month ratio too low: {positive_month_ratio:.2f}")
    if top5_concentration > 0.50:
        reasons.append(f"profit concentration too high: {top5_concentration:.2f}")
    if reasons:
        return "REJECT", reasons
    if trades >= 150 and expectancy > 0.0005 and pf >= 1.15 and positive_month_ratio >= 0.55:
        return "GO", ["passes execution validation thresholds"]
    return "WATCH", ["passes minimum execution filters, but not GO thresholds"]


def render_report(summary: pd.DataFrame, output_dir: Path) -> None:
    base = summary[
        (summary["fee_roundtrip"] == summary["fee_roundtrip"].min())
        & (summary["slippage"] == summary["slippage"].min())
        & (summary["entry_delay"] == summary["entry_delay"].min())
    ].copy()
    rank = {"GO": 0, "WATCH": 1, "REJECT": 2}
    base["_rank"] = base["decision"].map(rank).fillna(9)
    base = base.sort_values(["_rank", "expectancy"], ascending=[True, False])

    lines = [
        "=" * 80,
        "WATCH CANDIDATE EXECUTION VALIDATION REPORT",
        "=" * 80,
        "",
        f"Candidates: {summary['candidate_id'].nunique()}",
        f"Scenario rows: {len(summary)}",
        "",
        "BASE SCENARIO",
        "-" * 80,
    ]
    for _, row in base.iterrows():
        lines.append(
            f"{row['decision']:6s} | {row['candidate_id']} | trades={int(row['trades'])} "
            f"exp={row['expectancy']:.6f} pf={row['profit_factor']:.3f} "
            f"recent_exp={row['recent_expectancy']:.6f} pos_months={row['positive_month_ratio']:.2f}"
        )
        lines.append(f"         reasons: {row['reasons']}")

    lines.extend(["", "WORST COST/DELAY SCENARIO", "-" * 80])
    worst = summary.sort_values(["candidate_id", "fee_roundtrip", "slippage", "entry_delay"]).groupby("candidate_id").tail(1)
    for _, row in worst.iterrows():
        lines.append(
            f"{row['candidate_id']} | fee={row['fee_roundtrip']:.4f} slip={row['slippage']:.4f} "
            f"delay={int(row['entry_delay'])} trades={int(row['trades'])} exp={row['expectancy']:.6f} "
            f"pf={row['profit_factor']:.3f} decision={row['decision']}"
        )

    (output_dir / "WATCH_EXECUTION_VALIDATION_REPORT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup_logging()
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)
    summary_path = Path(args.input_summary)
    deep_summary = pd.read_csv(summary_path)
    watch = deep_summary[deep_summary["decision"] == "WATCH"].copy()
    if watch.empty:
        raise SystemExit("No WATCH candidates found. Run 26_deep_validate_edge_candidates.py first.")

    fees = parse_float_list(args.fees)
    slippages = parse_float_list(args.slippages)
    entry_delays = parse_int_list(args.entry_delays)
    all_trades = []
    all_summary = []
    all_monthly = []

    for _, row in watch.iterrows():
        candidate = candidate_from_summary(row)
        logger.info("Rebuilding signal: %s", candidate.candidate_id)
        data, horizon_bars = build_execution_data(candidate, args)
        logger.info("  anchor=%s horizon_bars=%d", anchor_timeframe(candidate), horizon_bars)
        for fee in fees:
            for slip in slippages:
                for delay in entry_delays:
                    trades = simulate_execution(
                        candidate=candidate,
                        data=data,
                        horizon_bars=horizon_bars,
                        fee=fee,
                        slippage=slip,
                        spread_proxy=args.spread_proxy,
                        entry_delay=delay,
                        allow_overlap=args.allow_overlap,
                    )
                    all_trades.append(trades)
                    row_summary = summarize(trades, candidate, len(data), args.recent_fraction)
                    all_summary.append(row_summary)
                    monthly = monthly_summary(trades)
                    if not monthly.empty:
                        monthly.insert(0, "candidate_id", candidate.candidate_id)
                        monthly.insert(1, "fee_roundtrip", fee)
                        monthly.insert(2, "slippage", slip)
                        monthly.insert(3, "entry_delay", delay)
                        all_monthly.append(monthly)
                    logger.info(
                        "  fee=%.4f slip=%.4f delay=%d %s trades=%d exp=%.6f pf=%.3f",
                        fee,
                        slip,
                        delay,
                        row_summary["decision"],
                        row_summary["trades"],
                        row_summary["expectancy"],
                        row_summary["profit_factor"],
                    )

    summary_df = pd.DataFrame(all_summary)
    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    monthly_df = pd.concat(all_monthly, ignore_index=True) if all_monthly else pd.DataFrame()
    summary_df.to_csv(output_dir / "watch_execution_validation_summary.csv", index=False)
    trades_df.to_csv(output_dir / "watch_execution_validation_trades.csv", index=False)
    monthly_df.to_csv(output_dir / "watch_execution_validation_monthly.csv", index=False)
    render_report(summary_df, output_dir)
    logger.info("Saved outputs under %s", output_dir)


if __name__ == "__main__":
    main()
