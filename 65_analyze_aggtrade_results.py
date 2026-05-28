#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Analyze aggTrade flow backtest outputs and write an honest research report.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from edge_research_utils import ensure_dir, max_drawdown_from_returns, profit_factor, setup_logging, sharpe_like


def metrics(group: pd.DataFrame) -> dict:
    returns = group["net_return"].to_numpy(float)
    if len(returns) == 0:
        return {}
    sorted_abs = np.sort(np.abs(returns))[::-1]
    top5_abs_share = float(sorted_abs[: max(1, int(len(sorted_abs) * 0.05))].sum() / (np.abs(returns).sum() + 1e-12))
    elapsed_days = np.nan
    exposure = np.nan
    if "entry_timestamp" in group.columns and len(group) > 1:
        start = pd.to_datetime(group["entry_timestamp"], utc=True).min()
        end = pd.to_datetime(group["exit_timestamp"], utc=True).max()
        elapsed_days = max(float((end - start).total_seconds() / 86400.0), 1.0 / 86400.0)
        exposure = float(group["holding_seconds"].sum() / max((end - start).total_seconds(), 1.0))
    return {
        "trades": int(len(group)),
        "trades_per_day": float(len(group) / elapsed_days) if np.isfinite(elapsed_days) else np.nan,
        "exposure": exposure,
        "net_expectancy": float(np.mean(returns)),
        "median_net_return": float(np.median(returns)),
        "win_rate": float((returns > 0).mean()),
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
        "sharpe_like": sharpe_like(returns),
        "total_net_return": float(np.sum(returns)),
        "top5_abs_return_share": top5_abs_share,
        "avg_holding_seconds": float(group["holding_seconds"].mean()),
    }


def grouped_metrics(trades: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    rows = []
    for keys, group in trades.groupby(cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(cols, keys))
        row.update(metrics(group))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(cols) if rows else pd.DataFrame()


def slippage_sensitivity(trades: pd.DataFrame, extra_bps_values: List[float]) -> pd.DataFrame:
    rows = []
    for extra in extra_bps_values:
        tmp = trades.copy()
        tmp["net_return"] = tmp["net_return"] - 2.0 * extra / 10_000.0
        row = {"extra_one_way_slippage_bps": extra}
        row.update(metrics(tmp))
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_flags(summary: pd.DataFrame) -> dict:
    test = summary[summary.get("split", "") == "test"].copy() if "split" in summary.columns else pd.DataFrame()
    if test.empty:
        return {"has_test_trades": False, "candidate_count": 0}
    candidates = test[
        (test["trades"] >= 30)
        & (test["net_expectancy"] > 0)
        & (test["profit_factor"] > 1.05)
        & (test["top5_abs_return_share"] < 0.50)
    ].copy()
    return {
        "has_test_trades": True,
        "candidate_count": int(len(candidates)),
        "best_candidates": candidates.sort_values("net_expectancy", ascending=False).head(10).to_dict("records"),
    }


def table_text(df: pd.DataFrame) -> str:
    if df.empty:
        return "No data."
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def write_report(
    trades: pd.DataFrame,
    summary: pd.DataFrame,
    by_month: pd.DataFrame,
    by_hour: pd.DataFrame,
    sensitivity: pd.DataFrame,
    out_path: Path,
) -> None:
    flags = robustness_flags(summary)
    lines = [
        "# AggTrade Flow Backtest Report",
        "",
        "## Executive conclusion",
        "",
    ]
    if trades.empty:
        lines += [
            "No trades were generated. This is not evidence against the hypothesis; it means the current data/rules did not produce accepted signals.",
            "",
        ]
    elif flags["candidate_count"] == 0:
        lines += [
            "No strategy family currently passes a minimal net-edge screen on the test split.",
            "The default conclusion is: continue research, but do not paper trade this yet except as instrumentation.",
            "",
        ]
    else:
        lines += [
            f"{flags['candidate_count']} candidate rows passed the minimal test screen.",
            "Treat them as watch candidates only until they survive fresh forward data and harsher cost assumptions.",
            "",
        ]

    lines += [
        "Minimal screen used here: at least 30 test trades, positive net expectancy, profit factor above 1.05, and top 5% absolute-return share below 50%.",
        "",
        "## Overall metrics",
        "",
    ]
    overall = metrics(trades) if not trades.empty else {}
    for key, value in overall.items():
        lines.append(f"- {key}: {value}")

    lines += ["", "## Best test rows", ""]
    if not summary.empty and "split" in summary.columns:
        best = summary[summary["split"] == "test"].sort_values("net_expectancy", ascending=False).head(10)
        if best.empty:
            lines.append("No test-split trades.")
        else:
            lines.append(table_text(best))

    lines += ["", "## Slippage sensitivity", ""]
    lines.append(table_text(sensitivity) if not sensitivity.empty else "No sensitivity data.")

    lines += ["", "## Robustness notes", ""]
    if not by_month.empty:
        month_positive_share = float((by_month["net_expectancy"] > 0).mean())
        lines.append(f"- Positive month-group share: {month_positive_share:.3f}")
    if not by_hour.empty:
        hour_positive_share = float((by_hour["net_expectancy"] > 0).mean())
        lines.append(f"- Positive hour-group share: {hour_positive_share:.3f}")
    if trades.empty:
        lines.append("- Outlier dependency: not applicable.")
    else:
        top_share = metrics(trades)["top5_abs_return_share"]
        lines.append(f"- Top 5% absolute-return share: {top_share:.3f}")
        lines.append("- If this share is high, any apparent edge may depend on a few outliers.")

    lines += [
        "",
        "## Paper trading readiness",
        "",
        "The setup is paper-tradable only after continuous websocket collection is stable, gap reports are clean, and the chosen candidate is frozen before forward testing.",
        "Short signals are analytical only for spot unless the execution venue supports short exposure.",
        "",
        "## Next steps",
        "",
        "1. Backfill at least several weeks for SOLUSDC and BTCUSDC.",
        "2. Run feature, label, backtest, and analysis scripts without changing test thresholds.",
        "3. Freeze at most one candidate per family from train/validation only.",
        "4. Run forward paper collection for 2-4 weeks and compare fills against the same event-driven assumptions.",
        "5. Reject candidates that fail under 2x slippage or depend on one symbol/month.",
        "",
    ]
    ensure_dir(out_path.parent)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze aggTrade flow backtest results.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--trades", type=Path, default=None)
    parser.add_argument("--output-report", type=Path, default=Path("AGGTRADE_BACKTEST_REPORT.md"))
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    trades_path = args.trades or args.data_dir / "reports" / "aggtrade_flow_backtest_trades.csv"
    if trades_path.exists():
        try:
            trades = pd.read_csv(trades_path)
        except EmptyDataError:
            trades = pd.DataFrame()
    else:
        trades = pd.DataFrame()
    if not trades.empty:
        trades["signal_timestamp"] = pd.to_datetime(trades["signal_timestamp"], utc=True, format="mixed")
        trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"], utc=True, format="mixed")
        trades["exit_timestamp"] = pd.to_datetime(trades["exit_timestamp"], utc=True, format="mixed")
        trades["month"] = trades["entry_timestamp"].dt.strftime("%Y-%m")
        trades["hour"] = trades["entry_timestamp"].dt.hour
        trades["volatility_bucket"] = pd.qcut(
            trades["signal_volume_zscore"].rank(method="first"),
            q=min(4, max(1, len(trades) // 20)),
            labels=False,
            duplicates="drop",
        )
    summary = grouped_metrics(trades, ["symbol", "window", "family", "side", "split"]) if not trades.empty else pd.DataFrame()
    by_month = grouped_metrics(trades, ["symbol", "family", "month"]) if not trades.empty else pd.DataFrame()
    by_hour = grouped_metrics(trades, ["symbol", "family", "hour"]) if not trades.empty else pd.DataFrame()
    by_vol = grouped_metrics(trades, ["symbol", "family", "volatility_bucket"]) if not trades.empty else pd.DataFrame()
    sensitivity = slippage_sensitivity(trades, [0.0, 1.0, 2.0, 5.0, 10.0]) if not trades.empty else pd.DataFrame()

    out_dir = args.data_dir / "reports"
    ensure_dir(out_dir)
    summary.to_csv(out_dir / "aggtrade_flow_analysis_summary.csv", index=False)
    by_month.to_csv(out_dir / "aggtrade_flow_by_month.csv", index=False)
    by_hour.to_csv(out_dir / "aggtrade_flow_by_hour.csv", index=False)
    by_vol.to_csv(out_dir / "aggtrade_flow_by_volatility_bucket.csv", index=False)
    sensitivity.to_csv(out_dir / "aggtrade_flow_slippage_sensitivity.csv", index=False)
    write_report(trades, summary, by_month, by_hour, sensitivity, args.output_report)


if __name__ == "__main__":
    main()
