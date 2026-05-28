#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtest aggTrade microstructure entries with wider exits and stricter filters.

This is a second-stage diagnostic after the first flow strategies showed weak
gross signal but no net edge under market-order spot costs. The script keeps
the same event-driven execution model, but tests:

- wider TP/SL/timeout profiles;
- stricter signal severity filters;
- gross, low-cost, and default-cost scenarios;
- train/valid/test reporting without selecting thresholds on test.

Output:
    data/aggtrades/reports/aggtrade_wide_exit_trades.csv
    data/aggtrades/reports/aggtrade_wide_exit_summary.csv
    data/aggtrades/reports/aggtrade_wide_exit_selected_candidates.csv
    AGGTRADE_WIDE_EXIT_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    load_numbered_module,
    max_drawdown_from_returns,
    profit_factor,
    setup_logging,
    sharpe_like,
)


DEFAULT_SYMBOLS = ["SOLUSDC", "BTCUSDC"]
DEFAULT_WINDOWS = ["5s", "10s", "30s", "60s", "180s"]


@dataclass(frozen=True)
class FilterProfile:
    name: str
    min_delta_z: float
    min_volume_z: float
    imbalance_quantile: float
    burst_quantile: float
    absorption_quantile: float
    max_absorption_move_bps: float


@dataclass(frozen=True)
class ExitProfile:
    name: str
    tp_bps: float
    sl_bps: float
    timeout_seconds: int


@dataclass(frozen=True)
class CostScenario:
    name: str
    fee_bps: float
    slippage_bps: float
    execution_delay_ms: int


def parse_csv(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def rolling_quantile(series: pd.Series, window: int, q: float, min_periods: int) -> pd.Series:
    return series.rolling(window, min_periods=min_periods).quantile(q).shift(1)


def enrich_thresholds(features: pd.DataFrame, baseline_windows: int) -> pd.DataFrame:
    out = features.copy()
    min_periods = max(20, baseline_windows // 5)
    out["buy_imbalance_q95"] = rolling_quantile(out["imbalance"], baseline_windows, 0.95, min_periods)
    out["buy_imbalance_q99"] = rolling_quantile(out["imbalance"], baseline_windows, 0.99, min_periods)
    out["sell_imbalance_q05"] = rolling_quantile(out["imbalance"], baseline_windows, 0.05, min_periods)
    out["sell_imbalance_q01"] = rolling_quantile(out["imbalance"], baseline_windows, 0.01, min_periods)
    out["burst_q99"] = rolling_quantile(out["burst_score"], baseline_windows, 0.99, min_periods)
    out["absorption_q95"] = rolling_quantile(out["absorption_score"], baseline_windows, 0.95, min_periods)
    out["absorption_q99"] = rolling_quantile(out["absorption_score"], baseline_windows, 0.99, min_periods)
    return out


def split_name(ts: pd.Timestamp, train_end: pd.Timestamp, valid_end: pd.Timestamp) -> str:
    if ts < train_end:
        return "train"
    if ts < valid_end:
        return "valid"
    return "test"


def add_temporal_splits(features: pd.DataFrame, train_frac: float, valid_frac: float) -> pd.DataFrame:
    out = features.copy()
    start = out.index.min()
    end = out.index.max()
    span = end - start
    train_end = start + span * train_frac
    valid_end = start + span * (train_frac + valid_frac)
    out["split"] = [split_name(ts, train_end, valid_end) for ts in out.index]
    return out


def filter_profiles() -> List[FilterProfile]:
    return [
        FilterProfile(
            name="strict_95",
            min_delta_z=1.5,
            min_volume_z=1.0,
            imbalance_quantile=0.95,
            burst_quantile=0.95,
            absorption_quantile=0.95,
            max_absorption_move_bps=4.0,
        ),
        FilterProfile(
            name="extreme_99",
            min_delta_z=2.0,
            min_volume_z=1.5,
            imbalance_quantile=0.99,
            burst_quantile=0.99,
            absorption_quantile=0.99,
            max_absorption_move_bps=3.0,
        ),
    ]


def exit_profiles() -> List[ExitProfile]:
    return [
        ExitProfile("tp30_sl15_t300", 30.0, 15.0, 300),
        ExitProfile("tp50_sl25_t900", 50.0, 25.0, 900),
        ExitProfile("tp80_sl40_t1800", 80.0, 40.0, 1800),
    ]


def cost_scenarios() -> List[CostScenario]:
    return [
        CostScenario("gross_no_cost", 0.0, 0.0, 0),
        CostScenario("low_fee1_slip1", 1.0, 1.0, 0),
        CostScenario("default_fee10_slip2", 10.0, 2.0, 250),
    ]


def threshold_col(base: str, quantile: float) -> str:
    if base == "buy":
        return "buy_imbalance_q99" if quantile >= 0.99 else "buy_imbalance_q95"
    if base == "sell":
        return "sell_imbalance_q01" if quantile >= 0.99 else "sell_imbalance_q05"
    if base == "burst":
        return "burst_q99" if quantile >= 0.99 else "burst_q95"
    if base == "absorption":
        return "absorption_q99" if quantile >= 0.99 else "absorption_q95"
    raise ValueError(base)


def generate_long_signals(features: pd.DataFrame, profile: FilterProfile) -> pd.DataFrame:
    rows = []
    buy_q = threshold_col("buy", profile.imbalance_quantile)
    sell_q = threshold_col("sell", profile.imbalance_quantile)
    burst_q = threshold_col("burst", profile.burst_quantile)
    absorption_q = threshold_col("absorption", profile.absorption_quantile)
    previous = None

    for window_start, row in features.iterrows():
        spread_ok = bool(pd.isna(row.get("spread_q90")) or row.get("implicit_spread_bps", np.inf) <= row.get("spread_q90", np.inf))
        volume_ok = bool(row.get("volume_zscore", -np.inf) >= profile.min_volume_z)
        common = spread_ok and volume_ok

        if (
            common
            and row.get("imbalance", 0.0) >= row.get(buy_q, np.inf)
            and row.get("delta_zscore", 0.0) >= profile.min_delta_z
            and row.get("burst_score", 0.0) >= row.get(burst_q, np.inf)
            and (bool(row.get("recent_high_breakout", False)) or bool(row.get("positive_displacement", False)))
        ):
            rows.append(
                {
                    "signal_timestamp": window_start,
                    "family": "flow_continuation",
                    "reason": f"buy_delta_{profile.name}",
                    "available_at": row["window_end"],
                    "split": row["split"],
                    "close_price": row["close_price"],
                    "imbalance": row.get("imbalance", np.nan),
                    "delta_zscore": row.get("delta_zscore", np.nan),
                    "volume_zscore": row.get("volume_zscore", np.nan),
                    "burst_score": row.get("burst_score", np.nan),
                    "absorption_score": row.get("absorption_score", np.nan),
                }
            )

        less_negative_delta = previous is not None and row.get("delta_volume", 0.0) > previous.get("delta_volume", 0.0)
        price_recovery = row.get("price_change", 0.0) > 0 or (
            previous is not None and row.get("close_price", 0.0) > previous.get("close_price", np.inf)
        )
        if (
            row.get("imbalance", 0.0) <= row.get(sell_q, -np.inf)
            and row.get("absorption_score", 0.0) >= row.get(absorption_q, np.inf)
            and row.get("abs_price_change_bps", np.inf) <= profile.max_absorption_move_bps
            and row.get("volume_zscore", -np.inf) >= profile.min_volume_z
            and (less_negative_delta or price_recovery)
        ):
            rows.append(
                {
                    "signal_timestamp": window_start,
                    "family": "absorption_reversal",
                    "reason": f"sell_absorption_{profile.name}",
                    "available_at": row["window_end"],
                    "split": row["split"],
                    "close_price": row["close_price"],
                    "imbalance": row.get("imbalance", np.nan),
                    "delta_zscore": row.get("delta_zscore", np.nan),
                    "volume_zscore": row.get("volume_zscore", np.nan),
                    "burst_score": row.get("burst_score", np.nan),
                    "absorption_score": row.get("absorption_score", np.nan),
                }
            )

        if previous is not None:
            prior_sell_burst = (
                previous.get("burst_score", 0.0) >= previous.get(burst_q, np.inf)
                and previous.get("imbalance", 0.0) < 0
                and previous.get("price_change", 0.0) <= 0
            )
            sell_pressure_faded = (
                row.get("imbalance", -1.0) > previous.get("imbalance", -1.0)
                and row.get("delta_volume", 0.0) > previous.get("delta_volume", 0.0)
            )
            failed_continuation = (
                row.get("close_price", 0.0) >= previous.get("close_price", np.inf)
                or row.get("price_change", 0.0) > -abs(previous.get("price_change", 0.0)) * 0.25
            )
            if prior_sell_burst and sell_pressure_faded and failed_continuation and row.get("volume_zscore", -np.inf) >= 0.0:
                rows.append(
                    {
                        "signal_timestamp": window_start,
                        "family": "exhaustion_after_burst",
                        "reason": f"sell_burst_exhaustion_{profile.name}",
                        "available_at": row["window_end"],
                        "split": row["split"],
                        "close_price": row["close_price"],
                        "imbalance": row.get("imbalance", np.nan),
                        "delta_zscore": row.get("delta_zscore", np.nan),
                        "volume_zscore": row.get("volume_zscore", np.nan),
                        "burst_score": row.get("burst_score", np.nan),
                        "absorption_score": row.get("absorption_score", np.nan),
                    }
                )
        previous = row

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("signal_timestamp").drop_duplicates(["signal_timestamp", "family", "reason"], keep="last")


def metrics(group: pd.DataFrame) -> Dict[str, float]:
    returns = group["net_return"].to_numpy(float)
    if len(returns) == 0:
        return {}
    return {
        "trades": int(len(group)),
        "net_expectancy": float(np.mean(returns)),
        "median_net_return": float(np.median(returns)),
        "win_rate": float((returns > 0).mean()),
        "profit_factor": profit_factor(returns),
        "max_drawdown": max_drawdown_from_returns(returns),
        "sharpe_like": sharpe_like(returns),
        "total_net_return": float(np.sum(returns)),
        "avg_holding_seconds": float(group["holding_seconds"].mean()),
        "top5_abs_return_share": float(
            np.sort(np.abs(returns))[::-1][: max(1, int(len(returns) * 0.05))].sum()
            / (np.abs(returns).sum() + 1e-12)
        ),
    }


def summarize(trades: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in trades.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(metrics(group))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols)


def simulate_profile(
    signals: pd.DataFrame,
    raw_trades: pd.DataFrame,
    module64,
    symbol: str,
    window: str,
    filter_profile: FilterProfile,
    exit_profile: ExitProfile,
    cost: CostScenario,
    allow_overlap: bool,
) -> List[dict]:
    if signals.empty:
        return []
    times = module64.timestamps_to_ns(raw_trades["timestamp"])
    rows = []
    next_available_exit_i = -1
    for signal in signals.itertuples(index=False):
        entry_i = int(np.searchsorted(times, pd.Timestamp(signal.available_at).value, side="left"))
        if entry_i >= len(raw_trades):
            continue
        if not allow_overlap and entry_i <= next_available_exit_i:
            continue
        result = module64.simulate_exit(
            raw_trades,
            entry_i,
            "long",
            exit_profile.tp_bps,
            exit_profile.sl_bps,
            exit_profile.timeout_seconds,
            cost.fee_bps,
            cost.slippage_bps,
            cost.execution_delay_ms,
        )
        if result is None:
            continue
        next_available_exit_i = int(result["exit_i"])
        rows.append(
            {
                "symbol": symbol,
                "window": window,
                "filter_profile": filter_profile.name,
                "exit_profile": exit_profile.name,
                "cost_scenario": cost.name,
                "family": signal.family,
                "side": "long",
                "split": signal.split,
                "signal_timestamp": signal.signal_timestamp,
                "available_at": signal.available_at,
                "signal_reason": signal.reason,
                "signal_imbalance": signal.imbalance,
                "signal_delta_zscore": signal.delta_zscore,
                "signal_volume_zscore": signal.volume_zscore,
                "signal_burst_score": signal.burst_score,
                "signal_absorption_score": signal.absorption_score,
                **{k: v for k, v in result.items() if k not in {"entry_i", "exit_i"}},
            }
        )
    return rows


def select_candidates(summary: pd.DataFrame, min_valid_trades: int) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    key_cols = ["symbol", "window", "filter_profile", "exit_profile", "cost_scenario", "family", "side"]
    valid = summary[summary["split"] == "valid"].copy()
    train = summary[summary["split"] == "train"].copy()
    test = summary[summary["split"] == "test"].copy()

    valid = valid[
        (valid["trades"] >= min_valid_trades)
        & (valid["net_expectancy"] > 0)
        & (valid["profit_factor"] > 1.05)
        & (valid["top5_abs_return_share"] < 0.50)
    ].copy()
    if valid.empty:
        return pd.DataFrame()

    train_keep = train.set_index(key_cols)[["net_expectancy", "profit_factor", "trades"]]
    test_keep = test.set_index(key_cols)[
        ["net_expectancy", "profit_factor", "win_rate", "trades", "total_net_return", "top5_abs_return_share"]
    ]
    selected = valid.set_index(key_cols)
    selected = selected.join(train_keep.add_prefix("train_"), how="left")
    selected = selected.join(test_keep.add_prefix("test_"), how="left")
    selected = selected.reset_index()
    selected = selected[
        (selected["train_net_expectancy"].fillna(-np.inf) > 0)
        & (selected["train_profit_factor"].fillna(0) > 1.0)
    ]
    return selected.sort_values(["cost_scenario", "net_expectancy"], ascending=[True, False])


def write_report(summary: pd.DataFrame, selected: pd.DataFrame, out_path: Path) -> None:
    def table_text(df: pd.DataFrame) -> str:
        if df.empty:
            return "No data."
        try:
            return df.to_markdown(index=False)
        except Exception:
            return df.to_string(index=False)

    lines = [
        "# AggTrade Wide Exit Report",
        "",
        "## Conclusion",
        "",
    ]
    if selected.empty:
        lines += [
            "No candidate passed the train/validation selection screen.",
            "This means wider exits and stricter filters did not produce a robust candidate under the tested grid.",
            "",
        ]
    else:
        lines += [
            f"{len(selected)} candidates passed the train/validation screen.",
            "Only candidates with positive test behavior should be considered for a frozen forward test.",
            "",
            table_text(selected.head(30)),
            "",
        ]

    lines += ["## Best Test Rows By Scenario", ""]
    if summary.empty:
        lines.append("No trades generated.")
    else:
        test = summary[summary["split"] == "test"].copy()
        cols = [
            "symbol",
            "window",
            "filter_profile",
            "exit_profile",
            "cost_scenario",
            "family",
            "trades",
            "net_expectancy",
            "win_rate",
            "profit_factor",
            "total_net_return",
            "top5_abs_return_share",
        ]
        best = test.sort_values(["cost_scenario", "net_expectancy"], ascending=[True, False]).groupby("cost_scenario").head(10)
        lines.append(table_text(best[cols]))
    ensure_dir(out_path.parent)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    module64 = load_numbered_module(Path("64_backtest_aggtrade_flow_strategies.py"), "aggtrade_base_backtest_64")
    all_rows: List[dict] = []
    filters = filter_profiles()
    exits = exit_profiles()
    costs = cost_scenarios()

    for symbol in parse_csv(args.symbols):
        symbol = symbol.upper()
        for window in parse_csv(args.windows):
            features = module64.load_features(args.data_dir, symbol, window)
            features = enrich_thresholds(features, args.baseline_windows)
            features = add_temporal_splits(features, args.train_frac, args.valid_frac)
            raw_start = features["window_end"].min()
            raw_end = features["window_end"].max() + pd.Timedelta(seconds=max(e.timeout_seconds for e in exits) + 60)
            raw = module64.load_raw(args.data_dir, symbol, raw_start, raw_end)
            logging.info("%s %s features=%d raw_trades=%d", symbol, window, len(features), len(raw))

            signal_cache: Dict[str, pd.DataFrame] = {}
            for filt in filters:
                signals = generate_long_signals(features, filt)
                signal_cache[filt.name] = signals
                logging.info("%s %s %s signals=%d", symbol, window, filt.name, len(signals))

            for filt in filters:
                signals = signal_cache[filt.name]
                for exit_profile in exits:
                    for cost in costs:
                        rows = simulate_profile(
                            signals,
                            raw,
                            module64,
                            symbol,
                            window,
                            filt,
                            exit_profile,
                            cost,
                            args.allow_overlap,
                        )
                        all_rows.extend(rows)

    trades = pd.DataFrame(all_rows)
    out_dir = args.data_dir / "reports"
    ensure_dir(out_dir)
    trades_path = out_dir / "aggtrade_wide_exit_trades.csv"
    summary_path = out_dir / "aggtrade_wide_exit_summary.csv"
    selected_path = out_dir / "aggtrade_wide_exit_selected_candidates.csv"
    config_path = out_dir / "aggtrade_wide_exit_config.json"
    report_path = Path(args.output_report)

    trades.to_csv(trades_path, index=False)
    summary = summarize(
        trades,
        ["symbol", "window", "filter_profile", "exit_profile", "cost_scenario", "family", "side", "split"],
    )
    summary.to_csv(summary_path, index=False)
    selected = select_candidates(summary, args.min_valid_trades)
    selected.to_csv(selected_path, index=False)
    config_path.write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    write_report(summary, selected, report_path)
    logging.info("Saved %s %s %s %s", trades_path, summary_path, selected_path, report_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest aggTrade entries with wider exits and strict filters.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--windows", type=str, default=",".join(DEFAULT_WINDOWS))
    parser.add_argument("--data-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--baseline-windows", type=int, default=720)
    parser.add_argument("--train-frac", type=float, default=0.60)
    parser.add_argument("--valid-frac", type=float, default=0.20)
    parser.add_argument("--min-valid-trades", type=int, default=30)
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument("--output-report", type=Path, default=Path("AGGTRADE_WIDE_EXIT_REPORT.md"))
    return parser.parse_args()


def main() -> None:
    setup_logging()
    run(parse_args())


if __name__ == "__main__":
    main()
