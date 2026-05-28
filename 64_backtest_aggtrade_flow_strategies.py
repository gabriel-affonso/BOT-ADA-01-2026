#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semi-event-driven backtest for simple aggTrade flow strategies.

Signals are computed from closed aggTrade feature windows. Entry is the next
trade at or after `window_end`; TP/SL/timeout are evaluated on raw trade prints.
Default mode is spot-compatible long-only. The script still logs theoretical
short signals as rejected unless --allow-short is set.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from edge_research_utils import ensure_dir, max_drawdown_from_returns, profit_factor, setup_logging, sharpe_like


DEFAULT_SYMBOLS = ["SOLUSDC", "BTCUSDC"]
DEFAULT_WINDOWS = ["5s", "10s", "30s", "60s", "180s"]


@dataclass(frozen=True)
class StrategySignal:
    family: str
    side: str
    reason: str


def parse_csv(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def load_features(data_dir: Path, symbol: str, window: str) -> pd.DataFrame:
    path = data_dir / "features" / f"{symbol}_{window}_features.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
    df["window_end"] = pd.to_datetime(df["window_end"], utc=True)
    return df.sort_index().replace([np.inf, -np.inf], np.nan)


def load_raw(data_dir: Path, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    root = data_dir / "raw" / f"symbol={symbol}"
    paths = sorted(root.glob("date=*/aggtrades.parquet"))
    frames = []
    for path in paths:
        df = pd.read_parquet(path)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
        if not df.empty:
            frames.append(df)
    if not frames:
        raise ValueError(f"No raw trades found for {symbol} in [{start}, {end}]")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["timestamp", "aggregate_trade_id"]).drop_duplicates("aggregate_trade_id", keep="last")
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    return out.dropna(subset=["timestamp", "price"]).reset_index(drop=True)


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


def strategy_signals(row: pd.Series, previous: pd.Series | None, args: argparse.Namespace) -> List[StrategySignal]:
    signals: List[StrategySignal] = []
    spread_ok = bool(pd.isna(row.get("spread_q90")) or row.get("implicit_spread_bps", np.inf) <= row.get("spread_q90", np.inf))
    volume_ok = bool(row.get("total_volume", 0.0) >= row.get("volume_q80", np.inf))

    # A. Flow continuation: strong aggressor imbalance plus favorable displacement/breakout.
    if (
        row.get("imbalance", 0.0) >= row.get("buy_imbalance_q90", np.inf)
        and row.get("delta_zscore", 0.0) >= args.min_delta_z
        and volume_ok
        and spread_ok
        and (bool(row.get("recent_high_breakout", False)) or bool(row.get("positive_displacement", False)))
    ):
        signals.append(StrategySignal("flow_continuation", "long", "buy_delta_breakout"))
    if (
        row.get("imbalance", 0.0) <= row.get("sell_imbalance_q10", -np.inf)
        and row.get("delta_zscore", 0.0) <= -args.min_delta_z
        and volume_ok
        and spread_ok
        and (bool(row.get("recent_low_breakout", False)) or bool(row.get("negative_displacement", False)))
    ):
        signals.append(StrategySignal("flow_continuation", "short", "sell_delta_breakdown"))

    # B. Absorption reversal: heavy sell aggression without proportional price fall,
    # followed by less-negative delta or small price recovery.
    less_negative_delta = previous is not None and row.get("delta_volume", 0.0) > previous.get("delta_volume", 0.0)
    price_recovery = row.get("price_change", 0.0) > 0 or (previous is not None and row.get("close_price", 0.0) > previous.get("close_price", np.inf))
    if (
        row.get("imbalance", 0.0) <= row.get("sell_imbalance_q10", -np.inf)
        and row.get("absorption_score", 0.0) >= row.get("absorption_q90", np.inf)
        and row.get("abs_price_change_bps", np.inf) <= args.max_absorption_move_bps
        and (less_negative_delta or price_recovery)
    ):
        signals.append(StrategySignal("absorption_reversal", "long", "sell_absorption_recovery"))

    # C. Exhaustion after burst: prior directional burst, current pressure fades,
    # and price fails to continue. Long variant handles sell-burst exhaustion.
    if previous is not None:
        prior_sell_burst = (
            previous.get("burst_score", 0.0) >= previous.get("burst_q95", np.inf)
            and previous.get("imbalance", 0.0) < 0
            and previous.get("price_change", 0.0) <= 0
        )
        sell_pressure_faded = row.get("imbalance", -1.0) > previous.get("imbalance", -1.0) and row.get("delta_volume", 0.0) > previous.get("delta_volume", 0.0)
        failed_continuation = row.get("close_price", 0.0) >= previous.get("close_price", np.inf) or row.get("price_change", 0.0) > -abs(previous.get("price_change", 0.0)) * 0.25
        if prior_sell_burst and sell_pressure_faded and failed_continuation:
            signals.append(StrategySignal("exhaustion_after_burst", "long", "sell_burst_exhaustion"))

        prior_buy_burst = (
            previous.get("burst_score", 0.0) >= previous.get("burst_q95", np.inf)
            and previous.get("imbalance", 0.0) > 0
            and previous.get("price_change", 0.0) >= 0
        )
        buy_pressure_faded = row.get("imbalance", 1.0) < previous.get("imbalance", 1.0) and row.get("delta_volume", 0.0) < previous.get("delta_volume", 0.0)
        failed_up_continuation = row.get("close_price", 0.0) <= previous.get("close_price", -np.inf) or row.get("price_change", 0.0) < abs(previous.get("price_change", 0.0)) * 0.25
        if prior_buy_burst and buy_pressure_faded and failed_up_continuation:
            signals.append(StrategySignal("exhaustion_after_burst", "short", "buy_burst_exhaustion"))

    return signals


def first_trade_at_or_after(times_ns: np.ndarray, ts: pd.Timestamp) -> int:
    return int(np.searchsorted(times_ns, ts.value, side="left"))


def timestamps_to_ns(values: pd.Series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return idx.tz_convert("UTC").tz_localize(None).astype("datetime64[ns]").astype("int64").to_numpy()


def simulate_exit(
    trades: pd.DataFrame,
    entry_i: int,
    side: str,
    tp_bps: float,
    sl_bps: float,
    timeout_seconds: int,
    fee_bps: float,
    slippage_bps: float,
    delay_ms: int,
) -> Dict[str, object] | None:
    times = timestamps_to_ns(trades["timestamp"])
    prices = trades["price"].to_numpy(float)
    if entry_i >= len(trades):
        return None
    if delay_ms > 0:
        delayed_ns = int(times[entry_i]) + int(pd.Timedelta(milliseconds=delay_ms).value)
        entry_i = int(np.searchsorted(times, delayed_ns, side="left"))
        if entry_i >= len(trades):
            return None
    entry_time_ns = int(times[entry_i])
    entry_ref = float(prices[entry_i])
    direction = 1.0 if side == "long" else -1.0
    entry_price = entry_ref * (1.0 + direction * slippage_bps / 10_000.0)
    if entry_price <= 0:
        return None

    end_i = int(np.searchsorted(times, entry_time_ns + int(pd.Timedelta(seconds=timeout_seconds).value), side="right"))
    end_i = min(max(end_i, entry_i + 1), len(trades))
    path = prices[entry_i:end_i]
    if len(path) < 2:
        return None
    rel = direction * (path / entry_price - 1.0)
    tp = tp_bps / 10_000.0
    sl = -sl_bps / 10_000.0
    tp_hits = np.flatnonzero(rel >= tp)
    sl_hits = np.flatnonzero(rel <= sl)
    exit_offset = len(path) - 1
    exit_reason = "timeout"
    if len(tp_hits) or len(sl_hits):
        first_tp = int(tp_hits[0]) if len(tp_hits) else 10**18
        first_sl = int(sl_hits[0]) if len(sl_hits) else 10**18
        if first_sl <= first_tp:
            exit_offset = first_sl
            exit_reason = "sl"
        else:
            exit_offset = first_tp
            exit_reason = "tp"
    exit_i = entry_i + exit_offset
    exit_ref = float(prices[exit_i])
    exit_price = exit_ref * (1.0 - direction * slippage_bps / 10_000.0)
    gross_return = direction * (exit_price / entry_price - 1.0)
    net_return = gross_return - 2.0 * fee_bps / 10_000.0
    return {
        "entry_i": entry_i,
        "exit_i": exit_i,
        "entry_timestamp": pd.Timestamp(entry_time_ns, tz="UTC"),
        "exit_timestamp": pd.Timestamp(int(times[exit_i]), tz="UTC"),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "gross_return": gross_return,
        "net_return": net_return,
        "exit_reason": exit_reason,
        "holding_seconds": float((int(times[exit_i]) - entry_time_ns) / 1e9),
        "mfe": float(np.nanmax(rel)),
        "mae": float(np.nanmin(rel)),
    }


def summarize(trades: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in trades.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        returns = group["net_return"].to_numpy(float)
        row = dict(zip(group_cols, keys))
        row.update(
            {
                "trades": int(len(group)),
                "net_expectancy": float(np.mean(returns)) if len(returns) else 0.0,
                "gross_expectancy": float(group["gross_return"].mean()),
                "win_rate": float((returns > 0).mean()),
                "profit_factor": profit_factor(returns),
                "max_drawdown": max_drawdown_from_returns(returns),
                "sharpe_like": sharpe_like(returns),
                "total_net_return": float(np.sum(returns)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols)


def run_symbol_window(args: argparse.Namespace, symbol: str, window: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = add_temporal_splits(load_features(args.data_dir, symbol, window), args.train_frac, args.valid_frac)
    raw_start = features["window_end"].min()
    raw_end = features["window_end"].max() + pd.Timedelta(seconds=args.timeout_seconds + 60)
    trades = load_raw(args.data_dir, symbol, raw_start, raw_end)
    times = timestamps_to_ns(trades["timestamp"])
    accepted = []
    rejected = []
    next_available_exit_i = -1
    previous = None

    for window_start, row in features.iterrows():
        signals = strategy_signals(row, previous, args)
        previous = row
        if not signals:
            continue
        for sig in signals:
            if sig.side == "short" and not args.allow_short:
                rejected.append(
                    {
                        "symbol": symbol,
                        "window": window,
                        "family": sig.family,
                        "side": sig.side,
                        "signal_timestamp": window_start,
                        "reason": "short_theoretical_spot_disabled",
                    }
                )
                continue
            entry_i = first_trade_at_or_after(times, pd.Timestamp(row["window_end"]))
            if entry_i >= len(trades):
                continue
            if not args.allow_overlap and entry_i <= next_available_exit_i:
                rejected.append(
                    {
                        "symbol": symbol,
                        "window": window,
                        "family": sig.family,
                        "side": sig.side,
                        "signal_timestamp": window_start,
                        "reason": "position_already_open",
                    }
                )
                continue
            result = simulate_exit(
                trades,
                entry_i,
                sig.side,
                args.tp_bps,
                args.sl_bps,
                args.timeout_seconds,
                args.fee_bps,
                args.slippage_bps,
                args.execution_delay_ms,
            )
            if result is None:
                continue
            next_available_exit_i = int(result["exit_i"])
            accepted.append(
                {
                    "symbol": symbol,
                    "window": window,
                    "family": sig.family,
                    "side": sig.side,
                    "split": row["split"],
                    "signal_timestamp": window_start,
                    "available_at": row["window_end"],
                    "signal_reason": sig.reason,
                    "signal_imbalance": row.get("imbalance", np.nan),
                    "signal_delta_zscore": row.get("delta_zscore", np.nan),
                    "signal_volume_zscore": row.get("volume_zscore", np.nan),
                    "signal_absorption_score": row.get("absorption_score", np.nan),
                    "signal_burst_score": row.get("burst_score", np.nan),
                    **{k: v for k, v in result.items() if k not in {"entry_i", "exit_i"}},
                }
            )
    return pd.DataFrame(accepted), pd.DataFrame(rejected)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtest aggTrade flow strategy families.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--windows", type=str, default=",".join(DEFAULT_WINDOWS))
    parser.add_argument("--data-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--tp-bps", type=float, default=12.0)
    parser.add_argument("--sl-bps", type=float, default=8.0)
    parser.add_argument("--timeout-seconds", type=int, default=180)
    parser.add_argument("--fee-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--execution-delay-ms", type=int, default=250)
    parser.add_argument("--min-delta-z", type=float, default=1.0)
    parser.add_argument("--max-absorption-move-bps", type=float, default=4.0)
    parser.add_argument("--train-frac", type=float, default=0.60)
    parser.add_argument("--valid-frac", type=float, default=0.20)
    parser.add_argument("--allow-short", action="store_true")
    parser.add_argument("--allow-overlap", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    all_trades = []
    all_rejected = []
    for symbol in parse_csv(args.symbols):
        for window in parse_csv(args.windows):
            try:
                trades, rejected = run_symbol_window(args, symbol.upper(), window)
            except FileNotFoundError as exc:
                logging.warning("Skipping missing input: %s", exc)
                continue
            if not trades.empty:
                all_trades.append(trades)
            if not rejected.empty:
                all_rejected.append(rejected)
            logging.info("%s %s accepted=%d rejected=%d", symbol, window, len(trades), len(rejected))

    out_dir = args.data_dir / "reports"
    ensure_dir(out_dir)
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    rejected = pd.concat(all_rejected, ignore_index=True) if all_rejected else pd.DataFrame()
    trades_path = out_dir / "aggtrade_flow_backtest_trades.csv"
    rejected_path = out_dir / "aggtrade_flow_rejected_signals.csv"
    summary_path = out_dir / "aggtrade_flow_backtest_summary.csv"
    config_path = out_dir / "aggtrade_flow_backtest_config.json"
    trades.to_csv(trades_path, index=False)
    rejected.to_csv(rejected_path, index=False)
    summary = summarize(trades, ["symbol", "window", "family", "side", "split"]) if not trades.empty else pd.DataFrame()
    summary.to_csv(summary_path, index=False)
    config_path.write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    logging.info("Saved trades=%s summary=%s rejected=%s", trades_path, summary_path, rejected_path)


if __name__ == "__main__":
    main()
