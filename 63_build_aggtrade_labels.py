#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build short-horizon labels for aggTrade microstructure research.

Labels are anchored after each feature window closes. Entry reference is the
first trade at or after `window_end`, preventing intra-window lookahead.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from edge_research_utils import ensure_dir, setup_logging


DEFAULT_SYMBOLS = ["SOLUSDC", "BTCUSDC"]
DEFAULT_WINDOWS = ["5s", "10s", "30s", "60s", "180s"]
DEFAULT_HORIZONS = [30, 60, 180, 300]


def parse_csv(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_int_csv(raw: str) -> List[int]:
    return [int(x) for x in parse_csv(raw)]


def load_features(data_dir: Path, symbol: str, window: str) -> pd.DataFrame:
    path = data_dir / "features" / f"{symbol}_{window}_features.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "window_start" in df.columns:
            df = df.set_index(pd.to_datetime(df["window_start"], utc=True))
        else:
            raise ValueError(f"{path} must have a DatetimeIndex or window_start.")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index, utc=True))
    df["window_end"] = pd.to_datetime(df["window_end"], utc=True)
    return df.sort_index()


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
    return out.dropna(subset=["timestamp", "price"])


def first_index_at_or_after(times_ns: np.ndarray, ts: pd.Timestamp) -> int:
    return int(np.searchsorted(times_ns, ts.value, side="left"))


def timestamps_to_ns(values: pd.Series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return idx.tz_convert("UTC").tz_localize(None).astype("datetime64[ns]").astype("int64").to_numpy()


def label_one_horizon(
    feature: pd.DataFrame,
    trades: pd.DataFrame,
    horizon_seconds: int,
    tp_bps: float,
    sl_bps: float,
    fee_bps: float,
    slippage_bps: float,
) -> pd.DataFrame:
    times = timestamps_to_ns(trades["timestamp"])
    prices = trades["price"].to_numpy(float)
    rows = []
    horizon_ns = int(pd.Timedelta(seconds=horizon_seconds).value)
    tp = tp_bps / 10_000.0
    sl = sl_bps / 10_000.0
    roundtrip_cost = 2.0 * (fee_bps + slippage_bps) / 10_000.0

    for window_start, row in feature.iterrows():
        available_at = pd.Timestamp(row["window_end"])
        entry_i = first_index_at_or_after(times, available_at)
        if entry_i >= len(trades):
            continue
        entry_time_ns = int(times[entry_i])
        end_time_ns = entry_time_ns + horizon_ns
        end_i = int(np.searchsorted(times, end_time_ns, side="right"))
        if end_i <= entry_i + 1:
            continue

        entry_price = float(prices[entry_i])
        path = prices[entry_i:end_i]
        future_return = float(path[-1] / entry_price - 1.0)
        path_returns = path / entry_price - 1.0
        mfe = float(np.nanmax(path_returns))
        mae = float(np.nanmin(path_returns))
        adverse_selection_5s = np.nan
        adv_end_i = int(np.searchsorted(times, entry_time_ns + int(pd.Timedelta(seconds=5).value), side="right"))
        if adv_end_i > entry_i + 1:
            adverse_selection_5s = float(np.nanmin(prices[entry_i:adv_end_i] / entry_price - 1.0))

        tp_hit_idx = np.flatnonzero(path_returns >= tp)
        sl_hit_idx = np.flatnonzero(path_returns <= -sl)
        tp_before_sl = False
        first_event = "timeout"
        first_event_seconds = np.nan
        if len(tp_hit_idx) or len(sl_hit_idx):
            first_tp = int(tp_hit_idx[0]) if len(tp_hit_idx) else 10**18
            first_sl = int(sl_hit_idx[0]) if len(sl_hit_idx) else 10**18
            if first_tp < first_sl:
                tp_before_sl = True
                first_event = "tp"
                first_event_seconds = float((int(times[entry_i + first_tp]) - entry_time_ns) / 1e9)
            else:
                first_event = "sl"
                first_event_seconds = float((int(times[entry_i + first_sl]) - entry_time_ns) / 1e9)

        rows.append(
            {
                "symbol": row["symbol"],
                "window": row["window"],
                "window_start": window_start,
                "available_at": available_at,
                "entry_timestamp": pd.Timestamp(entry_time_ns, tz="UTC"),
                "horizon_seconds": horizon_seconds,
                "entry_price": entry_price,
                "future_return_gross": future_return,
                "future_return_net": future_return - roundtrip_cost,
                "mfe": mfe,
                "mae": mae,
                "adverse_selection_5s": adverse_selection_5s,
                "tp_bps": tp_bps,
                "sl_bps": sl_bps,
                "tp_before_sl": tp_before_sl,
                "first_event": first_event,
                "first_event_seconds": first_event_seconds,
                "roundtrip_cost_bps": 2.0 * (fee_bps + slippage_bps),
                "moves_x_before_minus_y": tp_before_sl,
            }
        )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["window_start"] = pd.to_datetime(out["window_start"], utc=True)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build aggTrade microstructure labels.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--windows", type=str, default=",".join(DEFAULT_WINDOWS))
    parser.add_argument("--horizons", type=str, default=",".join(str(x) for x in DEFAULT_HORIZONS))
    parser.add_argument("--data-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--tp-bps", type=float, default=12.0)
    parser.add_argument("--sl-bps", type=float, default=8.0)
    parser.add_argument("--fee-bps", type=float, default=10.0, help="One-way spot fee in bps; adjust for VIP/BNB discounts.")
    parser.add_argument("--slippage-bps", type=float, default=2.0, help="One-way market-order slippage estimate.")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    horizons = parse_int_csv(args.horizons)
    for symbol in parse_csv(args.symbols):
        for window in parse_csv(args.windows):
            features = load_features(args.data_dir, symbol, window)
            raw_start = features["window_end"].min() - pd.Timedelta(minutes=1)
            raw_end = features["window_end"].max() + pd.Timedelta(seconds=max(horizons) + 60)
            trades = load_raw(args.data_dir, symbol, raw_start, raw_end)
            all_labels = []
            for horizon in horizons:
                labels = label_one_horizon(
                    features,
                    trades,
                    horizon,
                    args.tp_bps,
                    args.sl_bps,
                    args.fee_bps,
                    args.slippage_bps,
                )
                if not labels.empty:
                    all_labels.append(labels)
            if not all_labels:
                logging.warning("No labels generated for %s %s", symbol, window)
                continue
            out = pd.concat(all_labels, ignore_index=True)
            path = args.data_dir / "labels" / f"{symbol}_{window}_labels.parquet"
            ensure_dir(path.parent)
            out.to_parquet(path, index=False)
            logging.info("Saved %s rows=%d", path, len(out))


if __name__ == "__main__":
    main()
