#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_build_labels_multitimeframe.py

Build long-only TP-before-SL labels with dynamic ATR barriers.

Entry is the execution candle close.  TP/SL distances come from the latest
closed 5m ATR(14):
    TP = entry + 1.5 * ATR_14_5m
    SL = entry - 1.0 * ATR_14_5m
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from edge_research_utils import (
    average_true_range,
    causal_join_by_available_at,
    ensure_dir,
    interval_to_minutes,
    normalize_datetime_index,
    read_feature_columns,
    read_kline_parquet,
    setup_logging,
)


def raw_path(symbol: str, timeframe: str, base_dir: Path) -> Path:
    return base_dir / symbol.upper() / timeframe / f"{symbol.upper()}_{timeframe}_klines.parquet"


def load_input(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = normalize_datetime_index(pd.read_parquet(path))
    missing = [c for c in ["close", "high", "low"] if c not in df.columns]
    if missing:
        raise ValueError(f"Input missing OHLC columns: {missing}")
    return df


def attach_5m_atr(df: pd.DataFrame, symbol: str, base_dir: Path, atr_timeframe: str, atr_window: int) -> pd.DataFrame:
    atr_ohlc = read_kline_parquet(raw_path(symbol, atr_timeframe, base_dir), required=["open", "high", "low", "close"])
    atr_frame = pd.DataFrame(index=atr_ohlc.index)
    atr_frame["atr_14_5m"] = average_true_range(atr_ohlc, window=atr_window)
    atr_frame["atr_14_5m_pct"] = atr_frame["atr_14_5m"] / pd.to_numeric(atr_ohlc["close"], errors="coerce")
    return causal_join_by_available_at(df, atr_frame, atr_timeframe)


def build_atr_tp_before_sl_label(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    tp_atr: float,
    sl_atr: float,
    horizon: int,
) -> Dict[str, np.ndarray]:
    n = len(close)
    target = np.zeros(n, dtype=np.int8)
    label_valid = np.zeros(n, dtype=np.int8)
    tp_first = np.zeros(n, dtype=np.int8)
    sl_first = np.zeros(n, dtype=np.int8)
    neither = np.zeros(n, dtype=np.int8)
    ambiguous = np.zeros(n, dtype=np.int8)
    time_to_event = np.full(n, np.nan, dtype=np.float32)
    event_type = np.full(n, "invalid", dtype=object)
    tp_distance_pct = np.full(n, np.nan, dtype=np.float32)
    sl_distance_pct = np.full(n, np.nan, dtype=np.float32)
    future_max_return = np.full(n, np.nan, dtype=np.float32)
    future_min_return = np.full(n, np.nan, dtype=np.float32)
    future_close_return = np.full(n, np.nan, dtype=np.float32)

    last_valid_i = n - horizon - 1
    for i in range(0, max(last_valid_i + 1, 0)):
        entry = close[i]
        atr_i = atr[i]
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr_i) or atr_i <= 0:
            continue

        label_valid[i] = 1
        tp_price = entry + tp_atr * atr_i
        sl_price = entry - sl_atr * atr_i
        tp_distance_pct[i] = tp_price / entry - 1.0
        sl_distance_pct[i] = 1.0 - sl_price / entry

        h = high[i + 1 : i + horizon + 1]
        l = low[i + 1 : i + horizon + 1]
        c = close[i + 1 : i + horizon + 1]
        future_max_return[i] = np.nanmax(h / entry - 1.0)
        future_min_return[i] = np.nanmin(l / entry - 1.0)
        future_close_return[i] = c[-1] / entry - 1.0

        tp_indices = np.flatnonzero(h >= tp_price)
        sl_indices = np.flatnonzero(l <= sl_price)
        if len(tp_indices) == 0 and len(sl_indices) == 0:
            neither[i] = 1
            event_type[i] = "neither"
            time_to_event[i] = float(horizon)
            continue

        first_tp = int(tp_indices[0]) if len(tp_indices) else None
        first_sl = int(sl_indices[0]) if len(sl_indices) else None
        if first_tp is not None and first_sl is not None and first_tp == first_sl:
            ambiguous[i] = 1
            event_type[i] = "ambiguous"
            time_to_event[i] = float(first_tp + 1)
        elif first_tp is not None and (first_sl is None or first_tp < first_sl):
            target[i] = 1
            tp_first[i] = 1
            event_type[i] = "tp_first"
            time_to_event[i] = float(first_tp + 1)
        else:
            sl_first[i] = 1
            event_type[i] = "sl_first"
            time_to_event[i] = float(first_sl + 1)

    return {
        "target": target,
        "label_valid": label_valid,
        "tp_first": tp_first,
        "sl_first": sl_first,
        "neither": neither,
        "ambiguous": ambiguous,
        "time_to_event": time_to_event,
        "event_type": event_type,
        "tp_distance_pct": tp_distance_pct,
        "sl_distance_pct": sl_distance_pct,
        "future_max_return": future_max_return,
        "future_min_return": future_min_return,
        "future_close_return": future_close_return,
    }


def add_dynamic_label(df: pd.DataFrame, name: str, tp_atr: float, sl_atr: float, horizon: int) -> tuple[pd.DataFrame, dict]:
    result = build_atr_tp_before_sl_label(
        close=df["close"].to_numpy(float),
        high=df["high"].to_numpy(float),
        low=df["low"].to_numpy(float),
        atr=df["atr_14_5m"].to_numpy(float),
        tp_atr=tp_atr,
        sl_atr=sl_atr,
        horizon=horizon,
    )
    new_cols = {f"{key}_{name}": val for key, val in result.items()}
    new_cols["target_label"] = result["target"]
    new_cols["label_valid"] = result["label_valid"]
    labeled = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    valid = result["label_valid"].astype(bool)
    target_valid = result["target"][valid]
    metadata = {
        "name": name,
        "target_col": f"target_{name}",
        "valid_col": f"label_valid_{name}",
        "tp_atr": tp_atr,
        "sl_atr": sl_atr,
        "horizon_bars": horizon,
        "atr_source_timeframe": "5m",
        "valid_rows": int(valid.sum()),
        "invalid_rows": int((~valid).sum()),
        "positive_rows": int(target_valid.sum()) if len(target_valid) else 0,
        "positive_rate": float(target_valid.mean()) if len(target_valid) else None,
        "median_tp_distance_pct": float(np.nanmedian(result["tp_distance_pct"])),
        "median_sl_distance_pct": float(np.nanmedian(result["sl_distance_pct"])),
    }
    return labeled, metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ATR-dynamic multi-timeframe labels.")
    parser.add_argument("--symbol", type=str, default="ADAUSDC")
    parser.add_argument("--execution-timeframe", type=str, default="5m")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--feature-columns", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metadata-output", type=Path, default=None)
    parser.add_argument("--model-columns-output", type=Path, default=None)
    parser.add_argument("--base-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--tp-atr", type=float, default=1.5)
    parser.add_argument("--sl-atr", type=float, default=1.0)
    parser.add_argument("--atr-timeframe", type=str, default="5m")
    parser.add_argument("--atr-window", type=int, default=14)
    parser.add_argument("--horizon-bars", type=int, default=12)
    parser.add_argument("--horizon-minutes", type=int, default=None)
    parser.add_argument("--drop-invalid-future", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    symbol = args.symbol.upper()
    execution_timeframe = args.execution_timeframe
    input_path = args.input or Path(f"data/features/{symbol.lower()}_{execution_timeframe}_features.parquet")
    feature_columns_path = args.feature_columns or input_path.with_name(input_path.stem + "_feature_columns.txt")
    output_path = args.output or Path(f"data/labels/{symbol.lower()}_{execution_timeframe}_atr_dynamic_labeled.parquet")
    metadata_path = args.metadata_output or output_path.with_name(output_path.stem.replace("_labeled", "") + "_metadata.json")
    model_cols_path = args.model_columns_output or output_path.with_name(output_path.stem.replace("_labeled", "") + "_model_columns.txt")

    horizon = args.horizon_bars
    if args.horizon_minutes is not None:
        horizon = max(int(args.horizon_minutes / interval_to_minutes(execution_timeframe)), 1)

    df = load_input(input_path)
    feature_cols = read_feature_columns(feature_columns_path)
    df = attach_5m_atr(df, symbol, args.base_dir, args.atr_timeframe, args.atr_window)
    name = f"atr{args.tp_atr:g}x_sl{args.sl_atr:g}x_h{horizon}".replace(".", "p")
    labeled, metadata = add_dynamic_label(df, name, args.tp_atr, args.sl_atr, horizon)

    if args.drop_invalid_future:
        before = len(labeled)
        labeled = labeled[labeled[f"label_valid_{name}"].astype(bool)].copy()
        logging.info("Dropped invalid rows: %d -> %d", before, len(labeled))

    ensure_dir(output_path.parent)
    labeled.to_parquet(output_path)
    model_cols_path.write_text("\n".join(feature_cols) + "\n", encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "symbol": symbol,
                "input": str(input_path),
                "output": str(output_path),
                "feature_columns": str(feature_columns_path),
                "main_recommended_target": f"target_{name}",
                "main_recommended_valid_col": f"label_valid_{name}",
                "labels": {name: metadata},
                "notes": [
                    "TP/SL are dynamic ATR barriers based on the latest closed 5m ATR(14).",
                    "Do not use future_* or event_type_* columns as model features.",
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    logging.info("Saved labeled dataset to %s", output_path)
    logging.info("Saved metadata to %s", metadata_path)


if __name__ == "__main__":
    main()
