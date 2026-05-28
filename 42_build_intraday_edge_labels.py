#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
42_build_intraday_edge_labels.py

Build TP-before-SL labels for intraday/cross-market feature datasets.

Outputs:
    data/labels_intraday/<symbol>_<timeframe>_labeled.parquet
    data/labels_intraday/<symbol>_<timeframe>_model_columns.txt
    reports/intraday_label_summary.csv
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cross_market_intraday_utils import (
    CUSTOM_TIMEFRAMES,
    DEFAULT_SYMBOLS,
    cross_feature_columns_path,
    cross_feature_path,
    ensure_dir,
    feature_columns_path,
    feature_path,
    label_path,
    labels_for_timeframe,
    parse_csv,
    read_feature_columns,
    setup_logging,
    write_json,
    write_lines,
)


def load_feature_dataset(symbol: str, timeframe: str, cross_dir: Path, intraday_dir: Path, prefer_cross: bool) -> tuple[pd.DataFrame, list[str], str]:
    candidates = []
    if prefer_cross:
        candidates.append((cross_feature_path(cross_dir, symbol, timeframe), cross_feature_columns_path(cross_dir, symbol, timeframe), "cross_market"))
    candidates.append((feature_path(intraday_dir, symbol, timeframe), feature_columns_path(intraday_dir, symbol, timeframe), "intraday"))
    for path, cols_path, kind in candidates:
        if path.exists() and cols_path.exists():
            df = pd.read_parquet(path)
            if "open_time" in df.columns:
                df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
                df = df.set_index("open_time")
            elif not isinstance(df.index, pd.DatetimeIndex):
                raise ValueError(f"{path} needs open_time or DatetimeIndex")
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            else:
                df.index = df.index.tz_convert("UTC")
            return df.sort_index(), read_feature_columns(cols_path), kind
    raise FileNotFoundError(f"No features found for {symbol} {timeframe}")


def build_label_arrays(close: np.ndarray, high: np.ndarray, low: np.ndarray, tp: float, sl: float, horizon: int) -> dict[str, np.ndarray]:
    n = len(close)
    target = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=np.int8)
    mfe = np.full(n, np.nan, dtype=np.float32)
    mae = np.full(n, np.nan, dtype=np.float32)
    future_ret = np.full(n, np.nan, dtype=np.float32)
    realized_rr = np.full(n, np.nan, dtype=np.float32)
    time_to_event = np.full(n, np.nan, dtype=np.float32)
    tp_first = np.zeros(n, dtype=np.int8)
    sl_first = np.zeros(n, dtype=np.int8)
    neither = np.zeros(n, dtype=np.int8)
    ambiguous = np.zeros(n, dtype=np.int8)

    for i in range(0, max(n - horizon, 0)):
        entry = close[i]
        if not np.isfinite(entry) or entry <= 0:
            continue
        valid[i] = 1
        h = high[i + 1 : i + horizon + 1]
        l = low[i + 1 : i + horizon + 1]
        c = close[i + horizon]
        mfe[i] = np.nanmax(h / entry - 1.0)
        mae[i] = np.nanmin(l / entry - 1.0)
        future_ret[i] = c / entry - 1.0
        realized_rr[i] = future_ret[i] / sl if sl > 0 else np.nan
        tp_hit = h >= entry * (1.0 + tp)
        sl_hit = l <= entry * (1.0 - sl)
        tp_idx = np.flatnonzero(tp_hit)
        sl_idx = np.flatnonzero(sl_hit)
        if len(tp_idx) == 0 and len(sl_idx) == 0:
            neither[i] = 1
            time_to_event[i] = horizon
        elif len(tp_idx) and len(sl_idx) and int(tp_idx[0]) == int(sl_idx[0]):
            ambiguous[i] = 1
            time_to_event[i] = float(tp_idx[0] + 1)
        elif len(tp_idx) and (not len(sl_idx) or int(tp_idx[0]) < int(sl_idx[0])):
            target[i] = 1
            tp_first[i] = 1
            time_to_event[i] = float(tp_idx[0] + 1)
        else:
            sl_first[i] = 1
            time_to_event[i] = float(sl_idx[0] + 1)

    return {
        "target": target,
        "valid": valid,
        "mfe": mfe,
        "mae": mae,
        "future_return": future_ret,
        "realized_rr": realized_rr,
        "time_to_event": time_to_event,
        "tp_first": tp_first,
        "sl_first": sl_first,
        "neither": neither,
        "ambiguous": ambiguous,
    }


def add_labels(df: pd.DataFrame, timeframe: str) -> tuple[pd.DataFrame, list[dict]]:
    close = df["close"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    new_cols = {}
    summary_rows = []
    for spec in labels_for_timeframe(timeframe):
        result = build_label_arrays(close, high, low, spec.tp, spec.sl, spec.horizon)
        prefix = spec.name
        new_cols[f"target_{prefix}"] = result["target"]
        new_cols[f"label_valid_{prefix}"] = result["valid"]
        new_cols[f"tp_first_{prefix}"] = result["tp_first"]
        new_cols[f"sl_first_{prefix}"] = result["sl_first"]
        new_cols[f"neither_{prefix}"] = result["neither"]
        new_cols[f"ambiguous_{prefix}"] = result["ambiguous"]
        new_cols[f"time_to_event_{prefix}"] = result["time_to_event"]
        new_cols[f"future_return_h{spec.horizon}"] = result["future_return"]
        new_cols[f"max_favorable_excursion_h{spec.horizon}"] = result["mfe"]
        new_cols[f"max_adverse_excursion_h{spec.horizon}"] = result["mae"]
        new_cols[f"realized_rr_h{spec.horizon}"] = result["realized_rr"]
        mask = result["valid"].astype(bool)
        summary_rows.append(
            {
                "target": f"target_{prefix}",
                "valid_rows": int(mask.sum()),
                "positive_rate": float(result["target"][mask].mean()) if mask.any() else np.nan,
                "mean_future_return": float(np.nanmean(result["future_return"][mask])) if mask.any() else np.nan,
                "median_future_return": float(np.nanmedian(result["future_return"][mask])) if mask.any() else np.nan,
            }
        )
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1), summary_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build intraday TP-before-SL labels.")
    parser.add_argument("--symbols", type=str, default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default=",".join(CUSTOM_TIMEFRAMES))
    parser.add_argument("--intraday-dir", type=Path, default=Path("data/features_intraday"))
    parser.add_argument("--cross-dir", type=Path, default=Path("data/features_cross_market"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/labels_intraday"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--prefer-cross", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    rows = []

    for symbol in parse_csv(args.symbols):
        for timeframe in parse_csv(args.timeframes):
            out_path = label_path(args.output_dir, symbol, timeframe)
            model_cols_path = args.output_dir / f"{symbol.lower()}_{timeframe}_model_columns.txt"
            metadata_path = args.output_dir / f"{symbol.lower()}_{timeframe}_label_metadata.json"
            if out_path.exists() and model_cols_path.exists() and not args.overwrite:
                logging.info("Skipping existing labels %s", out_path)
                continue
            try:
                df, feature_cols, source_kind = load_feature_dataset(symbol, timeframe, args.cross_dir, args.intraday_dir, args.prefer_cross)
            except FileNotFoundError as exc:
                logging.warning("%s", exc)
                continue
            labeled, summaries = add_labels(df, timeframe)
            labeled.reset_index().to_parquet(out_path, index=False)
            write_lines(model_cols_path, feature_cols)
            write_json(metadata_path, {"source_kind": source_kind, "labels": [s.__dict__ for s in labels_for_timeframe(timeframe)]})
            for row in summaries:
                row.update(
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "start_timestamp": labeled.index.min(),
                        "end_timestamp": labeled.index.max(),
                    }
                )
                rows.append(row)
            logging.info("Labels %s %s rows=%d source=%s", symbol, timeframe, len(labeled), source_kind)

    pd.DataFrame(rows).to_csv(args.reports_dir / "intraday_label_summary.csv", index=False)


if __name__ == "__main__":
    main()
