#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_build_labels.py

Build TP-before-SL labels for ADAUSDC day-trading/scalping.

Input:
    data/features/adausdc_1m_features.parquet
    data/features/adausdc_1m_features_feature_columns.txt

Outputs:
    data/labels/adausdc_1m_labeled.parquet
    data/labels/adausdc_1m_label_metadata.json
    data/labels/adausdc_1m_model_columns.txt

Core idea:
    Each row is treated as a possible long entry at the candle close.
    For the next H candles, we check whether TP or SL is reached first.

Important:
    target = 1 if TP is reached before SL.
    target = 0 if SL is reached first, neither is reached, or the event is ambiguous.
    label_valid = 0 for rows without enough future candles.

Scalping-oriented default labels:
    Main target:
        target_tp030_sl020_h15

    Meaning:
        1 = ADA rises +0.30% before falling -0.20% within the next 15 minutes.

This is more realistic for ADA day-trading than +0.80% in 30 minutes,
but it requires low fees/slippage and selective execution.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


# ---------------------------------------------------------------------
# Label config
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class LabelConfig:
    name: str
    tp: float
    sl: float
    horizon: int


DEFAULT_LABELS: List[LabelConfig] = [
    # Scalping / short day-trade labels
    LabelConfig(name="tp025_sl015_h10", tp=0.0025, sl=0.0015, horizon=10),
    LabelConfig(name="tp030_sl020_h10", tp=0.0030, sl=0.0020, horizon=10),
    LabelConfig(name="tp030_sl020_h15", tp=0.0030, sl=0.0020, horizon=15),  # main realistic target
    LabelConfig(name="tp035_sl020_h15", tp=0.0035, sl=0.0020, horizon=15),
    LabelConfig(name="tp040_sl025_h20", tp=0.0040, sl=0.0025, horizon=20),
    LabelConfig(name="tp050_sl030_h20", tp=0.0050, sl=0.0030, horizon=20),

    # Previous/reference labels, useful for comparison
    LabelConfig(name="tp060_sl040_h20", tp=0.0060, sl=0.0040, horizon=20),
    LabelConfig(name="tp080_sl050_h30", tp=0.0080, sl=0.0050, horizon=30),
]


# ---------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_feature_columns(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Feature columns file not found: {path}")

    cols = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    if not cols:
        raise ValueError(f"No feature columns found in {path}")

    return cols


def load_features(path: Path, start: Optional[str], end: Optional[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {path}")

    logging.info("Reading features from %s", path)
    df = pd.read_parquet(path)

    if not isinstance(df.index, pd.DatetimeIndex):
        if "open_time" in df.columns:
            df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
            df = df.set_index("open_time")
        elif "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        else:
            raise ValueError("Dataset must have a DatetimeIndex or an open_time/timestamp column.")

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df.sort_index()

    if start:
        df = df.loc[df.index >= pd.Timestamp(start, tz="UTC")]

    if end:
        df = df.loc[df.index <= pd.Timestamp(end, tz="UTC")]

    logging.info(
        "Input rows=%d columns=%d range=[%s, %s]",
        len(df),
        len(df.columns),
        df.index.min(),
        df.index.max(),
    )

    required = ["close", "high", "low"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLC columns: {missing}")

    return df


# ---------------------------------------------------------------------
# Label engine
# ---------------------------------------------------------------------

def build_tp_before_sl_label(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    tp: float,
    sl: float,
    horizon: int,
) -> Dict[str, np.ndarray]:
    """
    Long-only TP-before-SL label.

    Entry price:
        close[t]

    Future window:
        t+1 ... t+horizon

    TP price:
        close[t] * (1 + tp)

    SL price:
        close[t] * (1 - sl)

    Ambiguous case:
        TP and SL are both touched in the same future candle before any prior event.
        With 1m OHLC data we do not know intrabar order.
        We assign target=0 by default and flag ambiguous=1.
    """
    n = len(close)

    target = np.zeros(n, dtype=np.int8)
    label_valid = np.zeros(n, dtype=np.int8)

    tp_first = np.zeros(n, dtype=np.int8)
    sl_first = np.zeros(n, dtype=np.int8)
    neither = np.zeros(n, dtype=np.int8)
    ambiguous = np.zeros(n, dtype=np.int8)

    time_to_event = np.full(n, np.nan, dtype=np.float32)
    event_type = np.full(n, "invalid", dtype=object)

    # Realized max/min movement inside horizon
    future_max_return = np.full(n, np.nan, dtype=np.float32)
    future_min_return = np.full(n, np.nan, dtype=np.float32)
    future_close_return = np.full(n, np.nan, dtype=np.float32)

    last_valid_i = n - horizon - 1

    for i in range(0, max(last_valid_i + 1, 0)):
        entry = close[i]

        if not np.isfinite(entry) or entry <= 0:
            continue

        label_valid[i] = 1

        tp_price = entry * (1.0 + tp)
        sl_price = entry * (1.0 - sl)

        h = high[i + 1 : i + horizon + 1]
        l = low[i + 1 : i + horizon + 1]
        c = close[i + 1 : i + horizon + 1]

        future_max_return[i] = np.nanmax(h / entry - 1.0)
        future_min_return[i] = np.nanmin(l / entry - 1.0)
        future_close_return[i] = c[-1] / entry - 1.0

        tp_hit = h >= tp_price
        sl_hit = l <= sl_price

        tp_indices = np.flatnonzero(tp_hit)
        sl_indices = np.flatnonzero(sl_hit)

        if len(tp_indices) == 0 and len(sl_indices) == 0:
            neither[i] = 1
            event_type[i] = "neither"
            time_to_event[i] = float(horizon)
            target[i] = 0
            continue

        first_tp = int(tp_indices[0]) if len(tp_indices) else None
        first_sl = int(sl_indices[0]) if len(sl_indices) else None

        if first_tp is not None and first_sl is not None and first_tp == first_sl:
            ambiguous[i] = 1
            event_type[i] = "ambiguous"
            time_to_event[i] = float(first_tp + 1)
            target[i] = 0
            continue

        if first_tp is not None and (first_sl is None or first_tp < first_sl):
            tp_first[i] = 1
            event_type[i] = "tp_first"
            time_to_event[i] = float(first_tp + 1)
            target[i] = 1
            continue

        if first_sl is not None and (first_tp is None or first_sl < first_tp):
            sl_first[i] = 1
            event_type[i] = "sl_first"
            time_to_event[i] = float(first_sl + 1)
            target[i] = 0
            continue

    return {
        "target": target,
        "label_valid": label_valid,
        "tp_first": tp_first,
        "sl_first": sl_first,
        "neither": neither,
        "ambiguous": ambiguous,
        "time_to_event": time_to_event,
        "event_type": event_type,
        "future_max_return": future_max_return,
        "future_min_return": future_min_return,
        "future_close_return": future_close_return,
    }


def add_labels(df: pd.DataFrame, labels: List[LabelConfig]) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)

    metadata: Dict[str, dict] = {}

    new_cols = {}

    for cfg in labels:
        logging.info(
            "Building label %s: TP=%.4f SL=%.4f horizon=%d",
            cfg.name,
            cfg.tp,
            cfg.sl,
            cfg.horizon,
        )

        result = build_tp_before_sl_label(
            close=close,
            high=high,
            low=low,
            tp=cfg.tp,
            sl=cfg.sl,
            horizon=cfg.horizon,
        )

        prefix = cfg.name

        new_cols[f"target_{prefix}"] = result["target"]
        new_cols[f"label_valid_{prefix}"] = result["label_valid"]
        new_cols[f"tp_first_{prefix}"] = result["tp_first"]
        new_cols[f"sl_first_{prefix}"] = result["sl_first"]
        new_cols[f"neither_{prefix}"] = result["neither"]
        new_cols[f"ambiguous_{prefix}"] = result["ambiguous"]
        new_cols[f"time_to_event_{prefix}"] = result["time_to_event"]
        new_cols[f"event_type_{prefix}"] = result["event_type"]
        new_cols[f"future_max_return_{prefix}"] = result["future_max_return"]
        new_cols[f"future_min_return_{prefix}"] = result["future_min_return"]
        new_cols[f"future_close_return_{prefix}"] = result["future_close_return"]

        valid = result["label_valid"].astype(bool)
        target_valid = result["target"][valid]

        metadata[prefix] = {
            **asdict(cfg),
            "target_col": f"target_{prefix}",
            "valid_col": f"label_valid_{prefix}",
            "valid_rows": int(valid.sum()),
            "invalid_rows": int((~valid).sum()),
            "positive_rows": int(target_valid.sum()) if len(target_valid) else 0,
            "positive_rate": float(target_valid.mean()) if len(target_valid) else None,
            "tp_first": int(result["tp_first"][valid].sum()),
            "sl_first": int(result["sl_first"][valid].sum()),
            "neither": int(result["neither"][valid].sum()),
            "ambiguous": int(result["ambiguous"][valid].sum()),
        }

    labeled = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return labeled, metadata


# ---------------------------------------------------------------------
# Optional economic preview
# ---------------------------------------------------------------------

def breakeven_win_rate(tp: float, sl: float, roundtrip_fee: float, slippage: float) -> float:
    win = tp - roundtrip_fee - slippage
    loss = sl + roundtrip_fee + slippage

    if win <= 0:
        return float("inf")

    return loss / (loss + win)


def add_economic_preview(metadata: Dict[str, dict], roundtrip_fee: float, slippage: float) -> None:
    for name, m in metadata.items():
        tp = float(m["tp"])
        sl = float(m["sl"])
        win_net = tp - roundtrip_fee - slippage
        loss_net = -sl - roundtrip_fee - slippage
        br = breakeven_win_rate(tp, sl, roundtrip_fee, slippage)

        m["economic_preview"] = {
            "roundtrip_fee": roundtrip_fee,
            "slippage": slippage,
            "net_win_if_tp": win_net,
            "net_loss_if_sl": loss_net,
            "breakeven_win_rate": br,
            "warning": (
                "TP is smaller than or equal to assumed costs; this setup is not economically viable."
                if win_net <= 0
                else None
            ),
        }


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def parse_custom_labels(raw: Optional[str]) -> List[LabelConfig]:
    """
    Parse custom labels in the format:
        name,tp,sl,horizon;name,tp,sl,horizon

    Example:
        custom030,0.003,0.002,15;custom040,0.004,0.0025,20
    """
    if not raw:
        return DEFAULT_LABELS

    labels: List[LabelConfig] = []

    for item in raw.split(";"):
        item = item.strip()
        if not item:
            continue

        parts = [p.strip() for p in item.split(",")]
        if len(parts) != 4:
            raise ValueError(
                "Custom labels must use: name,tp,sl,horizon;name,tp,sl,horizon"
            )

        name, tp, sl, horizon = parts
        labels.append(LabelConfig(name=name, tp=float(tp), sl=float(sl), horizon=int(horizon)))

    if not labels:
        raise ValueError("No valid custom labels parsed.")

    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build TP-before-SL labels for ADAUSDC XGBoost dataset."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/features/adausdc_1m_features.parquet"),
        help="Input feature parquet.",
    )
    parser.add_argument(
        "--feature-columns",
        type=Path,
        default=Path("data/features/adausdc_1m_features_feature_columns.txt"),
        help="Feature column list generated by 02_build_features.py.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/labels/adausdc_1m_labeled.parquet"),
        help="Output labeled parquet.",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=Path("data/labels/adausdc_1m_label_metadata.json"),
        help="Output label metadata JSON.",
    )
    parser.add_argument(
        "--model-columns-output",
        type=Path,
        default=Path("data/labels/adausdc_1m_model_columns.txt"),
        help="Output feature columns file for model training.",
    )

    parser.add_argument("--start", type=str, default=None, help="Optional UTC start date.")
    parser.add_argument("--end", type=str, default=None, help="Optional UTC end date.")

    parser.add_argument(
        "--custom-labels",
        type=str,
        default=None,
        help=(
            "Optional custom labels. Format: name,tp,sl,horizon;name,tp,sl,horizon. "
            "Example: tp030_sl020_h15,0.003,0.002,15"
        ),
    )

    parser.add_argument(
        "--drop-invalid-future",
        action="store_true",
        help="Drop rows that are invalid for the largest horizon.",
    )

    parser.add_argument(
        "--roundtrip-fee",
        type=float,
        default=0.0015,
        help=(
            "Assumed round-trip fee for economic preview only. "
            "Default 0.15%% = 0.0015. Adjust according to Binance tier/order type."
        ),
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0003,
        help="Assumed slippage for economic preview only. Default 0.03%% = 0.0003.",
    )

    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()

    labels = parse_custom_labels(args.custom_labels)

    df = load_features(args.input, args.start, args.end)
    feature_cols = load_feature_columns(args.feature_columns)

    missing_features = [c for c in feature_cols if c not in df.columns]
    if missing_features:
        raise ValueError(
            f"{len(missing_features)} model feature columns are missing from the feature dataset. "
            f"First missing: {missing_features[:20]}"
        )

    labeled, metadata = add_labels(df, labels)
    add_economic_preview(metadata, args.roundtrip_fee, args.slippage)

    if args.drop_invalid_future:
        max_h = max(c.horizon for c in labels)
        valid_cols = [f"label_valid_{c.name}" for c in labels if c.horizon == max_h]
        keep = labeled[valid_cols[0]].astype(bool)
        before = len(labeled)
        labeled = labeled.loc[keep].copy()
        logging.info("Dropped invalid future-window rows: %d -> %d", before, len(labeled))
    else:
        logging.info("Keeping invalid future-window rows. Use label_valid_* columns to filter before training.")

    ensure_dir(args.output.parent)
    ensure_dir(args.metadata_output.parent)
    ensure_dir(args.model_columns_output.parent)

    logging.info("Saving labeled dataset to %s", args.output)
    labeled.to_parquet(args.output)

    full_metadata = {
        "input": str(args.input),
        "output": str(args.output),
        "feature_columns": str(args.feature_columns),
        "n_rows": int(len(labeled)),
        "n_columns": int(len(labeled.columns)),
        "labels": metadata,
        "main_recommended_target": "target_tp030_sl020_h15",
        "main_recommended_valid_col": "label_valid_tp030_sl020_h15",
        "notes": [
            "For +0.30% targets, profitability depends strongly on fees and slippage.",
            "Prefer limit-maker execution or low-fee tier if possible.",
            "Use label_valid_* to remove rows without full future horizon before training.",
            "Do not use future_* columns as model features.",
        ],
    }

    with open(args.metadata_output, "w", encoding="utf-8") as f:
        json.dump(full_metadata, f, indent=2, ensure_ascii=False)

    args.model_columns_output.write_text(
        "\n".join(feature_cols) + "\n",
        encoding="utf-8",
    )

    logging.info("Saved metadata to %s", args.metadata_output)
    logging.info("Saved model columns to %s", args.model_columns_output)
    logging.info(
        "Final rows=%d columns=%d model_features=%d",
        len(labeled),
        len(labeled.columns),
        len(feature_cols),
    )

    for name, m in metadata.items():
        econ = m["economic_preview"]
        logging.info(
            "Label %-18s | valid=%d pos_rate=%.4f TP_first=%d SL_first=%d neither=%d ambiguous=%d | "
            "net_win=%.4f net_loss=%.4f breakeven_wr=%s",
            name,
            m["valid_rows"],
            m["positive_rate"],
            m["tp_first"],
            m["sl_first"],
            m["neither"],
            m["ambiguous"],
            econ["net_win_if_tp"],
            econ["net_loss_if_sl"],
            "inf" if not np.isfinite(econ["breakeven_win_rate"]) else f"{econ['breakeven_win_rate']:.4f}",
        )

    logging.info("Done.")


if __name__ == "__main__":
    main()
