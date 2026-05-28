#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_build_features_multiframe_base.py

Build feature and label datasets for one or more symbols on 3m/5m/15m using
the same feature families as 02_build_features.py.  Label horizons are
expressed in real minutes in the research plan and converted to bars per
timeframe internally.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    interval_to_minutes,
    interval_to_timedelta,
    load_numbered_module,
    MULTIFRAME_LABEL_PLAN,
    parse_csv,
    read_kline_parquet,
    setup_logging,
    validate_time_grid,
    write_json,
    write_lines,
)

LABEL_PLAN = MULTIFRAME_LABEL_PLAN


def raw_path(base_dir: Path, symbol: str, timeframe: str) -> Path:
    return base_dir / symbol / timeframe / f"{symbol}_{timeframe}_klines.parquet"


def ensure_time_grid(df: pd.DataFrame, symbol: str, timeframe: str, fill: bool = False) -> pd.DataFrame:
    freq = interval_to_timedelta(timeframe)
    full_index = pd.date_range(df.index.min(), df.index.max(), freq=freq, tz="UTC")
    out = df.reindex(full_index)
    out.index.name = "open_time"
    flag_col = f"{symbol.lower()}_missing_flag"
    out[flag_col] = out["close"].isna().astype("int8")
    missing_count = int(out[flag_col].sum())
    if missing_count:
        logging.warning("%s %s has %d missing candles after reindexing.", symbol, timeframe, missing_count)
    else:
        logging.info("%s %s grid OK.", symbol, timeframe)

    if fill:
        price_cols = [c for c in ["open", "high", "low", "close"] if c in out.columns]
        vol_cols = [
            c
            for c in ["volume", "quote_volume", "num_trades", "taker_buy_base_volume", "taker_buy_quote_volume"]
            if c in out.columns
        ]
        out[price_cols] = out[price_cols].ffill()
        out[vol_cols] = out[vol_cols].fillna(0)
        if "num_trades" in out.columns:
            out["num_trades"] = out["num_trades"].astype("int64")
    return out


def build_feature_dataset(
    timeframe: str,
    asset_symbol: str,
    context_symbol: str,
    asset_path: Path,
    btc_path: Path,
    out_path: Path,
    feature_module_path: Path,
    start: str | None,
    end: str | None,
    drop_initial_nan: bool,
) -> Tuple[pd.DataFrame, List[str]]:
    feature_mod = load_numbered_module(feature_module_path, "feature_mod_02")
    asset_symbol = asset_symbol.upper()
    context_symbol = context_symbol.upper()
    asset_raw = read_kline_parquet(asset_path)
    btc_raw = read_kline_parquet(btc_path)

    for symbol, frame in [(asset_symbol, asset_raw), (context_symbol, btc_raw)]:
        gaps = validate_time_grid(frame, timeframe)
        if not gaps.empty:
            logging.warning("%s %s has %d gaps before feature build.", symbol, timeframe, len(gaps))

    asset = ensure_time_grid(asset_raw, asset_symbol, timeframe, fill=False)
    btc = ensure_time_grid(btc_raw, context_symbol, timeframe, fill=True)

    if start:
        start_ts = pd.Timestamp(start, tz="UTC")
        asset = asset.loc[asset.index >= start_ts]
        btc = btc.loc[btc.index >= start_ts]
    if end:
        end_ts = pd.Timestamp(end, tz="UTC")
        asset = asset.loc[asset.index <= end_ts]
        btc = btc.loc[btc.index <= end_ts]

    asset_alias = "ada" if asset_symbol == "ADAUSDC" else "asset"
    include_legacy_aliases = asset_alias != "ada"

    asset, asset_features = feature_mod.build_asset_features(asset, prefix="")
    asset, time_features = feature_mod.add_time_features(asset)
    btc, btc_features_raw = feature_mod.build_asset_features(btc, prefix="")
    btc_prefixed = btc.add_prefix("btc_")
    btc_features = [f"btc_{c}" for c in btc_features_raw]

    df = asset.join(btc_prefixed, how="left")

    data_quality_features: List[str] = []
    for col in [f"{asset_symbol.lower()}_missing_flag", f"btc_{context_symbol.lower()}_missing_flag"]:
        if col in df.columns:
            data_quality_features.append(col)

    df, cross_features = feature_mod.add_cross_asset_features(
        df,
        asset_alias=asset_alias,
        include_legacy_ada_aliases=include_legacy_aliases,
    )
    df, regime_features = feature_mod.add_regime_features(
        df,
        asset_alias=asset_alias,
        include_legacy_ada_aliases=include_legacy_aliases,
    )

    base_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "num_trades",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "btc_open",
        "btc_high",
        "btc_low",
        "btc_close",
        "btc_volume",
        "btc_quote_volume",
        "btc_num_trades",
        "btc_taker_buy_base_volume",
        "btc_taker_buy_quote_volume",
    ]

    feature_cols = asset_features + time_features + btc_features + cross_features + regime_features + data_quality_features
    seen = set()
    feature_cols = [c for c in feature_cols if not (c in seen or seen.add(c))]

    before = len(df)
    asset_missing_flag = f"{asset_symbol.lower()}_missing_flag"
    if asset_missing_flag in df.columns:
        df = df[df[asset_missing_flag] == 0].copy()
    if before != len(df):
        logging.warning("Removed %d rows with missing %s candles.", before - len(df), asset_symbol)

    df = df.replace([np.inf, -np.inf], np.nan)
    if drop_initial_nan:
        before = len(df)
        df = df.dropna(subset=feature_cols).copy()
        logging.info("Dropped %d rows with feature NaNs/inf warm-up.", before - len(df))

    final_cols = [c for c in base_cols if c in df.columns] + [c for c in feature_cols if c in df.columns]
    df = df[final_cols].copy()

    ensure_dir(out_path.parent)
    df.to_parquet(out_path, index=True)
    write_lines(out_path.with_name(out_path.stem + "_feature_columns.txt"), feature_cols)
    write_json(
        out_path.with_name(out_path.stem + "_feature_metadata.json"),
        {
            "description": f"{asset_symbol} {timeframe} enriched feature dataset derived from local klines",
            "tradable_symbol": asset_symbol,
            "context_symbol": context_symbol,
            "timeframe": timeframe,
            "rows": int(len(df)),
            "start": str(df.index.min()),
            "end": str(df.index.max()),
            "n_features": int(len(feature_cols)),
            "feature_columns_file": str(out_path.with_name(out_path.stem + "_feature_columns.txt")),
            "feature_groups": {
                "asset_features": len(asset_features),
                "time_features": len(time_features),
                "btc_features": len(btc_features),
                "cross_asset_features": len(cross_features),
                "regime_features": len(regime_features),
                "data_quality_features": len(data_quality_features),
            },
            "notes": [
                "Features are current/past only within the candle timeframe.",
                "Window suffixes inherited from 02_build_features.py are bar counts, not always real minutes.",
                "Non-ADA symbols include legacy ada_* aliases for compatibility with existing scanners.",
                "Labels are built separately in the same script when --no-labels is not used.",
            ],
        },
    )
    logging.info("Saved %s %s features rows=%d cols=%d to %s", asset_symbol, timeframe, len(df), len(df.columns), out_path)
    return df, feature_cols


def labels_for_timeframe(timeframe: str, label_mod) -> List[object]:
    tf_minutes = interval_to_minutes(timeframe)
    labels = []
    for item in LABEL_PLAN.get(timeframe, []):
        horizon_bars = int(item["horizon_minutes"] // tf_minutes)
        if item["horizon_minutes"] % tf_minutes:
            horizon_bars += 1
        labels.append(label_mod.LabelConfig(item["name"], float(item["tp"]), float(item["sl"]), horizon_bars))
    return labels


def build_labels_for_dataset(
    timeframe: str,
    df: pd.DataFrame,
    feature_cols: List[str],
    out_path: Path,
    label_module_path: Path,
    roundtrip_fee: float,
    slippage: float,
    drop_invalid_future: bool,
) -> None:
    label_mod = load_numbered_module(label_module_path, "label_mod_03")
    labels = labels_for_timeframe(timeframe, label_mod)
    if not labels:
        logging.warning("No label plan configured for %s; skipping labels.", timeframe)
        return

    labeled, metadata = label_mod.add_labels(df, labels)
    label_mod.add_economic_preview(metadata, roundtrip_fee, slippage)

    for cfg in labels:
        m = metadata[cfg.name]
        m["horizon_bars"] = int(cfg.horizon)
        m["horizon_minutes_real"] = int(LABEL_PLAN[timeframe][[x["name"] for x in LABEL_PLAN[timeframe]].index(cfg.name)]["horizon_minutes"])

    if drop_invalid_future:
        max_h = max(c.horizon for c in labels)
        valid_cols = [f"label_valid_{c.name}" for c in labels if c.horizon == max_h]
        before = len(labeled)
        labeled = labeled[labeled[valid_cols[0]].astype(bool)].copy()
        logging.info("Dropped invalid future rows: %d -> %d", before, len(labeled))

    ensure_dir(out_path.parent)
    labeled.to_parquet(out_path)
    columns_path = out_path.with_name(out_path.stem.replace("_labeled", "") + "_model_columns.txt")
    metadata_path = out_path.with_name(out_path.stem.replace("_labeled", "") + "_label_metadata.json")
    write_lines(columns_path, feature_cols)
    write_json(
        metadata_path,
        {
            "input_timeframe": timeframe,
            "output": str(out_path),
            "n_rows": int(len(labeled)),
            "n_columns": int(len(labeled.columns)),
            "labels": metadata,
            "notes": [
                "Label horizons in names are real minutes from the research plan.",
                "The label engine receives horizon_bars after timeframe conversion.",
                "Future columns must not be used as model features.",
            ],
        },
    )
    logging.info("Saved %s labels to %s", timeframe, out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build multiframe base features and labels.")
    parser.add_argument("--symbols", type=str, default="ADAUSDC", help="Comma-separated tradable symbols.")
    parser.add_argument("--context-symbol", type=str, default="BTCUSDC", help="Context symbol, usually BTCUSDC.")
    parser.add_argument("--timeframes", type=str, default="3m,5m,15m")
    parser.add_argument("--base-dir", type=Path, default=Path("data/raw/binance/spot"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--labels-dir", type=Path, default=Path("data/labels"))
    parser.add_argument("--feature-module", type=Path, default=Path("02_build_features.py"))
    parser.add_argument("--label-module", type=Path, default=Path("03_build_labels.py"))
    parser.add_argument("--start", type=str, default=None)
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--keep-nans", action="store_true")
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--drop-invalid-future", action="store_true")
    parser.add_argument("--roundtrip-fee", type=float, default=0.0010)
    parser.add_argument("--slippage", type=float, default=0.0002)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    context_symbol = args.context_symbol.upper()
    for symbol in parse_csv(args.symbols):
        asset_symbol = symbol.upper()
        for timeframe in parse_csv(args.timeframes):
            asset_path = raw_path(args.base_dir, asset_symbol, timeframe)
            btc_path = raw_path(args.base_dir, context_symbol, timeframe)
            out = args.features_dir / f"{asset_symbol.lower()}_{timeframe}_features.parquet"
            df, feature_cols = build_feature_dataset(
                timeframe=timeframe,
                asset_symbol=asset_symbol,
                context_symbol=context_symbol,
                asset_path=asset_path,
                btc_path=btc_path,
                out_path=out,
                feature_module_path=args.feature_module,
                start=args.start,
                end=args.end,
                drop_initial_nan=not args.keep_nans,
            )
            if not args.no_labels:
                build_labels_for_dataset(
                    timeframe=timeframe,
                    df=df,
                    feature_cols=feature_cols,
                    out_path=args.labels_dir / f"{asset_symbol.lower()}_{timeframe}_labeled.parquet",
                    label_module_path=args.label_module,
                    roundtrip_fee=args.roundtrip_fee,
                    slippage=args.slippage,
                    drop_invalid_future=args.drop_invalid_future,
                )


if __name__ == "__main__":
    main()
