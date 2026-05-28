#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build meta-labeling event tables from interpretable setup definitions.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from cross_market_intraday_utils import ensure_dir, label_path, timeframe_to_minutes


OUTCOME_PREFIXES = (
    "target_",
    "label_valid_",
    "tp_first_",
    "sl_first_",
    "neither_",
    "ambiguous_",
    "time_to_event_",
    "future_return_",
    "max_favorable_excursion_",
    "max_adverse_excursion_",
    "realized_rr_",
)
METADATA_COLUMNS = {"open_time", "close_time", "symbol", "interval"}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def read_setups(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    try:
        return json.loads(raw)["setups"]
    except json.JSONDecodeError as exc:
        raise SystemExit("config/meta_labeling_setups.yaml must remain JSON-compatible YAML because PyYAML is not installed.") from exc


def target_for_timeframe(timeframe: str) -> tuple[str, str, str, str, str, float, float]:
    if timeframe_to_minutes(timeframe) >= 30:
        return (
            "target_tp080_sl040_h8",
            "label_valid_tp080_sl040_h8",
            "future_return_h8",
            "max_favorable_excursion_h8",
            "max_adverse_excursion_h8",
            0.0080,
            0.0040,
        )
    return (
        "target_tp050_sl025_h20",
        "label_valid_tp050_sl025_h20",
        "future_return_h20",
        "max_favorable_excursion_h20",
        "max_adverse_excursion_h20",
        0.0050,
        0.0025,
    )


def load_labeled(path: Path) -> pd.DataFrame:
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
    return df.sort_index()


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for col in df.columns:
        if col in METADATA_COLUMNS:
            continue
        if col.startswith(OUTCOME_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def setup_mask(df: pd.DataFrame, setup: dict) -> pd.Series:
    missing = [c for c in setup.get("required_columns", []) if c not in df.columns]
    if missing:
        return pd.Series(False, index=df.index)
    mask = pd.Series(True, index=df.index)
    for cond in setup.get("entry_conditions", []):
        try:
            mask &= df.eval(cond).fillna(False).astype(bool)
        except Exception:
            mask &= False
    return mask


def build_events_for_setup(setup: dict, symbol: str, timeframe: str, input_dir: Path, output_dir: Path) -> dict:
    path = label_path(input_dir, symbol, timeframe)
    if not path.exists():
        return {"setup_name": setup["name"], "symbol": symbol, "timeframe": timeframe, "status": "missing_input", "n_events": 0}
    df = load_labeled(path)
    target_col, valid_col, future_col, mfe_col, mae_col, tp_ret, sl_ret = target_for_timeframe(timeframe)
    required = [target_col, valid_col, future_col, mfe_col, mae_col]
    if any(c not in df.columns for c in required):
        return {"setup_name": setup["name"], "symbol": symbol, "timeframe": timeframe, "status": "missing_target", "n_events": 0}
    mask = setup_mask(df, setup) & df[valid_col].astype(bool)
    events = df.loc[mask].copy()
    if events.empty:
        return {"setup_name": setup["name"], "symbol": symbol, "timeframe": timeframe, "status": "empty", "n_events": 0}
    fee = float(setup.get("costs", {}).get("roundtrip_fee", 0.001))
    slippage = float(setup.get("costs", {}).get("slippage", 0.0002))
    events["event_timestamp"] = events.index
    events["setup_name"] = setup["name"]
    events["event_symbol"] = symbol
    events["event_timeframe"] = timeframe
    events["target_col"] = target_col
    events["tp_before_sl"] = events[target_col].astype("int8")
    events["event_future_return"] = pd.to_numeric(events[future_col], errors="coerce")
    events["event_mfe"] = pd.to_numeric(events[mfe_col], errors="coerce")
    events["event_mae"] = pd.to_numeric(events[mae_col], errors="coerce")
    events["event_realized_rr"] = events["event_future_return"] / sl_ret
    events["estimated_cost"] = fee + slippage
    events["event_net_return"] = events["event_future_return"] - events["estimated_cost"]
    events["meta_label"] = (events["event_net_return"] > 0).astype("int8")
    keep = [
        "event_timestamp",
        "setup_name",
        "event_symbol",
        "event_timeframe",
        "target_col",
        "tp_before_sl",
        "event_future_return",
        "event_mfe",
        "event_mae",
        "event_realized_rr",
        "estimated_cost",
        "event_net_return",
        "meta_label",
    ] + feature_columns(events)
    keep = list(dict.fromkeys([c for c in keep if c in events.columns]))
    out_dir = output_dir
    ensure_dir(out_dir)
    out_path = out_dir / f"{slug(setup['name'])}_{symbol.lower()}_{timeframe}.parquet"
    events[keep].reset_index(drop=True).to_parquet(out_path, index=False)
    return {
        "setup_name": setup["name"],
        "symbol": symbol,
        "timeframe": timeframe,
        "target": target_col,
        "status": "ok",
        "n_events": int(len(events)),
        "meta_positive_rate": float(events["meta_label"].mean()),
        "tp_before_sl_rate": float(events["tp_before_sl"].mean()),
        "mean_net_return": float(events["event_net_return"].mean()),
        "start_timestamp": str(events.index.min()),
        "end_timestamp": str(events.index.max()),
        "output_path": str(out_path),
    }


def write_setup_report(setups: list[dict], summary: pd.DataFrame, reports_dir: Path) -> None:
    lines = ["# Setup Definition Report", "", "Fase: `diagnostic_meta_labeling_edge_research`.", ""]
    for setup in setups:
        lines.extend(
            [
                f"## {setup['name']}",
                "",
                setup.get("description", ""),
                "",
                f"Racional: {setup.get('economic_rationale', '')}",
                "",
                "Condicoes:",
                "",
            ]
        )
        lines.extend([f"- `{c}`" for c in setup.get("entry_conditions", [])])
        rows = summary[summary["setup_name"] == setup["name"]] if not summary.empty else pd.DataFrame()
        lines.extend(["", f"Eventos gerados: {int(rows['n_events'].sum()) if not rows.empty else 0}", ""])
    (reports_dir / "SETUP_DEFINITION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build meta-labeling setup events.")
    parser.add_argument("--setups", type=Path, default=Path("config/meta_labeling_setups.yaml"))
    parser.add_argument("--input-dir", type=Path, default=Path("data/labels_intraday"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/meta_labeling_events"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    ensure_dir(args.reports_dir)
    setups = read_setups(args.setups)
    rows = []
    for setup in setups:
        for symbol in setup.get("allowed_symbols", []):
            for timeframe in setup.get("allowed_timeframes", []):
                rows.append(build_events_for_setup(setup, symbol, timeframe, args.input_dir, args.output_dir))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.reports_dir / "meta_labeling_event_summary.csv", index=False)
    write_setup_report(setups, summary, args.reports_dir)


if __name__ == "__main__":
    main()
