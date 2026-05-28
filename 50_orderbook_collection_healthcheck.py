#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Healthcheck for collected order book snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cross_market_intraday_utils import ensure_dir


def inspect_symbol(symbol_dir: Path) -> dict:
    files = sorted(symbol_dir.glob("date=*/*.parquet"))
    symbol = symbol_dir.name
    if not files:
        return {"symbol": symbol, "files": 0, "rows": 0, "status": "no_files"}
    frames = []
    for path in files:
        try:
            frame = pd.read_parquet(path)
            frame["_file"] = str(path)
            frames.append(frame)
        except Exception:
            continue
    if not frames:
        return {"symbol": symbol, "files": len(files), "rows": 0, "status": "unreadable"}
    df = pd.concat(frames, ignore_index=True)
    df["local_timestamp"] = pd.to_datetime(df["local_timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["local_timestamp"]).sort_values("local_timestamp")
    gaps = df["local_timestamp"].diff().dt.total_seconds()
    dupes = int(df.duplicated(subset=["local_timestamp", "update_id"], keep=False).sum()) if "update_id" in df else int(df.duplicated(subset=["local_timestamp"], keep=False).sum())
    spread_bad = int((pd.to_numeric(df.get("spread", 0), errors="coerce") < 0).sum())
    missing_mid = int(pd.to_numeric(df.get("mid_price", np.nan), errors="coerce").isna().sum())
    latency = np.nan
    if "exchange_timestamp" in df:
        exchange_ts = pd.to_datetime(df["exchange_timestamp"], utc=True, errors="coerce")
        if exchange_ts.notna().any():
            latency = float((df["local_timestamp"] - exchange_ts).dt.total_seconds().median())
    return {
        "symbol": symbol,
        "files": len(files),
        "rows": int(len(df)),
        "start_timestamp": str(df["local_timestamp"].min()),
        "end_timestamp": str(df["local_timestamp"].max()),
        "median_gap_seconds": float(gaps.median()) if gaps.notna().any() else np.nan,
        "max_gap_seconds": float(gaps.max()) if gaps.notna().any() else np.nan,
        "large_gaps_gt_10s": int((gaps > 10).sum()),
        "duplicates": dupes,
        "median_latency_seconds": latency,
        "negative_spread_rows": spread_bad,
        "missing_mid_rows": missing_mid,
        "median_spread_bps": float(pd.to_numeric(df.get("spread_bps", np.nan), errors="coerce").median()),
        "coverage_hours": float((df["local_timestamp"].max() - df["local_timestamp"].min()).total_seconds() / 3600.0) if len(df) > 1 else 0.0,
        "status": "ok" if len(df) and spread_bad == 0 and missing_mid == 0 else "quality_issue",
    }


def write_report(summary: pd.DataFrame, path: Path) -> None:
    lines = ["# Order Book Collection Healthcheck", ""]
    if summary.empty:
        lines.append("Nenhum snapshot encontrado.")
    else:
        headers = list(summary.columns)
        lines.extend(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"])
        for row in summary.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
        lines.extend(
            [
                "",
                "## Observacoes",
                "",
                "- `exchange_timestamp` pode ficar vazio no endpoint REST `/api/v3/depth`; nesse caso a latencia real nao e estimavel.",
                "- Gaps grandes, duplicatas e spreads negativos devem bloquear qualquer integracao futura ao modelo.",
                "- Esta fase apenas acumula historico; order book ainda nao deve entrar no meta-labeling sem cobertura suficiente.",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check orderbook snapshot coverage and quality.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/orderbook_snapshots"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.reports_dir)
    rows = []
    if args.input_dir.exists():
        for symbol_dir in sorted([p for p in args.input_dir.iterdir() if p.is_dir()]):
            rows.append(inspect_symbol(symbol_dir))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.reports_dir / "orderbook_collection_healthcheck.csv", index=False)
    write_report(summary, args.reports_dir / "ORDERBOOK_COLLECTION_HEALTHCHECK.md")


if __name__ == "__main__":
    main()
