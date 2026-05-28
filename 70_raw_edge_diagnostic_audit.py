#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 70: raw edge diagnostic audit.

This is intentionally not another horizontal strategy search. It audits whether
the available OHLCV/cross-market/model outputs contain any simple gross edge
before costs and before complex execution rules.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(".")
REPORT_DIR = ROOT / "data/raw_edge_diagnostics/reports"
REPORT_PATH = ROOT / "RAW_EDGE_DIAGNOSTIC_REPORT.md"

DEFAULT_SYMBOLS = ["BTCUSDC", "ETHUSDC", "SOLUSDC", "XRPUSDC", "BNBUSDC", "ADAUSDC"]
DEFAULT_TIMEFRAMES = ["5m", "15m", "30m", "60m"]
HORIZON_MINUTES = [5, 15, 30, 60, 240]

LOW_COST_ROUND_TRIP = 0.0004
DEFAULT_ROUND_TRIP = 0.0024
MIN_EVENTS = 200


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def timeframe_minutes(timeframe: str) -> int:
    tf = timeframe.lower()
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    raise ValueError(f"Unsupported timeframe: {timeframe}")


def to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce").dt.as_unit("ns")


def feature_path(symbol: str, timeframe: str) -> Path:
    return ROOT / f"data/features_cross_market/{symbol.lower()}_{timeframe}_cross_market_features.parquet"


def load_frame(symbol: str, timeframe: str) -> pd.DataFrame:
    path = feature_path(symbol, timeframe)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df["open_time"] = to_utc(df["open_time"])
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last").reset_index(drop=True)
    df["symbol"] = symbol
    df["timeframe"] = timeframe
    return df.replace([np.inf, -np.inf], np.nan)


def max_drawdown(values: np.ndarray) -> float:
    if len(values) == 0:
        return np.nan
    equity = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, equity])[:-1]
    return float((equity - peak).min()) if len(equity) else 0.0


def profit_factor(values: np.ndarray) -> float:
    gains = values[values > 0].sum()
    losses = values[values < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else np.nan
    return float(gains / abs(losses))


def summarize_returns(values: pd.Series, meta: dict) -> dict:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    wins = clean[clean > 0]
    losses = clean[clean < 0]
    gross_mean = float(np.mean(clean)) if len(clean) else np.nan
    gross_median = float(np.median(clean)) if len(clean) else np.nan
    row = {
        **meta,
        "events": int(len(clean)),
        "gross_mean": gross_mean,
        "gross_median": gross_median,
        "win_rate": float((clean > 0).mean()) if len(clean) else np.nan,
        "profit_factor": profit_factor(clean),
        "avg_gain": float(wins.mean()) if len(wins) else np.nan,
        "avg_loss": float(losses.mean()) if len(losses) else np.nan,
        "payoff_ratio": float(wins.mean() / abs(losses.mean())) if len(wins) and len(losses) else np.nan,
        "total_return": float(clean.sum()) if len(clean) else 0.0,
        "max_drawdown": max_drawdown(clean),
        "low_cost_mean": gross_mean - LOW_COST_ROUND_TRIP if len(clean) else np.nan,
        "default_cost_mean": gross_mean - DEFAULT_ROUND_TRIP if len(clean) else np.nan,
        "max_round_trip_cost_bps": gross_mean * 10_000 if len(clean) else np.nan,
    }
    return row


def add_future_returns(df: pd.DataFrame, horizons: Iterable[int]) -> tuple[pd.DataFrame, list[str]]:
    out = df.copy()
    tf_min = timeframe_minutes(str(out["timeframe"].iloc[0]))
    cols = []
    close = out["close"].astype(float)
    for requested in horizons:
        bars = max(1, int(math.ceil(requested / tf_min)))
        actual = bars * tf_min
        col = f"future_return_{requested}m_actual_{actual}m"
        out[col] = close.shift(-bars) / close - 1.0
        cols.append(col)
    return out, cols


def condition_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    index = df.index
    masks: dict[str, pd.Series] = {"all_rows": pd.Series(True, index=index)}

    if "cumulative_return_20" in df:
        ret20 = pd.to_numeric(df["cumulative_return_20"], errors="coerce")
        masks["momentum_20_positive"] = ret20 > 0
        masks["momentum_20_negative"] = ret20 < 0
    if "trend_regime_medium" in df:
        trend = pd.to_numeric(df["trend_regime_medium"], errors="coerce")
        masks["medium_trend_positive"] = trend > 0
        masks["medium_trend_nonpositive"] = trend <= 0
    if "btc_cumulative_return_20" in df:
        btc20 = pd.to_numeric(df["btc_cumulative_return_20"], errors="coerce")
        masks["btc_20_positive"] = btc20 > 0
        masks["btc_20_negative"] = btc20 < 0
    if "eth_cumulative_return_20" in df:
        eth20 = pd.to_numeric(df["eth_cumulative_return_20"], errors="coerce")
        masks["eth_20_positive"] = eth20 > 0
        masks["eth_20_negative"] = eth20 < 0
    if "market_risk_on_flag" in df:
        masks["market_risk_on"] = pd.to_numeric(df["market_risk_on_flag"], errors="coerce").fillna(0) == 1
    if "market_risk_off_flag" in df:
        masks["market_not_risk_off"] = pd.to_numeric(df["market_risk_off_flag"], errors="coerce").fillna(0) == 0
        masks["market_risk_off"] = pd.to_numeric(df["market_risk_off_flag"], errors="coerce").fillna(0) == 1
    if "volume_zscore_20" in df:
        volz = pd.to_numeric(df["volume_zscore_20"], errors="coerce")
        masks["volume_z20_high"] = volz > 1.0
        masks["volume_z20_low"] = volz < -1.0
    if "atr_pct" in df:
        atr = pd.to_numeric(df["atr_pct"], errors="coerce")
        q30 = atr.quantile(0.30)
        q70 = atr.quantile(0.70)
        masks["atr_pct_low"] = atr <= q30
        masks["atr_pct_mid"] = (atr > q30) & (atr < q70)
        masks["atr_pct_high"] = atr >= q70
    if "hour_utc" in df:
        hour = pd.to_numeric(df["hour_utc"], errors="coerce")
        masks["session_asia_00_07"] = hour.between(0, 7)
        masks["session_europe_08_15"] = hour.between(8, 15)
        masks["session_us_16_23"] = hour.between(16, 23)

    return {k: v.fillna(False).astype(bool) for k, v in masks.items()}


def raw_edge_by_condition(frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for df in frames:
        df, return_cols = add_future_returns(df, HORIZON_MINUTES)
        symbol = str(df["symbol"].iloc[0])
        timeframe = str(df["timeframe"].iloc[0])
        masks = condition_masks(df)
        for condition, mask in masks.items():
            subset = df[mask]
            if len(subset) < MIN_EVENTS:
                continue
            for col in return_cols:
                match = re.match(r"future_return_(\d+)m_actual_(\d+)m", col)
                requested = int(match.group(1)) if match else np.nan
                actual = int(match.group(2)) if match else np.nan
                rows.append(
                    summarize_returns(
                        subset[col],
                        {
                            "symbol": symbol,
                            "timeframe": timeframe,
                            "condition": condition,
                            "requested_horizon_minutes": requested,
                            "actual_horizon_minutes": actual,
                        },
                    )
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    baseline_cols = ["symbol", "timeframe", "requested_horizon_minutes", "actual_horizon_minutes"]
    baseline = out[out["condition"].eq("all_rows")][baseline_cols + ["gross_mean"]].rename(columns={"gross_mean": "baseline_all_gross_mean"})
    out = out.merge(baseline, on=baseline_cols, how="left")
    out["excess_vs_all_mean"] = out["gross_mean"] - out["baseline_all_gross_mean"]
    return out


def bucket_series(series: pd.Series, buckets: int = 5) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce")
    if clean.nunique(dropna=True) < 3:
        return pd.Series(index=series.index, dtype="object")
    try:
        labels = [f"q{i + 1}" for i in range(buckets)]
        return pd.qcut(clean, q=buckets, labels=labels, duplicates="drop")
    except ValueError:
        return pd.Series(index=series.index, dtype="object")


def raw_edge_by_feature_bucket(frames: list[pd.DataFrame]) -> pd.DataFrame:
    bucket_features = [
        "cumulative_return_20",
        "rolling_vol_20",
        "atr_pct",
        "volume_zscore_20",
        "taker_buy_ratio",
        "btc_cumulative_return_20",
        "eth_cumulative_return_20",
        "market_positive_ratio_20",
        "rolling_corr_with_btc_20",
        "rolling_beta_to_btc_50",
    ]
    rows = []
    for df in frames:
        df, return_cols = add_future_returns(df, HORIZON_MINUTES)
        symbol = str(df["symbol"].iloc[0])
        timeframe = str(df["timeframe"].iloc[0])
        for feature in bucket_features:
            if feature not in df.columns:
                continue
            bucket_col = bucket_series(df[feature])
            if bucket_col.dropna().empty:
                continue
            tmp = df.assign(bucket=bucket_col)
            for bucket, subset in tmp.groupby("bucket", observed=True):
                if len(subset) < MIN_EVENTS:
                    continue
                feature_values = pd.to_numeric(subset[feature], errors="coerce")
                for col in return_cols:
                    match = re.match(r"future_return_(\d+)m_actual_(\d+)m", col)
                    rows.append(
                        summarize_returns(
                            subset[col],
                            {
                                "symbol": symbol,
                                "timeframe": timeframe,
                                "feature": feature,
                                "bucket": str(bucket),
                                "feature_min": float(feature_values.min()),
                                "feature_max": float(feature_values.max()),
                                "feature_mean": float(feature_values.mean()),
                                "requested_horizon_minutes": int(match.group(1)) if match else np.nan,
                                "actual_horizon_minutes": int(match.group(2)) if match else np.nan,
                            },
                        )
                    )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    baseline = raw_edge_by_condition(frames)
    if baseline.empty:
        return out
    baseline_cols = ["symbol", "timeframe", "requested_horizon_minutes", "actual_horizon_minutes"]
    base = baseline[baseline["condition"].eq("all_rows")][baseline_cols + ["gross_mean"]].rename(columns={"gross_mean": "baseline_all_gross_mean"})
    out = out.merge(base, on=baseline_cols, how="left")
    out["excess_vs_all_mean"] = out["gross_mean"] - out["baseline_all_gross_mean"]
    return out


def parse_model_id(path: Path) -> dict | None:
    model_id = path.parent.name
    match = re.search(r"_([a-z0-9]+usdc)_([0-9]+m)_", model_id.lower())
    if not match:
        return None
    return {
        "model_id": model_id,
        "symbol": match.group(1).upper(),
        "timeframe": match.group(2),
        "prediction_path": str(path),
    }


def score_bucket_diagnostics(max_models: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail_rows = []
    summary_rows = []
    feature_cache: dict[tuple[str, str], pd.DataFrame] = {}
    paths = sorted((ROOT / "data/models").glob("**/all_fold_predictions.parquet"))[:max_models]
    for path in paths:
        parsed = parse_model_id(path)
        if parsed is None:
            continue
        symbol = parsed["symbol"]
        timeframe = parsed["timeframe"]
        key = (symbol, timeframe)
        try:
            if key not in feature_cache:
                feature_cache[key] = load_frame(symbol, timeframe)
            features, return_cols = add_future_returns(feature_cache[key], HORIZON_MINUTES)
            preds = pd.read_parquet(path)
        except Exception as exc:
            logging.warning("Skipping score diagnostic for %s: %s", path, exc)
            continue
        if "timestamp" not in preds or "y_prob" not in preds:
            continue
        preds = preds.copy()
        preds["timestamp"] = to_utc(preds["timestamp"])
        merged = preds.merge(
            features[["open_time"] + return_cols],
            left_on="timestamp",
            right_on="open_time",
            how="left",
        )
        merged["score_bucket"] = bucket_series(merged["y_prob"])
        if merged["score_bucket"].dropna().empty:
            continue
        for col in return_cols:
            match = re.match(r"future_return_(\d+)m_actual_(\d+)m", col)
            per_bucket = []
            for bucket, subset in merged.groupby("score_bucket", observed=True):
                if len(subset) < 30:
                    continue
                row = summarize_returns(
                    subset[col],
                    {
                        **parsed,
                        "split": "all",
                        "score_bucket": str(bucket),
                        "score_min": float(pd.to_numeric(subset["y_prob"], errors="coerce").min()),
                        "score_max": float(pd.to_numeric(subset["y_prob"], errors="coerce").max()),
                        "score_mean": float(pd.to_numeric(subset["y_prob"], errors="coerce").mean()),
                        "requested_horizon_minutes": int(match.group(1)) if match else np.nan,
                        "actual_horizon_minutes": int(match.group(2)) if match else np.nan,
                    },
                )
                detail_rows.append(row)
                per_bucket.append(row)
            if len(per_bucket) >= 3:
                bdf = pd.DataFrame(per_bucket).sort_values("score_bucket")
                bucket_index = np.arange(len(bdf), dtype=float)
                means = bdf["gross_mean"].to_numpy(float)
                corr = np.corrcoef(bucket_index, means)[0, 1] if np.isfinite(means).all() else np.nan
                summary_rows.append(
                    {
                        **parsed,
                        "requested_horizon_minutes": int(match.group(1)) if match else np.nan,
                        "actual_horizon_minutes": int(match.group(2)) if match else np.nan,
                        "buckets": int(len(bdf)),
                        "events": int(bdf["events"].sum()),
                        "bucket_mean_corr": float(corr) if np.isfinite(corr) else np.nan,
                        "top_bucket_mean": float(bdf.iloc[-1]["gross_mean"]),
                        "bottom_bucket_mean": float(bdf.iloc[0]["gross_mean"]),
                        "top_minus_bottom": float(bdf.iloc[-1]["gross_mean"] - bdf.iloc[0]["gross_mean"]),
                        "top_bucket_low_cost_mean": float(bdf.iloc[-1]["gross_mean"] - LOW_COST_ROUND_TRIP),
                        "is_monotonic_positive": bool(
                            (corr > 0.5)
                            and (bdf.iloc[-1]["gross_mean"] > bdf.iloc[0]["gross_mean"])
                            and (bdf.iloc[-1]["gross_mean"] > LOW_COST_ROUND_TRIP)
                        ),
                    }
                )
    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:
        logging.warning("Could not read %s: %s", path, exc)
        return pd.DataFrame()


def normalize_stage69() -> pd.DataFrame:
    path = ROOT / "data/regime_crossmarket/reports/regime_crossmarket_train_valid_test_summary.csv"
    df = read_csv_if_exists(path)
    if df.empty:
        return pd.DataFrame()
    key_cols = [
        "strategy_family",
        "symbol",
        "timeframe",
        "setup",
        "regime_filter",
        "exit_id",
        "variant",
        "model_name",
        "feature_set",
        "split",
    ]
    test = df[df["split"].eq("test")].copy()
    gross = test[test["cost_scenario"].eq("gross_no_cost")]
    low = test[test["cost_scenario"].eq("low_fee1_slip1")]
    merged = low.merge(
        gross[key_cols + ["expectancy_mean", "profit_factor", "cumulative_return"]].rename(
            columns={
                "expectancy_mean": "gross_expectancy",
                "profit_factor": "gross_profit_factor",
                "cumulative_return": "gross_total_return",
            }
        ),
        on=key_cols,
        how="left",
    )
    rows = []
    for _, row in merged.iterrows():
        rows.append(
            {
                "source": "stage69_regime_crossmarket_atr_metalabel",
                "candidate_id": "|".join(str(row.get(c, "")) for c in key_cols[:-1]),
                "symbol": row.get("symbol"),
                "timeframe": row.get("timeframe"),
                "trades": row.get("trades"),
                "gross_expectancy": row.get("gross_expectancy"),
                "net_expectancy": row.get("expectancy_mean"),
                "gross_profit_factor": row.get("gross_profit_factor"),
                "net_profit_factor": row.get("profit_factor"),
                "gross_total_return": row.get("gross_total_return"),
                "net_total_return": row.get("cumulative_return"),
                "max_drawdown": row.get("max_drawdown"),
                "profit_top2_day_share": row.get("profit_top2_day_share"),
            }
        )
    return pd.DataFrame(rows)


def normalize_aggtrade_wide_exit() -> pd.DataFrame:
    df = read_csv_if_exists(ROOT / "data/aggtrades/reports/aggtrade_wide_exit_summary.csv")
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, row in df.iterrows():
        if str(row.get("split", "")).lower() != "test":
            continue
        rows.append(
            {
                "source": "stage66_aggtrade_wide_exit",
                "candidate_id": "|".join(str(row.get(c, "")) for c in ["symbol", "window", "filter_profile", "exit_profile", "family", "side", "cost_scenario"]),
                "symbol": row.get("symbol"),
                "timeframe": row.get("window"),
                "trades": row.get("trades"),
                "gross_expectancy": np.nan if row.get("cost_scenario") != "gross_no_cost" else row.get("net_expectancy"),
                "net_expectancy": row.get("net_expectancy"),
                "gross_profit_factor": np.nan if row.get("cost_scenario") != "gross_no_cost" else row.get("profit_factor"),
                "net_profit_factor": row.get("profit_factor"),
                "gross_total_return": np.nan if row.get("cost_scenario") != "gross_no_cost" else row.get("total_net_return"),
                "net_total_return": row.get("total_net_return"),
                "max_drawdown": row.get("max_drawdown"),
                "profit_top2_day_share": np.nan,
            }
        )
    return pd.DataFrame(rows)


def normalize_aggtrade_exhaustion() -> pd.DataFrame:
    df = read_csv_if_exists(ROOT / "data/aggtrades/reports/aggtrade_exhaustion_confirmation_summary.csv")
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, row in df.iterrows():
        if str(row.get("sample_period", "")).lower() != "confirmation":
            continue
        rows.append(
            {
                "source": "stage67_aggtrade_exhaustion_confirmation",
                "candidate_id": "|".join(str(row.get(c, "")) for c in ["variant_id", "symbol", "sample_period", "cost_scenario"]),
                "symbol": row.get("symbol"),
                "timeframe": "aggtrade",
                "trades": row.get("trades"),
                "gross_expectancy": row.get("gross_expectancy_mean"),
                "net_expectancy": row.get("expectancy_mean"),
                "gross_profit_factor": np.nan,
                "net_profit_factor": row.get("profit_factor"),
                "gross_total_return": np.nan,
                "net_total_return": row.get("estimated_net_return"),
                "max_drawdown": row.get("max_drawdown"),
                "profit_top2_day_share": row.get("daily_top2_profit_share"),
            }
        )
    return pd.DataFrame(rows)


def normalize_aggtrade_filter() -> pd.DataFrame:
    df = read_csv_if_exists(ROOT / "data/aggtrades/reports/aggtrade_filter_experiments_summary.csv")
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, row in df.iterrows():
        if str(row.get("split", "")).lower() != "test":
            continue
        rows.append(
            {
                "source": "stage68_aggtrade_filters_on_base",
                "candidate_id": "|".join(str(row.get(c, "")) for c in ["strategy_id", "agg_window", "filter_name", "cost_scenario"]),
                "symbol": row.get("symbol"),
                "timeframe": row.get("timeframe"),
                "trades": row.get("trades"),
                "gross_expectancy": row.get("gross_expectancy_mean", np.nan),
                "net_expectancy": row.get("expectancy_mean", np.nan),
                "gross_profit_factor": np.nan,
                "net_profit_factor": row.get("profit_factor", np.nan),
                "gross_total_return": np.nan,
                "net_total_return": row.get("cumulative_return", np.nan),
                "max_drawdown": row.get("max_drawdown", np.nan),
                "profit_top2_day_share": np.nan,
            }
        )
    return pd.DataFrame(rows)


def normalize_old_metalabel() -> pd.DataFrame:
    df = read_csv_if_exists(ROOT / "reports/meta_labeling_results.csv")
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, row in df.iterrows():
        rows.append(
            {
                "source": "old_meta_labeling_results",
                "candidate_id": "|".join(str(row.get(c, "")) for c in ["setup_name", "symbol", "timeframe", "target", "model_type"]),
                "symbol": row.get("symbol"),
                "timeframe": row.get("timeframe"),
                "trades": row.get("trades_selected"),
                "gross_expectancy": np.nan,
                "net_expectancy": row.get("expectancy_per_trade"),
                "gross_profit_factor": np.nan,
                "net_profit_factor": row.get("profit_factor"),
                "gross_total_return": np.nan,
                "net_total_return": row.get("net_profit"),
                "max_drawdown": row.get("max_drawdown"),
                "profit_top2_day_share": np.nan,
            }
        )
    return pd.DataFrame(rows)


def candidate_cost_audit() -> pd.DataFrame:
    parts = [
        normalize_stage69(),
        normalize_aggtrade_wide_exit(),
        normalize_aggtrade_exhaustion(),
        normalize_aggtrade_filter(),
        normalize_old_metalabel(),
    ]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True) if any(not p.empty for p in parts) else pd.DataFrame()
    if df.empty:
        return df
    for col in ["trades", "gross_expectancy", "net_expectancy", "gross_profit_factor", "net_profit_factor", "net_total_return"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["max_round_trip_cost_bps_from_gross"] = df["gross_expectancy"] * 10_000
    df["estimated_cost_drag_bps"] = (df["gross_expectancy"] - df["net_expectancy"]) * 10_000
    df["failure_mode"] = np.select(
        [
            df["gross_expectancy"].notna() & (df["gross_expectancy"] <= 0),
            df["gross_expectancy"].notna() & (df["gross_expectancy"] > 0) & (df["net_expectancy"] <= 0),
            df["gross_expectancy"].notna() & (df["net_expectancy"] > 0) & (df["trades"] < 200),
            df["gross_expectancy"].notna() & (df["net_expectancy"] > 0) & (df["net_profit_factor"] < 1.10),
            df["gross_expectancy"].notna() & (df["net_expectancy"] > 0),
            df["gross_expectancy"].isna() & (df["net_expectancy"] <= 0),
            df["gross_expectancy"].isna() & (df["net_expectancy"] > 0) & (df["trades"] < 200),
            df["gross_expectancy"].isna() & (df["net_expectancy"] > 0) & (df["net_profit_factor"] < 1.10),
            df["gross_expectancy"].isna() & (df["net_expectancy"] > 0),
        ],
        [
            "no_gross_edge",
            "cost_destroyed_gross_edge",
            "low_sample_positive_after_cost",
            "weak_pf_positive_after_cost",
            "positive_after_reported_cost",
            "no_reported_net_edge",
            "gross_unknown_low_sample_positive",
            "gross_unknown_weak_pf_positive",
            "gross_unknown_reported_positive",
        ],
        default="insufficient_gross_data",
    )
    return df.sort_values(["net_expectancy", "gross_expectancy", "trades"], ascending=[False, False, False])


def md_table(df: pd.DataFrame, cols: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    view = df[[c for c in cols if c in df.columns]].head(max_rows).copy()
    if view.empty:
        return "_No rows._"

    def fmt(value) -> str:
        if pd.isna(value):
            return "NA"
        if isinstance(value, (float, np.floating)):
            if math.isinf(float(value)):
                return "inf"
            return f"{float(value):.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    rows = [[fmt(x) for x in row] for row in view.to_numpy()]
    headers = list(view.columns)
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    lines.extend("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |" for row in rows)
    return "\n".join(lines)


def write_report(raw_condition: pd.DataFrame, raw_bucket: pd.DataFrame, score_summary: pd.DataFrame, audit: pd.DataFrame) -> None:
    robust_raw = raw_condition[
        (raw_condition["events"] >= MIN_EVENTS)
        & (raw_condition["gross_mean"] > 0)
        & (raw_condition["low_cost_mean"] > 0)
        & (raw_condition["condition"] != "all_rows")
        & (raw_condition["excess_vs_all_mean"] > 0)
    ].copy()
    robust_raw = robust_raw.sort_values(["low_cost_mean", "excess_vs_all_mean", "events"], ascending=[False, False, False])

    robust_bucket = raw_bucket[
        (raw_bucket["events"] >= MIN_EVENTS)
        & (raw_bucket["gross_mean"] > 0)
        & (raw_bucket["low_cost_mean"] > 0)
        & (raw_bucket["excess_vs_all_mean"] > 0)
    ].copy()
    robust_bucket = robust_bucket.sort_values(["low_cost_mean", "excess_vs_all_mean", "events"], ascending=[False, False, False])

    monotonic = score_summary[score_summary.get("is_monotonic_positive", False).eq(True)].copy() if not score_summary.empty else pd.DataFrame()
    if not monotonic.empty:
        monotonic = monotonic.sort_values(["top_bucket_low_cost_mean", "top_minus_bottom"], ascending=[False, False])

    if robust_raw.empty and robust_bucket.empty and monotonic.empty:
        classification = "a) nenhum edge bruto simples consistente encontrado"
        decision = "Nao ha base ainda para paper trading; a proxima decisao deve ser mudar a formulacao do problema ou investigar relative strength/volatilidade."
    elif monotonic.empty:
        classification = "b) ha bolsao bruto isolado, mas scores/modelos ainda nao ordenam retorno"
        decision = "Usar os bolsoes apenas como diagnostico; nao transformar em estrategia sem validacao temporal dedicada."
    else:
        classification = "c) existe sinal bruto ou monotonicidade suficiente para uma etapa minimalista"
        decision = "Construir uma unica hipotese congelada sobre o melhor bolsao, com splits temporais e custos realistas."

    failure_counts = audit["failure_mode"].value_counts().reset_index() if not audit.empty else pd.DataFrame()
    if not failure_counts.empty:
        failure_counts.columns = ["failure_mode", "count"]

    lines = [
        "# Raw Edge Diagnostic Report",
        "",
        "## Resumo executivo",
        "",
        "Esta etapa congela a expansao horizontal e audita edge bruto, monotonicidade de score e tolerancia a custos.",
        "",
        f"Classificacao: **{classification}**.",
        "",
        decision,
        "",
        "## Metodologia",
        "",
        "- Nao foram otimizados thresholds, exits ou combinacoes de estrategia.",
        "- Retornos futuros sao close-to-close e servem como diagnostico bruto, nao como simulacao executavel.",
        "- Custos de referencia: low-cost 4 bps round-trip e default 24 bps round-trip.",
        "- Score buckets usam `y_prob` ja gerado por modelos anteriores e verificam se score alto ordena retorno futuro.",
        "- Auditoria de candidatos compara etapas recentes e classifica se morreram por ausencia de gross edge ou por custos.",
        "",
        "## Top edge bruto por condicao simples",
        "",
        md_table(
            robust_raw,
            [
                "symbol",
                "timeframe",
                "condition",
                "requested_horizon_minutes",
                "actual_horizon_minutes",
                "events",
                "gross_mean",
                "baseline_all_gross_mean",
                "excess_vs_all_mean",
                "low_cost_mean",
                "profit_factor",
                "win_rate",
                "max_round_trip_cost_bps",
            ],
            max_rows=30,
        ),
        "",
        "## Top edge bruto por bucket de feature",
        "",
        md_table(
            robust_bucket,
            [
                "symbol",
                "timeframe",
                "feature",
                "bucket",
                "requested_horizon_minutes",
                "actual_horizon_minutes",
                "events",
                "gross_mean",
                "baseline_all_gross_mean",
                "excess_vs_all_mean",
                "low_cost_mean",
                "feature_mean",
                "profit_factor",
                "max_round_trip_cost_bps",
            ],
            max_rows=30,
        ),
        "",
        "## Score monotonicity",
        "",
        md_table(
            monotonic,
            [
                "model_id",
                "symbol",
                "timeframe",
                "requested_horizon_minutes",
                "actual_horizon_minutes",
                "events",
                "bucket_mean_corr",
                "top_bucket_mean",
                "bottom_bucket_mean",
                "top_minus_bottom",
                "top_bucket_low_cost_mean",
            ],
            max_rows=30,
        ),
        "",
        "## Auditoria de candidatos recentes",
        "",
        md_table(
            audit,
            [
                "source",
                "symbol",
                "timeframe",
                "trades",
                "gross_expectancy",
                "net_expectancy",
                "net_profit_factor",
                "max_round_trip_cost_bps_from_gross",
                "estimated_cost_drag_bps",
                "failure_mode",
            ],
            max_rows=40,
        ),
        "",
        "## Contagem por modo de falha",
        "",
        md_table(failure_counts, ["failure_mode", "count"], max_rows=20),
        "",
        "## Decisao operacional",
        "",
        "Manter aggTrades congelado como linha principal. Nao iniciar paper trading ate haver um bolsao bruto simples que sobreviva a custos e uma regra minimalista validada fora da amostra.",
        "",
        "Se houver continuidade, priorizar uma destas duas linhas: relative strength cross-pair ou previsao de volatilidade/breakout em timeframes maiores.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Raw edge diagnostic audit.")
    parser.add_argument("--symbols", default=",".join(DEFAULT_SYMBOLS))
    parser.add_argument("--timeframes", default=",".join(DEFAULT_TIMEFRAMES))
    parser.add_argument("--max-models", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    setup_logging()
    args = parse_args()
    ensure_dir(REPORT_DIR)
    symbols = [x.strip().upper() for x in args.symbols.split(",") if x.strip()]
    timeframes = [x.strip() for x in args.timeframes.split(",") if x.strip()]

    frames = []
    inventory_rows = []
    for symbol in symbols:
        for timeframe in timeframes:
            try:
                df = load_frame(symbol, timeframe)
            except FileNotFoundError:
                logging.warning("Missing features for %s %s", symbol, timeframe)
                continue
            frames.append(df)
            inventory_rows.append(
                {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "rows": len(df),
                    "start": df["open_time"].min(),
                    "end": df["open_time"].max(),
                    "path": str(feature_path(symbol, timeframe)),
                }
            )
            logging.info("Loaded %s %s rows=%d", symbol, timeframe, len(df))

    inventory = pd.DataFrame(inventory_rows)
    raw_condition = raw_edge_by_condition(frames)
    raw_bucket = raw_edge_by_feature_bucket(frames)
    score_summary, score_detail = score_bucket_diagnostics(args.max_models)
    audit = candidate_cost_audit()

    outputs = {
        "raw_edge_inventory.csv": inventory,
        "raw_edge_by_condition.csv": raw_condition,
        "raw_edge_by_feature_bucket.csv": raw_bucket,
        "score_bucket_monotonicity.csv": score_summary,
        "score_bucket_details.csv": score_detail,
        "candidate_cost_tolerance_audit.csv": audit,
    }
    for name, df in outputs.items():
        path = REPORT_DIR / name
        df.to_csv(path, index=False)
        logging.info("Saved %s rows=%d", path, len(df))

    write_report(raw_condition, raw_bucket, score_summary, audit)
    logging.info("Saved report %s", REPORT_PATH)


if __name__ == "__main__":
    main()
