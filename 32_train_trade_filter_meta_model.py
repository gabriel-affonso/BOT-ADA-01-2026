#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train a walk-forward meta-model that filters bad candidate trades."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from conditional_edge_utils import (
    REPORT_DIR,
    candidate_trades,
    conservative_status,
    load_candidate_specs,
    load_regime_dataset,
    metrics_from_trade_frame,
    write_report,
)
from edge_research_utils import ensure_dir, setup_logging


def encode_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    x = df[feature_cols].copy()
    cat = [c for c in x.columns if x[c].dtype == "object"]
    num = [c for c in x.columns if c not in cat]
    x[num] = x[num].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    x[num] = x[num].fillna(x[num].median(numeric_only=True))
    if cat:
        x = pd.get_dummies(x, columns=cat, dummy_na=True)
    return x


def fallback_score(train: pd.DataFrame, test: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    scores = np.zeros(len(test), dtype=float)
    priors = train["target"].mean()
    for col in feature_cols:
        if train[col].dtype != "object":
            continue
        rates = train.groupby(col)["target"].mean()
        scores += test[col].map(rates).fillna(priors).to_numpy(float) - priors
    return priors + scores / max(1, len(feature_cols))


def walkforward_filter(data: pd.DataFrame, feature_cols: list[str], min_keep_frac: float, max_keep_frac: float) -> pd.DataFrame:
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except Exception:
        HistGradientBoostingClassifier = None

    months = sorted(data["month"].dropna().unique())
    rows = []
    for i in range(4, len(months)):
        train_months = months[:i]
        test_month = months[i]
        train = data[data["month"].isin(train_months)].copy()
        test = data[data["month"] == test_month].copy()
        if len(train) < 200 or len(test) < 20 or train["target"].nunique() < 2:
            continue

        if HistGradientBoostingClassifier is None:
            score = fallback_score(train, test, feature_cols)
        else:
            x_train = encode_features(train, feature_cols)
            x_test = encode_features(test, feature_cols).reindex(columns=x_train.columns, fill_value=0)
            model = HistGradientBoostingClassifier(max_iter=80, learning_rate=0.04, max_leaf_nodes=12, l2_regularization=0.2)
            model.fit(x_train, train["target"].astype(int))
            score = model.predict_proba(x_test)[:, 1]

        test = test.copy()
        test["meta_probability"] = score
        q = 1.0 - min(max_keep_frac, max(min_keep_frac, 0.45))
        threshold = float(np.nanquantile(score, q))
        test["meta_threshold"] = threshold
        test["kept_by_filter"] = test["meta_probability"] >= threshold
        test["wf_train_months"] = len(train_months)
        rows.append(test)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-candidates", type=int, default=220)
    parser.add_argument("--min-keep-frac", type=float, default=0.20)
    parser.add_argument("--max-keep-frac", type=float, default=0.65)
    args = parser.parse_args()

    setup_logging()
    ensure_dir(REPORT_DIR)
    regimes = load_regime_dataset()
    candidates = load_candidate_specs()
    trades = candidate_trades(candidates, max_candidates=args.max_candidates)
    if trades.empty:
        raise SystemExit("No candidate trades could be reconstructed.")

    feature_cols = [
        "source",
        "symbol",
        "timeframe",
        "family",
        "tp",
        "sl",
        "max_hold_bars",
        "holding_bars",
        "volatility_bucket",
        "volume_bucket",
        "btc_trend_bucket",
        "eth_trend_bucket",
        "corr_btc_bucket",
        "rs_btc_bucket",
        "rs_universe_bucket",
        "vol_state",
        "liquidity_bucket",
        "ema_distance_bucket",
        "rsi_bucket",
        "drawdown_bucket",
        "breakout_range_condition",
        "hour_utc",
        "day_of_week",
        "realized_vol",
        "atr_relative",
        "volume_relative",
        "trend_local",
        "relative_strength_btc_60",
        "relative_strength_universe_60",
        "ema_distance",
        "local_drawdown",
    ]
    regime_cols = list(dict.fromkeys(["timestamp", "symbol", "timeframe"] + [c for c in feature_cols if c in regimes.columns]))
    data = trades.merge(regimes[regime_cols], on=["timestamp", "symbol", "timeframe"], how="left")
    data["target"] = (data["net_return"] > 0).astype(int)
    use_features = [c for c in feature_cols if c in data.columns]
    filtered = walkforward_filter(data, use_features, args.min_keep_frac, args.max_keep_frac)
    if filtered.empty:
        raise SystemExit("Insufficient data for meta-model walk-forward.")

    filtered.to_csv(REPORT_DIR / "meta_filter_trades.csv", index=False)
    baseline = metrics_from_trade_frame(filtered)
    kept = metrics_from_trade_frame(filtered[filtered["kept_by_filter"]])
    removed = metrics_from_trade_frame(filtered[~filtered["kept_by_filter"]])
    keep_frac = kept["n_trades"] / max(1, baseline["n_trades"])
    interesting = (
        kept["expectancy"] > baseline["expectancy"]
        and kept["expectancy"] > 0
        and kept["profit_factor"] > 1.0
        and kept["max_drawdown"] > baseline["max_drawdown"]
        and args.min_keep_frac <= keep_frac <= args.max_keep_frac
    )
    results = pd.DataFrame(
        [
            {"slice": "baseline_no_filter", **baseline, "keep_fraction": 1.0, "status": conservative_status(baseline)},
            {"slice": "meta_filter_kept", **kept, "keep_fraction": keep_frac, "status": "META_FILTER_WATCH" if interesting else "REJECT"},
            {"slice": "meta_filter_removed", **removed, "keep_fraction": 1.0 - keep_frac, "status": "DIAGNOSTIC"},
        ]
    )
    results.to_csv(REPORT_DIR / "meta_filter_results.csv", index=False)

    lines = [
        "Conditional Edge Discovery - Trade Filter Meta-Model Report",
        "",
        f"Walk-forward evaluated trades: {len(filtered):,}",
        f"Kept trades: {int(kept['n_trades'])} ({keep_frac:.1%})",
        f"Baseline expectancy/PF/DD: {baseline['expectancy']:.6f} / {baseline['profit_factor']:.3f} / {baseline['max_drawdown']:.4f}",
        f"Filtered expectancy/PF/DD: {kept['expectancy']:.6f} / {kept['profit_factor']:.3f} / {kept['max_drawdown']:.4f}",
        "",
        "Decision: " + ("WATCH - filter improved expectancy and drawdown without removing almost all trades." if interesting else "REJECT - filter did not clear conservative improvement criteria."),
    ]
    write_report(REPORT_DIR / "META_FILTER_REPORT.txt", lines)
    logging.info("Wrote meta filter outputs.")


if __name__ == "__main__":
    main()
