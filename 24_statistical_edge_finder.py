#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
24_statistical_edge_finder.py

Statistical edge discovery with dynamic label handling across top20 datasets.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# ==================== CONFIG ====================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

TOP20_SYMBOLS = [
    "BTCUSDC", "ETHUSDC", "SOLUSDC", "BNBUSDC", "XRPUSDC", "DOGEUSDC", "ADAUSDC",
    "AVAXUSDC", "LINKUSDC", "TRXUSDC", "DOTUSDC", "LTCUSDC", "BCHUSDC", "UNIUSDC",
    "ATOMUSDC", "ETCUSDC", "FILUSDC", "ICPUSDC", "NEARUSDC", "APTUSDC",
]

logger = logging.getLogger(__name__)


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


setup_logging()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical edge finder.")
    parser.add_argument("--symbols", type=str, default=",".join(TOP20_SYMBOLS))
    parser.add_argument("--timeframes", type=str, default="5m,15m")
    parser.add_argument("--include-context", action="store_true")
    parser.add_argument("--max-datasets", type=int, default=40)
    parser.add_argument("--max-rows", type=int, default=150_000)
    parser.add_argument("--output", type=str, default=str(REPORTS_DIR / "statistical_edge_findings.csv"))
    return parser.parse_args()


def parse_dataset_name(path: Path) -> tuple[Optional[str], Optional[str], bool]:
    name = path.name
    lower = name.lower()
    is_context = "context" in lower or "with_15m_1h_context" in lower
    m = re.match(r"([a-z0-9]+)_(1m|3m|5m|15m)_", lower)
    if m:
        return m.group(1).upper(), m.group(2), is_context
    m2 = re.match(r"([A-Z0-9]+)_(1m|3m|5m|15m)_", name)
    if m2:
        return m2.group(1).upper(), m2.group(2), is_context
    return None, None, is_context


def discover_datasets(
    symbols: List[str],
    timeframes: List[str],
    include_context: bool,
    max_datasets: int,
) -> List[Path]:
    datasets = []
    symbol_set = {s.upper() for s in symbols}
    timeframe_set = {tf.lower() for tf in timeframes}

    for path in sorted((DATA_DIR / "labels").glob("*_labeled.parquet")):
        symbol, timeframe, is_context = parse_dataset_name(path)
        if symbol is None or timeframe is None:
            continue
        if symbol not in symbol_set:
            continue
        if timeframe not in timeframe_set:
            continue
        if is_context and not include_context:
            continue
        datasets.append(path)

    return datasets[:max_datasets] if max_datasets > 0 else datasets


def extract_label_configs(df: pd.DataFrame) -> List[str]:
    target_cfgs = {c.replace("target_", "") for c in df.columns if c.startswith("target_")}
    valid_cfgs = {c.replace("label_valid_", "") for c in df.columns if c.startswith("label_valid_")}
    return sorted(target_cfgs.intersection(valid_cfgs))


def parse_label_tp_sl(label_config: str) -> tuple[float, float]:
    m = re.match(r"tp(\d+)_sl(\d+)_h\d+", label_config)
    if not m:
        return 0.0080, 0.0050
    tp = int(m.group(1)) / 10000.0
    sl = int(m.group(2)) / 10000.0
    return tp, sl


# ==================== SIMPLE STATISTICAL TESTS ====================

def test_mean_reversion(df: pd.DataFrame, window: int = 20) -> Tuple[float, float]:
    df_local = df.copy()
    df_local["ma"] = df_local["close"].rolling(window).mean()
    df_local["dev"] = (df_local["close"] - df_local["ma"]) / (df_local["ma"] * 0.01)
    df_local["next_close"] = df_local["close"].shift(-1)
    df_local["reverted"] = (df_local["next_close"] - df_local["close"]) * df_local["dev"] < 0
    valid = df_local[["ma", "reverted"]].notna().all(axis=1)

    if int(valid.sum()) < 100:
        return 0.0, 1.0

    revert_hits = int(df_local.loc[valid, "reverted"].sum())
    n = int(valid.sum())
    revert_rate = revert_hits / n

    # scipy>=1.7 uses binomtest
    p_value = float(scipy_stats.binomtest(revert_hits, n, 0.5, alternative="greater").pvalue)
    return revert_rate, p_value


def test_momentum(df: pd.DataFrame, lookback: int = 3) -> Tuple[float, float]:
    df_local = df.copy()
    df_local["momentum"] = (df_local["close"] - df_local["close"].shift(lookback)).rolling(2).mean()
    df_local["next_up"] = (df_local["close"].shift(-1) - df_local["close"]) > 0

    df_local["strong_positive"] = df_local["momentum"] > df_local["momentum"].quantile(0.75)
    df_local["strong_negative"] = df_local["momentum"] < df_local["momentum"].quantile(0.25)

    valid_pos = df_local["strong_positive"].fillna(False)
    valid_neg = df_local["strong_negative"].fillna(False)
    if int(valid_pos.sum()) < 50 or int(valid_neg.sum()) < 50:
        return 0.0, 0.0

    up_rate_pos = df_local.loc[valid_pos, "next_up"].astype(float).mean()
    up_rate_neg = df_local.loc[valid_neg, "next_up"].astype(float).mean()
    effect = (up_rate_pos - 0.5) + (0.5 - up_rate_neg)
    return float(effect), float(max(up_rate_pos, up_rate_neg))


def test_label_regime_effect(
    df: pd.DataFrame,
    target_col: str,
    valid_col: str,
    tp_pct: float,
    sl_pct: float,
    window: int = 20,
) -> Dict[str, float]:
    df_local = df[df[valid_col].fillna(False) == True].copy()
    if len(df_local) < 200:
        return {}

    returns = df_local["close"].pct_change()
    vol = returns.rolling(window).std()
    vol_median = vol.median()
    df_local["high_vol"] = vol > vol_median

    low_vol = df_local[~df_local["high_vol"]]
    high_vol = df_local[df_local["high_vol"]]
    if len(low_vol) < 30 or len(high_vol) < 30:
        return {}

    low_wr = float(low_vol[target_col].astype(float).mean())
    high_wr = float(high_vol[target_col].astype(float).mean())
    low_exp = low_wr * (tp_pct - 0.0020) + (1 - low_wr) * (-sl_pct - 0.0020)
    high_exp = high_wr * (tp_pct - 0.0020) + (1 - high_wr) * (-sl_pct - 0.0020)

    return {
        "low_vol_wr": low_wr,
        "high_vol_wr": high_wr,
        "low_vol_exp": low_exp,
        "high_vol_exp": high_exp,
        "vol_effect_exp_abs": abs(high_exp - low_exp),
    }


def test_hour_effect(df: pd.DataFrame, target_col: str, valid_col: str, tp_pct: float, sl_pct: float) -> Dict[str, float]:
    if not isinstance(df.index, pd.DatetimeIndex):
        return {}
    df_local = df[df[valid_col].fillna(False) == True].copy()
    if len(df_local) < 200:
        return {}

    df_local["hour"] = df_local.index.hour
    stats_by_hour = {}
    for hour in range(24):
        hour_data = df_local[df_local["hour"] == hour]
        if len(hour_data) < 20:
            continue
        wr = float(hour_data[target_col].astype(float).mean())
        exp = wr * (tp_pct - 0.0020) + (1 - wr) * (-sl_pct - 0.0020)
        stats_by_hour[hour] = exp

    if not stats_by_hour:
        return {}
    best_hour = max(stats_by_hour, key=stats_by_hour.get)
    worst_hour = min(stats_by_hour, key=stats_by_hour.get)
    return {
        "best_hour": int(best_hour),
        "best_hour_exp": float(stats_by_hour[best_hour]),
        "worst_hour": int(worst_hour),
        "worst_hour_exp": float(stats_by_hour[worst_hour]),
        "hour_spread_exp": float(stats_by_hour[best_hour] - stats_by_hour[worst_hour]),
    }


def test_volume_effect(df: pd.DataFrame, target_col: str, valid_col: str, tp_pct: float, sl_pct: float) -> Dict[str, float]:
    if "volume" not in df.columns:
        return {}
    df_local = df[df[valid_col].fillna(False) == True].copy()
    if len(df_local) < 200:
        return {}

    vol_median = df_local["volume"].median()
    vol_q75 = df_local["volume"].quantile(0.75)

    def wr_exp(sub: pd.DataFrame) -> tuple[float, float]:
        wr = float(sub[target_col].astype(float).mean())
        exp = wr * (tp_pct - 0.0020) + (1 - wr) * (-sl_pct - 0.0020)
        return wr, exp

    out = {}
    low = df_local[df_local["volume"] < vol_median]
    med = df_local[(df_local["volume"] >= vol_median) & (df_local["volume"] < vol_q75)]
    high = df_local[df_local["volume"] >= vol_q75]
    if len(low) >= 30:
        _, out["volume_low_exp"] = wr_exp(low)
    if len(med) >= 30:
        _, out["volume_med_exp"] = wr_exp(med)
    if len(high) >= 30:
        _, out["volume_high_exp"] = wr_exp(high)
    return out


def test_simple_threshold_strategy(
    df: pd.DataFrame,
    feature_name: str,
    threshold: float,
    target_col: str,
    valid_col: str,
    tp_pct: float,
    sl_pct: float,
    direction: str = "above",
) -> Tuple[float, float, int]:
    if feature_name not in df.columns:
        return 0.0, 0.0, 0

    df_local = df[df[valid_col].fillna(False) == True].copy()
    if len(df_local) < 60:
        return 0.0, 0.0, 0

    if direction == "above":
        signal = df_local[feature_name] > threshold
    else:
        signal = df_local[feature_name] < threshold

    trades = df_local[signal]
    if len(trades) < 20:
        return 0.0, 0.0, 0

    wr = float(trades[target_col].astype(float).mean())
    exp = wr * (tp_pct - 0.0020) + (1 - wr) * (-sl_pct - 0.0020)
    return exp, wr, len(trades)


def analyze_dataset_statistics(dataset_path: Path, max_rows: int) -> Optional[Dict]:
    try:
        df = pd.read_parquet(dataset_path)
    except Exception as exc:
        logger.warning("Could not read %s: %s", dataset_path.name, exc)
        return None

    if max_rows > 0 and len(df) > max_rows:
        df = df.tail(max_rows).copy()

    if len(df) < 800:
        return None

    symbol, timeframe, is_context = parse_dataset_name(dataset_path)
    results = {
        "dataset": dataset_path.stem,
        "symbol": symbol,
        "timeframe": timeframe,
        "is_context": is_context,
        "n_rows": len(df),
    }

    # Label selection: evaluate all available and keep best simple strategy.
    label_configs = extract_label_configs(df)
    if not label_configs:
        results["best_simple_exp"] = np.nan
        results["best_simple_strategy"] = None
        results["best_label_config"] = None
        return results

    # Base non-label tests
    mr_rate, mr_pval = test_mean_reversion(df)
    mom_effect, mom_strength = test_momentum(df)
    results["mean_reversion_rate"] = mr_rate
    results["mean_reversion_pval"] = mr_pval
    results["momentum_effect"] = mom_effect
    results["momentum_strength"] = mom_strength

    best_simple = None
    best_label = None
    best_aux_stats = {}

    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume"]]
    feature_cols = [c for c in feature_cols if not c.startswith("target_") and not c.startswith("label_valid_")]

    for label_cfg in label_configs:
        target_col = f"target_{label_cfg}"
        valid_col = f"label_valid_{label_cfg}"
        if target_col not in df.columns or valid_col not in df.columns:
            continue

        tp_pct, sl_pct = parse_label_tp_sl(label_cfg)

        # Test regime/hour/volume by this label config
        reg_stats = test_label_regime_effect(df, target_col, valid_col, tp_pct, sl_pct)
        hour_stats = test_hour_effect(df, target_col, valid_col, tp_pct, sl_pct)
        volume_stats = test_volume_effect(df, target_col, valid_col, tp_pct, sl_pct)

        # Simple threshold scan
        for feat in feature_cols[:12]:
            series = df[feat]
            if series.notna().sum() < 150:
                continue
            mean = series.mean()
            std = series.std()
            if pd.isna(std) or std <= 1e-12:
                continue

            for z in [0.5, 1.0]:
                up_th = mean + z * std
                dn_th = mean - z * std
                up_exp, up_wr, up_n = test_simple_threshold_strategy(
                    df, feat, up_th, target_col, valid_col, tp_pct, sl_pct, "above"
                )
                dn_exp, dn_wr, dn_n = test_simple_threshold_strategy(
                    df, feat, dn_th, target_col, valid_col, tp_pct, sl_pct, "below"
                )

                for direction, exp, wr, n_trades in [
                    ("above", up_exp, up_wr, up_n),
                    ("below", dn_exp, dn_wr, dn_n),
                ]:
                    if n_trades < 40:
                        continue
                    candidate = {
                        "label_config": label_cfg,
                        "feature": feat,
                        "direction": direction,
                        "z": z,
                        "expectancy": exp,
                        "win_rate": wr,
                        "n_trades": n_trades,
                    }
                    if best_simple is None or candidate["expectancy"] > best_simple["expectancy"]:
                        best_simple = candidate
                        best_label = label_cfg
                        best_aux_stats = {}
                        best_aux_stats.update(reg_stats)
                        best_aux_stats.update(hour_stats)
                        best_aux_stats.update(volume_stats)

    if best_simple is not None:
        results["best_simple_strategy"] = (
            f"{best_simple['feature']} {best_simple['direction']} z={best_simple['z']}"
        )
        results["best_simple_exp"] = best_simple["expectancy"]
        results["best_simple_wr"] = best_simple["win_rate"]
        results["best_simple_n_trades"] = best_simple["n_trades"]
        results["best_label_config"] = best_label
        results.update(best_aux_stats)
    else:
        results["best_simple_strategy"] = None
        results["best_simple_exp"] = np.nan
        results["best_simple_wr"] = np.nan
        results["best_simple_n_trades"] = 0
        results["best_label_config"] = None

    return results


def save_results(all_results: List[Dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not all_results:
        pd.DataFrame(columns=[
            "dataset", "symbol", "timeframe", "best_simple_strategy",
            "best_simple_exp", "best_label_config",
        ]).to_csv(output_path, index=False)
        return
    df = pd.DataFrame(all_results).sort_values("best_simple_exp", ascending=False, na_position="last")
    df.to_csv(output_path, index=False)


def main():
    args = parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    timeframes = [t.strip().lower() for t in args.timeframes.split(",") if t.strip()]
    output_path = Path(args.output)

    logger.info("=" * 80)
    logger.info("STATISTICAL EDGE FINDER")
    logger.info("=" * 80)

    datasets = discover_datasets(
        symbols=symbols,
        timeframes=timeframes,
        include_context=args.include_context,
        max_datasets=args.max_datasets,
    )
    logger.info("Analyzing %d datasets...", len(datasets))

    all_results: List[Dict] = []
    for i, dataset_path in enumerate(datasets, 1):
        logger.info("\n[%d/%d] %s", i, len(datasets), dataset_path.name)
        result = analyze_dataset_statistics(dataset_path, max_rows=args.max_rows)
        if result is None:
            continue
        all_results.append(result)

        if pd.notna(result.get("best_simple_exp")) and result["best_simple_exp"] > 0.0001:
            logger.info(
                "  ✓ Best simple strategy: %s | %s | exp=%.6f",
                result.get("best_label_config"),
                result.get("best_simple_strategy"),
                result.get("best_simple_exp", 0.0),
            )

        # Incremental checkpoint
        save_results(all_results, output_path)

    save_results(all_results, output_path)

    if all_results:
        df = pd.DataFrame(all_results)
        sig_simple = int((df["best_simple_exp"] > 0.0001).sum())
        sig_mr = int((df["mean_reversion_pval"] < 0.05).sum()) if "mean_reversion_pval" in df else 0
        logger.info("\nSimple strategy positives: %d", sig_simple)
        logger.info("Significant mean-reversion datasets: %d", sig_mr)

    logger.info("\n" + "=" * 80)
    logger.info("STATISTICAL ANALYSIS COMPLETE")
    logger.info("=" * 80)
    logger.info("Saved: %s", output_path)


if __name__ == "__main__":
    main()

