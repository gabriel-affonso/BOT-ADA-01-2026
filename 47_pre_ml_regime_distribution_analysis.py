#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-ML conditional distribution diagnostics for diagnostic_meta_labeling_edge_research.

This script does not train models. It asks whether interpretable market
conditions change the future-return and TP-before-SL distributions enough to
justify a small meta-labeling phase.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from cross_market_intraday_utils import ensure_dir, label_path, parse_csv, timeframe_to_minutes


DEFAULT_SYMBOLS = ["XRPUSDC", "ADAUSDC", "SOLUSDC", "DOGEUSDC", "BTCUSDC", "ETHUSDC"]
DEFAULT_TIMEFRAMES = ["15m", "31m", "43m", "61m"]


def target_for_timeframe(timeframe: str) -> tuple[str, str, str, float, float]:
    if timeframe_to_minutes(timeframe) >= 30:
        return (
            "target_tp080_sl040_h8",
            "label_valid_tp080_sl040_h8",
            "future_return_h8",
            0.0080,
            0.0040,
        )
    return (
        "target_tp050_sl025_h20",
        "label_valid_tp050_sl025_h20",
        "future_return_h20",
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


def condition_specs(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    z20 = df.get("jump_zscore_return_20", pd.Series(np.nan, index=df.index))
    btc5 = df.get("btc_cumulative_return_5", pd.Series(np.nan, index=df.index))
    btc_vol = df.get("btc_rolling_vol_20", pd.Series(np.nan, index=df.index))
    market_pos = df.get("market_positive_ratio_5", pd.Series(np.nan, index=df.index))
    vol_z = df.get("volatility_zscore_20", pd.Series(np.nan, index=df.index))
    vol_asset = df.get("volume_zscore_20", pd.Series(np.nan, index=df.index))
    ret5 = df.get("cumulative_return_5", pd.Series(np.nan, index=df.index))
    rel_btc5 = df.get("rel_return_vs_btc_5", pd.Series(np.nan, index=df.index))
    rel_eth5 = df.get("rel_return_vs_eth_5", pd.Series(np.nan, index=df.index))
    reversal = df.get("reversal_risk_flag", pd.Series(0, index=df.index))
    chop = df.get("market_chop_flag", pd.Series(0, index=df.index))
    adverse = df.get("btc_adverse_jump_flag", pd.Series(0, index=df.index))

    btc_vol_med = btc_vol.rolling(500, min_periods=100).median()
    return [
        ("btc_stable", "BTC estavel", df.get("btc_stable_flag", pd.Series(0, index=df.index)) == 1),
        ("btc_up", "BTC em alta", btc5 > 0.0015),
        ("btc_down", "BTC em queda", btc5 < -0.0015),
        ("btc_positive_jump", "BTC com jump positivo", df.get("btc_jump_flag_20", pd.Series(0, index=df.index)).eq(1) & (df.get("btc_log_return_1", 0) > 0)),
        ("btc_negative_jump", "BTC com jump negativo", df.get("btc_jump_flag_20", pd.Series(0, index=df.index)).eq(1) & (df.get("btc_log_return_1", 0) < 0)),
        ("btc_high_volatility", "BTC alta volatilidade", btc_vol > btc_vol_med),
        ("btc_low_volatility", "BTC baixa volatilidade", btc_vol <= btc_vol_med),
        ("market_risk_on", "Market risk-on", df.get("market_risk_on_flag", pd.Series(0, index=df.index)) == 1),
        ("market_risk_off", "Market risk-off", df.get("market_risk_off_flag", pd.Series(0, index=df.index)) == 1),
        ("market_chop", "Market chop", chop == 1),
        ("breadth_positive", "Breadth positivo", market_pos > 0.60),
        ("breadth_negative", "Breadth negativo", market_pos < 0.40),
        ("majority_pairs_positive", "Maioria dos pares positivos", df.get("market_positive_ratio_1", market_pos) > 0.50),
        ("majority_pairs_negative", "Maioria dos pares negativos", df.get("market_positive_ratio_1", market_pos) < 0.50),
        ("relative_strength_btc_positive", "Forca relativa positiva contra BTC", rel_btc5 > 0),
        ("relative_strength_btc_negative", "Forca relativa negativa contra BTC", rel_btc5 < 0),
        ("relative_strength_eth_positive", "Forca relativa positiva contra ETH", rel_eth5 > 0),
        ("high_volume_zscore", "Volume z-score alto", vol_asset > 1.5),
        ("high_volatility_zscore", "Volatilidade z-score alta", vol_z > 1.5),
        ("post_positive_jump", "Pos-jump positivo", df.get("positive_jump_flag", pd.Series(0, index=df.index)) == 1),
        ("post_negative_jump", "Pos-jump negativo", df.get("negative_jump_flag", pd.Series(0, index=df.index)) == 1),
        ("local_momentum_positive", "Momentum local positivo", ret5 > 0),
        ("local_momentum_negative", "Momentum local negativo", ret5 < 0),
        ("reversal_risk", "Reversal risk flag", reversal == 1),
        ("btc_stable_relative_strength", "BTC estavel + ativo forte contra BTC", (df.get("btc_stable_flag", 0) == 1) & (rel_btc5 > 0)),
        ("btc_stable_high_volume", "BTC estavel + volume alto", (df.get("btc_stable_flag", 0) == 1) & (vol_asset > 1.5)),
        ("risk_on_relative_strength", "Risk-on + ativo forte contra BTC", (df.get("market_risk_on_flag", 0) == 1) & (rel_btc5 > 0)),
        ("risk_on_positive_momentum", "Risk-on + momentum positivo", (df.get("market_risk_on_flag", 0) == 1) & (ret5 > 0)),
        ("positive_jump_reversal_risk", "Pos-jump positivo + reversal risk", (z20 > 2.5) & (reversal == 1)),
        ("btc_adverse_asset_positive", "BTC jump adverso + ativo positivo", (adverse == 1) & (ret5 > 0)),
        ("market_chop_reversal", "Market chop + reversao", (chop == 1) & (reversal == 1)),
        ("high_vol_extreme_volume", "Alta volatilidade + volume extremo", (vol_z > 1.5) & (vol_asset.abs() > 2.0)),
    ]


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) < 30 or n_boot <= 0:
        return np.nan, np.nan
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def analyze_condition(
    df: pd.DataFrame,
    mask: pd.Series,
    target_col: str,
    future_col: str,
    tp_return: float,
    sl_return: float,
    roundtrip_fee: float,
    slippage: float,
    rng: np.random.Generator,
    n_boot: int,
) -> dict:
    base_ret = pd.to_numeric(df[future_col], errors="coerce")
    cond = df.loc[mask.fillna(False)]
    cond_ret = pd.to_numeric(cond[future_col], errors="coerce").dropna()
    base_clean = base_ret.dropna()
    target = pd.to_numeric(cond[target_col], errors="coerce")
    base_target = pd.to_numeric(df[target_col], errors="coerce")
    positive_rate = float((cond_ret > 0).mean()) if len(cond_ret) else np.nan
    tp_rate = float(target.mean()) if len(target.dropna()) else np.nan
    base_mean = float(base_clean.mean()) if len(base_clean) else np.nan
    diff = float(cond_ret.mean() - base_mean) if len(cond_ret) else np.nan
    norm_diff = float(diff / base_clean.std(ddof=0)) if len(base_clean) > 1 and base_clean.std(ddof=0) else np.nan
    win_net = tp_return - roundtrip_fee - slippage
    loss_net = -sl_return - roundtrip_fee - slippage
    expectancy_net = tp_rate * win_net + (1.0 - tp_rate) * loss_net if np.isfinite(tp_rate) else np.nan
    expectancy_gross = tp_rate * tp_return + (1.0 - tp_rate) * (-sl_return) if np.isfinite(tp_rate) else np.nan
    ci_low, ci_high = bootstrap_ci(cond_ret.to_numpy(dtype=float), rng, n_boot)
    try:
        p_value = float(mannwhitneyu(cond_ret, base_clean.sample(min(len(base_clean), max(len(cond_ret), 1)), random_state=7), alternative="two-sided").pvalue) if len(cond_ret) >= 20 and len(base_clean) >= 20 else np.nan
    except Exception:
        p_value = np.nan
    by_year = cond.assign(_ret=cond_ret).groupby(cond.index.year)["_ret"].mean()
    return {
        "n_events": int(len(cond_ret)),
        "future_return_mean": float(cond_ret.mean()) if len(cond_ret) else np.nan,
        "future_return_median": float(cond_ret.median()) if len(cond_ret) else np.nan,
        "future_return_p25": float(cond_ret.quantile(0.25)) if len(cond_ret) else np.nan,
        "future_return_p75": float(cond_ret.quantile(0.75)) if len(cond_ret) else np.nan,
        "positive_rate": positive_rate,
        "tp_before_sl_positive_rate": tp_rate,
        "expectancy_gross": float(expectancy_gross) if np.isfinite(expectancy_gross) else np.nan,
        "expectancy_net": float(expectancy_net) if np.isfinite(expectancy_net) else np.nan,
        "diff_vs_universe": diff,
        "normalized_diff_vs_universe": norm_diff,
        "bootstrap_mean_ci_low": ci_low,
        "bootstrap_mean_ci_high": ci_high,
        "mannwhitney_p_value": p_value,
        "stability_blocks": int(by_year.count()),
        "positive_mean_blocks": int((by_year > 0).sum()) if len(by_year) else 0,
        "fragile_few_events": int(len(cond_ret) < 100),
        "unstable_time": int(len(by_year) >= 2 and (by_year > 0).mean() < 0.50),
    }


def write_report(results: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    if results.empty:
        path.write_text("# Pre-ML Regime Distribution Analysis\n\nNenhum resultado gerado.\n", encoding="utf-8")
        return
    eligible = results[(results["n_events"] >= 100) & (results["expectancy_net"] > 0)].copy()
    eligible = eligible.sort_values(["expectancy_net", "n_events"], ascending=[False, False])
    top = results.sort_values(["expectancy_net", "normalized_diff_vs_universe"], ascending=[False, False]).head(20)
    lines = [
        "# Pre-ML Regime Distribution Analysis",
        "",
        "Fase: `diagnostic_meta_labeling_edge_research`.",
        "",
        "Nao houve treinamento de ML nesta etapa. As condicoes foram predefinidas e avaliadas contra o universo do mesmo par/timeframe.",
        "",
        "## Conclusao objetiva",
    ]
    if eligible.empty:
        lines.append("Nenhuma condicao combinou expectancy liquida positiva, tamanho minimo de eventos e estabilidade temporal suficiente de forma conclusiva.")
    else:
        best = eligible.iloc[0]
        lines.append(
            f"A melhor condicao liquida foi `{best['condition']}` em {best['symbol']} {best['timeframe']} "
            f"com expectancy_net={best['expectancy_net']:.6g}, n_events={int(best['n_events'])}."
        )
    lines.extend(["", "## Top condicoes por expectancy liquida", ""])
    view_cols = ["symbol", "timeframe", "condition", "n_events", "expectancy_net", "future_return_mean", "tp_before_sl_positive_rate", "fragile_few_events", "unstable_time"]
    view = top[view_cols].copy()
    headers = list(view.columns)
    lines.extend(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
    )
    for row in view.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    lines.extend(
        [
            "",
            "## Respostas",
            "",
            f"1. Condicoes com expectancy liquida positiva: {len(eligible)} com n_events >= 100.",
            "2. Eventos suficientes: marcados por `fragile_few_events == 0`.",
            "3. Estabilidade temporal: marcada por `unstable_time`; blocos anuais escassos reduzem confianca.",
            "4. Interpretabilidade economica: priorizar BTC estavel, risk-on, forca relativa e momentum local; descartar condicoes raras sem racional.",
            "5. Setup: somente condicoes com n suficiente e racional claro devem virar setup.",
            "6. Se os setups falharem no meta-labeling, a evidencia aponta que OHLCV/cross-market nao contem edge exploravel suficiente apos custos.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pre-ML conditional distribution analysis.")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    parser.add_argument("--timeframes", nargs="+", default=DEFAULT_TIMEFRAMES)
    parser.add_argument("--input-dir", type=Path, default=Path("data/labels_intraday"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--roundtrip-fee", type=float, default=0.001)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--bootstrap-samples", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.reports_dir)
    rng = np.random.default_rng(7)
    rows = []
    for symbol in parse_csv(",".join(args.symbols)):
        for timeframe in args.timeframes:
            path = label_path(args.input_dir, symbol, timeframe)
            if not path.exists():
                continue
            target_col, valid_col, future_col, tp_ret, sl_ret = target_for_timeframe(timeframe)
            df = load_labeled(path)
            required = [target_col, valid_col, future_col]
            if any(c not in df.columns for c in required):
                continue
            df = df[df[valid_col].astype(bool)].copy()
            df = df.dropna(subset=[target_col, future_col])
            if df.empty:
                continue
            for condition, description, mask in condition_specs(df):
                metrics = analyze_condition(
                    df,
                    mask,
                    target_col,
                    future_col,
                    tp_ret,
                    sl_ret,
                    args.roundtrip_fee,
                    args.slippage,
                    rng,
                    args.bootstrap_samples,
                )
                rows.append(
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "target": target_col,
                        "condition": condition,
                        "description": description,
                        **metrics,
                    }
                )
    results = pd.DataFrame(rows)
    results.to_csv(args.reports_dir / "pre_ml_regime_distribution_results.csv", index=False)
    write_report(results, args.reports_dir / "PRE_ML_REGIME_DISTRIBUTION_ANALYSIS.md")


if __name__ == "__main__":
    main()
