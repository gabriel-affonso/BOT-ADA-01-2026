#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Confirm the frozen SOLUSDC aggTrade exhaustion hypothesis.

This script is intentionally not a scan. The primary hypothesis is fixed from
the previous discovery work:

    SOLUSDC, 10s aggTrade window, strict_95 filter,
    exhaustion_after_burst long signal, TP 50 bps, SL 25 bps, timeout 900s.

The discovery window is kept separate from the confirmation window:

    discovery: 2026-05-18 through 2026-05-24
    confirmation: default 90 calendar days before discovery_start

Outputs are written under data/aggtrades/reports plus a root markdown report.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from edge_research_utils import (
    ensure_dir,
    load_numbered_module,
    max_drawdown_from_returns,
    profit_factor,
    setup_logging,
)


PRIMARY_SYMBOL = "SOLUSDC"
CONTROL_SYMBOL = "BTCUSDC"
WINDOW = "10s"
PRIMARY_FILTER = "strict_95"
PRIMARY_EXIT = "tp50_sl25_t900"
FAMILY = "exhaustion_after_burst"
DISCOVERY_START = pd.Timestamp("2026-05-18", tz="UTC")
DISCOVERY_END_EXCLUSIVE = pd.Timestamp("2026-05-25", tz="UTC")


def parse_bool(raw: str) -> bool:
    return str(raw).strip().lower() in {"1", "true", "yes", "y"}


def date_string(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def partition_dates(data_dir: Path, symbol: str) -> List[pd.Timestamp]:
    root = data_dir / "raw" / f"symbol={symbol.upper()}"
    dates = []
    for path in sorted(root.glob("date=*/aggtrades.parquet")):
        raw = path.parent.name.replace("date=", "")
        try:
            dates.append(pd.Timestamp(raw, tz="UTC"))
        except Exception:
            continue
    return dates


def missing_dates(data_dir: Path, symbol: str, start: pd.Timestamp, end_exclusive: pd.Timestamp) -> List[str]:
    have = {date_string(d) for d in partition_dates(data_dir, symbol)}
    expected = pd.date_range(start.normalize(), end_exclusive.normalize() - pd.Timedelta(days=1), freq="D", tz="UTC")
    return [date_string(d) for d in expected if date_string(d) not in have]


def load_raw_for_range(module62, data_dir: Path, symbol: str, start: pd.Timestamp, end_exclusive: pd.Timestamp) -> pd.DataFrame:
    end_inclusive = end_exclusive - pd.Timedelta(microseconds=1)
    return module62.load_raw_aggtrades(data_dir, symbol, start.isoformat(), end_inclusive.isoformat())


def add_confirmation_splits(
    features: pd.DataFrame,
    confirmation_start: pd.Timestamp,
    confirmation_end_exclusive: pd.Timestamp,
) -> pd.DataFrame:
    out = features.copy()
    midpoint = confirmation_start + (confirmation_end_exclusive - confirmation_start) / 2
    split = []
    sample_period = []
    for ts in pd.DatetimeIndex(out.index):
        if DISCOVERY_START <= ts < DISCOVERY_END_EXCLUSIVE:
            sample_period.append("discovery")
            split.append("discovery")
        elif confirmation_start <= ts < confirmation_end_exclusive:
            sample_period.append("confirmation")
            split.append("confirmation_validation" if ts < midpoint else "confirmation_test")
        else:
            sample_period.append("outside")
            split.append("outside")
    out["sample_period"] = sample_period
    out["split"] = split
    return out


def get_by_name(items: Iterable[object], name: str):
    for item in items:
        if getattr(item, "name") == name:
            return item
    raise ValueError(f"No item named {name}")


def variant_definitions(module66, selected_path: Path) -> List[Dict[str, object]]:
    filters = {item.name: item for item in module66.filter_profiles()}
    exits = {item.name: item for item in module66.exit_profiles()}
    selected = pd.read_csv(selected_path) if selected_path.exists() else pd.DataFrame()

    variants: List[Dict[str, object]] = [
        {
            "variant_id": "primary_sol_strict95_tp50",
            "variant_role": "primary",
            "symbol": PRIMARY_SYMBOL,
            "window": WINDOW,
            "filter_profile": filters[PRIMARY_FILTER],
            "exit_profile": exits[PRIMARY_EXIT],
            "enabled": True,
            "skip_reason": "",
        }
    ]

    def selected_contains(symbol: str, filt: str, exit_name: str) -> bool:
        if selected.empty:
            return False
        mask = (
            (selected["symbol"].astype(str).str.upper() == symbol.upper())
            & (selected["window"].astype(str) == WINDOW)
            & (selected["filter_profile"].astype(str) == filt)
            & (selected["exit_profile"].astype(str) == exit_name)
            & (selected["family"].astype(str) == FAMILY)
        )
        return bool(mask.any())

    variants.append(
        {
            "variant_id": "sensitivity_sol_extreme99_tp50",
            "variant_role": "sensitivity",
            "symbol": PRIMARY_SYMBOL,
            "window": WINDOW,
            "filter_profile": filters["extreme_99"],
            "exit_profile": exits[PRIMARY_EXIT],
            "enabled": selected_contains(PRIMARY_SYMBOL, "extreme_99", PRIMARY_EXIT),
            "skip_reason": "not present in previous selected candidates",
        }
    )
    variants.append(
        {
            "variant_id": "sensitivity_sol_strict95_tp80",
            "variant_role": "sensitivity",
            "symbol": PRIMARY_SYMBOL,
            "window": WINDOW,
            "filter_profile": filters[PRIMARY_FILTER],
            "exit_profile": exits["tp80_sl40_t1800"],
            "enabled": selected_contains(PRIMARY_SYMBOL, PRIMARY_FILTER, "tp80_sl40_t1800"),
            "skip_reason": "not present in previous selected candidates",
        }
    )
    variants.append(
        {
            "variant_id": "sensitivity_btc_control_strict95_tp50",
            "variant_role": "negative_control",
            "symbol": CONTROL_SYMBOL,
            "window": WINDOW,
            "filter_profile": filters[PRIMARY_FILTER],
            "exit_profile": exits[PRIMARY_EXIT],
            "enabled": True,
            "skip_reason": "",
        }
    )
    return variants


def costs(module66):
    return module66.cost_scenarios()


def timestamps_to_ns(values: pd.Series) -> np.ndarray:
    idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True))
    return idx.tz_convert("UTC").tz_localize(None).astype("datetime64[ns]").astype("int64").to_numpy()


def simulate_exit_from_arrays(
    times: np.ndarray,
    prices: np.ndarray,
    entry_i: int,
    side: str,
    tp_bps: float,
    sl_bps: float,
    timeout_seconds: int,
    fee_bps: float,
    slippage_bps: float,
    delay_ms: int,
) -> Dict[str, object] | None:
    if entry_i >= len(prices):
        return None
    if delay_ms > 0:
        delayed_ns = int(times[entry_i]) + int(pd.Timedelta(milliseconds=delay_ms).value)
        entry_i = int(np.searchsorted(times, delayed_ns, side="left"))
        if entry_i >= len(prices):
            return None

    entry_time_ns = int(times[entry_i])
    entry_ref = float(prices[entry_i])
    direction = 1.0 if side == "long" else -1.0
    entry_price = entry_ref * (1.0 + direction * slippage_bps / 10_000.0)
    if entry_price <= 0:
        return None

    end_i = int(np.searchsorted(times, entry_time_ns + int(pd.Timedelta(seconds=timeout_seconds).value), side="right"))
    end_i = min(max(end_i, entry_i + 1), len(prices))
    path = prices[entry_i:end_i]
    if len(path) < 2:
        return None

    rel = direction * (path / entry_price - 1.0)
    tp = tp_bps / 10_000.0
    sl = -sl_bps / 10_000.0
    tp_hits = np.flatnonzero(rel >= tp)
    sl_hits = np.flatnonzero(rel <= sl)
    exit_offset = len(path) - 1
    exit_reason = "timeout"
    if len(tp_hits) or len(sl_hits):
        first_tp = int(tp_hits[0]) if len(tp_hits) else 10**18
        first_sl = int(sl_hits[0]) if len(sl_hits) else 10**18
        if first_sl <= first_tp:
            exit_offset = first_sl
            exit_reason = "sl"
        else:
            exit_offset = first_tp
            exit_reason = "tp"

    exit_i = entry_i + exit_offset
    exit_ref = float(prices[exit_i])
    exit_price = exit_ref * (1.0 - direction * slippage_bps / 10_000.0)
    gross_return = direction * (exit_price / entry_price - 1.0)
    net_return = gross_return - 2.0 * fee_bps / 10_000.0
    return {
        "entry_i": entry_i,
        "exit_i": exit_i,
        "entry_timestamp": pd.Timestamp(entry_time_ns, tz="UTC"),
        "exit_timestamp": pd.Timestamp(int(times[exit_i]), tz="UTC"),
        "entry_price": entry_price,
        "exit_price": exit_price,
        "gross_return": gross_return,
        "net_return": net_return,
        "exit_reason": exit_reason,
        "holding_seconds": float((int(times[exit_i]) - entry_time_ns) / 1e9),
        "mfe": float(np.nanmax(rel)),
        "mae": float(np.nanmin(rel)),
    }


def simulate_profile_fast(
    signals: pd.DataFrame,
    raw_trades: pd.DataFrame,
    symbol: str,
    window: str,
    filter_profile,
    exit_profile,
    cost,
    allow_overlap: bool,
) -> List[dict]:
    if signals.empty:
        return []
    raw = raw_trades.dropna(subset=["timestamp", "price"]).copy()
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    raw = raw.dropna(subset=["price"]).sort_values(["timestamp", "aggregate_trade_id"]).reset_index(drop=True)
    times = timestamps_to_ns(raw["timestamp"])
    prices = raw["price"].to_numpy(float)

    rows = []
    next_available_exit_i = -1
    for signal in signals.itertuples(index=False):
        entry_i = int(np.searchsorted(times, pd.Timestamp(signal.available_at).value, side="left"))
        if entry_i >= len(prices):
            continue
        if not allow_overlap and entry_i <= next_available_exit_i:
            continue
        result = simulate_exit_from_arrays(
            times,
            prices,
            entry_i,
            "long",
            exit_profile.tp_bps,
            exit_profile.sl_bps,
            exit_profile.timeout_seconds,
            cost.fee_bps,
            cost.slippage_bps,
            cost.execution_delay_ms,
        )
        if result is None:
            continue
        next_available_exit_i = int(result["exit_i"])
        rows.append(
            {
                "symbol": symbol,
                "window": window,
                "filter_profile": filter_profile.name,
                "exit_profile": exit_profile.name,
                "cost_scenario": cost.name,
                "family": signal.family,
                "side": "long",
                "split": signal.split,
                "signal_timestamp": signal.signal_timestamp,
                "available_at": signal.available_at,
                "signal_reason": signal.reason,
                "signal_imbalance": signal.imbalance,
                "signal_delta_zscore": signal.delta_zscore,
                "signal_volume_zscore": signal.volume_zscore,
                "signal_burst_score": signal.burst_score,
                "signal_absorption_score": signal.absorption_score,
                **{k: v for k, v in result.items() if k not in {"entry_i", "exit_i"}},
            }
        )
    return rows


def metric_row(group: pd.DataFrame) -> Dict[str, float]:
    returns = group["net_return"].to_numpy(float)
    gross_returns = group["gross_return"].to_numpy(float)
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    loss_streak = 0
    max_loss_streak = 0
    for value in returns:
        if value < 0:
            loss_streak += 1
            max_loss_streak = max(max_loss_streak, loss_streak)
        else:
            loss_streak = 0
    avg_gain = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    payoff = float(avg_gain / abs(avg_loss)) if avg_gain > 0 and avg_loss < 0 else 0.0
    return {
        "trades": int(len(group)),
        "expectancy_mean": float(np.mean(returns)) if len(returns) else 0.0,
        "expectancy_median": float(np.median(returns)) if len(returns) else 0.0,
        "gross_expectancy_mean": float(np.mean(gross_returns)) if len(gross_returns) else 0.0,
        "win_rate": float((returns > 0).mean()) if len(returns) else 0.0,
        "profit_factor": profit_factor(returns),
        "cumulative_return": float(np.sum(returns)) if len(returns) else 0.0,
        "estimated_net_return": float(np.sum(returns)) if len(returns) else 0.0,
        "max_drawdown": max_drawdown_from_returns(returns) if len(returns) else 0.0,
        "max_loss_streak": int(max_loss_streak),
        "avg_gain": avg_gain,
        "avg_loss": avg_loss,
        "payoff_ratio": payoff,
        "avg_holding_seconds": float(group["holding_seconds"].mean()) if len(group) else 0.0,
        "tp_rate": float((group["exit_reason"] == "tp").mean()) if len(group) else 0.0,
        "sl_rate": float((group["exit_reason"] == "sl").mean()) if len(group) else 0.0,
        "timeout_rate": float((group["exit_reason"] == "timeout").mean()) if len(group) else 0.0,
    }


def summarize_groups(trades: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=group_cols)
    rows = []
    for keys, group in trades.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update(metric_row(group.sort_values("entry_timestamp")))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_cols)


def period_concentration(period_df: pd.DataFrame) -> Dict[str, float]:
    if period_df.empty:
        return {
            "positive_periods": 0,
            "negative_periods": 0,
            "top1_profit_share": 0.0,
            "top2_profit_share": 0.0,
            "top3_profit_share": 0.0,
            "best_period_return": 0.0,
            "worst_period_return": 0.0,
        }
    totals = period_df["estimated_net_return"].to_numpy(float)
    positives = np.sort(totals[totals > 0])[::-1]
    positive_sum = float(positives.sum())

    def share(n: int) -> float:
        if positive_sum <= 0:
            return 0.0
        return float(positives[:n].sum() / positive_sum)

    return {
        "positive_periods": int((totals > 0).sum()),
        "negative_periods": int((totals < 0).sum()),
        "top1_profit_share": share(1),
        "top2_profit_share": share(2),
        "top3_profit_share": share(3),
        "best_period_return": float(np.max(totals)) if len(totals) else 0.0,
        "worst_period_return": float(np.min(totals)) if len(totals) else 0.0,
    }


def build_daily_weekly(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if trades.empty:
        return pd.DataFrame(), pd.DataFrame()
    work = trades.copy()
    work["signal_date"] = pd.to_datetime(work["signal_timestamp"], utc=True).dt.strftime("%Y-%m-%d")
    work["week_start"] = (
        pd.to_datetime(work["signal_timestamp"], utc=True)
        .dt.to_period("W-SUN")
        .dt.start_time
        .dt.strftime("%Y-%m-%d")
    )
    daily = summarize_groups(
        work,
        ["variant_id", "variant_role", "symbol", "sample_period", "cost_scenario", "signal_date"],
    )
    weekly = summarize_groups(
        work,
        ["variant_id", "variant_role", "symbol", "sample_period", "cost_scenario", "week_start"],
    )
    return daily, weekly


def enrich_summary(summary: pd.DataFrame, daily: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary
    rows = []
    key_cols = ["variant_id", "variant_role", "symbol", "sample_period", "cost_scenario"]
    for row in summary.to_dict("records"):
        key = {col: row[col] for col in key_cols}
        day_mask = pd.Series(True, index=daily.index)
        week_mask = pd.Series(True, index=weekly.index)
        for col, value in key.items():
            day_mask &= daily[col] == value
            week_mask &= weekly[col] == value
        row.update({f"daily_{k}": v for k, v in period_concentration(daily[day_mask]).items()})
        row.update({f"weekly_{k}": v for k, v in period_concentration(weekly[week_mask]).items()})
        row["weekly_positive_share"] = (
            row["weekly_positive_periods"] / (row["weekly_positive_periods"] + row["weekly_negative_periods"])
            if (row["weekly_positive_periods"] + row["weekly_negative_periods"]) > 0
            else 0.0
        )
        rows.append(row)
    return pd.DataFrame(rows)


def classify(primary_confirmation: pd.DataFrame) -> tuple[str, List[str]]:
    reasons: List[str] = []
    if primary_confirmation.empty:
        return "rejeitada", ["no primary confirmation rows were generated"]

    indexed = primary_confirmation.set_index("cost_scenario")
    if "gross_no_cost" not in indexed.index:
        return "rejeitada", ["gross_no_cost scenario missing"]

    gross = indexed.loc["gross_no_cost"]
    low = indexed.loc["low_fee1_slip1"] if "low_fee1_slip1" in indexed.index else None
    default = indexed.loc["default_fee10_slip2"] if "default_fee10_slip2" in indexed.index else None

    gross_alive = (
        gross["trades"] >= 150
        and gross["expectancy_mean"] > 0
        and gross["profit_factor"] > 1.10
        and gross.get("daily_top1_profit_share", 1.0) < 0.50
        and gross.get("daily_top2_profit_share", 1.0) < 0.75
    )
    if not gross_alive:
        if gross["trades"] < 150:
            reasons.append("gross_no_cost has fewer than 150 trades")
        if gross["expectancy_mean"] <= 0:
            reasons.append("gross_no_cost expectancy is not positive")
        if gross["profit_factor"] <= 1.10:
            reasons.append("gross_no_cost profit factor is not above 1.10")
        if gross.get("daily_top1_profit_share", 1.0) >= 0.50 or gross.get("daily_top2_profit_share", 1.0) >= 0.75:
            reasons.append("gross_no_cost profit is concentrated in one or two days")
        return "rejeitada", reasons

    if default is not None and default["expectancy_mean"] > 0 and default["profit_factor"] > 1.05:
        return "candidata para paper trading apenas como monitoramento, sem capital real", [
            "default_fee10_slip2 is positive, but still needs forward confirmation"
        ]

    if low is not None and low["expectancy_mean"] >= -0.00005 and low["profit_factor"] >= 0.95:
        return "candidata para estudo de execucao maker/limit", [
            "low_fee1_slip1 is near breakeven or positive while default costs remain demanding"
        ]

    if low is not None and low["expectancy_mean"] < -0.00005:
        return "sinal bruto existe, mas nao e tradeavel", [
            "gross signal survives, but low_fee1_slip1 is materially negative"
        ]

    return "sinal bruto promissor, mas dependente de execucao low-cost", [
        "gross signal survives, but low-cost execution evidence is incomplete"
    ]


def table_text(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "No data."
    shown = df.head(max_rows)
    try:
        return shown.to_markdown(index=False)
    except Exception:
        return shown.to_string(index=False)


def write_report(
    path: Path,
    args: argparse.Namespace,
    raw_stats: pd.DataFrame,
    summary: pd.DataFrame,
    split_summary: pd.DataFrame,
    daily: pd.DataFrame,
    weekly: pd.DataFrame,
    cost_comparison: pd.DataFrame,
    sensitivity: pd.DataFrame,
    classification: str,
    classification_reasons: List[str],
    skipped_variants: List[Dict[str, str]],
    missing: Dict[str, List[str]],
) -> None:
    primary_summary = summary[
        (summary["variant_role"] == "primary")
        & (summary["sample_period"].isin(["confirmation", "discovery"]))
    ].copy()
    primary_daily = daily[
        (daily["variant_role"] == "primary")
        & (daily["sample_period"] == "confirmation")
        & (daily["cost_scenario"] == "gross_no_cost")
    ].sort_values("signal_date")
    primary_weekly = weekly[
        (weekly["variant_role"] == "primary")
        & (weekly["sample_period"] == "confirmation")
        & (weekly["cost_scenario"] == "gross_no_cost")
    ].sort_values("week_start")
    primary_split = split_summary[
        (split_summary["variant_role"] == "primary")
        & (split_summary["sample_period"] == "confirmation")
    ].sort_values(["cost_scenario", "split"])

    lines = [
        "# AggTrade Exhaustion Confirmation Report",
        "",
        "## Resumo executivo",
        "",
        f"Classificacao conservadora: **{classification}**.",
        "",
    ]
    if classification_reasons:
        lines += ["Razoes principais:", ""]
        lines += [f"- {reason}" for reason in classification_reasons]
        lines.append("")

    lines += [
        "## Hipotese testada",
        "",
        "- Symbol: `SOLUSDC`",
        "- Window: `10s`",
        "- Filter: `strict_95`",
        "- Signal: `exhaustion_after_burst`",
        "- Exit: `TP 50 bps / SL 25 bps / timeout 900s`",
        "- Discovery window preservada: `2026-05-18` a `2026-05-24`.",
        "- Nenhum threshold, janela, filtro, TP, SL ou timeout foi reotimizado neste script.",
        "",
        "## Periodo usado",
        "",
        f"- Confirmation desejada: `{args.confirmation_start}` a `{args.confirmation_end}`.",
        f"- Lookback configurado: `{args.lookback_days}` dias.",
        f"- Overlap de posicoes permitido: `{args.allow_overlap}`.",
        "",
        table_text(raw_stats),
        "",
    ]

    if any(missing.values()):
        lines += ["Dados ausentes por simbolo:", ""]
        for symbol, dates in missing.items():
            if dates:
                preview = ", ".join(dates[:12])
                suffix = " ..." if len(dates) > 12 else ""
                lines.append(f"- `{symbol}`: {len(dates)} datas ausentes: {preview}{suffix}")
        lines.append("")

    lines += [
        "## Metodologia",
        "",
        "Features foram recalculadas em memoria a partir dos parquets brutos de aggTrades, usando a mesma logica causal dos scripts anteriores. O setup primario foi aplicado sem busca de parametros. O periodo de confirmacao foi dividido temporalmente em `confirmation_validation` e `confirmation_test` apenas para leitura de estabilidade; essa divisao nao escolhe parametros.",
        "",
        "Cenarios de custo:",
        "",
        "- `gross_no_cost`: fee 0 bps, slippage 0 bps.",
        "- `low_fee1_slip1`: fee 1 bps por lado, slippage 1 bps por lado.",
        "- `default_fee10_slip2`: fee 10 bps por lado, slippage 2 bps por lado, delay 250 ms.",
        "",
        "## Resultados principais",
        "",
        table_text(primary_summary),
        "",
        "## Comparacao de custos",
        "",
        table_text(cost_comparison),
        "",
        "## Validation/test temporal",
        "",
        "O periodo ampliado foi dividido em dois blocos temporais apenas para leitura de estabilidade; nenhum parametro foi escolhido com base nessa divisao.",
        "",
        table_text(
            primary_split[
                [
                    "split",
                    "cost_scenario",
                    "trades",
                    "expectancy_mean",
                    "profit_factor",
                    "estimated_net_return",
                    "max_drawdown",
                    "win_rate",
                ]
            ]
        ),
        "",
        "## Resultados por dia",
        "",
        "Tabela abaixo: setup primario, periodo de confirmacao, gross_no_cost.",
        "",
        table_text(primary_daily, max_rows=120),
        "",
        "## Resultados por semana",
        "",
        "Tabela abaixo: setup primario, periodo de confirmacao, gross_no_cost.",
        "",
        table_text(primary_weekly, max_rows=60),
        "",
        "## Analise de concentracao",
        "",
        table_text(
            primary_summary[
                [
                    "sample_period",
                    "cost_scenario",
                    "trades",
                    "estimated_net_return",
                    "daily_positive_periods",
                    "daily_negative_periods",
                    "daily_top1_profit_share",
                    "daily_top2_profit_share",
                    "daily_top3_profit_share",
                    "weekly_positive_share",
                    "weekly_best_period_return",
                    "weekly_worst_period_return",
                ]
            ]
        ),
        "",
        "## Comparacao com a semana discovery",
        "",
        table_text(primary_summary.sort_values(["cost_scenario", "sample_period"])),
        "",
        "## Sensibilidade restrita",
        "",
    ]

    if skipped_variants:
        lines += ["Variacoes nao executadas porque nao estavam entre os candidatos selecionados anteriores:", ""]
        for item in skipped_variants:
            lines.append(f"- `{item['variant_id']}`: {item['skip_reason']}")
        lines.append("")

    lines += [
        table_text(sensitivity),
        "",
        "## Conclusao conservadora",
        "",
        f"A hipotese fica classificada como: **{classification}**.",
        "Nao ha declaracao de edge real sem sobrevivencia clara aos custos e sem forward test congelado.",
        "",
        "## Recomendacao do proximo passo",
        "",
    ]
    if classification.startswith("rejeitada"):
        lines.append("Pausar esta configuracao como candidato de trading. Se a frente aggTrade continuar, o proximo passo deve ser coleta/execucao e nao reotimizacao em cima deste periodo.")
    elif "maker/limit" in classification:
        lines.append("Estudar simulacao de execucao maker/limit e adverse selection, mantendo a mesma hipotese congelada antes de qualquer paper trading.")
    elif "monitoramento" in classification:
        lines.append("Rodar paper trading monitorado e congelado por 2-4 semanas, sem capital real, comparando fills reais com a simulacao event-driven.")
    else:
        lines.append("Manter apenas como diagnostico de microestrutura; nao converter em trading real nem em paper trading operacional.")

    ensure_dir(path.parent)
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    module62 = load_numbered_module(Path("62_build_aggtrade_features.py"), "aggtrade_features_62_confirm")
    module64 = load_numbered_module(Path("64_backtest_aggtrade_flow_strategies.py"), "aggtrade_backtest_64_confirm")
    module66 = load_numbered_module(Path("66_backtest_aggtrade_wide_exits.py"), "aggtrade_wide_66_confirm")

    confirmation_start = pd.Timestamp(args.confirmation_start, tz="UTC")
    confirmation_end_exclusive = pd.Timestamp(args.confirmation_end, tz="UTC") + pd.Timedelta(days=1)
    analysis_start = min(confirmation_start, DISCOVERY_START)
    analysis_end_exclusive = max(confirmation_end_exclusive, DISCOVERY_END_EXCLUSIVE) + pd.Timedelta(seconds=1800 + 60)

    variants = variant_definitions(module66, args.selected_candidates)
    enabled_variants = [v for v in variants if bool(v["enabled"])]
    skipped_variants = [
        {"variant_id": str(v["variant_id"]), "skip_reason": str(v["skip_reason"])}
        for v in variants
        if not bool(v["enabled"])
    ]
    symbols = sorted({str(v["symbol"]) for v in enabled_variants})
    missing = {symbol: missing_dates(args.data_dir, symbol, analysis_start, max(confirmation_end_exclusive, DISCOVERY_END_EXCLUSIVE)) for symbol in symbols}

    raw_stats = []
    all_rows: List[dict] = []

    for symbol in symbols:
        raw = load_raw_for_range(module62, args.data_dir, symbol, analysis_start, analysis_end_exclusive)
        enriched_raw = module62.add_trade_fields(raw, args.large_trade_quantile, args.large_trade_window)
        features = module62.aggregate_window(enriched_raw, WINDOW, args.baseline_windows)
        del enriched_raw
        features = module66.enrich_thresholds(features, args.baseline_windows)
        features = add_confirmation_splits(features, confirmation_start, confirmation_end_exclusive)
        raw_stats.append(
            {
                "symbol": symbol,
                "raw_aggtrades_used": int(len(raw)),
                "raw_start": raw["timestamp"].min(),
                "raw_end": raw["timestamp"].max(),
                "feature_windows": int(len(features)),
                "missing_calendar_days": int(len(missing[symbol])),
            }
        )
        logging.info("%s raw=%d features=%d", symbol, len(raw), len(features))

        for variant in [v for v in enabled_variants if str(v["symbol"]) == symbol]:
            max_timeout = int(getattr(variant["exit_profile"], "timeout_seconds"))
            usable = features[
                features["sample_period"].isin(["confirmation", "discovery"])
                & (
                    (features["sample_period"] == "discovery")
                    | (
                        pd.to_datetime(features["window_end"], utc=True)
                        <= confirmation_end_exclusive - pd.Timedelta(seconds=max_timeout)
                    )
                )
            ].copy()
            signals = module66.generate_long_signals(usable, variant["filter_profile"])
            if signals.empty:
                continue
            signals = signals[signals["family"] == FAMILY].copy()
            if signals.empty:
                continue
            signal_period = usable[["sample_period"]].copy()
            signals = signals.merge(
                signal_period,
                left_on="signal_timestamp",
                right_index=True,
                how="left",
            )
            signal_period_map = signals.drop_duplicates("signal_timestamp").set_index("signal_timestamp")["sample_period"]
            for cost in costs(module66):
                rows = simulate_profile_fast(
                    signals,
                    raw,
                    symbol,
                    WINDOW,
                    variant["filter_profile"],
                    variant["exit_profile"],
                    cost,
                    args.allow_overlap,
                )
                for row in rows:
                    row["variant_id"] = variant["variant_id"]
                    row["variant_role"] = variant["variant_role"]
                    row["sample_period"] = signal_period_map.loc[row["signal_timestamp"]]
                all_rows.extend(rows)

        del raw
        del features

    trades = pd.DataFrame(all_rows)
    out_dir = args.data_dir / "reports"
    ensure_dir(out_dir)

    if not trades.empty:
        trades["signal_timestamp"] = pd.to_datetime(trades["signal_timestamp"], utc=True)
        trades["entry_timestamp"] = pd.to_datetime(trades["entry_timestamp"], utc=True)
        trades["exit_timestamp"] = pd.to_datetime(trades["exit_timestamp"], utc=True)
        sort_cols = ["variant_role", "variant_id", "cost_scenario", "signal_timestamp"]
        trades = trades.sort_values(sort_cols).reset_index(drop=True)

    daily, weekly = build_daily_weekly(trades)
    summary = summarize_groups(
        trades,
        ["variant_id", "variant_role", "symbol", "sample_period", "cost_scenario"],
    )
    split_summary = summarize_groups(
        trades,
        ["variant_id", "variant_role", "symbol", "sample_period", "split", "cost_scenario"],
    )
    summary = enrich_summary(summary, daily, weekly)
    cost_comparison = summary[
        (summary["variant_role"] == "primary") & (summary["sample_period"] == "confirmation")
    ].copy()
    sensitivity = summary[summary["variant_role"].isin(["sensitivity", "negative_control"])].copy()

    primary_confirmation = summary[
        (summary["variant_role"] == "primary") & (summary["sample_period"] == "confirmation")
    ].copy()
    classification, reasons = classify(primary_confirmation)

    raw_stats_df = pd.DataFrame(raw_stats)
    trades.to_csv(out_dir / "aggtrade_exhaustion_confirmation_trades.csv", index=False)
    summary.to_csv(out_dir / "aggtrade_exhaustion_confirmation_summary.csv", index=False)
    split_summary.to_csv(out_dir / "aggtrade_exhaustion_confirmation_split_summary.csv", index=False)
    daily.to_csv(out_dir / "aggtrade_exhaustion_confirmation_daily.csv", index=False)
    weekly.to_csv(out_dir / "aggtrade_exhaustion_confirmation_weekly.csv", index=False)
    cost_comparison.to_csv(out_dir / "aggtrade_exhaustion_confirmation_cost_comparison.csv", index=False)
    sensitivity.to_csv(out_dir / "aggtrade_exhaustion_confirmation_sensitivity.csv", index=False)
    (out_dir / "aggtrade_exhaustion_confirmation_raw_stats.csv").write_text(raw_stats_df.to_csv(index=False), encoding="utf-8")
    (out_dir / "aggtrade_exhaustion_confirmation_config.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )
    write_report(
        args.output_report,
        args,
        raw_stats_df,
        summary,
        split_summary,
        daily,
        weekly,
        cost_comparison,
        sensitivity,
        classification,
        reasons,
        skipped_variants,
        missing,
    )
    logging.info("Saved confirmation outputs under %s and %s", out_dir, args.output_report)


def parse_args() -> argparse.Namespace:
    default_start = (DISCOVERY_START - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    default_end = (DISCOVERY_START - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    parser = argparse.ArgumentParser(description="Confirm frozen aggTrade exhaustion hypothesis.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/aggtrades"))
    parser.add_argument("--confirmation-start", type=str, default=default_start)
    parser.add_argument("--confirmation-end", type=str, default=default_end)
    parser.add_argument("--lookback-days", type=int, default=90)
    parser.add_argument("--baseline-windows", type=int, default=720)
    parser.add_argument("--large-trade-quantile", type=float, default=0.95)
    parser.add_argument("--large-trade-window", type=int, default=100_000)
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument(
        "--selected-candidates",
        type=Path,
        default=Path("data/aggtrades/reports/aggtrade_wide_exit_selected_candidates.csv"),
    )
    parser.add_argument("--output-report", type=Path, default=Path("AGGTRADE_EXHAUSTION_CONFIRMATION_REPORT.md"))
    return parser.parse_args()


def main() -> None:
    setup_logging()
    run(parse_args())


if __name__ == "__main__":
    main()
