#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate the frozen XRPUSDC 5m/15m ensemble on the unseen period after
2026-01-31. This script never retrains, recalibrates, or changes the frozen
threshold/weights; labels are used only for ex-post validation and horizon
validity.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).parent
CONFIG_PATH = PROJECT_ROOT / "reports" / "xrp_forward_candidate" / "xrp_candidate_config.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "xrp_forward_unseen_validation"
UNSEEN_START = pd.Timestamp("2026-02-01T00:00:00Z")

THRESHOLDS = [0.55, 0.57, 0.59, 0.60, 0.608620689655, 0.62, 0.64, 0.66, 0.68, 0.70]
FEES = [0.002, 0.003, 0.004, 0.005, 0.006]
SLIPPAGES = [0.0000, 0.0002, 0.0005]
ENTRY_DELAYS = [1, 2]


@dataclass(frozen=True)
class ExecutionParams:
    threshold: float
    fee_roundtrip: float
    slippage: float
    entry_delay: int
    allow_overlap: bool


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_lines(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def label_horizon_minutes(label: str) -> int:
    match = re.search(r"_h(\d+)$", label)
    if not match:
        raise ValueError(f"Could not parse horizon from label: {label}")
    return int(match.group(1))


def timeframe_minutes(timeframe: str) -> int:
    match = re.fullmatch(r"(\d+)m", timeframe)
    if not match:
        raise ValueError(f"Only minute timeframes are supported here: {timeframe}")
    return int(match.group(1))


def profit_factor(returns: Iterable[float]) -> float:
    arr = np.asarray(list(returns), dtype=float)
    if arr.size == 0:
        return 0.0
    gross_profit = arr[arr > 0].sum()
    gross_loss = -arr[arr < 0].sum()
    if gross_loss <= 0:
        return float("inf") if gross_profit > 0 else 0.0
    return float(gross_profit / gross_loss)


def equity_stats(returns: Iterable[float]) -> Dict[str, float | int]:
    arr = np.asarray(list(returns), dtype=float)
    if arr.size == 0:
        return {
            "total_return_units": 0.0,
            "max_drawdown_units": 0.0,
            "longest_losing_streak": 0,
            "longest_no_new_high_streak": 0,
        }

    equity = np.cumsum(arr)
    peak = np.maximum.accumulate(np.maximum(equity, 0.0))
    drawdown = equity - peak

    losing = 0
    longest_losing = 0
    no_new_high = 0
    longest_no_new_high = 0
    running_peak = 0.0
    for value, eq in zip(arr, equity):
        if value < 0:
            losing += 1
            longest_losing = max(longest_losing, losing)
        else:
            losing = 0

        if eq > running_peak:
            running_peak = eq
            no_new_high = 0
        else:
            no_new_high += 1
            longest_no_new_high = max(longest_no_new_high, no_new_high)

    return {
        "total_return_units": float(arr.sum()),
        "max_drawdown_units": float(drawdown.min()),
        "longest_losing_streak": int(longest_losing),
        "longest_no_new_high_streak": int(longest_no_new_high),
    }


def summarize_returns(trades: pd.DataFrame) -> Dict[str, float | int]:
    returns = trades["net_return"].to_numpy(float) if not trades.empty else np.array([], dtype=float)
    stats = equity_stats(returns)
    return {
        "trades": int(len(returns)),
        "win_rate": float((returns > 0).mean()) if len(returns) else 0.0,
        "expectancy": float(returns.mean()) if len(returns) else 0.0,
        "profit_factor": profit_factor(returns),
        **stats,
    }


def period_summary(trades: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    if trades.empty:
        return pd.DataFrame(columns=[col, "trades", "win_rate", "expectancy", "profit_factor", "total_return_units"])
    for key, group in trades.groupby(col, sort=True):
        summary = summarize_returns(group)
        rows.append(
            {
                col: key,
                "trades": summary["trades"],
                "win_rate": summary["win_rate"],
                "expectancy": summary["expectancy"],
                "profit_factor": summary["profit_factor"],
                "total_return_units": summary["total_return_units"],
            }
        )
    return pd.DataFrame(rows)


def load_labeled(symbol: str, timeframe: str) -> pd.DataFrame:
    path = PROJECT_ROOT / "data" / "labels" / f"{symbol.lower()}_{timeframe}_labeled.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index, utc=True)
    return df.sort_index()


def load_frozen_model(path: Path) -> XGBClassifier:
    model = XGBClassifier()
    model.load_model(path)
    return model


def build_predictions(config: dict) -> tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    symbol = config["symbol"]
    timeframes = config["timeframes"]
    label_map = config["resolved_label_map"]
    weights = {tf: float(config["weights"][tf]) for tf in timeframes}

    frames: Dict[str, pd.DataFrame] = {}
    probs: Dict[str, pd.Series] = {}
    valid_indices = []

    for tf in timeframes:
        df = load_labeled(symbol, tf)
        frames[tf] = df

        label = label_map[tf]
        valid_col = f"label_valid_{label}"
        if valid_col not in df.columns:
            raise ValueError(f"{valid_col} missing from {symbol} {tf} labels")

        artifact = config["artifacts"][tf]
        features = read_lines(Path(artifact["features_path"]))
        missing = [col for col in features if col not in df.columns]
        if missing:
            raise ValueError(f"{symbol} {tf} missing frozen features: {missing[:10]}")

        model = load_frozen_model(Path(artifact["model_path"]))
        mask = (df.index >= UNSEEN_START) & df[valid_col].astype(bool)
        subset = df.loc[mask, features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        probs[tf] = pd.Series(model.predict_proba(subset.to_numpy())[:, 1], index=subset.index, name=f"prob_{tf}")
        valid_indices.append(subset.index)

    common_index = valid_indices[0]
    for idx in valid_indices[1:]:
        common_index = common_index.intersection(idx)
    common_index = common_index.sort_values()
    if len(common_index) == 0:
        raise RuntimeError("No common unseen rows after applying frozen label validity filters.")

    out = pd.DataFrame(index=common_index)
    weighted = np.zeros(len(out), dtype=float)
    for tf in timeframes:
        out[f"prob_{tf}"] = probs[tf].loc[common_index].to_numpy(float)
        weighted += weights[tf] * out[f"prob_{tf}"].to_numpy(float)

    out["weighted_probability"] = weighted
    out["threshold"] = float(config["threshold"])
    out["signal"] = out["weighted_probability"] >= out["threshold"]

    anchor = config["anchor_timeframe"]
    anchor_label = label_map[anchor]
    out["target_anchor"] = frames[anchor].loc[common_index, f"target_{anchor_label}"].fillna(0).astype(int)
    out["open"] = frames[anchor].loc[common_index, "open"].astype(float)
    out["high"] = frames[anchor].loc[common_index, "high"].astype(float)
    out["low"] = frames[anchor].loc[common_index, "low"].astype(float)
    out["close"] = frames[anchor].loc[common_index, "close"].astype(float)
    out = out.reset_index(names="timestamp")
    return out, frames


def build_execution_frame(predictions: pd.DataFrame, anchor_frame: pd.DataFrame) -> pd.DataFrame:
    ohlc = anchor_frame.loc[anchor_frame.index >= UNSEEN_START, ["open", "high", "low", "close"]].astype(float).copy()
    sig = predictions.set_index("timestamp")[
        ["prob_5m", "prob_15m", "weighted_probability", "threshold", "signal", "target_anchor"]
    ]
    data = ohlc.join(sig, how="left")
    data["has_prediction"] = data["weighted_probability"].notna()
    data["signal"] = data["signal"].fillna(False).astype(bool)
    return data


def simulate_trades(
    data: pd.DataFrame,
    config: dict,
    params: ExecutionParams,
) -> pd.DataFrame:
    tp = float(config["tp"])
    sl = float(config["sl"])
    same_candle_rule = config["execution"].get("same_candle_rule", "sl_first")
    if same_candle_rule != "sl_first":
        raise ValueError(f"Unsupported same-candle rule: {same_candle_rule}")

    anchor = config["anchor_timeframe"]
    horizon_minutes = label_horizon_minutes(config["resolved_label_map"][anchor])
    horizon_bars = max(1, int(round(horizon_minutes / timeframe_minutes(anchor))))

    opens = data["open"].to_numpy(float)
    highs = data["high"].to_numpy(float)
    lows = data["low"].to_numpy(float)
    closes = data["close"].to_numpy(float)
    signal_rows = np.flatnonzero(data["signal"].to_numpy(bool))
    next_available_i = 0
    trades: List[dict] = []

    for signal_i in signal_rows:
        if signal_i < next_available_i and not params.allow_overlap:
            continue
        entry_i = signal_i + params.entry_delay
        if entry_i >= len(data):
            continue
        entry_ref = opens[entry_i]
        if not np.isfinite(entry_ref) or entry_ref <= 0:
            continue

        entry_price = entry_ref * (1.0 + params.slippage)
        tp_price = entry_price * (1.0 + tp)
        sl_price = entry_price * (1.0 - sl)

        max_exit_i = min(entry_i + horizon_bars, len(data) - 1)
        exit_i = max_exit_i
        exit_ref = closes[max_exit_i]
        exit_reason = "time_stop"

        for i in range(entry_i, max_exit_i + 1):
            tp_hit = highs[i] >= tp_price
            sl_hit = lows[i] <= sl_price
            if sl_hit:
                exit_i = i
                exit_ref = sl_price
                exit_reason = "sl_same_candle" if tp_hit else "sl"
                break
            if tp_hit:
                exit_i = i
                exit_ref = tp_price
                exit_reason = "tp"
                break

        exit_price = exit_ref * (1.0 - params.slippage)
        net_return = exit_price / entry_price - 1.0 - params.fee_roundtrip
        signal_ts = pd.Timestamp(data.index[signal_i])
        entry_ts = pd.Timestamp(data.index[entry_i])
        exit_ts = pd.Timestamp(data.index[exit_i])

        trades.append(
            {
                "symbol": config["symbol"],
                "signal_timestamp": signal_ts,
                "entry_timestamp": entry_ts,
                "exit_timestamp": exit_ts,
                "probability_5m": float(data.iloc[signal_i]["prob_5m"]),
                "probability_15m": float(data.iloc[signal_i]["prob_15m"]),
                "weighted_probability": float(data.iloc[signal_i]["weighted_probability"]),
                "threshold": float(params.threshold),
                "target_anchor": int(data.iloc[signal_i]["target_anchor"]) if pd.notna(data.iloc[signal_i]["target_anchor"]) else 0,
                "entry_price": float(entry_price),
                "exit_price": float(exit_price),
                "net_return": float(net_return),
                "exit_reason": exit_reason,
                "holding_bars": int(exit_i - entry_i + 1),
                "fee_roundtrip": float(params.fee_roundtrip),
                "slippage": float(params.slippage),
                "entry_delay": int(params.entry_delay),
                "month": signal_ts.strftime("%Y-%m"),
                "week": f"{signal_ts.isocalendar().year}-W{signal_ts.isocalendar().week:02d}",
                "hour_utc": int(signal_ts.hour),
                "day_of_week": signal_ts.day_name(),
            }
        )
        if not params.allow_overlap:
            next_available_i = exit_i + 1

    return pd.DataFrame(trades)


def simulate_with_threshold(data: pd.DataFrame, config: dict, threshold: float, fee: float, slippage: float, delay: int) -> pd.DataFrame:
    sim_data = data.copy()
    sim_data["threshold"] = threshold
    sim_data["signal"] = sim_data["weighted_probability"].ge(threshold).fillna(False)
    params = ExecutionParams(
        threshold=threshold,
        fee_roundtrip=fee,
        slippage=slippage,
        entry_delay=delay,
        allow_overlap=bool(config["execution"].get("allow_overlap", False)),
    )
    return simulate_trades(sim_data, config, params)


def make_drawdown(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["trade_number", "signal_timestamp", "net_return", "equity", "peak", "drawdown"])
    returns = trades["net_return"].to_numpy(float)
    equity = np.cumsum(returns)
    peak = np.maximum.accumulate(np.maximum(equity, 0.0))
    return pd.DataFrame(
        {
            "trade_number": np.arange(1, len(trades) + 1),
            "signal_timestamp": trades["signal_timestamp"].to_numpy(),
            "net_return": returns,
            "equity": equity,
            "peak": peak,
            "drawdown": equity - peak,
        }
    )


def sensitivity_row(name: str, value: object, trades: pd.DataFrame, extra: dict | None = None) -> dict:
    row = {name: value, **summarize_returns(trades)}
    if extra:
        row.update(extra)
    return row


def remove_best_trades(trades: pd.DataFrame, n: int) -> Dict[str, float | int]:
    if trades.empty:
        return summarize_returns(trades)
    trimmed = trades.sort_values("net_return", ascending=False).iloc[n:].copy()
    return summarize_returns(trimmed)


def remove_best_group(trades: pd.DataFrame, group_col: str) -> tuple[str | None, Dict[str, float | int]]:
    if trades.empty:
        return None, summarize_returns(trades)
    grouped = trades.groupby(group_col)["net_return"].sum().sort_values(ascending=False)
    if grouped.empty:
        return None, summarize_returns(trades)
    best = str(grouped.index[0])
    trimmed = trades[trades[group_col].astype(str) != best].copy()
    return best, summarize_returns(trimmed)


def classify_candidate(base: dict, top5_removed: dict, best_month_removed: dict, threshold_df: pd.DataFrame, cost_df: pd.DataFrame) -> tuple[str, List[str]]:
    reasons: List[str] = []
    trades = int(base["trades"])
    expectancy = float(base["expectancy"])
    pf = float(base["profit_factor"])

    robust_thresholds = threshold_df[(threshold_df["expectancy"] > 0) & (threshold_df["profit_factor"] >= 1.05)]
    realistic_cost = cost_df[
        (cost_df["fee_roundtrip"] <= 0.003)
        & (cost_df["slippage"] <= 0.0002)
        & (cost_df["entry_delay"] <= 2)
        & (cost_df["expectancy"] > 0)
        & (cost_df["profit_factor"] >= 1.05)
    ]

    if expectancy <= 0:
        reasons.append(f"expectancy negativa no cego: {expectancy:.6f}")
    if pf < 1.05:
        reasons.append(f"PF abaixo de 1.05: {pf:.3f}")
    if float(top5_removed["expectancy"]) <= 0:
        reasons.append("resultado vira negativo ao remover os 5 melhores trades")
    if float(best_month_removed["expectancy"]) <= 0:
        reasons.append("resultado depende do melhor mês")
    if len(robust_thresholds) < 5:
        reasons.append(f"threshold pouco robusto: {len(robust_thresholds)}/{len(threshold_df)} cenários com exp>0 e PF>=1.05")
    if len(realistic_cost) < 4:
        reasons.append("quebra em custos/delays realistas leves")

    if reasons:
        return "REJECT", reasons

    go_reasons = []
    if trades < 30:
        go_reasons.append(f"menos de 30 trades: {trades}")
    if pf <= 1.15:
        go_reasons.append(f"PF não passa 1.15: {pf:.3f}")
    if len(robust_thresholds) < 7:
        go_reasons.append("robustez de threshold parcial")
    if float(top5_removed["total_return_units"]) <= 0:
        go_reasons.append("retorno total sem top 5 não é positivo")

    if go_reasons:
        return "WATCH", go_reasons
    return "GO", ["passa critérios de trades, PF, concentração, threshold e custos"]


def format_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "(empty)"
    with pd.option_context("display.max_rows", max_rows, "display.width", 220, "display.max_columns", 20):
        return df.head(max_rows).to_string(index=False)


def render_report(
    config: dict,
    predictions: pd.DataFrame,
    base_trades: pd.DataFrame,
    monthly: pd.DataFrame,
    weekly: pd.DataFrame,
    hourly: pd.DataFrame,
    dow: pd.DataFrame,
    threshold_df: pd.DataFrame,
    cost_df: pd.DataFrame,
    decision: str,
    reasons: List[str],
    top5_removed: dict,
    best_month: str | None,
    best_month_removed: dict,
    best_week: str | None,
    best_week_removed: dict,
    output_path: Path,
) -> None:
    base = summarize_returns(base_trades)
    period_start = str(predictions["timestamp"].min()) if not predictions.empty else "NA"
    period_end = str(predictions["timestamp"].max()) if not predictions.empty else "NA"

    lines = [
        "=" * 96,
        "XRPUSDC FROZEN CANDIDATE UNSEEN VALIDATION REPORT",
        "=" * 96,
        "",
        "Frozen candidate",
        "-" * 96,
        f"candidate_id: {config['candidate_id']}",
        f"symbol: {config['symbol']}",
        f"timeframes: {','.join(config['timeframes'])}",
        f"anchor_timeframe: {config['anchor_timeframe']}",
        f"label_map: {config['resolved_label_map']}",
        f"threshold_frozen: {float(config['threshold']):.12f}",
        f"weights_frozen: {config['weights']}",
        f"tp/sl: {float(config['tp']):.4f}/{float(config['sl']):.4f}",
        f"execution: {config['execution']}",
        "",
        "Unseen period",
        "-" * 96,
        f"cutoff: strictly after 2026-01-31; evaluated from {period_start} to {period_end}",
        f"prediction rows/common 5m-15m candles: {len(predictions)}",
        f"signals above frozen threshold: {int(predictions['signal'].sum()) if not predictions.empty else 0}",
        f"executed trades with overlap=False: {base['trades']}",
        "",
        "Base execution result",
        "-" * 96,
        f"win_rate: {base['win_rate']:.4f}",
        f"expectancy_net: {base['expectancy']:.6f}",
        f"profit_factor: {base['profit_factor']:.3f}",
        f"cumulative_return_units: {base['total_return_units']:.6f}",
        f"max_drawdown_trade_sequence_units: {base['max_drawdown_units']:.6f}",
        f"longest_losing_streak: {base['longest_losing_streak']}",
        f"longest_no_new_high_streak: {base['longest_no_new_high_streak']}",
        "",
        "Fragility checks",
        "-" * 96,
        f"remove_top_5_trades: trades={top5_removed['trades']} exp={top5_removed['expectancy']:.6f} pf={top5_removed['profit_factor']:.3f} total={top5_removed['total_return_units']:.6f}",
        f"remove_best_month ({best_month}): trades={best_month_removed['trades']} exp={best_month_removed['expectancy']:.6f} pf={best_month_removed['profit_factor']:.3f} total={best_month_removed['total_return_units']:.6f}",
        f"remove_best_week ({best_week}): trades={best_week_removed['trades']} exp={best_week_removed['expectancy']:.6f} pf={best_week_removed['profit_factor']:.3f} total={best_week_removed['total_return_units']:.6f}",
        "",
        "Performance by month",
        "-" * 96,
        format_table(monthly),
        "",
        "Performance by week",
        "-" * 96,
        format_table(weekly, max_rows=80),
        "",
        "Performance by hour UTC",
        "-" * 96,
        format_table(hourly, max_rows=24),
        "",
        "Performance by day of week",
        "-" * 96,
        format_table(dow, max_rows=7),
        "",
        "Threshold sensitivity",
        "-" * 96,
        format_table(threshold_df),
        "",
        "Cost / slippage / delay sensitivity",
        "-" * 96,
        format_table(cost_df, max_rows=200),
        "",
        "Decision",
        "-" * 96,
        f"classification: {decision}",
        "reasons:",
    ]
    lines.extend([f"- {reason}" for reason in reasons])
    lines.extend(
        [
            "",
            "Method guardrails",
            "-" * 96,
            "No retraining was performed.",
            "No threshold recalibration was performed.",
            "Frozen model artifacts and frozen feature lists were used.",
            "Labels after the cutoff were used only for ex-post evaluation/horizon validity.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ensure_dir(OUTPUT_DIR)
    config = load_config(CONFIG_PATH)
    predictions, frames = build_predictions(config)
    predictions.to_csv(OUTPUT_DIR / "xrp_unseen_predictions.csv", index=False)

    data = build_execution_frame(predictions, frames[config["anchor_timeframe"]])
    base_params = ExecutionParams(
        threshold=float(config["threshold"]),
        fee_roundtrip=float(config["execution"]["fee_roundtrip"]),
        slippage=float(config["execution"]["slippage"]),
        entry_delay=int(config["execution"]["entry_delay"]),
        allow_overlap=bool(config["execution"].get("allow_overlap", False)),
    )
    base_trades = simulate_trades(data, config, base_params)
    base_trades.to_csv(OUTPUT_DIR / "xrp_unseen_trades.csv", index=False)

    monthly = period_summary(base_trades, "month")
    weekly = period_summary(base_trades, "week")
    hourly = period_summary(base_trades, "hour_utc")
    dow = period_summary(base_trades, "day_of_week")
    monthly.to_csv(OUTPUT_DIR / "xrp_unseen_monthly.csv", index=False)
    make_drawdown(base_trades).to_csv(OUTPUT_DIR / "xrp_unseen_drawdown.csv", index=False)

    threshold_rows = []
    for threshold in THRESHOLDS:
        trades = simulate_with_threshold(
            data=data,
            config=config,
            threshold=threshold,
            fee=base_params.fee_roundtrip,
            slippage=base_params.slippage,
            delay=base_params.entry_delay,
        )
        threshold_rows.append(sensitivity_row("threshold", threshold, trades))
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(OUTPUT_DIR / "xrp_unseen_threshold_sensitivity.csv", index=False)

    cost_rows = []
    for fee in FEES:
        for slippage in SLIPPAGES:
            for delay in ENTRY_DELAYS:
                trades = simulate_with_threshold(
                    data=data,
                    config=config,
                    threshold=base_params.threshold,
                    fee=fee,
                    slippage=slippage,
                    delay=delay,
                )
                cost_rows.append(
                    sensitivity_row(
                        "scenario",
                        f"fee={fee:.4f}|slip={slippage:.4f}|delay={delay}",
                        trades,
                        {"fee_roundtrip": fee, "slippage": slippage, "entry_delay": delay},
                    )
                )
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(OUTPUT_DIR / "xrp_unseen_cost_sensitivity.csv", index=False)

    top5_removed = remove_best_trades(base_trades, 5)
    best_month, best_month_removed = remove_best_group(base_trades, "month")
    best_week, best_week_removed = remove_best_group(base_trades, "week")
    base_summary = summarize_returns(base_trades)
    decision, reasons = classify_candidate(base_summary, top5_removed, best_month_removed, threshold_df, cost_df)

    render_report(
        config=config,
        predictions=predictions,
        base_trades=base_trades,
        monthly=monthly,
        weekly=weekly,
        hourly=hourly,
        dow=dow,
        threshold_df=threshold_df,
        cost_df=cost_df,
        decision=decision,
        reasons=reasons,
        top5_removed=top5_removed,
        best_month=best_month,
        best_month_removed=best_month_removed,
        best_week=best_week,
        best_week_removed=best_week_removed,
        output_path=OUTPUT_DIR / "XRP_UNSEEN_VALIDATION_REPORT.txt",
    )

    print(f"Saved unseen validation outputs to {OUTPUT_DIR}")
    print(f"Decision: {decision}")
    print(
        "Base: "
        f"trades={base_summary['trades']} "
        f"exp={base_summary['expectancy']:.6f} "
        f"pf={base_summary['profit_factor']:.3f} "
        f"total={base_summary['total_return_units']:.6f} "
        f"mdd={base_summary['max_drawdown_units']:.6f}"
    )


if __name__ == "__main__":
    main()
