#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Framework de validacao estatistica e viabilidade operacional para estrategias
intraday na Binance Spot/Futures.

O modulo foi desenhado para ser acoplado a pipelines de pesquisa existentes:
as estrategias recebem DataFrames pandas e retornam trades ja impactados por
friccao, latencia, rejeicoes e limites simulados de API.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from dataclasses import field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover - fallback for lean research envs.
    scipy_stats = None

try:
    from statsmodels.tsa.stattools import adfuller
except Exception:  # pragma: no cover - fallback for lean research envs.
    adfuller = None


logger = logging.getLogger(__name__)


class MarketType(str, Enum):
    SPOT = "spot"
    FUTURES = "futures"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT_MAKER = "limit_maker"
    LIMIT_TAKER = "limit_taker"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True)
class FeeConfig:
    spot_fee_rate: float = 0.0010
    futures_maker_fee_rate: float = 0.0002
    futures_taker_fee_rate: float = 0.0005
    bnb_discount_enabled: bool = False
    bnb_discount_rate: float = 0.25

    def rate(self, market: MarketType, order_type: OrderType) -> float:
        if market == MarketType.SPOT:
            rate = self.spot_fee_rate
        elif order_type == OrderType.LIMIT_MAKER:
            rate = self.futures_maker_fee_rate
        else:
            rate = self.futures_taker_fee_rate
        if self.bnb_discount_enabled:
            rate *= 1.0 - self.bnb_discount_rate
        return float(rate)


@dataclass(frozen=True)
class ExecutionConfig:
    min_latency_ms: int = 50
    max_latency_ms: int = 300
    reject_rate: float = 0.005
    base_slippage_bps: float = 1.0
    market_volatility_multiplier: float = 1.35
    taker_volatility_multiplier: float = 0.85
    maker_volatility_multiplier: float = 0.20
    max_slippage_bps: float = 75.0
    seed: int = 42


@dataclass(frozen=True)
class ApiLimitConfig:
    ip_weight_limit_per_minute: int = 6000
    order_limit_per_second: int = 10
    order_limit_per_day: int = 160_000
    order_weight: int = 1
    market_data_weight: int = 2


@dataclass(frozen=True)
class RiskConfig:
    starting_equity: float = 10_000.0
    notional_per_trade: float = 1_000.0
    ruin_equity_fraction: float = 0.70
    min_trades_for_approval: int = 30
    max_allowed_reject_rate: float = 0.03
    max_underwater_fraction: float = 0.75


@dataclass(frozen=True)
class ValidationConfig:
    fee: FeeConfig = field(default_factory=FeeConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    api_limits: ApiLimitConfig = field(default_factory=ApiLimitConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    market: MarketType = MarketType.FUTURES
    entry_order_type: OrderType = OrderType.MARKET
    exit_order_type: OrderType = OrderType.MARKET
    annualization_factor: float = 365.0 * 24.0 * 60.0


@dataclass(frozen=True)
class ApiUsageEvent:
    timestamp: pd.Timestamp
    endpoint: str
    weight: int
    is_order: bool


class BinanceApiWeightLimiter:
    """Simula consumo de IP weight e limites de ordens da Binance."""

    def __init__(self, config: ApiLimitConfig) -> None:
        self.config = config
        self.events: List[ApiUsageEvent] = []
        self.violations: List[Dict[str, Any]] = []

    def consume(self, timestamp: pd.Timestamp, endpoint: str, *, weight: int, is_order: bool) -> bool:
        ts = pd.Timestamp(timestamp)
        self.events.append(ApiUsageEvent(ts, endpoint, int(weight), bool(is_order)))
        recent_minute = [e for e in self.events if ts - e.timestamp < pd.Timedelta(minutes=1)]
        recent_second_orders = [
            e for e in self.events if e.is_order and ts - e.timestamp < pd.Timedelta(seconds=1)
        ]
        day_start = ts.floor("D")
        day_orders = [e for e in self.events if e.is_order and e.timestamp >= day_start]

        minute_weight = sum(e.weight for e in recent_minute)
        ok = True
        if minute_weight > self.config.ip_weight_limit_per_minute:
            self._violate(ts, "ip_weight_per_minute", minute_weight, self.config.ip_weight_limit_per_minute)
            ok = False
        if len(recent_second_orders) > self.config.order_limit_per_second:
            self._violate(ts, "orders_per_second", len(recent_second_orders), self.config.order_limit_per_second)
            ok = False
        if len(day_orders) > self.config.order_limit_per_day:
            self._violate(ts, "orders_per_day", len(day_orders), self.config.order_limit_per_day)
            ok = False
        return ok

    def _violate(self, timestamp: pd.Timestamp, limit_name: str, observed: float, limit: float) -> None:
        payload = {
            "timestamp": str(timestamp),
            "limit": limit_name,
            "observed": float(observed),
            "allowed": float(limit),
        }
        self.violations.append(payload)
        logger.warning("API limit violation simulated: %s", payload)

    def summary(self) -> Dict[str, Any]:
        total_weight = sum(e.weight for e in self.events)
        total_orders = sum(1 for e in self.events if e.is_order)
        return {
            "total_api_events": len(self.events),
            "total_ip_weight": int(total_weight),
            "total_order_events": int(total_orders),
            "violations_count": len(self.violations),
            "violations": self.violations[:20],
        }


class BinanceFrictionSimulator:
    """Aplica slippage, fees, latencia, rejeicoes e API limits."""

    def __init__(self, config: ValidationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.execution.seed)
        self.limiter = BinanceApiWeightLimiter(config.api_limits)
        self.rejected_orders = 0
        self.executed_orders = 0

    def slippage_pct(self, reference_price: float, atr: float, order_type: OrderType) -> float:
        if reference_price <= 0 or not np.isfinite(reference_price):
            return 0.0
        atr_pct = 0.0 if not np.isfinite(atr) else max(float(atr) / float(reference_price), 0.0)
        if order_type == OrderType.MARKET:
            multiplier = self.config.execution.market_volatility_multiplier
        elif order_type == OrderType.LIMIT_MAKER:
            multiplier = self.config.execution.maker_volatility_multiplier
        else:
            multiplier = self.config.execution.taker_volatility_multiplier
        bps = self.config.execution.base_slippage_bps + atr_pct * 10_000.0 * multiplier
        return float(min(bps, self.config.execution.max_slippage_bps) / 10_000.0)

    def execute_order(
        self,
        *,
        timestamp: pd.Timestamp,
        side: Side,
        order_type: OrderType,
        reference_price: float,
        atr: float,
        notional: float,
        endpoint: str = "order",
    ) -> Dict[str, Any]:
        ok_limits = self.limiter.consume(
            timestamp,
            endpoint,
            weight=self.config.api_limits.order_weight,
            is_order=True,
        )
        latency_ms = int(
            self.rng.integers(
                self.config.execution.min_latency_ms,
                self.config.execution.max_latency_ms + 1,
            )
        )
        rejected = (self.rng.random() < self.config.execution.reject_rate) or not ok_limits
        if rejected:
            self.rejected_orders += 1
            return {
                "accepted": False,
                "timestamp": pd.Timestamp(timestamp),
                "fill_timestamp": pd.Timestamp(timestamp) + pd.Timedelta(milliseconds=latency_ms),
                "latency_ms": latency_ms,
                "reference_price": float(reference_price),
                "fill_price": np.nan,
                "fee": 0.0,
                "slippage_pct": np.nan,
                "reason": "api_limit_or_connection_reject",
            }

        slip = self.slippage_pct(reference_price, atr, order_type)
        fill_price = reference_price * (1.0 + slip) if side == Side.BUY else reference_price * (1.0 - slip)
        fee = abs(notional) * self.config.fee.rate(self.config.market, order_type)
        self.executed_orders += 1
        return {
            "accepted": True,
            "timestamp": pd.Timestamp(timestamp),
            "fill_timestamp": pd.Timestamp(timestamp) + pd.Timedelta(milliseconds=latency_ms),
            "latency_ms": latency_ms,
            "reference_price": float(reference_price),
            "fill_price": float(fill_price),
            "fee": float(fee),
            "slippage_pct": float(slip),
            "reason": "filled",
        }

    def summary(self) -> Dict[str, Any]:
        out = self.limiter.summary()
        total = self.executed_orders + self.rejected_orders
        out.update(
            {
                "executed_orders": int(self.executed_orders),
                "rejected_orders": int(self.rejected_orders),
                "order_reject_rate": float(self.rejected_orders / total) if total else 0.0,
            }
        )
        return out


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        for col in ("open_time", "timestamp", "time", "date"):
            if col in out.columns:
                out.index = pd.to_datetime(out[col], utc=True)
                break
        else:
            raise ValueError("OHLCV DataFrame precisa de DatetimeIndex ou coluna timestamp/open_time.")
    out.index = pd.to_datetime(out.index, utc=True)
    out = out.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    required = ["open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"OHLCV ausente: {missing}")
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["open", "high", "low", "close"])


def average_true_range(df: pd.DataFrame, window: int = 14) -> pd.Series:
    high = pd.to_numeric(df["high"], errors="coerce")
    low = pd.to_numeric(df["low"], errors="coerce")
    close = pd.to_numeric(df["close"], errors="coerce")
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def _annualized_ratio(returns: np.ndarray, annualization_factor: float, downside_only: bool) -> float:
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    if len(returns) < 2:
        return 0.0
    mean = float(np.mean(returns))
    sample_per_trade_factor = np.sqrt(min(float(annualization_factor), float(len(returns))))
    if downside_only:
        downside = returns[returns < 0]
        denom = float(np.std(downside, ddof=1)) if len(downside) >= 2 else 0.0
    else:
        denom = float(np.std(returns, ddof=1))
    if denom <= 0:
        return 0.0
    return float(mean / denom * sample_per_trade_factor)


def profit_factor(returns: Sequence[float]) -> float:
    arr = np.asarray(returns, dtype=float)
    gains = float(arr[arr > 0].sum())
    losses = float(-arr[arr < 0].sum())
    if losses == 0.0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / losses)


def max_drawdown_and_recovery(equity: pd.Series) -> Dict[str, Any]:
    if equity.empty:
        return {"max_drawdown": 0.0, "max_underwater_duration": "0 days", "underwater_fraction": 0.0}
    curve = equity.astype(float)
    peak = curve.cummax()
    drawdown = curve - peak
    max_dd = float(drawdown.min())
    underwater = drawdown < 0
    underwater_fraction = float(underwater.mean())
    max_duration = pd.Timedelta(0)
    start: Optional[pd.Timestamp] = None
    for ts, is_underwater in underwater.items():
        if bool(is_underwater) and start is None:
            start = pd.Timestamp(ts)
        elif not bool(is_underwater) and start is not None:
            max_duration = max(max_duration, pd.Timestamp(ts) - start)
            start = None
    if start is not None:
        max_duration = max(max_duration, pd.Timestamp(equity.index[-1]) - start)
    return {
        "max_drawdown": max_dd,
        "max_underwater_duration": str(max_duration),
        "underwater_fraction": underwater_fraction,
    }


def monte_carlo_trade_shuffle(
    trade_returns: Sequence[float],
    *,
    starting_equity: float,
    notional_per_trade: float,
    ruin_equity_fraction: float,
    iterations: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    returns = np.asarray(trade_returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    if len(returns) == 0:
        return {"iterations": iterations, "ruin_probability": 0.0, "net_pnl_p05": 0.0, "net_pnl_p50": 0.0, "net_pnl_p95": 0.0}
    rng = np.random.default_rng(seed)
    final_pnls = np.zeros(iterations)
    ruined = np.zeros(iterations, dtype=bool)
    ruin_threshold = starting_equity * ruin_equity_fraction
    for i in range(iterations):
        shuffled = rng.permutation(returns)
        equity_path = starting_equity + np.cumsum(shuffled * notional_per_trade)
        final_pnls[i] = equity_path[-1] - starting_equity
        ruined[i] = bool(np.any(equity_path <= ruin_threshold))
    return {
        "iterations": int(iterations),
        "ruin_probability": float(ruined.mean()),
        "net_pnl_p05": float(np.quantile(final_pnls, 0.05)),
        "net_pnl_p50": float(np.quantile(final_pnls, 0.50)),
        "net_pnl_p95": float(np.quantile(final_pnls, 0.95)),
    }


def temporal_fold_metrics(trades: pd.DataFrame, folds: int = 5) -> List[Dict[str, Any]]:
    if trades.empty or "exit_time" not in trades.columns:
        return []
    ordered = trades.sort_values("exit_time").reset_index(drop=True)
    out: List[Dict[str, Any]] = []
    index_chunks = np.array_split(np.arange(len(ordered)), folds)
    for i, positions in enumerate(index_chunks, start=1):
        chunk = ordered.iloc[positions].copy()
        if chunk.empty:
            out.append({"fold": i, "trades": 0, "profit_factor": 0.0, "sharpe_ratio": 0.0})
            continue
        rets = chunk["return_pct"].to_numpy(float)
        out.append(
            {
                "fold": i,
                "start": str(chunk["exit_time"].iloc[0]),
                "end": str(chunk["exit_time"].iloc[-1]),
                "trades": int(len(chunk)),
                "profit_factor": profit_factor(rets),
                "sharpe_ratio": _annualized_ratio(rets, annualization_factor=len(rets), downside_only=False),
            }
        )
    return out


def one_sample_ttest_pvalue_greater(returns: Sequence[float]) -> float:
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 1.0
    if scipy_stats is not None:
        result = scipy_stats.ttest_1samp(arr, popmean=0.0, alternative="greater")
        return float(result.pvalue) if np.isfinite(result.pvalue) else 1.0
    sd = float(np.std(arr, ddof=1))
    if sd <= 0.0:
        return 0.0 if float(np.mean(arr)) > 0.0 else 1.0
    t_stat = float(np.mean(arr) / (sd / np.sqrt(len(arr))))
    # Normal approximation fallback. SciPy is preferred when installed.
    return float(0.5 * math.erfc(t_stat / math.sqrt(2.0)))


def build_validation_report(
    trades: pd.DataFrame,
    aborted_trades: int,
    friction: BinanceFrictionSimulator,
    config: ValidationConfig,
) -> Dict[str, Any]:
    if trades.empty:
        returns = np.array([], dtype=float)
        equity = pd.Series(dtype=float)
    else:
        trades = trades.sort_values("exit_time").copy()
        returns = trades["return_pct"].to_numpy(float)
        equity = pd.Series(
            config.risk.starting_equity + trades["net_pnl"].cumsum().to_numpy(float),
            index=pd.to_datetime(trades["exit_time"], utc=True),
        )

    p_value = one_sample_ttest_pvalue_greater(returns)
    dd = max_drawdown_and_recovery(equity)
    mc = monte_carlo_trade_shuffle(
        returns,
        starting_equity=config.risk.starting_equity,
        notional_per_trade=config.risk.notional_per_trade,
        ruin_equity_fraction=config.risk.ruin_equity_fraction,
        seed=config.execution.seed,
    )
    api = friction.summary()
    net_pnl = float(trades["net_pnl"].sum()) if not trades.empty else 0.0
    reject_rate = float(api["order_reject_rate"])
    passed = (
        len(returns) >= config.risk.min_trades_for_approval
        and p_value < 0.05
        and net_pnl > 0
        and reject_rate <= config.risk.max_allowed_reject_rate
        and float(dd["underwater_fraction"]) <= config.risk.max_underwater_fraction
        and int(api["violations_count"]) == 0
    )
    return {
        "net_realized_pnl_after_friction": net_pnl,
        "executed_trades": int(len(trades)),
        "aborted_trades_latency_cost_or_reject": int(aborted_trades),
        "gross_profit_factor": profit_factor(returns),
        "sharpe_ratio_adjusted": _annualized_ratio(returns, config.annualization_factor, downside_only=False),
        "sortino_ratio_adjusted": _annualized_ratio(returns, config.annualization_factor, downside_only=True),
        "p_value_ttest_mean_return_gt_zero": p_value,
        "statistically_significant_p_lt_0_05": bool(p_value < 0.05),
        "drawdown": dd,
        "monte_carlo": mc,
        "temporal_folds": temporal_fold_metrics(trades, folds=5),
        "api_usage": api,
        "config": asdict(config),
        "operational_verdict": "APROVADA PARA FORWARD TEST" if passed else "REJEITADA POR FRICCAO/RUIDO",
    }


def print_terminal_report(report: Mapping[str, Any]) -> None:
    lines = [
        "",
        "========== RELATORIO DE VALIDACAO QUANTITATIVA ==========",
        f"Lucro liquido realizado: {report['net_realized_pnl_after_friction']:.2f}",
        f"Trades executados: {report['executed_trades']}",
        f"Trades abortados: {report['aborted_trades_latency_cost_or_reject']}",
        f"Sharpe ajustado: {report['sharpe_ratio_adjusted']:.3f}",
        f"Sortino ajustado: {report['sortino_ratio_adjusted']:.3f}",
        f"P-value T-test: {report['p_value_ttest_mean_return_gt_zero']:.6f}",
        f"Max drawdown: {report['drawdown']['max_drawdown']:.2f}",
        f"Tempo maximo underwater: {report['drawdown']['max_underwater_duration']}",
        f"Probabilidade de ruina Monte Carlo: {report['monte_carlo']['ruin_probability']:.2%}",
        f"Violacoes simuladas de API: {report['api_usage']['violations_count']}",
        f"Veredicto Operacional: {report['operational_verdict']}",
        "=========================================================",
    ]
    print("\n".join(lines))


def _ensure_atr(df: pd.DataFrame, atr_window: int = 14) -> pd.DataFrame:
    out = normalize_ohlcv(df)
    if "atr" not in out.columns:
        out["atr"] = average_true_range(out, atr_window)
    return out


def _single_asset_trade(
    *,
    df: pd.DataFrame,
    friction: BinanceFrictionSimulator,
    signal_i: int,
    side: Side,
    hold_bars: int,
    notional: float,
    exit_on_vwap: bool = False,
) -> Optional[Dict[str, Any]]:
    entry_i = signal_i + 1
    exit_i = min(signal_i + hold_bars, len(df) - 1)
    if entry_i >= len(df) or exit_i <= entry_i:
        return None
    entry_row = df.iloc[entry_i]
    exit_row = df.iloc[exit_i]
    entry = friction.execute_order(
        timestamp=df.index[entry_i],
        side=side,
        order_type=friction.config.entry_order_type,
        reference_price=float(entry_row["open"]),
        atr=float(entry_row.get("atr", np.nan)),
        notional=notional,
    )
    if not entry["accepted"]:
        return None
    if exit_on_vwap and "vwap" in df.columns:
        window = df.iloc[entry_i : exit_i + 1]
        crossed = window[window["high"] >= window["vwap"]] if side == Side.BUY else window[window["low"] <= window["vwap"]]
        if not crossed.empty:
            exit_ts = crossed.index[0]
            exit_i = int(df.index.get_loc(exit_ts))
            exit_row = df.iloc[exit_i]
            exit_reference = float(exit_row["vwap"])
        else:
            exit_reference = float(exit_row["close"])
    else:
        exit_reference = float(exit_row["close"])
    exit_side = Side.SELL if side == Side.BUY else Side.BUY
    exit_order = friction.execute_order(
        timestamp=df.index[exit_i],
        side=exit_side,
        order_type=friction.config.exit_order_type,
        reference_price=exit_reference,
        atr=float(exit_row.get("atr", np.nan)),
        notional=notional,
    )
    if not exit_order["accepted"]:
        return None
    entry_price = float(entry["fill_price"])
    exit_price = float(exit_order["fill_price"])
    direction = 1.0 if side == Side.BUY else -1.0
    gross_return = direction * (exit_price / entry_price - 1.0)
    fees = float(entry["fee"] + exit_order["fee"])
    net_pnl = gross_return * notional - fees
    return {
        "entry_time": entry["fill_timestamp"],
        "exit_time": exit_order["fill_timestamp"],
        "side": side.value,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "gross_return_pct": gross_return,
        "return_pct": net_pnl / notional,
        "net_pnl": net_pnl,
        "fees": fees,
        "entry_latency_ms": entry["latency_ms"],
        "exit_latency_ms": exit_order["latency_ms"],
    }


def rolling_adf_pvalue(series: pd.Series, window: int) -> pd.Series:
    values = series.to_numpy(float)
    pvals = np.full(len(values), np.nan, dtype=float)
    for i in range(window - 1, len(values)):
        sample = values[i - window + 1 : i + 1]
        if not np.all(np.isfinite(sample)) or np.std(sample) <= 0:
            continue
        try:
            if adfuller is not None:
                pvals[i] = float(adfuller(sample, autolag="AIC")[1])
            else:
                # Fallback Dickey-Fuller sem lags: delta_y = alpha + gamma*y_lag + eps.
                # O p-value e aproximado pela distribuicao t; statsmodels continua
                # preferivel para inferencia formal quando disponivel.
                y_lag = sample[:-1]
                dy = np.diff(sample)
                x = np.column_stack([np.ones_like(y_lag), y_lag])
                beta, *_ = np.linalg.lstsq(x, dy, rcond=None)
                resid = dy - x @ beta
                dof = max(len(dy) - x.shape[1], 1)
                sigma2 = float(np.sum(resid**2) / dof)
                cov = sigma2 * np.linalg.pinv(x.T @ x)
                se = float(np.sqrt(max(cov[1, 1], 0.0)))
                if se > 0 and scipy_stats is not None:
                    t_stat = float(beta[1] / se)
                    pvals[i] = float(scipy_stats.t.cdf(t_stat, df=dof))
        except Exception:
            pvals[i] = np.nan
    return pd.Series(pvals, index=series.index)


def generate_pairs_trading_signals(
    asset_a: pd.DataFrame,
    asset_b: pd.DataFrame,
    *,
    rolling_window: int = 240,
    z_entry: float = 2.0,
    z_exit: float = 0.25,
    adf_pvalue_threshold: float = 0.05,
) -> pd.DataFrame:
    a = normalize_ohlcv(asset_a)[["close"]].rename(columns={"close": "close_a"})
    b = normalize_ohlcv(asset_b)[["close"]].rename(columns={"close": "close_b"})
    data = a.join(b, how="inner").dropna()
    log_a = np.log(data["close_a"])
    log_b = np.log(data["close_b"])
    beta = log_a.rolling(rolling_window).cov(log_b) / log_b.rolling(rolling_window).var()
    spread = log_a - beta * log_b
    mean = spread.rolling(rolling_window).mean()
    std = spread.rolling(rolling_window).std()
    z = (spread - mean) / std
    pvals = rolling_adf_pvalue(spread, rolling_window)
    signals = pd.DataFrame(index=data.index)
    signals["zscore"] = z
    signals["hedge_ratio"] = beta
    signals["adf_pvalue"] = pvals
    signals["spread"] = spread
    signals["signal"] = 0
    stationary = pvals < adf_pvalue_threshold
    signals.loc[(z > z_entry) & stationary, "signal"] = -1
    signals.loc[(z < -z_entry) & stationary, "signal"] = 1
    signals["exit_signal"] = z.abs() < z_exit
    return signals.dropna(subset=["zscore", "hedge_ratio"])


def backtest_pairs_trading(
    asset_a: pd.DataFrame,
    asset_b: pd.DataFrame,
    config: ValidationConfig,
    *,
    rolling_window: int = 240,
    max_hold_bars: int = 120,
    z_entry: float = 2.0,
    z_exit: float = 0.25,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    a = _ensure_atr(asset_a)
    b = _ensure_atr(asset_b)
    signals = generate_pairs_trading_signals(a, b, rolling_window=rolling_window, z_entry=z_entry, z_exit=z_exit)
    friction = BinanceFrictionSimulator(config)
    trades: List[Dict[str, Any]] = []
    aborted = 0
    active_until = pd.Timestamp.min.tz_localize("UTC")
    idx = signals.index
    for signal_time, row in signals[signals["signal"] != 0].iterrows():
        if signal_time <= active_until:
            continue
        signal_i = int(idx.get_loc(signal_time))
        search = signals.iloc[signal_i + 1 : signal_i + max_hold_bars + 1]
        exits = search[search["exit_signal"]]
        exit_time = exits.index[0] if not exits.empty else search.index[-1] if not search.empty else None
        if exit_time is None:
            aborted += 1
            continue
        entry_time = a.index[a.index.searchsorted(signal_time) + 1] if a.index.searchsorted(signal_time) + 1 < len(a) else None
        if entry_time is None or exit_time not in a.index or exit_time not in b.index:
            aborted += 1
            continue
        spread_side = int(row["signal"])
        side_a = Side.BUY if spread_side > 0 else Side.SELL
        side_b = Side.SELL if spread_side > 0 else Side.BUY
        notional_leg = config.risk.notional_per_trade / 2.0
        leg_trades = []
        for df_leg, side in ((a, side_a), (b, side_b)):
            entry_i = int(df_leg.index.get_loc(entry_time))
            exit_i = int(df_leg.index.get_loc(exit_time))
            trade = _single_asset_trade(
                df=df_leg,
                friction=friction,
                signal_i=entry_i - 1,
                side=side,
                hold_bars=exit_i - entry_i,
                notional=notional_leg,
            )
            if trade is not None:
                leg_trades.append(trade)
        if len(leg_trades) != 2:
            aborted += 1
            continue
        net_pnl = sum(float(t["net_pnl"]) for t in leg_trades)
        fees = sum(float(t["fees"]) for t in leg_trades)
        trades.append(
            {
                "entry_time": max(t["entry_time"] for t in leg_trades),
                "exit_time": max(t["exit_time"] for t in leg_trades),
                "side": "long_spread" if spread_side > 0 else "short_spread",
                "zscore": float(row["zscore"]),
                "adf_pvalue": float(row["adf_pvalue"]),
                "gross_return_pct": sum(float(t["gross_return_pct"]) for t in leg_trades) / 2.0,
                "return_pct": net_pnl / config.risk.notional_per_trade,
                "net_pnl": net_pnl,
                "fees": fees,
            }
        )
        active_until = pd.Timestamp(exit_time)
    trade_df = pd.DataFrame(trades)
    report = build_validation_report(trade_df, aborted, friction, config)
    return trade_df, report


def generate_liquidation_cascade_signals(
    df: pd.DataFrame,
    *,
    atr_window: int = 14,
    volume_window: int = 1440,
    volume_z_threshold: float = 3.0,
    wick_atr_multiplier: float = 3.0,
) -> pd.DataFrame:
    out = _ensure_atr(df, atr_window=atr_window)
    vol_mean = out["volume"].rolling(volume_window, min_periods=max(30, volume_window // 10)).mean()
    vol_std = out["volume"].rolling(volume_window, min_periods=max(30, volume_window // 10)).std()
    out["volume_z"] = (out["volume"] - vol_mean) / vol_std
    body_high = out[["open", "close"]].max(axis=1)
    body_low = out[["open", "close"]].min(axis=1)
    upper_wick = out["high"] - body_high
    lower_wick = body_low - out["low"]
    out["upper_wick_atr"] = upper_wick / out["atr"]
    out["lower_wick_atr"] = lower_wick / out["atr"]
    out["signal"] = 0
    anomaly = out["volume_z"] >= volume_z_threshold
    out.loc[anomaly & (out["lower_wick_atr"] >= wick_atr_multiplier), "signal"] = 1
    out.loc[anomaly & (out["upper_wick_atr"] >= wick_atr_multiplier), "signal"] = -1
    if "quote_volume" in out.columns:
        qv = pd.to_numeric(out["quote_volume"], errors="coerce")
        out["vwap"] = qv.rolling(30, min_periods=5).sum() / out["volume"].rolling(30, min_periods=5).sum()
    else:
        typical = (out["high"] + out["low"] + out["close"]) / 3.0
        out["vwap"] = (typical * out["volume"]).rolling(30, min_periods=5).sum() / out["volume"].rolling(30, min_periods=5).sum()
    return out


def backtest_liquidation_cascade(
    df: pd.DataFrame,
    config: ValidationConfig,
    *,
    hold_bars: int = 10,
    exit_on_vwap: bool = True,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    data = generate_liquidation_cascade_signals(df)
    friction = BinanceFrictionSimulator(config)
    trades: List[Dict[str, Any]] = []
    aborted = 0
    for signal_i in np.flatnonzero(data["signal"].to_numpy(int) != 0):
        side = Side.BUY if int(data["signal"].iloc[signal_i]) > 0 else Side.SELL
        trade = _single_asset_trade(
            df=data,
            friction=friction,
            signal_i=int(signal_i),
            side=side,
            hold_bars=hold_bars,
            notional=config.risk.notional_per_trade,
            exit_on_vwap=exit_on_vwap,
        )
        if trade is None:
            aborted += 1
            continue
        trade["volume_z"] = float(data["volume_z"].iloc[signal_i])
        trades.append(trade)
    trade_df = pd.DataFrame(trades)
    report = build_validation_report(trade_df, aborted, friction, config)
    return trade_df, report


def calculate_order_book_imbalance(depth: pd.DataFrame, levels: int = 5) -> pd.Series:
    bid_cols = [f"bid_size_{i}" for i in range(1, levels + 1) if f"bid_size_{i}" in depth.columns]
    ask_cols = [f"ask_size_{i}" for i in range(1, levels + 1) if f"ask_size_{i}" in depth.columns]
    if not bid_cols or not ask_cols:
        raise ValueError("Depth precisa de colunas bid_size_1..N e ask_size_1..N.")
    bids = depth[bid_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    asks = depth[ask_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    denom = bids + asks
    return ((bids - asks) / denom.replace(0, np.nan)).clip(-1.0, 1.0)


def generate_obi_signals(depth: pd.DataFrame, *, levels: int = 5, threshold: float = 0.8) -> pd.DataFrame:
    out = depth.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.get("timestamp"), utc=True)
    out = out.sort_index()
    out["obi"] = calculate_order_book_imbalance(out, levels=levels)
    out["signal"] = 0
    out.loc[out["obi"] > threshold, "signal"] = 1
    out.loc[out["obi"] < -threshold, "signal"] = -1
    return out


def backtest_obi_momentum(
    ohlcv: pd.DataFrame,
    depth: pd.DataFrame,
    config: ValidationConfig,
    *,
    hold_bars: int = 3,
    threshold: float = 0.8,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    data = _ensure_atr(ohlcv)
    obi = generate_obi_signals(depth, threshold=threshold)
    joined = pd.merge_asof(
        data.reset_index().rename(columns={data.index.name or "index": "timestamp"}),
        obi[["obi", "signal"]].reset_index().rename(columns={obi.index.name or "index": "timestamp"}),
        on="timestamp",
        direction="backward",
    ).set_index("timestamp")
    joined["signal"] = joined["signal"].fillna(0).astype(int)
    friction = BinanceFrictionSimulator(config)
    trades: List[Dict[str, Any]] = []
    aborted = 0
    last_exit_i = -1
    signal_indices = np.flatnonzero(joined["signal"].to_numpy(int) != 0)
    for signal_i in signal_indices:
        if signal_i <= last_exit_i:
            continue
        side = Side.BUY if int(joined["signal"].iloc[signal_i]) > 0 else Side.SELL
        trade = _single_asset_trade(
            df=joined,
            friction=friction,
            signal_i=int(signal_i),
            side=side,
            hold_bars=hold_bars,
            notional=config.risk.notional_per_trade,
        )
        if trade is None:
            aborted += 1
            continue
        trade["obi"] = float(joined["obi"].iloc[signal_i])
        trades.append(trade)
        last_exit_i = signal_i + hold_bars
    trade_df = pd.DataFrame(trades)
    report = build_validation_report(trade_df, aborted, friction, config)
    return trade_df, report


def save_report_json(report: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def synthetic_ohlcv(rows: int = 5000, seed: int = 42, start_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=rows, freq="1min", tz="UTC")
    rets = rng.normal(0.00002, 0.0018, rows)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]]
    span = np.abs(rng.normal(0.0012, 0.0005, rows)) * close
    high = np.maximum(open_, close) + span
    low = np.minimum(open_, close) - span
    volume = rng.lognormal(8.0, 0.45, rows)
    for i in range(500, rows, 777):
        direction = -1 if i % 2 == 0 else 1
        close[i] *= 1.0 + direction * 0.015
        low[i] = min(low[i], close[i] * 0.965)
        high[i] = max(high[i], close[i] * 1.035)
        volume[i] *= 12.0
    quote_volume = volume * close
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "quote_volume": quote_volume,
        },
        index=idx,
    )


def synthetic_depth_from_ohlcv(ohlcv: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex(ohlcv.index)
    rows: Dict[str, Any] = {}
    imbalance_driver = np.tanh(pd.Series(ohlcv["close"]).pct_change(3).fillna(0.0).to_numpy() * 450.0)
    for level in range(1, 6):
        base = rng.lognormal(4.0 - level * 0.05, 0.35, len(idx))
        noise = rng.normal(0.0, 0.10, len(idx))
        rows[f"bid_size_{level}"] = base * (1.0 + imbalance_driver + noise).clip(0.05, None)
        rows[f"ask_size_{level}"] = base * (1.0 - imbalance_driver - noise).clip(0.05, None)
    return pd.DataFrame(rows, index=idx)


def synthetic_cointegrated_pair(rows: int = 5000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = synthetic_ohlcv(rows=rows, seed=seed, start_price=80.0)
    rng = np.random.default_rng(seed + 1)
    noise = rng.normal(0.0, 0.004, rows)
    b = base.copy()
    ratio = 1.28 * np.exp(noise)
    for col in ("open", "high", "low", "close"):
        b[col] = base[col] / ratio
    b["volume"] = base["volume"] * rng.uniform(0.7, 1.3, rows)
    b["quote_volume"] = b["volume"] * b["close"]
    return base, b
