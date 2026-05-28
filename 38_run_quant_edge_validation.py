#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runner CLI para o framework de validacao de edge intraday na Binance.

Exemplos:
  python 38_run_quant_edge_validation.py --strategy demo
  python 38_run_quant_edge_validation.py --strategy liquidation --ohlcv data.parquet
  python 38_run_quant_edge_validation.py --strategy obi --ohlcv data.parquet --depth depth.parquet
  python 38_run_quant_edge_validation.py --strategy pairs --asset-a sol.parquet --asset-b avax.parquet
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from edge_research_utils import ensure_dir, setup_logging
from quant_edge_validation import (
    ExecutionConfig,
    FeeConfig,
    MarketType,
    OrderType,
    RiskConfig,
    ValidationConfig,
    backtest_liquidation_cascade,
    backtest_obi_momentum,
    backtest_pairs_trading,
    print_terminal_report,
    save_report_json,
    synthetic_cointegrated_pair,
    synthetic_depth_from_ohlcv,
    synthetic_ohlcv,
)


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validacao estatistica e operacional de estrategias intraday.")
    parser.add_argument("--strategy", choices=["demo", "liquidation", "obi", "pairs"], default="demo")
    parser.add_argument("--ohlcv", type=Path, help="Arquivo Parquet/CSV OHLCV para liquidation/obi.")
    parser.add_argument("--depth", type=Path, help="Arquivo Parquet/CSV de order book depth para obi.")
    parser.add_argument("--asset-a", type=Path, help="OHLCV do ativo A para pairs.")
    parser.add_argument("--asset-b", type=Path, help="OHLCV do ativo B para pairs.")
    parser.add_argument("--output-json", type=Path, default=Path("reports/quant_edge_validation_report.json"))
    parser.add_argument("--output-trades", type=Path, default=Path("reports/quant_edge_validation_trades.csv"))
    parser.add_argument("--market", choices=["spot", "futures"], default="futures")
    parser.add_argument("--entry-order-type", choices=["market", "limit_maker", "limit_taker"], default="market")
    parser.add_argument("--exit-order-type", choices=["market", "limit_maker", "limit_taker"], default="market")
    parser.add_argument("--use-bnb-discount", action="store_true")
    parser.add_argument("--notional", type=float, default=1000.0)
    parser.add_argument("--starting-equity", type=float, default=10_000.0)
    parser.add_argument("--reject-rate", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=6000, help="Linhas sinteticas no modo demo.")
    parser.add_argument("--hold-bars", type=int, default=10)
    return parser.parse_args()


def read_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Formato nao suportado: {path}")


def build_config(args: argparse.Namespace) -> ValidationConfig:
    return ValidationConfig(
        fee=FeeConfig(bnb_discount_enabled=bool(args.use_bnb_discount)),
        execution=ExecutionConfig(reject_rate=float(args.reject_rate), seed=int(args.seed)),
        risk=RiskConfig(starting_equity=float(args.starting_equity), notional_per_trade=float(args.notional)),
        market=MarketType(args.market),
        entry_order_type=OrderType(args.entry_order_type),
        exit_order_type=OrderType(args.exit_order_type),
    )


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    config = build_config(args)

    if args.strategy == "demo":
        ohlcv = synthetic_ohlcv(rows=args.rows, seed=args.seed)
        depth = synthetic_depth_from_ohlcv(ohlcv, seed=args.seed)
        trades, report = backtest_obi_momentum(ohlcv, depth, config, hold_bars=3, threshold=0.80)
        report["strategy"] = "demo_obi_synthetic"
        return trades, report

    if args.strategy == "liquidation":
        if args.ohlcv is None:
            raise ValueError("--ohlcv e obrigatorio para strategy=liquidation")
        trades, report = backtest_liquidation_cascade(
            read_frame(args.ohlcv),
            config,
            hold_bars=args.hold_bars,
            exit_on_vwap=True,
        )
        report["strategy"] = "liquidation_cascade"
        return trades, report

    if args.strategy == "obi":
        if args.ohlcv is None or args.depth is None:
            raise ValueError("--ohlcv e --depth sao obrigatorios para strategy=obi")
        trades, report = backtest_obi_momentum(
            read_frame(args.ohlcv),
            read_frame(args.depth),
            config,
            hold_bars=args.hold_bars,
            threshold=0.80,
        )
        report["strategy"] = "order_book_imbalance"
        return trades, report

    if args.strategy == "pairs":
        if args.asset_a is None or args.asset_b is None:
            logger.info("Sem --asset-a/--asset-b; usando par sintetico cointegrado.")
            asset_a, asset_b = synthetic_cointegrated_pair(rows=args.rows, seed=args.seed)
        else:
            asset_a, asset_b = read_frame(args.asset_a), read_frame(args.asset_b)
        trades, report = backtest_pairs_trading(asset_a, asset_b, config)
        report["strategy"] = "cointegration_pairs_trading"
        return trades, report

    raise ValueError(f"Strategy invalida: {args.strategy}")


def main() -> None:
    setup_logging()
    args = parse_args()
    trades, report = run(args)
    ensure_dir(args.output_json.parent)
    save_report_json(report, args.output_json)
    ensure_dir(args.output_trades.parent)
    trades.to_csv(args.output_trades, index=False)
    print_terminal_report(report)
    logger.info("JSON exportado para %s", args.output_json)
    logger.info("Trades exportados para %s", args.output_trades)


if __name__ == "__main__":
    main()

