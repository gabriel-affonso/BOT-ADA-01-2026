# Stage 71 data integrity audit

## Data locations
- Raw candles: `data/raw/binance/spot/<SYMBOL>/1m/<SYMBOL>_1m_klines.parquet`
- Raw aggTrades: `data/aggtrades/raw/symbol=<SYMBOL>/date=<YYYY-MM-DD>/aggtrades.parquet`
- Existing aggTrade features: `data/aggtrades/features/`
- Existing model outputs: `data/models/`
- Existing reports: `reports/` and root `*_REPORT.md` files

## AggTrade inventory
| symbol | aggtrade_partitions | aggtrade_start | aggtrade_end | first_partition_rows | has_required_columns | sufficient_for_event_study |
| --- | --- | --- | --- | --- | --- | --- |
| BTCUSDC | 97 | 2026-02-17 | 2026-05-24 | 253596.0 | True | True |
| ETHUSDC | 0 |  |  |  | False | False |
| SOLUSDC | 401 | 2024-06-01 | 2026-05-24 | 8202.0 | True | True |
| XRPUSDC | 0 |  |  |  | False | False |

## Candle inventory
| symbol | exists | rows | start | end | path |
| --- | --- | --- | --- | --- | --- |
| BTCUSDC | True | 1686532 | 2023-03-12 06:30:00+00:00 | 2026-05-26 12:41:00+00:00 | data/raw/binance/spot/BTCUSDC/1m/BTCUSDC_1m_klines.parquet |
| ETHUSDC | True | 1304641 | 2023-12-01 00:00:00+00:00 | 2026-05-25 00:00:00+00:00 | data/raw/binance/spot/ETHUSDC/1m/ETHUSDC_1m_klines.parquet |
| SOLUSDC | True | 1102561 | 2023-12-28 08:00:00+00:00 | 2026-02-01 00:00:00+00:00 | data/raw/binance/spot/SOLUSDC/1m/SOLUSDC_1m_klines.parquet |
| XRPUSDC | True | 1267480 | 2023-12-28 08:00:00+00:00 | 2026-05-26 12:39:00+00:00 | data/raw/binance/spot/XRPUSDC/1m/XRPUSDC_1m_klines.parquet |

## Integrity checks
| symbol | data_type | rows | start | end | timezone | duplicate_open_time | is_monotonic_open_time | max_time_gap_seconds | gaps_over_2m | duplicate_timestamps | duplicate_aggregate_trade_id | is_monotonic_by_timestamp_id | gaps_over_60s | aggregate_trade_id_gaps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BTCUSDC | candles_1m | 1686532 | 2023-03-12 06:30:00+00:00 | 2026-05-26 12:41:00+00:00 | UTC | 0.0 | True | 4860.0 | 1.0 |  |  |  |  |  |
| ETHUSDC | candles_1m | 1304641 | 2023-12-01 00:00:00+00:00 | 2026-05-25 00:00:00+00:00 | UTC | 0.0 | True | 60.0 | 0.0 |  |  |  |  |  |
| SOLUSDC | candles_1m | 1102561 | 2023-12-28 08:00:00+00:00 | 2026-02-01 00:00:00+00:00 | UTC | 0.0 | True | 60.0 | 0.0 |  |  |  |  |  |
| XRPUSDC | candles_1m | 1267480 | 2023-12-28 08:00:00+00:00 | 2026-05-26 12:39:00+00:00 | UTC | 0.0 | True | 60.0 | 0.0 |  |  |  |  |  |
| BTCUSDC | aggtrades | 23144887 | 2026-02-17 00:00:00.134106+00:00 | 2026-05-24 23:59:59.641217+00:00 | UTC |  |  | 81.959442 |  | 8851419.0 | 0.0 | True | 8.0 | 0.0 |
| SOLUSDC | aggtrades | 34072480 | 2024-06-01 00:00:05.554000+00:00 | 2026-05-24 23:59:59.127279+00:00 | UTC |  |  | 27820800.604546 |  | 6874581.0 | 0.0 | True | 11444.0 | 1.0 |

## Candle/aggTrade alignment
| symbol | agg_window | agg_start | agg_end | candle_start | candle_end | overlap_start | overlap_end | has_overlap | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BTCUSDC | 10s | 2026-02-17 00:00:10+00:00 | 2026-05-25 00:00:00+00:00 | 2023-03-12 06:31:00+00:00 | 2026-05-26 12:42:00+00:00 | 2026-02-17 00:00:10+00:00 | 2026-05-25 00:00:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| BTCUSDC | 30s | 2026-02-17 00:00:30+00:00 | 2026-05-25 00:00:00+00:00 | 2023-03-12 06:31:00+00:00 | 2026-05-26 12:42:00+00:00 | 2026-02-17 00:00:30+00:00 | 2026-05-25 00:00:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| BTCUSDC | 60s | 2026-02-17 00:01:00+00:00 | 2026-05-25 00:00:00+00:00 | 2023-03-12 06:31:00+00:00 | 2026-05-26 12:42:00+00:00 | 2026-02-17 00:01:00+00:00 | 2026-05-25 00:00:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| BTCUSDC | 5m | 2026-02-17 00:05:00+00:00 | 2026-05-25 00:00:00+00:00 | 2023-03-12 06:31:00+00:00 | 2026-05-26 12:42:00+00:00 | 2026-02-17 00:05:00+00:00 | 2026-05-25 00:00:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| SOLUSDC | 10s | 2024-06-01 00:00:10+00:00 | 2026-05-25 00:00:00+00:00 | 2023-12-28 08:01:00+00:00 | 2026-02-01 00:01:00+00:00 | 2024-06-01 00:00:10+00:00 | 2026-02-01 00:01:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| SOLUSDC | 30s | 2024-06-01 00:00:30+00:00 | 2026-05-25 00:00:00+00:00 | 2023-12-28 08:01:00+00:00 | 2026-02-01 00:01:00+00:00 | 2024-06-01 00:00:30+00:00 | 2026-02-01 00:01:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| SOLUSDC | 60s | 2024-06-01 00:01:00+00:00 | 2026-05-25 00:00:00+00:00 | 2023-12-28 08:01:00+00:00 | 2026-02-01 00:01:00+00:00 | 2024-06-01 00:01:00+00:00 | 2026-02-01 00:01:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |
| SOLUSDC | 5m | 2024-06-01 00:05:00+00:00 | 2026-05-25 00:00:00+00:00 | 2023-12-28 08:01:00+00:00 | 2026-02-01 00:01:00+00:00 | 2024-06-01 00:05:00+00:00 | 2026-02-01 00:01:00+00:00 | True | agg price stream used for aggTrade event returns; candles used for cross-pair regimes/baselines |

## Causality notes
- aggTrade window features are computed on a closed window ending at `event_time`.
- Rolling z-scores and quantiles use shifted rolling baselines, so the threshold reference excludes the current event window.
- Forward returns enter at the first available price observation strictly after `event_time`.
- The exit uses the first available price observation at or after `entry_time + horizon`.
- Event families are de-clustered causally, keeping the first event per cluster with a minimum 24-hour gap for the same family/threshold/side.
- Binance `m` / `is_buyer_maker=True` is treated as sell-aggressor flow; `False` is buy-aggressor flow.
- No order book fields are read.
