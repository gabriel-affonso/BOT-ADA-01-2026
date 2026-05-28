# AggTrade Filters On Base Strategies Report

## Resumo executivo

Esta etapa mudou a funcao dos aggTrades: eles foram usados apenas como filtros/vetos sobre estrategias base ja existentes, nao como geradores autonomos de entrada.

Classificacao conservadora: **e) promissor, mas ainda insuficiente para paper trading**.

Motivo: Alguns filtros melhoraram a qualidade em gross, mas o efeito nao sobreviveu ao cenario low-cost.

## Hipotese testada

Pergunta: os aggTrades acrescentam valor marginal quando usados como filtro de estrategias de candles/regime/cross-market?

Filtros testados, sem combinacoes otimizadas:

- base_no_filter: estrategia original, sem veto aggTrade;
- imbalance_confirms_long: aceita apenas fluxo comprador liquido;
- reject_counter_burst: rejeita burst extremo com imbalance vendedor;
- reject_extreme_sell_imbalance: rejeita imbalance vendedor extremo;
- reject_micro_vol_extreme: rejeita micro-volatilidade/spread acima do quantil local;
- reject_sell_flow_acceleration: rejeita aceleracao de fluxo vendedor.

## Periodo e dados

Estrategias base selecionadas: 4.
IDs selecionados: C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter, C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter, C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter, C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter.
Linhas de aggTrades SOLUSDC carregadas na etapa de features: 26837697.

As estrategias com predicoes temporais estavam majoritariamente em 2024-2025. Para viabilizar a confirmacao como filtro, foram usados os aggTrades historicos SOLUSDC com sobreposicao temporal. O candidato de meta-labeling foi inventariado, mas nao entrou nos experimentos porque nao havia arquivo de predicoes por timestamp equivalente.

## Inventario de estrategias base

| source_type                          | strategy_id                                                                       | symbol   | timeframe | target                 | base_trades | gross_expectancy | gross_profit_factor | prediction_start          | prediction_end            | has_aggtrade_overlap |
| ------------------------------------ | --------------------------------------------------------------------------------- | -------- | --------- | ---------------------- | ----------- | ---------------- | ------------------- | ------------------------- | ------------------------- | -------------------- |
| cross_market_walkforward_predictions | C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter                   | SOLUSDC  | 61m       | target_tp080_sl040_h8  | 1109        | 0.000198377      | 1.07628             | 2024-06-29 13:55:00+00:00 | 2025-03-26 12:07:00+00:00 | True                 |
| cross_market_walkforward_predictions | C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter                  | SOLUSDC  | 15m       | target_tp050_sl025_h20 | 10195       | -3.2614e-05      | 0.980558            | 2024-06-26 11:45:00+00:00 | 2025-03-23 11:30:00+00:00 | True                 |
| cross_market_walkforward_predictions | C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter                   | SOLUSDC  | 5m        | target_tp050_sl025_h20 | 49715       | -5.10912e-05     | 0.969655            | 2024-06-26 02:25:00+00:00 | 2025-03-23 02:20:00+00:00 | True                 |
| cross_market_walkforward_predictions | C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter                   | SOLUSDC  | 31m       | target_tp080_sl040_h8  | 5220        | -0.000117241     | 0.956669            | 2024-06-27 11:36:00+00:00 | 2025-03-24 11:07:00+00:00 | True                 |
| cross_market_walkforward_predictions | A_baseline_xrpusdc_31m_intraday_tp080_sl040_h8_nofilter                           | XRPUSDC  | 31m       | target_tp080_sl040_h8  | 675         | 0.000497778      | 1.19905             | 2024-06-30 00:03:00+00:00 | 2025-03-26 23:34:00+00:00 | False                |
| cross_market_walkforward_predictions | B_parlike_xrpusdc_31m_intraday_tp080_sl040_h8_nofilter                            | XRPUSDC  | 31m       | target_tp080_sl040_h8  | 675         | 0.000497778      | 1.19905             | 2024-06-30 00:03:00+00:00 | 2025-03-26 23:34:00+00:00 | False                |
| cross_market_walkforward_predictions | C_cross_market_xrpusdc_31m_cross_market_tp080_sl040_h8_nofilter                   | XRPUSDC  | 31m       | target_tp080_sl040_h8  | 675         | 0.000497778      | 1.19905             | 2024-06-30 00:03:00+00:00 | 2025-03-26 23:34:00+00:00 | False                |
| cross_market_walkforward_predictions | E_timeframe_regions_xrpusdc_31m_cross_market_tp080_sl040_h8_nofilter              | XRPUSDC  | 31m       | target_tp080_sl040_h8  | 675         | 0.000497778      | 1.19905             | 2024-06-30 00:03:00+00:00 | 2025-03-26 23:34:00+00:00 | False                |
| cross_market_walkforward_predictions | D_regime_filters_adausdc_15m_cross_market_tp050_sl025_h20_btc_stable_flageq1      | ADAUSDC  | 15m       | target_tp050_sl025_h20 | 1507        | 0.000192435      | 1.12008             | 2024-07-15 07:15:00+00:00 | 2025-04-10 13:15:00+00:00 | False                |
| cross_market_walkforward_predictions | E_timeframe_regions_xrpusdc_67m_cross_market_tp080_sl040_h8_nofilter              | XRPUSDC  | 67m       | target_tp080_sl040_h8  | 696         | 0.000172414      | 1.06608             | 2024-06-29 23:29:00+00:00 | 2025-03-26 22:23:00+00:00 | False                |
| cross_market_walkforward_predictions | E_timeframe_regions_adausdc_17m_cross_market_tp050_sl025_h20_nofilter             | ADAUSDC  | 17m       | target_tp050_sl025_h20 | 3224        | 0.000154311      | 1.09554             | 2024-07-08 17:08:00+00:00 | 2025-04-04 16:41:00+00:00 | False                |
| cross_market_walkforward_predictions | D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0  | XRPUSDC  | 61m       | target_tp080_sl040_h8  | 710         | 0.000107042      | 1.04069             | 2024-06-30 06:11:00+00:00 | 2025-03-27 04:23:00+00:00 | False                |
| cross_market_walkforward_predictions | D_regime_filters_adausdc_15m_cross_market_tp050_sl025_h20_market_risk_off_flageq0 | ADAUSDC  | 15m       | target_tp050_sl025_h20 | 2854        | 9.89839e-05      | 1.06059             | 2024-07-09 01:00:00+00:00 | 2025-04-05 00:15:00+00:00 | False                |
| cross_market_walkforward_predictions | A_baseline_btcusdc_61m_intraday_tp080_sl040_h8_nofilter                           | BTCUSDC  | 61m       | target_tp080_sl040_h8  | 2067        | 8.12772e-05      | 1.03079             | 2024-05-31 04:21:00+00:00 | 2025-02-25 02:33:00+00:00 | False                |
| cross_market_walkforward_predictions | B_parlike_btcusdc_61m_intraday_tp080_sl040_h8_nofilter                            | BTCUSDC  | 61m       | target_tp080_sl040_h8  | 2067        | 8.12772e-05      | 1.03079             | 2024-05-31 04:21:00+00:00 | 2025-02-25 02:33:00+00:00 | False                |
| cross_market_walkforward_predictions | A_baseline_xrpusdc_15m_baseline_ohlcv_tp050_sl025_h20_nofilter                    | XRPUSDC  | 15m       | target_tp050_sl025_h20 | 3014        | 6.80159e-05      | 1.04137             | 2024-07-01 15:45:00+00:00 | 2024-08-30 15:30:00+00:00 | False                |
| cross_market_walkforward_predictions | C_cross_market_dogeusdc_5m_cross_market_tp050_sl025_h20_nofilter                  | DOGEUSDC | 5m        | target_tp050_sl025_h20 | 10182       | 6.18739e-05      | 1.03759             | 2024-09-04 16:10:00+00:00 | 2025-06-01 16:05:00+00:00 | False                |
| cross_market_walkforward_predictions | C_cross_market_dogeusdc_15m_cross_market_tp050_sl025_h20_nofilter                 | DOGEUSDC | 15m       | target_tp050_sl025_h20 | 12696       | 5.67108e-05      | 1.03442             | 2024-09-04 15:30:00+00:00 | 2025-06-01 15:15:00+00:00 | False                |
| cross_market_walkforward_predictions | A_baseline_adausdc_5m_intraday_tp050_sl025_h20_nofilter                           | ADAUSDC  | 5m        | target_tp050_sl025_h20 | 11973       | 4.25958e-05      | 1.02578             | 2024-07-01 14:20:00+00:00 | 2025-03-28 14:15:00+00:00 | False                |
| cross_market_walkforward_predictions | B_parlike_adausdc_5m_intraday_tp050_sl025_h20_nofilter                            | ADAUSDC  | 5m        | target_tp050_sl025_h20 | 11973       | 4.25958e-05      | 1.02578             | 2024-07-01 14:20:00+00:00 | 2025-03-28 14:15:00+00:00 | False                |

## Estrategias selecionadas

| strategy_id                                                      | symbol  | timeframe | target                 | base_trades | valid_trades | test_trades | gross_expectancy | gross_profit_factor |
| ---------------------------------------------------------------- | ------- | --------- | ---------------------- | ----------- | ------------ | ----------- | ---------------- | ------------------- |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | SOLUSDC | 15m       | target_tp050_sl025_h20 | 10195       | 4953         | 5242        | -3.2614e-05      | 0.980558            |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | SOLUSDC | 31m       | target_tp080_sl040_h8  | 5220        | 2610         | 2610        | -0.000117241     | 0.956669            |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | SOLUSDC | 5m        | target_tp050_sl025_h20 | 49715       | 25308        | 24407       | -5.10912e-05     | 0.969655            |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | SOLUSDC | 61m       | target_tp080_sl040_h8  | 1109        | 560          | 549         | 0.000198377      | 1.07628             |

## Custos assumidos

| scenario | fee por lado | slippage por lado | custo round-trip |
|---|---:|---:|---:|
| gross_no_cost | 0.0 bps | 0.0 bps | 0.0000% |
| low_fee1_slip1 | 1.0 bps | 1.0 bps | 0.0400% |
| default_fee10_slip2 | 10.0 bps | 2.0 bps | 0.2400% |

## Resultados principais

Top linhas em test/low_fee1_slip1 por expectancy. Esta tabela nao escolhe novo candidato; ela serve para diagnosticar valor marginal.

| strategy_id                                                     | agg_window | filter_name                   | trades | pct_trades_removed | expectancy_mean | profit_factor | cumulative_return | max_drawdown | weekly_positive_ratio |
| --------------------------------------------------------------- | ---------- | ----------------------------- | ------ | ------------------ | --------------- | ------------- | ----------------- | ------------ | --------------------- |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_micro_vol_extreme      | 22634  | 0.0754098          | -0.000420765    | 0.783263      | -9.5236           | -9.6416      | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_counter_burst          | 23622  | 0.033692           | -0.00042286     | 0.782275      | -9.9888           | -10.116      | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_micro_vol_extreme      | 22358  | 0.0848637          | -0.000423034    | 0.782193      | -9.4582           | -9.5914      | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_counter_burst          | 21843  | 0.109122           | -0.000423348    | 0.782044      | -9.2472           | -9.3607      | 0.0857143             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_extreme_sell_imbalance | 21458  | 0.119099           | -0.000425049    | 0.781243      | -9.1207           | -9.2725      | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | 23735  | 0.0277381          | -0.000425174    | 0.781184      | -10.0915          | -10.2233     | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_sell_flow_acceleration | 23526  | 0.0373328          | -0.000425504    | 0.781029      | -10.0104          | -10.1376     | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_micro_vol_extreme      | 20998  | 0.144282           | -0.000425836    | 0.780872      | -8.9417           | -9.0496      | 0.0857143             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | base_no_filter                | 24269  | 0.00635623         | -0.000426783    | 0.780426      | -10.3576          | -10.4894     | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_sell_flow_acceleration | 21781  | 0.111033           | -0.000427317    | 0.780175      | -9.3074           | -9.4042      | 0.0857143             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_sell_flow_acceleration | 23601  | 0.0333099          | -0.000429236    | 0.779272      | -10.1304          | -10.2622     | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | base_no_filter                | 24393  | 0.000543096        | -0.000429517    | 0.77914       | -10.4772          | -10.609      | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | base_no_filter                | 22420  | 0.0853264          | -0.000429884    | 0.778967      | -9.638            | -9.7457      | 0.0857143             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_extreme_sell_imbalance | 21607  | 0.111013           | -0.00043205     | 0.777949      | -9.3353           | -9.4999      | 0.114286              |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter | 60s        | reject_extreme_sell_imbalance | 499    | 0.0991885          | -0.000432064    | 0.853293      | -0.2156           | -0.3348      | 0.411765              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_extreme_sell_imbalance | 19868  | 0.186563           | -0.000433471    | 0.777282      | -8.6122           | -8.7126      | 0.0857143             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | imbalance_confirms_long       | 12287  | 0.491361           | -0.000441304    | 0.77361       | -5.4223           | -5.5214      | 0.0857143             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | imbalance_confirms_long       | 11649  | 0.520084           | -0.000443137    | 0.772752      | -5.1621           | -5.2297      | 0.114286              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | imbalance_confirms_long       | 12248  | 0.495746           | -0.000443885    | 0.772402      | -5.4367           | -5.5406      | 0.0857143             |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter | 60s        | reject_counter_burst          | 539    | 0.0198377          | -0.000459369    | 0.84455       | -0.2476           | -0.3764      | 0.382353              |

## Valor marginal do filtro

| strategy_id                                                      | agg_window | filter_name                   | cost_scenario       | trades | pct_removed_vs_base | delta_expectancy | delta_profit_factor | drawdown_reduction | delta_weekly_positive_ratio | improves_quality | risk_filter_value |
| ---------------------------------------------------------------- | ---------- | ----------------------------- | ------------------- | ------ | ------------------- | ---------------- | ------------------- | ------------------ | --------------------------- | ---------------- | ----------------- |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 499    | 0.0894161           | 9.20235e-05      | 0.0148076           | 0.1768             | 0.0294118                   | True             | True              |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_counter_burst          | default_fee10_slip2 | 539    | 0.0164234           | 6.47184e-05      | 0.0103787           | 0.0576             | 0                           | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | 2331   | 0.106554            | 4.18036e-05      | 0.00656741          | 0.8192             | 0                           | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 30s        | reject_micro_vol_extreme      | default_fee10_slip2 | 2374   | 0.0848111           | 3.94248e-05      | 0.00619718          | 0.664              | 0                           | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 30s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 2294   | 0.115652            | 3.75651e-05      | 0.0059035           | 0.864              | 0.0285714                   | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 10s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 2009   | 0.131431            | 3.3153e-05       | 0.00516236          | 0.8768             | 0.0571429                   | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 10s        | reject_micro_vol_extreme      | default_fee10_slip2 | 2139   | 0.075227            | 2.63114e-05      | 0.00409362          | 0.5136             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | imbalance_confirms_long       | default_fee10_slip2 | 2681   | 0.48787             | 1.89314e-05      | 0.00289559          | 6.4621             | 0.0571429                   | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_sell_flow_acceleration | default_fee10_slip2 | 5054   | 0.034575            | 1.43516e-05      | 0.00219313          | 0.5269             | 0                           | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 10s        | reject_counter_burst          | default_fee10_slip2 | 2250   | 0.0272374           | 9.6083e-06       | 0.00149185          | 0.1872             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 4625   | 0.116523            | 8.69356e-06      | 0.00132703          | 1.5715             | 0                           | True             | True              |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | 485    | 0.114964            | 8.62367e-06      | 0.00137339          | 0.1704             | 0.0294118                   | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | 4940   | 0.0563515           | 7.58239e-06      | 0.00115716          | 0.778              | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_counter_burst          | default_fee10_slip2 | 21843  | 0.025736            | 6.53559e-06      | 0.00102937          | 1.5448             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_counter_burst          | default_fee10_slip2 | 4675   | 0.0238046           | 6.51962e-06      | 0.000988151         | 0.3186             | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | 22358  | 0.0834256           | 6.4824e-06       | 0.00102113          | 5.0916             | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_micro_vol_extreme      | default_fee10_slip2 | 22634  | 0.0673699           | 6.01792e-06      | 0.000948909         | 4.1118             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | default_fee10_slip2 | 5095   | 0.0267431           | 5.31028e-06      | 0.00081005          | 0.3785             | 0                           | True             | True              |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 2338   | 0.103871            | 4.62701e-06      | 0.00072361          | 0.7144             | -0.0285714                  | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_counter_burst          | default_fee10_slip2 | 23735  | 0.026975            | 4.34287e-06      | 0.000683814         | 1.7017             | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_micro_vol_extreme      | default_fee10_slip2 | 20998  | 0.0634255           | 4.04824e-06      | 0.000637292         | 3.5429             | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_counter_burst          | default_fee10_slip2 | 23622  | 0.0266595           | 3.92309e-06      | 0.000618338         | 1.6628             | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_sell_flow_acceleration | default_fee10_slip2 | 21781  | 0.0285013           | 2.56665e-06      | 0.000403934         | 1.6138             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_micro_vol_extreme      | default_fee10_slip2 | 4522   | 0.0557528           | 2.43052e-06      | 0.00036809          | 0.6858             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_sell_flow_acceleration | default_fee10_slip2 | 5038   | 0.030408            | 1.97288e-06      | 0.000300657         | 0.4067             | 0                           | True             | True              |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 4577   | 0.11913             | 1.90133e-06      | 0.000289748         | 1.5631             | 0                           | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_extreme_sell_imbalance | default_fee10_slip2 | 21458  | 0.115827            | 1.73421e-06      | 0.000273218         | 6.8589             | 0.0285714                   | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_sell_flow_acceleration | default_fee10_slip2 | 23526  | 0.0306152           | 1.27944e-06      | 0.000201553         | 1.8358             | 0                           | True             | True              |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | imbalance_confirms_long       | default_fee10_slip2 | 291    | 0.468978            | 3.76251e-07      | 5.98602e-05         | 0.6456             | 0.0294118                   | True             | True              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_sell_flow_acceleration | default_fee10_slip2 | 23601  | 0.0324683           | 2.80615e-07      | 4.41491e-05         | 1.9308             | 0                           | True             | True              |

## Resultados por dia

A distribuicao diaria completa esta em `data/aggtrades/reports/aggtrade_filter_daily_summary.csv`.

| strategy_id                                                     | agg_window | filter_name                   | cost_scenario | date       | count | sum    | mean        | median  |
| --------------------------------------------------------------- | ---------- | ----------------------------- | ------------- | ---------- | ----- | ------ | ----------- | ------- |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | base_no_filter                | gross_no_cost | 2024-10-11 | 262   | 0.335  | 0.00127863  | 0.005   |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_extreme_sell_imbalance | gross_no_cost | 2024-10-11 | 246   | 0.33   | 0.00134146  | 0.005   |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | base_no_filter                | gross_no_cost | 2024-10-11 | 264   | 0.33   | 0.00125     | 0.00125 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | base_no_filter                | gross_no_cost | 2024-11-29 | 332   | 0.325  | 0.000978916 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | base_no_filter                | gross_no_cost | 2024-11-29 | 333   | 0.3225 | 0.000968468 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_counter_burst          | gross_no_cost | 2024-11-29 | 324   | 0.315  | 0.000972222 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_micro_vol_extreme      | gross_no_cost | 2024-11-29 | 299   | 0.31   | 0.00103679  | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | gross_no_cost | 2024-10-11 | 257   | 0.31   | 0.00120623  | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_extreme_sell_imbalance | gross_no_cost | 2024-10-11 | 245   | 0.31   | 0.00126531  | 0.005   |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | gross_no_cost | 2024-11-29 | 325   | 0.305  | 0.000938462 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_counter_burst          | gross_no_cost | 2024-10-11 | 254   | 0.3025 | 0.00119094  | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_sell_flow_acceleration | gross_no_cost | 2024-10-11 | 248   | 0.3025 | 0.00121976  | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | base_no_filter                | gross_no_cost | 2024-11-29 | 309   | 0.3    | 0.000970874 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_sell_flow_acceleration | gross_no_cost | 2024-11-29 | 318   | 0.3    | 0.000943396 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_micro_vol_extreme      | gross_no_cost | 2024-10-11 | 243   | 0.3    | 0.00123457  | -0.0025 |

## Resultados por semana

A distribuicao semanal completa esta em `data/aggtrades/reports/aggtrade_filter_weekly_summary.csv`.

| strategy_id                                                     | agg_window | filter_name                   | cost_scenario | week                  | count | sum    | mean        | median  |
| --------------------------------------------------------------- | ---------- | ----------------------------- | ------------- | --------------------- | ----- | ------ | ----------- | ------- |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_sell_flow_acceleration | gross_no_cost | 2025-03-11/2025-03-17 | 1231  | 0.485  | 0.000393989 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_sell_flow_acceleration | gross_no_cost | 2025-03-11/2025-03-17 | 1223  | 0.4825 | 0.000394522 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_counter_burst          | gross_no_cost | 2025-03-11/2025-03-17 | 1242  | 0.48   | 0.000386473 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | gross_no_cost | 2025-03-11/2025-03-17 | 1242  | 0.48   | 0.000386473 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_counter_burst          | gross_no_cost | 2025-03-11/2025-03-17 | 1238  | 0.475  | 0.000383683 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_micro_vol_extreme      | gross_no_cost | 2025-03-11/2025-03-17 | 1211  | 0.475  | 0.000392238 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_micro_vol_extreme      | gross_no_cost | 2025-03-11/2025-03-17 | 1207  | 0.47   | 0.000389395 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | base_no_filter                | gross_no_cost | 2025-03-11/2025-03-17 | 1267  | 0.4625 | 0.000365036 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | base_no_filter                | gross_no_cost | 2025-03-11/2025-03-17 | 1267  | 0.4625 | 0.000365036 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | base_no_filter                | gross_no_cost | 2025-03-11/2025-03-17 | 1267  | 0.4625 | 0.000365036 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 10s        | reject_micro_vol_extreme      | gross_no_cost | 2025-03-11/2025-03-17 | 1218  | 0.4575 | 0.000375616 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_sell_flow_acceleration | gross_no_cost | 2025-03-11/2025-03-17 | 1233  | 0.45   | 0.000364964 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | gross_no_cost | 2024-11-05/2024-11-11 | 729   | 0.4425 | 0.000606996 | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 60s        | base_no_filter                | gross_no_cost | 2024-11-05/2024-11-11 | 750   | 0.4425 | 0.00059     | -0.0025 |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | 30s        | base_no_filter                | gross_no_cost | 2024-11-05/2024-11-11 | 750   | 0.4425 | 0.00059     | -0.0025 |

## Separacao temporal

Os arquivos `all_fold_predictions.parquet` ja trazem `valid` e `test` por walk-forward. A etapa usa `valid` apenas como tela de selecao diagnostica e preserva `test` para a leitura final. Nao ha nova otimizacao de threshold, alvo, janela de candle, TP, SL ou timeout.

| strategy_id                                                      | agg_window | filter_name                   | cost_scenario       | split | trades | expectancy_mean | profit_factor | cumulative_return | max_drawdown | weekly_positive_ratio |
| ---------------------------------------------------------------- | ---------- | ----------------------------- | ------------------- | ----- | ------ | --------------- | ------------- | ----------------- | ------------ | --------------------- |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_micro_vol_extreme      | default_fee10_slip2 | test  | 22634  | -0.00242077     | 0.262014      | -54.7916          | -54.8335     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_counter_burst          | default_fee10_slip2 | test  | 23622  | -0.00242286     | 0.261684      | -57.2328          | -57.2825     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | test  | 22358  | -0.00242303     | 0.261656      | -54.1742          | -54.2213     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_counter_burst          | default_fee10_slip2 | test  | 21843  | -0.00242335     | 0.261607      | -52.9332          | -52.9725     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_extreme_sell_imbalance | default_fee10_slip2 | test  | 21458  | -0.00242505     | 0.261339      | -52.0367          | -52.0864     | 0.0285714             |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_counter_burst          | default_fee10_slip2 | test  | 23735  | -0.00242517     | 0.261319      | -57.5615          | -57.6112     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | reject_sell_flow_acceleration | default_fee10_slip2 | test  | 23526  | -0.0024255      | 0.261267      | -57.0624          | -57.1095     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_micro_vol_extreme      | default_fee10_slip2 | test  | 20998  | -0.00242584     | 0.261215      | -50.9377          | -50.9744     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | base_no_filter                | default_fee10_slip2 | test  | 24269  | -0.00242678     | 0.261065      | -58.8956          | -58.9453     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_sell_flow_acceleration | default_fee10_slip2 | test  | 21781  | -0.00242732     | 0.260981      | -52.8694          | -52.9035     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_sell_flow_acceleration | default_fee10_slip2 | test  | 23601  | -0.00242924     | 0.260679      | -57.3324          | -57.3821     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | base_no_filter                | default_fee10_slip2 | test  | 24393  | -0.00242952     | 0.260635      | -59.2632          | -59.3129     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | base_no_filter                | default_fee10_slip2 | test  | 22420  | -0.00242988     | 0.260577      | -54.478           | -54.5173     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | reject_extreme_sell_imbalance | default_fee10_slip2 | test  | 21607  | -0.00243205     | 0.260237      | -52.5493          | -52.5938     | 0                     |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_extreme_sell_imbalance | default_fee10_slip2 | test  | 499    | -0.00243206     | 0.43226       | -1.2136           | -1.2256      | 0.117647              |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | reject_extreme_sell_imbalance | default_fee10_slip2 | test  | 19868  | -0.00243347     | 0.260014      | -48.3482          | -48.3823     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 30s        | imbalance_confirms_long       | default_fee10_slip2 | test  | 12287  | -0.0024413      | 0.258785      | -29.9963          | -30.0275     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 10s        | imbalance_confirms_long       | default_fee10_slip2 | test  | 11649  | -0.00244314     | 0.258498      | -28.4601          | -28.4783     | 0                     |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter  | 60s        | imbalance_confirms_long       | default_fee10_slip2 | test  | 12248  | -0.00244388     | 0.258381      | -29.9327          | -29.9587     | 0                     |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_counter_burst          | default_fee10_slip2 | test  | 539    | -0.00245937     | 0.427831      | -1.3256           | -1.3448      | 0.0882353             |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | imbalance_confirms_long       | default_fee10_slip2 | test  | 2681   | -0.00249138     | 0.25102       | -6.6794           | -6.6794      | 0.0571429             |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_sell_flow_acceleration | default_fee10_slip2 | test  | 5054   | -0.00249596     | 0.250318      | -12.6146          | -12.6146     | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_extreme_sell_imbalance | default_fee10_slip2 | test  | 4625   | -0.00250162     | 0.249452      | -11.57            | -11.57       | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | test  | 4940   | -0.00250273     | 0.249282      | -12.3635          | -12.3635     | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | reject_counter_burst          | default_fee10_slip2 | test  | 5095   | -0.002505       | 0.248935      | -12.763           | -12.763      | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_sell_flow_acceleration | default_fee10_slip2 | test  | 5038   | -0.00250917     | 0.248299      | -12.6412          | -12.6412     | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 30s        | reject_extreme_sell_imbalance | default_fee10_slip2 | test  | 4577   | -0.00250924     | 0.248288      | -11.4848          | -11.4848     | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 60s        | base_no_filter                | default_fee10_slip2 | test  | 5235   | -0.00251032     | 0.248125      | -13.1415          | -13.1415     | 0                     |
| C_cross_market_solusdc_15m_cross_market_tp050_sl025_h20_nofilter | 30s        | base_no_filter                | default_fee10_slip2 | test  | 5196   | -0.00251114     | 0.247999      | -13.0479          | -13.0479     | 0                     |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter  | 60s        | reject_micro_vol_extreme      | default_fee10_slip2 | test  | 485    | -0.00251546     | 0.418826      | -1.22             | -1.232       | 0.117647              |

## Conclusao conservadora

Classificacao final: **e) promissor, mas ainda insuficiente para paper trading**.

Alguns filtros melhoraram a qualidade em gross, mas o efeito nao sobreviveu ao cenario low-cost.

Nao foi declarado edge liquido apenas por melhora bruta. Qualquer melhoria precisa sobreviver ao cenario `low_fee1_slip1`, preservar robustez temporal e melhorar qualidade, drawdown ou estabilidade semanal no teste final.

## Recomendacao do proximo passo

Manter aggTrades apenas como diagnostico offline. Nao iniciar paper trading.
