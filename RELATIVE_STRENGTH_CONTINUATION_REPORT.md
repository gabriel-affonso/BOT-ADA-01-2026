# Relative Strength Continuation Strategy Report

## Resumo executivo

Decisao final: **REJEITADO COMO EDGE EXPLORAVEL**.

Este estagio testa uma unica familia congelada: long-only em altcoins USDC liquidas, 30m, uma posicao por vez, entrada no open do proximo candle, saida por 240 minutos, stop de 1.25 ATR20 ou desligamento do gate BTC/ETH.

A mudanca economica versus o pocket rejeitado na etapa 71 e que a entrada exige lideranca relativa: o ativo precisa superar BTC, ETH e o basket top-20 nos 240 minutos anteriores.

## Configuracao congelada

- Timeframe: 30m
- Symbols carregados: ADAUSDC, AVAXUSDC, BCHUSDC, BNBUSDC, BTCUSDC, DOGEUSDC, DOTUSDC, ETHUSDC, FILUSDC, ICPUSDC, LINKUSDC, LTCUSDC, SOLUSDC, TRXUSDC, UNIUSDC, XRPUSDC
- Universo liquido: top 20 por volume dolarizado rolling 30d, com BTC/ETH sempre como referencias
- Gate de mercado: BTC close > EMA48 e ETH close > EMA48
- Gate do ativo: close > EMA48 e ATR20_pct >= q80 congelado no discovery
- Ranking: maior retorno 240m excedente versus max(BTC, ETH, basket)
- Exit: 8 candles, stop 1.25 ATR20 de entrada, ou gate de mercado desligado

## Custos

| scenario | round-trip cost |
|---|---:|
| gross_no_cost | 0.0000% |
| low_cost_8bps | 0.0800% |
| realistic_cost_15bps | 0.1500% |
| stress_cost_30bps | 0.3000% |

## Resultado por bloco - estrategia alvo

| temporal_block | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return | max_drawdown | top5_profit_share |
| -------------- | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- | ------------ | ----------------- |
| all            | 1636   | -0.00083302     | -0.00549815       | 0.364303 | 0.904359      | -1.36282          | -1.78087     | 0.0944586         |
| discovery      | 441    | -0.00161564     | -0.00558697       | 0.356009 | 0.808003      | -0.712495         | -0.908618    | 0.138096          |
| validation_a   | 513    | 0.000471958     | -0.0065411        | 0.376218 | 1.04861       | 0.242115          | -0.869873    | 0.217727          |
| validation_b   | 384    | -0.000888584    | -0.00440518       | 0.382812 | 0.871705      | -0.341216         | -0.534533    | 0.174871          |
| final_holdout  | 298    | -0.00184974     | -0.00636708       | 0.332215 | 0.809818      | -0.551224         | -0.732556    | 0.26534           |

## Comparacao com baselines

| strategy_name                  | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return | max_drawdown | top5_profit_share |
| ------------------------------ | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- | ------------ | ----------------- |
| low_atr_relative_baseline      | 1021   | -0.000763467    | -0.00275747       | 0.339863 | 0.810101      | -0.7795           | -0.847605    | 0.0988886         |
| relative_strength_continuation | 1636   | -0.00083302     | -0.00549815       | 0.364303 | 0.904359      | -1.36282          | -1.78087     | 0.0944586         |
| simple_trend_baseline          | 3174   | -0.000867077    | -0.00391713       | 0.351607 | 0.870209      | -2.7521           | -2.93741     | 0.0637596         |
| absolute_high_atr_baseline     | 1984   | -0.000935998    | -0.00459346       | 0.367944 | 0.882373      | -1.85702          | -2.2368      | 0.0871287         |

## Alpha relativo

| relative_metric  | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return |
| ---------------- | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- |
| excess_vs_btc    | 1636   | 0.000723289     | -0.0030256        | 0.413814 | 1.10848       | 1.1833            |
| excess_vs_eth    | 1636   | 0.00046462      | -0.00226873       | 0.42176  | 1.07135       | 0.760118          |
| excess_vs_basket | 1636   | 0.00073603      | -0.00192417       | 0.418093 | 1.13631       | 1.20414           |

## Random baseline

| target_expectancy_mean | random_expectancy_mean_median | random_expectancy_mean_p75 | random_expectancy_mean_p90 | target_beats_random_median | target_beats_random_p75 | target_beats_random_p90 |
| ---------------------- | ----------------------------- | -------------------------- | -------------------------- | -------------------------- | ----------------------- | ----------------------- |
| -0.00083302            | -0.00128039                   | -0.00115252                | -0.00109183                | True                       | True                    | True                    |

## Checks de decisao

| check                            | passed | detail                                              |
| -------------------------------- | ------ | --------------------------------------------------- |
| minimum_total_trades             | True   | trades=1636                                         |
| minimum_final_holdout_trades     | True   | trades=298                                          |
| positive_realistic_expectancy    | False  | mean=-0.00083302                                    |
| positive_realistic_median        | False  | median=-0.00549815                                  |
| profit_factor_above_1p10         | False  | pf=0.904359                                         |
| validation_blocks_positive       | False  | validation_a=0.000471958, validation_b=-0.000888584 |
| final_holdout_positive           | False  | holdout=-0.00184974                                 |
| not_top5_dominated               | True   | top5_share=0.0944586                                |
| stress_cost_not_catastrophic     | False  | stress_mean=-0.00233302                             |
| beats_absolute_high_atr_baseline | True   | target=-0.00083302, baseline=-0.000935998           |
| beats_simple_trend_baseline      | True   | target=-0.00083302, baseline=-0.000867077           |
| beats_low_atr_relative_baseline  | False  | target=-0.00083302, baseline=-0.000763467           |
| positive_excess_vs_basket        | True   | mean=0.00073603                                     |
| positive_excess_vs_btc           | True   | mean=0.000723289                                    |
| positive_excess_vs_eth           | True   | mean=0.00046462                                     |
| beats_random_p75                 | True   | p75=-0.00115252                                     |
| beats_random_p90                 | True   | p90=-0.00109183                                     |

## Thresholds ATR congelados

| symbol   | atr_low_q20 | atr_high_q80 | discovery_rows |
| -------- | ----------- | ------------ | -------------- |
| ADAUSDC  | 0.00472571  | 0.00939167   | 14121          |
| AVAXUSDC | 0.00606532  | 0.0111662    | 14121          |
| BCHUSDC  | 0.00336146  | 0.00815603   | 9465           |
| BNBUSDC  | 0.00346041  | 0.00736955   | 15433          |
| BTCUSDC  | 0.00258835  | 0.00612839   | 28089          |
| DOGEUSDC | 0.0055401   | 0.012592     | 10761          |
| DOTUSDC  | 0.00438832  | 0.00909438   | 14121          |
| ETHUSDC  | 0.00389723  | 0.0076201    | 15433          |
| FILUSDC  | 0.00471742  | 0.0102827    | 11385          |
| ICPUSDC  | 0.00483681  | 0.0100068    | 8445           |
| LINKUSDC | 0.00456778  | 0.00910224   | 12825          |
| LTCUSDC  | 0.00332679  | 0.00699699   | 9465           |
| SOLUSDC  | 0.00623961  | 0.012097     | 14121          |
| TRXUSDC  | 0.00194695  | 0.00310061   | 2073           |
| UNIUSDC  | 0.00519475  | 0.0107333    | 11145          |
| XRPUSDC  | 0.00339112  | 0.00885433   | 14121          |

## Arquivos gerados

- `data/relative_strength_continuation/reports/trades.csv`
- `data/relative_strength_continuation/reports/summary_by_strategy.csv`
- `data/relative_strength_continuation/reports/relative_alpha_summary.csv`
- `data/relative_strength_continuation/reports/random_baseline_summary.csv`
- `data/relative_strength_continuation/reports/decision_checks.csv`
- `data/relative_strength_continuation/reports/atr_thresholds.csv`
- `data/relative_strength_continuation/reports/weekly_summary.csv`
- `data/relative_strength_continuation/reports/monthly_summary.csv`
