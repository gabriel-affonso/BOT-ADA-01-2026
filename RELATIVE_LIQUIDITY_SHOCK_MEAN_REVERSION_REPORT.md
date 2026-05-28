# Relative Liquidity Shock Mean Reversion Report

## Resumo executivo

Decisao final: **REJEITADO COMO EDGE EXPLORAVEL**.

Esta etapa testa uma familia nova: reversao relativa de curto prazo apos choque negativo idiossincratico em altcoins liquidas. Nao usa momentum/continuation, aggTrades, meta-labeling ou otimizacao livre de thresholds.

## Configuracao congelada

- Timeframe principal: 15m
- Universo: top 20 pares liquidos disponiveis, com BTC/ETH como benchmarks e fora da selecao principal
- Simbolos carregados: ADAUSDC, AVAXUSDC, BCHUSDC, BNBUSDC, BTCUSDC, DOGEUSDC, DOTUSDC, ETHUSDC, FILUSDC, ICPUSDC, LINKUSDC, LTCUSDC, SOLUSDC, TRXUSDC, UNIUSDC, XRPUSDC
- Entrada long no proximo candle quando rel_z_1h <= -2.0, asset_return_1h < 0, asset_return_1h < basket_return_1h, BTC/ETH/basket sem crash confirmado e volume_spike >= 1.0
- Ranking quando ha multiplos sinais: menor rel_z_1h
- Uma posicao por vez, sem trades sobrepostos
- Take profit: rel_z_1h >= -0.5
- Stop: rel_z_1h <= -3.0 ou queda intrabar de 1.0 ATR20 da entrada
- Time stop: 120 minutos

## Custos

| scenario | round-trip cost |
|---|---:|
| gross_no_cost | 0.0000% |
| low_cost | 0.0800% |
| realistic_cost | 0.1500% |
| stress_cost | 0.3000% |

## Resultado por bloco - regra principal

| temporal_block      | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return | max_drawdown | best5_profit_share |
| ------------------- | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- | ------------ | ------------------ |
| all                 | 5591   | -0.00128765     | -0.0015           | 0.416026 | 0.668885      | -7.19926          | -7.2122      | 0.0201586          |
| discovery_reference | 1836   | -0.000888655    | -0.00131308       | 0.428105 | 0.738457      | -1.63157          | -1.64614     | 0.0461084          |
| validation_A        | 1314   | -0.00107877     | -0.0015           | 0.4414   | 0.765854      | -1.41751          | -1.48291     | 0.0610249          |
| validation_B        | 1467   | -0.0015707      | -0.00164818       | 0.399455 | 0.551314      | -2.30421          | -2.31445     | 0.0411531          |
| final_holdout       | 974    | -0.00189525     | -0.0019838        | 0.383984 | 0.572178      | -1.84597          | -1.84756     | 0.0898161          |

## Comparacao contra baselines

| strategy_name                                    | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return | max_drawdown | best5_profit_share |
| ------------------------------------------------ | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- | ------------ | ------------------ |
| simple_dip_buying_baseline                       | 3149   | -0.000670573    | -0.0015           | 0.453795 | 0.872566      | -2.11164          | -2.53833     | 0.0741484          |
| stage72_relative_strength_continuation_benchmark | 1636   | -0.00083302     | -0.00549815       | 0.364303 | 0.904359      | -1.36282          | -1.78087     | NA                 |
| rel_z_no_btc_eth_baseline                        | 6048   | -0.00109055     | -0.0015           | 0.422288 | 0.730593      | -6.59567          | -6.71299     | 0.029726           |
| relative_liquidity_shock_mean_reversion          | 5591   | -0.00128765     | -0.0015           | 0.416026 | 0.668885      | -7.19926          | -7.2122      | 0.0201586          |
| random_matched_entries_baseline_median_run       | NA     | -0.00135896     | NA                | NA       | NA            | -7.59794          | NA           | NA                 |
| absolute_extreme_drop_baseline                   | 589    | -0.00144027     | -0.00232988       | 0.436333 | 0.787081      | -0.848317         | -0.888612    | 0.0993285          |
| buy_and_hold_basket_matched_windows              | 5591   | -0.00146332     | -0.00163573       | 0.350742 | 0.508203      | -8.18141          | -8.18141     | 0.0257219          |

## Random matched baseline

| target_expectancy_mean | random_expectancy_mean_median | random_expectancy_mean_p75 | random_expectancy_mean_p90 | target_beats_random_median | target_beats_random_p75 | target_beats_random_p90 |
| ---------------------- | ----------------------------- | -------------------------- | -------------------------- | -------------------------- | ----------------------- | ----------------------- |
| -0.00128765            | -0.00135896                   | -0.00131848                | -0.0012999                 | True                       | True                    | True                    |

## Auditoria de concentracao

| trades | cumulative_return | best5_profit_share | best10_profit_share | best20_profit_share | worst5_loss_share | worst10_loss_share | worst20_loss_share |
| ------ | ----------------- | ------------------ | ------------------- | ------------------- | ----------------- | ------------------ | ------------------ |
| 5591   | -7.19926          | 0.0201586          | 0.0361819           | 0.0619352           | 0.0118304         | 0.0206583          | 0.034592           |

## Performance por ativo

| symbol   | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return |
| -------- | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- |
| BCHUSDC  | 383    | -0.000672027    | -0.0012014        | 0.407311 | 0.780487      | -0.257386         |
| XRPUSDC  | 464    | -0.000684834    | -0.00110247       | 0.446121 | 0.831602      | -0.317763         |
| TRXUSDC  | 204    | -0.00158505     | -0.0015           | 0.269608 | 0.388064      | -0.32335          |
| DOTUSDC  | 460    | -0.000821229    | -0.000809248      | 0.465217 | 0.755643      | -0.377765         |
| FILUSDC  | 292    | -0.00136472     | -0.0015           | 0.424658 | 0.703347      | -0.3985           |
| UNIUSDC  | 382    | -0.00113317     | -0.00137242       | 0.445026 | 0.720414      | -0.43287          |
| ICPUSDC  | 452    | -0.00108521     | -0.00143422       | 0.449115 | 0.758208      | -0.490513         |
| SOLUSDC  | 429    | -0.00116195     | -0.00142857       | 0.433566 | 0.709412      | -0.498478         |
| BNBUSDC  | 376    | -0.00167474     | -0.00228538       | 0.340426 | 0.489727      | -0.629701         |
| LINKUSDC | 398    | -0.00160154     | -0.0015           | 0.434673 | 0.614339      | -0.637412         |
| LTCUSDC  | 426    | -0.00156775     | -0.00185168       | 0.387324 | 0.562749      | -0.667863         |
| ADAUSDC  | 485    | -0.00138245     | -0.0015           | 0.404124 | 0.645584      | -0.670488         |
| AVAXUSDC | 452    | -0.0016327      | -0.00226294       | 0.393805 | 0.603511      | -0.737979         |
| DOGEUSDC | 388    | -0.00195669     | -0.00171376       | 0.440722 | 0.579546      | -0.759194         |

## Performance por hora UTC

| hour_utc | trades | expectancy_mean | win_rate | profit_factor | cumulative_return |
| -------- | ------ | --------------- | -------- | ------------- | ----------------- |
| 0        | 250    | -0.00126653     | 0.424    | 0.7235        | -0.316632         |
| 1        | 273    | -0.00138438     | 0.373626 | 0.650764      | -0.377935         |
| 2        | 222    | -0.000450242    | 0.472973 | 0.863743      | -0.0999537        |
| 3        | 201    | -0.000912062    | 0.442786 | 0.763666      | -0.183325         |
| 4        | 210    | -0.00128402     | 0.409524 | 0.651531      | -0.269645         |
| 5        | 187    | -0.00148064     | 0.406417 | 0.611116      | -0.276879         |
| 6        | 172    | -0.00193084     | 0.401163 | 0.509997      | -0.332104         |
| 7        | 219    | -0.0010413      | 0.465753 | 0.6964        | -0.228045         |
| 8        | 232    | -0.000801881    | 0.413793 | 0.771005      | -0.186037         |
| 9        | 203    | -0.000737871    | 0.448276 | 0.773218      | -0.149788         |
| 10       | 225    | -0.00124054     | 0.435556 | 0.618487      | -0.279123         |
| 11       | 216    | -0.00131094     | 0.421296 | 0.652458      | -0.283163         |
| 12       | 256    | -0.00168607     | 0.351562 | 0.5732        | -0.431634         |
| 13       | 267    | -0.00182067     | 0.374532 | 0.590052      | -0.486119         |
| 14       | 326    | -0.0013334      | 0.368098 | 0.681685      | -0.434689         |
| 15       | 348    | -0.000967469    | 0.416667 | 0.748577      | -0.336679         |
| 16       | 337    | -0.00140029     | 0.418398 | 0.64937       | -0.471899         |
| 17       | 302    | -0.00135846     | 0.430464 | 0.654153      | -0.410256         |
| 18       | 218    | -0.00134612     | 0.458716 | 0.62717       | -0.293455         |
| 19       | 197    | -0.00127467     | 0.436548 | 0.707132      | -0.25111          |
| 20       | 187    | -0.00243924     | 0.352941 | 0.474913      | -0.456137         |
| 21       | 204    | -0.00136924     | 0.455882 | 0.64995       | -0.279325         |
| 22       | 186    | -0.00142742     | 0.419355 | 0.653882      | -0.2655           |
| 23       | 153    | -0.000652479    | 0.431373 | 0.821665      | -0.0998293        |

## Performance por regime BTC/ETH

| btc_eth_regime | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return |
| -------------- | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- |
| mixed          | 1148   | -0.00109458     | -0.00123429       | 0.43554  | 0.71404       | -1.25658          |
| risk_off       | 2540   | -0.00134251     | -0.0015           | 0.431496 | 0.670655      | -3.40998          |
| risk_on        | 1903   | -0.0013309      | -0.00165625       | 0.383605 | 0.637897      | -2.5327           |

## Checks de decisao

| check                                | passed | detail                                                         |
| ------------------------------------ | ------ | -------------------------------------------------------------- |
| positive_realistic_expectancy_total  | False  | mean=-0.00128765                                               |
| positive_validation_A                | False  | mean=-0.00107877                                               |
| positive_validation_B                | False  | mean=-0.0015707                                                |
| positive_final_holdout               | False  | mean=-0.00189525                                               |
| profit_factor_total_gt_1p10          | False  | pf=0.668885                                                    |
| profit_factor_oos_gt_1p03            | False  | validation_A=0.765854, validation_B=0.551314, holdout=0.572178 |
| median_not_strongly_negative         | False  | median=-0.0015                                                 |
| top5_not_dominant                    | True   | share=0.0201586                                                |
| minimum_holdout_trades               | True   | trades=974                                                     |
| beats_simple_dip_buying_baseline     | False  | target=-0.00128765, baseline=-0.000670573                      |
| beats_absolute_extreme_drop_baseline | True   | target=-0.00128765, baseline=-0.00144027                       |
| beats_rel_z_no_btc_eth_baseline      | False  | target=-0.00128765, baseline=-0.00109055                       |
| beats_random_matched_median          | True   | median=-0.00135896                                             |
| beats_random_matched_p75             | True   | p75=-0.00131848                                                |

## Arquivos gerados

- `data/relative_liquidity_shock_mr/reports/trades.csv`
- `data/relative_liquidity_shock_mr/reports/split_summary.csv`
- `data/relative_liquidity_shock_mr/reports/baseline_comparison.csv`
- `data/relative_liquidity_shock_mr/reports/asset_summary.csv`
- `data/relative_liquidity_shock_mr/reports/monthly_summary.csv`
- `data/relative_liquidity_shock_mr/reports/cost_sensitivity.csv`
- `data/relative_liquidity_shock_mr/reports/concentration_audit.csv`
