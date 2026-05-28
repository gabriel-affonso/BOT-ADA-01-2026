# Pre-ML Regime Distribution Analysis

Fase: `diagnostic_meta_labeling_edge_research`.

Nao houve treinamento de ML nesta etapa. As condicoes foram predefinidas e avaliadas contra o universo do mesmo par/timeframe.

## Conclusao objetiva
Nenhuma condicao combinou expectancy liquida positiva, tamanho minimo de eventos e estabilidade temporal suficiente de forma conclusiva.

## Top condicoes por expectancy liquida

| symbol | timeframe | condition | n_events | expectancy_net | future_return_mean | tp_before_sl_positive_rate | fragile_few_events | unstable_time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BTCUSDC | 61m | market_chop_reversal | 2 | 0.0068000000000000005 | 0.016939310356974602 | 1.0 | 1 | 0 |
| ADAUSDC | 61m | market_chop_reversal | 2 | 0.0068000000000000005 | -0.009745470248162746 | 1.0 | 1 | 0 |
| ETHUSDC | 43m | market_chop_reversal | 1 | 0.0068000000000000005 | -0.010645092464983463 | 1.0 | 1 | 0 |
| SOLUSDC | 61m | market_chop_reversal | 2 | 0.0008000000000000004 | 0.02900385856628418 | 0.5 | 1 | 0 |
| DOGEUSDC | 43m | market_chop_reversal | 2 | 0.0008000000000000004 | -0.03009989485144615 | 0.5 | 1 | 1 |
| DOGEUSDC | 15m | market_chop_reversal | 4 | 4.9999999999999914e-05 | 0.005621164105832577 | 0.5 | 1 | 0 |
| ETHUSDC | 61m | positive_jump_reversal_risk | 129 | -0.0007348837209302326 | 0.003521739738062024 | 0.37209302325581395 | 0 | 0 |
| SOLUSDC | 15m | market_chop_reversal | 8 | -0.0008875000000000003 | 0.00813891738653183 | 0.375 | 1 | 0 |
| ETHUSDC | 31m | positive_jump_reversal_risk | 226 | -0.0009522123893805304 | 0.0012334181228652596 | 0.35398230088495575 | 0 | 0 |
| DOGEUSDC | 61m | btc_stable_relative_strength | 916 | -0.0011519650655021831 | 0.0014090108452364802 | 0.3373362445414847 | 0 | 1 |
| ETHUSDC | 61m | btc_adverse_asset_positive | 313 | -0.0011744408945686896 | 0.0010921304346993566 | 0.3354632587859425 | 0 | 0 |
| DOGEUSDC | 15m | btc_stable_high_volume | 1207 | -0.001183429991714996 | -0.0012484355829656124 | 0.3355426677713339 | 0 | 1 |
| ADAUSDC | 15m | market_chop | 2571 | -0.001185414235705951 | -0.0001215313677676022 | 0.3352781019058732 | 0 | 0 |
| BTCUSDC | 15m | market_chop_reversal | 18 | -0.0012000000000000003 | -0.0012664690148085356 | 0.3333333333333333 | 1 | 0 |
| SOLUSDC | 61m | btc_positive_jump | 266 | -0.0012300751879699245 | 0.0018099447479471564 | 0.3308270676691729 | 0 | 1 |
| SOLUSDC | 61m | btc_adverse_asset_positive | 260 | -0.0012307692307692306 | 2.818886969180312e-05 | 0.33076923076923076 | 0 | 1 |
| ETHUSDC | 15m | market_chop | 2702 | -0.0012351591413767584 | 0.00030618897289969027 | 0.3286454478164323 | 0 | 0 |
| ADAUSDC | 15m | relative_strength_btc_negative | 43634 | -0.0012377572535178993 | 0.00017132535867858678 | 0.32829903286428014 | 0 | 0 |
| ADAUSDC | 15m | local_momentum_negative | 41473 | -0.0012505147927567334 | 0.00020958231471013278 | 0.32659802763243556 | 0 | 0 |
| ETHUSDC | 15m | risk_on_relative_strength | 15363 | -0.0012580941222417499 | 0.0002909084432758391 | 0.3255874503677667 | 0 | 0 |

## Respostas

1. Condicoes com expectancy liquida positiva: 0 com n_events >= 100.
2. Eventos suficientes: marcados por `fragile_few_events == 0`.
3. Estabilidade temporal: marcada por `unstable_time`; blocos anuais escassos reduzem confianca.
4. Interpretabilidade economica: priorizar BTC estavel, risk-on, forca relativa e momentum local; descartar condicoes raras sem racional.
5. Setup: somente condicoes com n suficiente e racional claro devem virar setup.
6. Se os setups falharem no meta-labeling, a evidencia aponta que OHLCV/cross-market nao contem edge exploravel suficiente apos custos.
