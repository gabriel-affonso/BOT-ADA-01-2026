# Single Pocket Temporal Validation Report

## Resumo executivo

Esta etapa valida uma unica hipotese congelada: XRPUSDC, atr_pct no bucket alto q5 da etapa 70, entrada no close e saida 240 minutos depois.

Decisao final: **REJEITADO COMO EDGE EXPLORAVEL**.

## Hipotese congelada

- Symbol: XRPUSDC
- Timeframe: 5m
- Feature: atr_pct
- Bucket alto: q5
- Threshold min reconstruido da etapa 70: 0.0039204437
- Threshold max reconstruido da etapa 70: 0.2288310061
- Baseline bucket baixo q1: 0.0000000000 a 0.0012683690
- Horizonte: 240 minutos
- Entrada: close do candle do sinal.
- Saida: close apos 240 minutos.
- Restricao: uma posicao aberta por vez.
- Sem aggTrades, meta-labeling, busca de threshold ou busca de exits.

## Custos

| scenario | round-trip cost |
|---|---:|
| gross_no_cost | 0.0000% |
| low_cost | 0.0400% |
| realistic_cost | 0.2400% |

## Resultado por bloco - alvo

| temporal_block      | trades | expectancy_mean | expectancy_median | win_rate | profit_factor | cumulative_return | max_drawdown | max_loss_streak | top5_profit_share |
| ------------------- | ------ | --------------- | ----------------- | -------- | ------------- | ----------------- | ------------ | --------------- | ----------------- |
| all                 | 1673   | -0.000377777    | -0.000424691      | 0.490735 | 0.958105      | -0.632021         | -2.16867     | 10              | 0.0617936         |
| discovery_reference | 279    | 0.0004156       | 0.00135747        | 0.537634 | 1.04969       | 0.115952          | -0.390505    | 6               | 0.162483          |
| validation_1        | 636    | 0.000771618     | 0.000342162       | 0.509434 | 1.07443       | 0.490749          | -0.927194    | 7               | 0.120625          |
| validation_2        | 416    | -0.00144289     | -0.00134732       | 0.449519 | 0.81436       | -0.600243         | -0.685616    | 10              | 0.165186          |
| final_holdout       | 342    | -0.0018669      | -0.00239984       | 0.467836 | 0.781766      | -0.638479         | -0.781039    | 6               | 0.131359          |

## Baseline atr_pct baixo

| temporal_block      | trades | expectancy_mean | win_rate | profit_factor | cumulative_return | max_drawdown | top5_profit_share |
| ------------------- | ------ | --------------- | -------- | ------------- | ----------------- | ------------ | ----------------- |
| all                 | 1746   | -0.00291003     | 0.340779 | 0.397784      | -5.08091          | -5.09221     | 0.061982          |
| discovery_reference | 792    | -0.00298244     | 0.352273 | 0.41185       | -2.3621           | -2.44185     | 0.104015          |
| validation_1        | 346    | -0.00326102     | 0.33237  | 0.337953      | -1.12831          | -1.13447     | 0.215239          |
| validation_2        | 186    | -0.00226951     | 0.354839 | 0.465352      | -0.422129         | -0.432817    | 0.243097          |
| final_holdout       | 422    | -0.00276866     | 0.319905 | 0.393699      | -1.16837          | -1.1871      | 0.221687          |

## Baseline buy-and-hold

| temporal_block      | trades | expectancy_mean | cumulative_return | entry_time                | exit_time                 |
| ------------------- | ------ | --------------- | ----------------- | ------------------------- | ------------------------- |
| all                 | 1      | 1.12918         | 1.12918           | 2023-12-28 09:10:00+00:00 | 2026-05-24 01:35:00+00:00 |
| discovery_reference | 1      | -0.133979       | -0.133979         | 2023-12-28 09:10:00+00:00 | 2024-08-04 00:00:00+00:00 |
| validation_1        | 1      | 3.13143         | 3.13143           | 2024-08-04 14:30:00+00:00 | 2025-03-12 08:15:00+00:00 |
| validation_2        | 1      | 0.0468378       | 0.0468378         | 2025-03-12 08:20:00+00:00 | 2025-10-17 18:45:00+00:00 |
| final_holdout       | 1      | -0.417437       | -0.417437         | 2025-10-19 09:05:00+00:00 | 2026-05-24 01:35:00+00:00 |

## Comparacao com entradas aleatorias

| baseline_name            | target_expectancy_mean | random_expectancy_mean_median | random_expectancy_mean_p75 | random_expectancy_mean_p90 | target_beats_random_median | target_beats_random_p75 | target_beats_random_p90 | target_cumulative_return | random_cumulative_return_p75 |
| ------------------------ | ---------------------- | ----------------------------- | -------------------------- | -------------------------- | -------------------------- | ----------------------- | ----------------------- | ------------------------ | ---------------------------- |
| random_same_block_counts | -0.000377777           | -0.00191416                   | -0.00165476                | -0.00142315                | True                       | True                    | True                    | -0.632021                | -2.76717                     |
| random_same_count_global | -0.000377777           | -0.00210292                   | -0.00185865                | -0.00162532                | True                       | True                    | True                    | -0.632021                | -3.10951                     |

## Checks conservadores

| check                                 | passed | detail                                   |
| ------------------------------------- | ------ | ---------------------------------------- |
| minimum_total_trades                  | True   | trades=1673                              |
| minimum_validation_trades             | True   | validation_1=636, validation_2=416       |
| positive_realistic_expectancy         | False  | mean=-0.000377777                        |
| realistic_profit_factor_above_1p10    | False  | pf=0.958105                              |
| validation_1_and_2_same_positive_sign | False  | v1=0.000771618, v2=-0.00144289           |
| final_holdout_positive                | False  | holdout=-0.0018669                       |
| not_top5_dominated                    | True   | top5_profit_share=0.0617936              |
| beats_low_atr_baseline                | True   | target=-0.000377777, low_atr=-0.00291003 |
| beats_random_same_block_p75           | True   | p75=-0.00165476                          |
| beats_random_same_block_p90           | True   | p90=-0.00142315                          |

## Interpretacao

O bolso nao demonstrou edge exploravel sob os criterios temporais, custos e baselines desta etapa.

A conclusao nao reabre busca horizontal. Se a linha continuar, o proximo passo deve ser uma unica variante pre-registrada ou migrar para relative strength/volatilidade.
