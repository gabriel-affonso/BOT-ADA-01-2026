# Invisible Edge Investigation

Este relatorio e gerado por `43_run_cross_market_edge_search.py`. Ele deve ser
interpretado como triagem quantitativa, nao como aprovacao para operar.

## Melhores candidatos

| block | symbol | timeframe | feature_set | target | regime_filter | total_trades | positive_folds | folds | net_profit | profit_factor | net_profit_slippage_2x | passes_candidate_filter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_baseline | XRPUSDC | 15m | baseline_ohlcv | target_tp050_sl025_h20 |  | 1435 | 0 | 1 | -2.1145 | 0.433611 | -2.4015 | False |

## Rejeicoes principais

| block | symbol | timeframe | feature_set | target | regime_filter | total_trades | positive_folds | folds | net_profit | profit_factor | threshold_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_baseline | XRPUSDC | 15m | baseline_ohlcv | target_tp050_sl025_h20 |  | 1435 | 0 | 1 | -2.1145 | 0.433611 | 0 |

## Respostas objetivas

1. Momentum versus reversao: comparar blocos B/C com `momentum_regime`, `reversal_risk_flag` e importance nos arquivos de interpretabilidade.
2. BTC estavel: verificar candidatos com filtro `btc_stable_flag == 1`.
3. BTC em alta: verificar `market_risk_on_flag == 1` e contexto BTC positivo.
4. BTC jump: rejeitar candidatos onde `btc_adverse_jump_flag` domine ou o filtro de estabilidade seja necessario demais.
5. XRP versus ADA: comparar `symbol == XRPUSDC` contra `ADAUSDC` por bloco e timeframe.
6. Timeframes nao convencionais: exigir vizinhos estaveis, nao um unico pico isolado.
7. Regiao 43m-67m: comparar 43m, 53m, 60m, 61m e 67m em conjunto.
8. Aceleracao/curvatura: comparar bloco B contra A.
9. Cross-market: comparar bloco C contra B com mesmo simbolo/timeframe/target.
10. Numero de trades: candidatos precisam passar `total_trades` minimo.
11. Custos: `net_profit` ja inclui fee e slippage configurados.
12. Slippage 2x: usar `net_profit_slippage_2x`.
13. Overfitting: suspeitar de threshold instavel, poucos folds positivos e lucro concentrado.
14. Forward test: somente candidatos com `passes_candidate_filter == True` e racional economico interpretavel.
15. Hipoteses refutadas: linhas rejeitadas por trades baixos, PF baixo, slippage fragil ou fold unico positivo.

## Criterio aplicado

O filtro exige lucro liquido positivo apos custos, profit factor minimo, trades
agregados suficientes, multiplos folds positivos, mediana de fold positiva,
threshold relativamente estavel e resistencia basica a slippage 2x.
