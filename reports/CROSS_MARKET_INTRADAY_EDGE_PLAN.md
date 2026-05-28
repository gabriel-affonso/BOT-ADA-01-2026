# Cross Market Intraday Edge Plan

## Arquivos reutilizados

- Dados OHLCV brutos: `data/raw`.
- Treinamento walk-forward XGBoost: `04_train_xgboost_walkforward.py`.
- Utilitarios compartilhados: `cross_market_intraday_utils.py`.
- Saidas de modelos: `data/models/cross_market_intraday_edge_research`.

## Scripts da nova fase

- `39_resample_custom_timeframes.py`: gera candles customizados em `data/resampled_custom`.
- `40_build_intraday_parlike_features.py`: gera features intraday/PAR-like em `data/features_intraday`.
- `41_build_cross_market_context.py`: adiciona contexto BTC/ETH e breadth em `data/features_cross_market`.
- `42_build_intraday_edge_labels.py`: gera labels TP-before-SL em `data/labels_intraday`.
- `43_run_cross_market_edge_search.py`: orquestra experimentos walk-forward.
- `44_collect_orderbook_snapshots.py`: estrutura inicial para coleta de snapshots de book.
- `45_build_orderbook_features.py`: estrutura inicial para agregacao futura de order book.
- `46_build_cross_market_interpretability.py`: consolida importance e quebras por contexto/regime.

## Fluxo experimental

1. Resample dos klines para timeframes comerciais e nao convencionais.
2. Build de features OHLCV intraday, jumps, regimes locais, aceleracao, curvatura e termos polinomiais.
3. Join de contexto BTC, ETH e breadth sem usar retornos futuros.
4. Build de labels TP-before-SL por horizonte em candles do timeframe.
5. Treino walk-forward sem embaralhamento, com threshold escolhido em validacao e teste separado.
6. Consolidacao por custos, folds, trades, profit factor, slippage 2x/3x e estabilidade.
7. Interpretabilidade dos melhores candidatos e registro de rejeicoes.

## Controle de leakage

- Features sao calculadas apenas com candles atuais/passados e rolling windows causais.
- Labels ficam em arquivos separados e nao entram na lista de colunas de modelo.
- Contexto cross-market e alinhado por timestamp usando apenas informacao disponivel naquele candle.
- Splits sao temporais, sem shuffle, com validacao anterior ao teste.
- Threshold e selecionado na validacao; teste permanece fora da escolha.

## Robustez

Um candidato so deve ser considerado se apresentar lucro liquido depois de custos, profit factor acima do minimo, trades agregados suficientes, multiplos folds positivos, mediana de fold positiva, threshold estavel e degradacao aceitavel com slippage 2x.

Resultados com poucos trades, lucro concentrado em um fold, dependencia de um unico timeframe ou queda forte com slippage maior devem ser tratados como rejeicoes, mesmo quando algum fold isolado parece bom.

## Interpretacao

O objetivo desta fase nao e escolher o maior lucro isolado. A leitura correta e procurar regioes estaveis por simbolo, timeframe e regime. A ausencia de candidatos aprovados e um resultado valido: significa que, sob os custos e filtros atuais, as hipoteses testadas ainda nao produziram edge exploravel robusto.
