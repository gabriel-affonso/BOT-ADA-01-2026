# Diagnostic Meta-Labeling Final Decision

Fase: `diagnostic_meta_labeling_edge_research`.

## Decisao objetiva

Existe um candidato para **paper trading**, nao para operacao real: `risk_on_continuation` em `SOLUSDC 61m` com `logistic_regression` e threshold medio `0.7333`.

A ressalva principal e forte: a analise pre-ML encontrou `0` condicoes com expectancy liquida positiva e n_events >= 100. Ou seja, a assimetria bruta dos regimes OHLCV/cross-market nao apareceu liquida apos custos; a melhora surgiu somente quando o meta-labeling filtrou eventos dentro de setups interpretaveis.

## Respostas

1. O pipeline tinha leakage ou erro metodologico?
   - Nao encontrei target, `label_valid`, `future_return`, MFE, MAE ou `realized_rr` nos arquivos de features/model columns.
   - Havia erro metodologico de ablation/rastreabilidade: A/B/C dependiam de colunas consolidadas e filtragem dinamica. Corrigido com `data/feature_sets/*.txt`.
   - Early stopping do XGBoost estava fragil. Corrigido e validado com XGBoost `3.2.0` no smoke test.

2. A ablation limpa mostrou ganho de PAR-like sobre baseline?
   - Ainda nao. A comparacao antiga deve ser descartada como evidencia final; a fase gerou os feature sets limpos, mas nao reexecutou busca ampla.

3. A ablation limpa mostrou ganho de cross-market sobre PAR-like?
   - Ainda nao pelos mesmos motivos. Reexecutar A/B/C/D com os arquivos limpos e escopo pequeno e o proximo passo, se necessario.

4. Os filtros de regime ajudaram ou apenas reduziram trades?
   - Na analise pre-ML, nenhum regime bruto virou expectancy liquida positiva. No meta-labeling, o setup risk-on criou uma base interpretavel, mas o edge veio do filtro meta-modelo.

5. Os near-misses indicam algum padrao aproveitavel?
   - O top 50 se concentrou principalmente em rejeicoes por `instabilidade temporal`. Eles justificam meta-labeling, mas nao forward test direto.

6. A analise pre-ML encontrou condicoes com expectancy liquida positiva?
   - Nao, usando fee `0.001` e slippage `0.0002` com n_events >= 100.

7. Quais setups foram definidos?
   - `relative_momentum_btc_stable`
   - `risk_on_continuation`
   - `post_jump_reversal_risk_avoid_long`
   - `altcoin_catch_up`

8. O meta-labeling melhorou a selecao de trades?
   - Sim em alguns casos. Foram `13` candidatos mecanicamente promissores; o preferido e `risk_on_continuation SOLUSDC 61m`.

9. Ha candidato para forward test?
   - Sim, apenas paper trading: `risk_on_continuation SOLUSDC 61m logistic_regression`.

10. Parametros do candidato:
   - target: `target_tp080_sl040_h8`
   - threshold medio: `0.7333`
   - trades selecionados em teste: `226`
   - profit factor: `1.8037`
   - net profit 1x/2x/3x slippage: `1.104583` / `1.059383` / `1.014183`
   - positive folds: `3`
   - worst fold: `0.028268`

11. Se nao, qual hipotese foi refutada?
   - Nao se aplica totalmente porque ha candidato de paper test. Hipotese parcialmente refutada: regimes OHLCV/cross-market simples, sem meta-filtro, nao apresentaram edge liquido bruto.

12. O caminho OHLCV/cross-market deve continuar ou ser pausado?
   - Continuar apenas como paper test congelado e diagnostico restrito. Nao voltar a busca ampla ainda.

13. A prioridade deve migrar para order book?
   - Sim em paralelo. Como o edge bruto nao apareceu e execucao/slippage sao centrais, order book deve ganhar prioridade de coleta.

14. Proximos passos concretos:
   - Rodar paper test congelado do candidato em `data/models/meta_labeling/best_meta_labeling_candidate.yaml`.
   - Coletar order book com `21_collect_orderbook_snapshots.py` por pelo menos algumas semanas.
   - Rodar `50_orderbook_collection_healthcheck.py` diariamente.
   - Reexecutar ablation limpa A/B/C/D somente em escopo pequeno, usando `data/feature_sets/*.txt`, se quiser medir contribuicao incremental.
   - Nao operar real ate paper test confirmar frequencia, slippage e estabilidade fora da amostra historica.
