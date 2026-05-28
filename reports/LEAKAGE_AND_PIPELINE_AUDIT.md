# Leakage and Pipeline Audit

Fase: `diagnostic_meta_labeling_edge_research`.

## Findings

| Severidade | Area | Problema | Evidencia | Correcao/Pendencia |
| --- | --- | --- | --- | --- |
| OK | model columns | No target, label_valid, future_return, MFE, MAE or realized_rr columns found in *_model_columns.txt | `[]` | No correction needed |
| OK | XRPUSDC 15m | Temporal grid/candle completeness sample | `{'duplicates': 0, 'monotonic': True, 'bad_source_1m_count': 0, 'invalid_tail_sample': {'label_valid_tp030_sl020_h10': 10, 'label_valid_tp040_sl020_h15': 15, 'label_valid_tp050_sl025_h20': 20}}` | No code correction applied; resampler already drops incomplete custom candles by source_1m_count |
| OK | ADAUSDC 31m | Temporal grid/candle completeness sample | `{'duplicates': 0, 'monotonic': True, 'bad_source_1m_count': 0, 'invalid_tail_sample': {'label_valid_tp050_sl030_h5': 5, 'label_valid_tp080_sl040_h8': 8, 'label_valid_tp100_sl050_h10': 10}}` | No code correction applied; resampler already drops incomplete custom candles by source_1m_count |
| OK | SOLUSDC 43m | Temporal grid/candle completeness sample | `{'duplicates': 0, 'monotonic': True, 'bad_source_1m_count': 0, 'invalid_tail_sample': {'label_valid_tp050_sl030_h5': 5, 'label_valid_tp080_sl040_h8': 8, 'label_valid_tp100_sl050_h10': 10}}` | No code correction applied; resampler already drops incomplete custom candles by source_1m_count |
| OK | DOGEUSDC 61m | Temporal grid/candle completeness sample | `{'duplicates': 0, 'monotonic': True, 'bad_source_1m_count': 0, 'invalid_tail_sample': {'label_valid_tp050_sl030_h5': 5, 'label_valid_tp080_sl040_h8': 8, 'label_valid_tp100_sl050_h10': 10}}` | No code correction applied; resampler already drops incomplete custom candles by source_1m_count |
| OK | BTCUSDC 15m | Temporal grid/candle completeness sample | `{'duplicates': 0, 'monotonic': True, 'bad_source_1m_count': 0, 'invalid_tail_sample': {'label_valid_tp030_sl020_h10': 10, 'label_valid_tp040_sl020_h15': 15, 'label_valid_tp050_sl025_h20': 20}}` | No code correction applied; resampler already drops incomplete custom candles by source_1m_count |
| OK | ETHUSDC 31m | Temporal grid/candle completeness sample | `{'duplicates': 0, 'monotonic': True, 'bad_source_1m_count': 0, 'invalid_tail_sample': {'label_valid_tp050_sl030_h5': 5, 'label_valid_tp080_sl040_h8': 8, 'label_valid_tp100_sl050_h10': 10}}` | No code correction applied; resampler already drops incomplete custom candles by source_1m_count |
| OK | rolling windows | Feature script uses rolling/shift/diff on current/past rows; labels start at i+1, so features are causal if decisions occur after candle close | `[]` | No correction applied |
| MEDIUM | BTC/ETH joins | Cross-market context uses same open_time join. This is causal after candle close but assumes all pair candles are finalized at the same timestamp. | `[]` | Pending: enforce close-time availability/latency model before live/paper execution |
| OK | labels | 42_build_intraday_edge_labels.py calculates TP/SL from future high/low slices i+1:i+horizon+1 and writes outcomes outside model column file | `[]` | No correction applied |
| OK | thresholds | 04_train_xgboost_walkforward.py searches thresholds on validation probabilities and applies the selected threshold to test | `[]` | No correction applied |
| OK | costs | Training and aggregation apply roundtrip_fee and slippage to win/loss trade economics; stress 2x/3x is now required in meta-labeling reports | `[]` | No correction applied |
| HIGH | clean ablation | Previous result matrix used consolidated cross-market labeled files and only dynamic column filtering. This made the audit trail weak and easy to contaminate. | `[]` | Corrected: 43 now writes/uses explicit data/feature_sets/*.txt files |
| HIGH | early stopping | Previous XGBoost path could silently train without early stopping on incompatible wrappers and did not record version/method consistently. | `[]` | Corrected: 04 now records xgboost_version, method, best_iteration and has callbacks/xgb.train/conservative fallbacks |

## Problemas Encontrados

- Nao encontrei colunas de target, label_valid, future_return, MFE, MAE ou realized_rr nos arquivos `*_model_columns.txt` nem nos novos feature sets.
- O principal problema metodologico encontrado foi a rastreabilidade fraca da ablacao A/B/C, agora corrigida com arquivos explicitos de colunas.
- O segundo problema relevante foi o early stopping do XGBoost, agora corrigido no script de treino.
- A sincronizacao cross-market continua assumindo decisao apos fechamento simultaneo das velas de todos os pares; isso e aceitavel para pesquisa de candles, mas deve ser modelado com latencia antes de execucao.

## Pendencias

- Rodar novamente os experimentos A/B/C/D com os novos arquivos de feature sets antes de comparar ganhos.
- Antes de paper trading, validar latencia de fechamento de candle e disponibilidade real dos dados cross-market.
- Order book ainda nao deve ser integrado ate haver cobertura historica suficiente.
