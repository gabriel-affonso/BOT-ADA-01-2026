# Clean Feature Set Definition

Arquivos gerados em `data/feature_sets/` e usados por `43_run_cross_market_edge_search.py` quando presentes.

| file | feature_count | context_feature_count | forbidden_count | forbidden_examples |
| --- | --- | --- | --- | --- |
| feature_columns_baseline.txt | 40 | 0 | 0 | [] |
| feature_columns_cross_market.txt | 116 | 46 | 0 | [] |
| feature_columns_cross_market_regime.txt | 116 | 46 | 0 | [] |
| feature_columns_intraday_parlike.txt | 70 | 0 | 0 | [] |

## Definicoes

- `A_baseline_ohlcv`: OHLCV, retornos simples, volatilidade, volume, ATR/spread proxy e calendario; sem PAR-like e sem contexto BTC/ETH/market.
- `B_intraday_parlike`: baseline mais aceleracao, curvatura, slope, powers, jumps e interacoes intraday; sem BTC/ETH/market breadth.
- `C_cross_market`: bloco B mais BTC, ETH, forca relativa, correlacao/beta rolling, breadth e flags de mercado.
- `D_cross_market_regime_filtered`: mesmo arquivo de colunas do C, com filtros de regime aplicados no dataset/avaliacao.

## Correcoes Aplicadas

- `43_run_cross_market_edge_search.py` agora materializa os quatro arquivos de colunas e cruza cada arquivo com as colunas disponiveis do par/timeframe.
- Arquivos de feature set foram auditados contra targets, `label_valid`, `future_return`, MFE, MAE e `realized_rr`.
- A comparacao limpa ainda precisa ser reexecutada; o resultado antigo nao deve ser usado como evidencia final de ganho incremental.
