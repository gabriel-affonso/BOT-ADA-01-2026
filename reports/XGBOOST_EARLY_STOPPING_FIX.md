# XGBoost Early Stopping Fix

Fase: `diagnostic_meta_labeling_edge_research`.

## Correcao aplicada

`04_train_xgboost_walkforward.py` agora tenta early stopping nesta ordem:

1. `early_stopping_rounds` nos parametros do `XGBClassifier`.
2. callbacks de XGBoost no `fit()`.
3. `xgb.train` com `DMatrix`.
4. fallback conservador sem early stopping, com menor capacidade.

## Smoke test

- xgboost_version: `3.2.0`
- early_stopping_method: `constructor_param`
- early_stopping_active: `1`
- best_iteration: `11`
- effective_n_estimators: `12`
- configured n_estimators in smoke test: `80`
- output: `data/models/diagnostic_meta_labeling_edge_research/early_stopping_smoke/`

## Parametros finais relevantes

- `max_depth=4`
- `min_child_weight=20.0`
- `subsample=0.80`
- `colsample_bytree=0.75`
- `reg_lambda=5.0`
- `reg_alpha=0.5`
- `tree_method=hist`

## Status

Early stopping esta ativo no ambiente atual via parametro do construtor/wrapper sklearn. Os fold reports agora registram versao do XGBoost, metodo usado, `best_iteration`, `effective_n_estimators` e observacao de fallback quando aplicavel.
