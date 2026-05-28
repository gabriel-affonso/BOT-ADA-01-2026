# Near-Miss Edge Analysis

Fonte: `reports/cross_market_intraday_edge_research/cross_market_edge_search_results.csv` e `data/models/cross_market_intraday_edge_research/*/walkforward_summary.csv`.

## Concentracao por ativo

| ativo | count |
| --- | --- |
| XRPUSDC | 24 |
| ADAUSDC | 17 |
| DOGEUSDC | 4 |
| SOLUSDC | 3 |
| ETHUSDC | 2 |

## Concentracao por timeframe

| timeframe | count |
| --- | --- |
| 31m | 15 |
| 15m | 11 |
| 5m | 10 |
| 61m | 7 |
| 30m | 2 |
| 43m | 2 |
| 67m | 1 |
| 60m | 1 |
| 53m | 1 |

## Concentracao por target

| target | count |
| --- | --- |
| tp080_sl040_h8 | 29 |
| tp050_sl025_h20 | 21 |

## Concentracao por motivo de rejeicao

| motivo de rejeicao | count |
| --- | --- |
| instabilidade temporal | 50 |

## Top 50 near-misses

| name | block | symbol | timeframe | target | total_trades | positive_folds | folds | net_profit | profit_factor | worst_fold | threshold_std | rejection_reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E_timeframe_regions_xrpusdc_67m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 67m | tp080_sl040_h8 | 297 | 2 | 8 | -0.41639999999999966 | 0.8187019482349154 | -0.2852 | 0.06343057228182634 | instabilidade temporal |
| D_regime_filters_xrpusdc_31m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | D_regime_filtered | XRPUSDC | 31m | tp080_sl040_h8 | 657 | 2 | 8 | -1.0163999999999995 | 0.9416292735042737 | -0.5315999999999999 | 0.07880950133074055 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_61m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 61m | tp080_sl040_h8 | 1018 | 2 | 8 | -1.7415999999999996 | 0.7625155473667692 | -0.6416 | 0.09333240326917544 | instabilidade temporal |
| B_parlike_xrpusdc_61m_intraday_tp080_sl040_h8_nofilter | B_intraday_parlike | XRPUSDC | 61m | tp080_sl040_h8 | 1018 | 2 | 8 | -1.7415999999999996 | 0.7625155473667692 | -0.6416 | 0.09333240326917544 | instabilidade temporal |
| A_baseline_xrpusdc_61m_intraday_tp080_sl040_h8_nofilter | A_baseline | XRPUSDC | 61m | tp080_sl040_h8 | 1018 | 2 | 8 | -1.7415999999999996 | 0.7625155473667692 | -0.6416 | 0.09333240326917544 | instabilidade temporal |
| C_cross_market_xrpusdc_61m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | XRPUSDC | 61m | tp080_sl040_h8 | 1018 | 2 | 8 | -1.7415999999999996 | 0.7625155473667692 | -0.6416 | 0.09333240326917544 | instabilidade temporal |
| A_baseline_adausdc_15m_intraday_tp050_sl025_h20_nofilter | A_baseline | ADAUSDC | 15m | tp050_sl025_h20 | 3910 | 1 | 8 | -5.039500000000002 | 0.6999812804227311 | -2.434400000000001 | 0.070433922934904 | instabilidade temporal |
| B_parlike_adausdc_15m_intraday_tp050_sl025_h20_nofilter | B_intraday_parlike | ADAUSDC | 15m | tp050_sl025_h20 | 3910 | 1 | 8 | -5.039500000000002 | 0.6999812804227311 | -2.434400000000001 | 0.070433922934904 | instabilidade temporal |
| E_timeframe_regions_adausdc_15m_cross_market_tp050_sl025_h20_nofilter | E_timeframe_regions | ADAUSDC | 15m | tp050_sl025_h20 | 3910 | 1 | 8 | -5.039500000000002 | 0.6999812804227311 | -2.434400000000001 | 0.070433922934904 | instabilidade temporal |
| C_cross_market_adausdc_15m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | ADAUSDC | 15m | tp050_sl025_h20 | 3910 | 1 | 8 | -5.039500000000002 | 0.6999812804227311 | -2.434400000000001 | 0.070433922934904 | instabilidade temporal |
| E_timeframe_regions_adausdc_30m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | ADAUSDC | 30m | tp080_sl040_h8 | 2364 | 1 | 8 | -3.268799999999999 | 0.7052670649341395 | -0.8407999999999998 | 0.06817945071647318 | instabilidade temporal |
| C_cross_market_solusdc_31m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | SOLUSDC | 31m | tp080_sl040_h8 | 2610 | 1 | 8 | -3.647999999999999 | 0.6892432218160319 | -1.2071999999999996 | 0.0747391296443837 | instabilidade temporal |
| C_cross_market_solusdc_61m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | SOLUSDC | 61m | tp080_sl040_h8 | 549 | 1 | 8 | -0.7307999999999995 | 0.7141459601888446 | -0.286 | 0.03479852726768759 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_60m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 60m | tp080_sl040_h8 | 652 | 2 | 8 | -1.0263999999999993 | 0.7004203719062211 | -0.4187999999999999 | 0.07261843774138903 | instabilidade temporal |
| A_baseline_adausdc_5m_intraday_tp050_sl025_h20_nofilter | A_baseline | ADAUSDC | 5m | tp050_sl025_h20 | 5901 | 1 | 8 | -6.961200000000002 | 0.6338000126852542 | -5.808200000000001 | 0.05590169943749472 | instabilidade temporal |
| B_parlike_adausdc_5m_intraday_tp050_sl025_h20_nofilter | B_intraday_parlike | ADAUSDC | 5m | tp050_sl025_h20 | 5901 | 1 | 8 | -6.961200000000002 | 0.6338000126852542 | -5.808200000000001 | 0.05590169943749472 | instabilidade temporal |
| C_cross_market_adausdc_5m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | ADAUSDC | 5m | tp050_sl025_h20 | 5901 | 1 | 8 | -6.961200000000002 | 0.6338000126852542 | -5.808200000000001 | 0.05590169943749472 | instabilidade temporal |
| D_regime_filters_xrpusdc_15m_cross_market_tp050_sl025_h20_reversal_risk_flageq0 | D_regime_filtered | XRPUSDC | 15m | tp050_sl025_h20 | 4290 | 1 | 8 | -5.913000000000001 | 0.6095178321035828 | -1.6952000000000005 | 0.05555121510822239 | instabilidade temporal |
| C_cross_market_dogeusdc_15m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | DOGEUSDC | 15m | tp050_sl025_h20 | 6191 | 1 | 8 | -7.509200000000002 | 0.5976664432635574 | -2.5587000000000004 | 0.05829611908180507 | instabilidade temporal |
| D_regime_filters_xrpusdc_31m_cross_market_tp080_sl040_h8_reversal_risk_flageq0 | D_regime_filtered | XRPUSDC | 31m | tp080_sl040_h8 | 1111 | 1 | 8 | -1.901199999999999 | 0.7061718943985511 | -1.4571999999999994 | 0.07806247497997995 | instabilidade temporal |
| C_cross_market_dogeusdc_61m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | DOGEUSDC | 61m | tp080_sl040_h8 | 1494 | 1 | 8 | -1.996799999999999 | 0.6636657386193092 | -0.4711999999999998 | 0.0747391296443837 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_31m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 31m | tp080_sl040_h8 | 344 | 0 | 8 | -0.40879999999999916 | 0.6502596882284383 | -0.1255999999999999 | 0.025000000000000022 | instabilidade temporal |
| A_baseline_xrpusdc_31m_intraday_tp080_sl040_h8_nofilter | A_baseline | XRPUSDC | 31m | tp080_sl040_h8 | 344 | 0 | 8 | -0.40879999999999916 | 0.6502596882284383 | -0.1255999999999999 | 0.025000000000000022 | instabilidade temporal |
| B_parlike_xrpusdc_31m_intraday_tp080_sl040_h8_nofilter | B_intraday_parlike | XRPUSDC | 31m | tp080_sl040_h8 | 344 | 0 | 8 | -0.40879999999999916 | 0.6502596882284383 | -0.1255999999999999 | 0.025000000000000022 | instabilidade temporal |
| C_cross_market_xrpusdc_31m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | XRPUSDC | 31m | tp080_sl040_h8 | 344 | 0 | 8 | -0.40879999999999916 | 0.6502596882284383 | -0.1255999999999999 | 0.025000000000000022 | instabilidade temporal |
| A_baseline_ethusdc_5m_intraday_tp050_sl025_h20_nofilter | A_baseline | ETHUSDC | 5m | tp050_sl025_h20 | 12385 | 1 | 8 | -16.334500000000006 | 0.5462361239881721 | -5.826100000000002 | 0.061237243569579415 | instabilidade temporal |
| B_parlike_ethusdc_5m_intraday_tp050_sl025_h20_nofilter | B_intraday_parlike | ETHUSDC | 5m | tp050_sl025_h20 | 12385 | 1 | 8 | -16.334500000000006 | 0.5462361239881721 | -5.826100000000002 | 0.061237243569579415 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_53m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 53m | tp080_sl040_h8 | 602 | 1 | 8 | -0.9583999999999995 | 0.6931590050990715 | -0.4851999999999999 | 0.07261843774138903 | instabilidade temporal |
| D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | D_regime_filtered | XRPUSDC | 61m | tp080_sl040_h8 | 347 | 0 | 8 | -0.44839999999999935 | 0.620982723206281 | -0.1255999999999999 | 0.054486236794258396 | instabilidade temporal |
| B_parlike_adausdc_31m_intraday_tp080_sl040_h8_nofilter | B_intraday_parlike | ADAUSDC | 31m | tp080_sl040_h8 | 2588 | 0 | 8 | -3.7615999999999983 | 0.6250033038601643 | -1.2671999999999994 | 0.07071067811865471 | instabilidade temporal |
| A_baseline_adausdc_31m_intraday_tp080_sl040_h8_nofilter | A_baseline | ADAUSDC | 31m | tp080_sl040_h8 | 2588 | 0 | 8 | -3.7615999999999983 | 0.6250033038601643 | -1.2671999999999994 | 0.07071067811865471 | instabilidade temporal |
| E_timeframe_regions_adausdc_31m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | ADAUSDC | 31m | tp080_sl040_h8 | 2588 | 0 | 8 | -3.7615999999999983 | 0.6250033038601643 | -1.2671999999999994 | 0.07071067811865471 | instabilidade temporal |
| C_cross_market_adausdc_31m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | ADAUSDC | 31m | tp080_sl040_h8 | 2588 | 0 | 8 | -3.7615999999999983 | 0.6250033038601643 | -1.2671999999999994 | 0.07071067811865471 | instabilidade temporal |
| C_cross_market_dogeusdc_31m_cross_market_tp080_sl040_h8_nofilter | C_cross_market | DOGEUSDC | 31m | tp080_sl040_h8 | 2689 | 0 | 8 | -3.7107999999999985 | 0.6180028566245331 | -1.0151999999999997 | 0.06584783595532959 | instabilidade temporal |
| E_timeframe_regions_adausdc_43m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | ADAUSDC | 43m | tp080_sl040_h8 | 973 | 1 | 8 | -1.663599999999999 | 0.6176409533728544 | -1.0483999999999998 | 0.05994789404140896 | instabilidade temporal |
| C_cross_market_dogeusdc_5m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | DOGEUSDC | 5m | tp050_sl025_h20 | 5401 | 0 | 8 | -6.5737000000000005 | 0.5640842008314484 | -2.5143000000000004 | 0.061237243569579415 | instabilidade temporal |
| D_regime_filters_adausdc_31m_cross_market_tp080_sl040_h8_reversal_risk_flageq0 | D_regime_filtered | ADAUSDC | 31m | tp080_sl040_h8 | 2803 | 0 | 8 | -4.507599999999998 | 0.56889359300533 | -1.5811999999999995 | 0.08637671850678279 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_30m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 30m | tp080_sl040_h8 | 1112 | 0 | 8 | -1.4623999999999988 | 0.6831783557784705 | -0.8839999999999997 | 0.04284784125250649 | instabilidade temporal |
| D_regime_filters_adausdc_31m_cross_market_tp080_sl040_h8_market_risk_on_flageq1 | D_regime_filtered | ADAUSDC | 31m | tp080_sl040_h8 | 735 | 1 | 8 | -1.2539999999999991 | 0.6043679812819145 | -0.4339999999999999 | 0.08569568250501301 | instabilidade temporal |
| D_regime_filters_adausdc_31m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | D_regime_filtered | ADAUSDC | 31m | tp080_sl040_h8 | 1171 | 0 | 8 | -1.625199999999999 | 0.6580060097638599 | -0.4423999999999999 | 0.06343057228182634 | instabilidade temporal |
| D_regime_filters_adausdc_15m_cross_market_tp050_sl025_h20_reversal_risk_flageq0 | D_regime_filtered | ADAUSDC | 15m | tp050_sl025_h20 | 4004 | 0 | 8 | -5.1998000000000015 | 0.5368519234250164 | -2.5222000000000007 | 0.06614378277661473 | instabilidade temporal |
| C_cross_market_xrpusdc_5m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | XRPUSDC | 5m | tp050_sl025_h20 | 9413 | 0 | 8 | -11.495600000000003 | 0.5362019034457853 | -7.324300000000001 | 0.04999999999999996 | instabilidade temporal |
| B_parlike_xrpusdc_5m_intraday_tp050_sl025_h20_nofilter | B_intraday_parlike | XRPUSDC | 5m | tp050_sl025_h20 | 9413 | 0 | 8 | -11.495600000000003 | 0.5362019034457853 | -7.324300000000001 | 0.04999999999999996 | instabilidade temporal |
| A_baseline_xrpusdc_5m_intraday_tp050_sl025_h20_nofilter | A_baseline | XRPUSDC | 5m | tp050_sl025_h20 | 9413 | 0 | 8 | -11.495600000000003 | 0.5362019034457853 | -7.324300000000001 | 0.04999999999999996 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_43m_cross_market_tp080_sl040_h8_nofilter | E_timeframe_regions | XRPUSDC | 43m | tp080_sl040_h8 | 1677 | 0 | 8 | -2.624399999999999 | 0.5935468249401256 | -1.0431999999999997 | 0.08569568250501303 | instabilidade temporal |
| A_baseline_xrpusdc_15m_intraday_tp050_sl025_h20_nofilter | A_baseline | XRPUSDC | 15m | tp050_sl025_h20 | 4553 | 0 | 8 | -6.4361000000000015 | 0.49989623728491955 | -2.619700000000001 | 0.0747391296443837 | instabilidade temporal |
| B_parlike_xrpusdc_15m_intraday_tp050_sl025_h20_nofilter | B_intraday_parlike | XRPUSDC | 15m | tp050_sl025_h20 | 4553 | 0 | 8 | -6.4361000000000015 | 0.49989623728491955 | -2.619700000000001 | 0.0747391296443837 | instabilidade temporal |
| E_timeframe_regions_xrpusdc_15m_cross_market_tp050_sl025_h20_nofilter | E_timeframe_regions | XRPUSDC | 15m | tp050_sl025_h20 | 4553 | 0 | 8 | -6.4361000000000015 | 0.49989623728491955 | -2.619700000000001 | 0.0747391296443837 | instabilidade temporal |
| C_cross_market_xrpusdc_15m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | XRPUSDC | 15m | tp050_sl025_h20 | 4553 | 0 | 8 | -6.4361000000000015 | 0.49989623728491955 | -2.619700000000001 | 0.0747391296443837 | instabilidade temporal |
| C_cross_market_solusdc_5m_cross_market_tp050_sl025_h20_nofilter | C_cross_market | SOLUSDC | 5m | tp050_sl025_h20 | 24407 | 0 | 8 | -30.005900000000004 | 0.49600773265575293 | -8.775000000000002 | 0.06959705453537525 | instabilidade temporal |

## Respostas objetivas

1. Ativos: concentracao principal em `XRPUSDC`. 
2. Timeframes: concentracao principal em `31m`. 
3. Targets: concentracao principal em `tp080_sl040_h8`. 
4. Regioes estaveis ou pontos isolados: maioria classificada por `instabilidade temporal`; timeframes `E_timeframe_regions` devem ser tratados como pontos isolados ate vizinhos confirmarem.
5. Principal causa de morte: `instabilidade temporal`.
6. Merecem meta-labeling: apenas near-misses com racional de regime/forca relativa, nao por lucro isolado.
7. Forward test: nenhum near-miss antigo deve ir direto para paper trading sem a fase meta-labeling.
8. Rejeicao: todos permanecem rejeitados como candidatos finais nesta etapa.
