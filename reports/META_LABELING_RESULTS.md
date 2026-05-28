# Meta-Labeling Results

Modelos treinados apenas nos eventos dos setups interpretaveis. Threshold foi escolhido na validacao de cada fold; teste ficou separado temporalmente.

## Resultado
Candidatos que passaram no filtro mecanico: 13.
Candidato preferido para paper test: `risk_on_continuation` SOLUSDC 61m com `logistic_regression`.
Observacao: a condicao pre-ML bruta nao teve expectancy liquida positiva; portanto isto e candidato de paper test, nao evidencia suficiente para operar real.

## Top resultados

| setup_name | symbol | timeframe | model_type | n_events | trades_selected | precision | net_profit | profit_factor | positive_folds | worst_fold | threshold_mean | threshold_std | slippage_2x_net_profit | promising_candidate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| risk_on_continuation | SOLUSDC | 61m | logistic_regression | 2806 | 226.0 | 0.5412430600620088 | 1.1045833694253346 | 1.8036935263156268 | 3.0 | 0.0282679778732359 | 0.7333333333333334 | 0.0235702260395516 | 1.0593833694253352 | True |
| risk_on_continuation | SOLUSDC | 43m | logistic_regression | 3906 | 680.0 | 0.5623193439959907 | 0.7241507523529287 | 1.1699021221198032 | 3.0 | 0.1770968054925729 | 0.5333333333333333 | 0.1178511301977578 | 0.5881507523529297 | True |
| relative_momentum_btc_stable | ADAUSDC | 61m | extra_trees | 256 | 85.0 | 0.5277777777777778 | 0.4976483603812521 | 1.9492874708437613 | 3.0 | 0.0316457330312579 | 0.45 | 0.0 | 0.4806483603812521 | True |
| relative_momentum_btc_stable | SOLUSDC | 61m | extra_trees | 174 | 74.0 | 0.5604040404040403 | 0.4083339330804766 | 2.0501617253693487 | 3.0 | 0.044895653349813 | 0.4666666666666666 | 0.0235702260395515 | 0.3935339330804767 | True |
| risk_on_continuation | ADAUSDC | 15m | logistic_regression | 11606 | 51.0 | 0.6114035087719297 | 0.3494382226163987 | 2.2477016956211475 | 3.0 | 0.0541999712441116 | 0.7999999999999999 | 0.0707106781186547 | 0.3392382226163987 | True |
| relative_momentum_btc_stable | DOGEUSDC | 61m | extra_trees | 187 | 55.0 | 0.546031746031746 | 0.3037722325741778 | 1.934439201531324 | 2.0 | -0.0001338249663822 | 0.5 | 0.0 | 0.2927722325741779 | True |
| altcoin_catch_up | DOGEUSDC | 15m | extra_trees | 1437 | 256.0 | 0.4452751166422937 | 0.2815627702613825 | 1.194980629318252 | 3.0 | 0.0260065797667018 | 0.5 | 0.0 | 0.2303627702613827 | True |
| relative_momentum_btc_stable | XRPUSDC | 61m | extra_trees | 200 | 76.0 | 0.576222672977237 | 0.2449454715777654 | 1.651310340143499 | 3.0 | 0.0233418762449175 | 0.45 | 0.0 | 0.2297454715777654 | True |
| relative_momentum_btc_stable | XRPUSDC | 31m | logistic_regression | 686 | 91.0 | 0.5343835539913971 | 0.1960918144676368 | 1.5620124265144175 | 2.0 | -0.0178458035964518 | 0.6333333333333333 | 0.1027402333828162 | 0.1778918144676368 | True |
| relative_momentum_btc_stable | DOGEUSDC | 61m | logistic_regression | 187 | 34.0 | 0.6063131313131312 | 0.1693742697414011 | 1.753075084217451 | 2.0 | -0.00016023738496 | 0.5333333333333333 | 0.1178511301977578 | 0.1625742697414011 | True |
| relative_momentum_btc_stable | ADAUSDC | 61m | logistic_regression | 256 | 40.0 | 0.5810185185185185 | 0.14128074176074 | 1.602920718880431 | 2.0 | -0.0027943508539348 | 0.6999999999999998 | 0.0816496580927725 | 0.1332807417607401 | True |
| relative_momentum_btc_stable | XRPUSDC | 61m | logistic_regression | 200 | 30.0 | 0.4696969696969697 | 0.0971342698540538 | 1.540499799026264 | 2.0 | -0.039424703178741 | 0.6666666666666666 | 0.1312334645668634 | 0.0911342698540538 | True |
| relative_momentum_btc_stable | XRPUSDC | 43m | extra_trees | 392 | 59.0 | 0.5297906602254429 | 0.0847340052000246 | 1.3273060480499852 | 2.0 | -0.0049399511881172 | 0.5166666666666667 | 0.0235702260395516 | 0.0729340052000247 | True |
| risk_on_continuation | ADAUSDC | 15m | xgboost | 11606 | 1194.0 | 0.5224606114698994 | 1.1018761493274238 | 1.132471595162041 | 2.0 | -1.078724512703228 | 0.45 | 0.0 | 0.8630761493274257 | False |
| risk_on_continuation | DOGEUSDC | 43m | logistic_regression | 3972 | 374.0 | 0.5937331518402861 | 1.0042689486855405 | 1.3538462472368284 | 2.0 | -0.0966780308526243 | 0.7666666666666666 | 0.1027402333828162 | 0.929468948685541 | False |
| relative_momentum_btc_stable | DOGEUSDC | 31m | xgboost | 589 | 202.0 | 0.5134207240948815 | 0.5035880985297787 | 1.4632380265271363 | 2.0 | -0.1217490057169459 | 0.4666666666666666 | 0.0235702260395515 | 0.4631880985297787 | False |
| altcoin_catch_up | DOGEUSDC | 15m | logistic_regression | 1437 | 239.0 | 0.4976545861790409 | 0.4747421452719601 | 1.383557533771238 | 2.0 | -0.0901154976816382 | 0.65 | 0.1080123449734643 | 0.4269421452719603 | False |
| risk_on_continuation | XRPUSDC | 61m | extra_trees | 2131 | 306.0 | 0.4605626749153041 | 0.3907180275060934 | 1.180282058648469 | 2.0 | -0.3485221751202828 | 0.5333333333333333 | 0.0235702260395516 | 0.3295180275060937 | False |
| altcoin_catch_up | XRPUSDC | 31m | xgboost | 1280 | 138.0 | 0.3204301075268817 | 0.3217910080423229 | 1.5201409257028098 | 1.0 | -0.0361443060573073 | 0.45 | 0.0 | 0.2941910080423229 | False |
| relative_momentum_btc_stable | SOLUSDC | 61m | logistic_regression | 174 | 24.0 | 0.8055555555555555 | 0.3060522772430442 | 5.944260015737804 | 3.0 | 0.0404099392399191 | 0.8333333333333331 | 0.0235702260395515 | 0.3012522772430442 | False |
| risk_on_continuation | SOLUSDC | 31m | xgboost | 5500 | 1584.0 | 0.4964814814814815 | 0.2715468887357737 | 1.0304474249405182 | 2.0 | -0.2710339763527737 | 0.4666666666666666 | 0.0235702260395515 | -0.0452531112642248 | False |
| relative_momentum_btc_stable | DOGEUSDC | 31m | logistic_regression | 589 | 79.0 | 0.4706349206349207 | 0.268557860402175 | 1.6052194517006593 | 2.0 | -0.0779058840877376 | 0.7333333333333333 | 0.0623609564462323 | 0.252757860402175 | False |
| relative_momentum_btc_stable | SOLUSDC | 31m | extra_trees | 625 | 155.0 | 0.4710910005027652 | 0.219698667942488 | 1.2836997631038218 | 2.0 | -0.0711011797562707 | 0.4833333333333333 | 0.0235702260395515 | 0.1886986679424881 | False |
| risk_on_continuation | DOGEUSDC | 61m | xgboost | 2834 | 863.0 | 0.5951059894721866 | 0.2160720405910732 | 1.025373869223164 | 2.0 | -1.5377671763336296 | 0.4666666666666666 | 0.0235702260395515 | 0.0434720405910735 | False |
| altcoin_catch_up | SOLUSDC | 43m | logistic_regression | 638 | 121.0 | 0.5100008475294516 | 0.1959489077989244 | 1.2209065701059063 | 1.0 | -0.118343226710963 | 0.6166666666666666 | 0.2013840995599094 | 0.1717489077989245 | False |

## Diagnostico

- `future_return`, MFE, MAE e realized_rr foram usados apenas como outcomes, nao como features.
- A maior fragilidade e que a analise pre-ML nao encontrou nenhuma condicao com expectancy liquida positiva; a melhora aparece somente apos meta-filtro.
- O candidato deve ser congelado e avaliado em paper trading; qualquer ajuste de threshold/modelo apos observar o paper test invalida a leitura.
