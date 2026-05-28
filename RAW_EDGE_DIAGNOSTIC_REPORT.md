# Raw Edge Diagnostic Report

## Resumo executivo

Esta etapa congela a expansao horizontal e audita edge bruto, monotonicidade de score e tolerancia a custos.

Classificacao: **c) existe sinal bruto ou monotonicidade suficiente para uma etapa minimalista**.

Construir uma unica hipotese congelada sobre o melhor bolsao, com splits temporais e custos realistas.

## Metodologia

- Nao foram otimizados thresholds, exits ou combinacoes de estrategia.
- Retornos futuros sao close-to-close e servem como diagnostico bruto, nao como simulacao executavel.
- Custos de referencia: low-cost 4 bps round-trip e default 24 bps round-trip.
- Score buckets usam `y_prob` ja gerado por modelos anteriores e verificam se score alto ordena retorno futuro.
- Auditoria de candidatos compara etapas recentes e classifica se morreram por ausencia de gross edge ou por custos.

## Top edge bruto por condicao simples

| symbol  | timeframe | condition            | requested_horizon_minutes | actual_horizon_minutes | events | gross_mean  | baseline_all_gross_mean | excess_vs_all_mean | low_cost_mean | profit_factor | win_rate | max_round_trip_cost_bps |
| ------- | --------- | -------------------- | ------------------------- | ---------------------- | ------ | ----------- | ----------------------- | ------------------ | ------------- | ------------- | -------- | ----------------------- |
| XRPUSDC | 5m        | atr_pct_high         | 240                       | 240                    | 76045  | 0.00142009  | 0.000293405             | 0.00112668         | 0.00102009    | 1.17986       | 0.519285 | 14.2009                 |
| XRPUSDC | 30m       | atr_pct_high         | 240                       | 240                    | 12671  | 0.00141873  | 0.000295106             | 0.00112362         | 0.00101873    | 1.18077       | 0.517007 | 14.1873                 |
| XRPUSDC | 60m       | volume_z20_high      | 240                       | 240                    | 3370   | 0.00141084  | 0.000292591             | 0.00111825         | 0.00101084    | 1.24909       | 0.516024 | 14.1084                 |
| XRPUSDC | 15m       | atr_pct_high         | 240                       | 240                    | 25346  | 0.00133254  | 0.000293699             | 0.00103884         | 0.000932544   | 1.16872       | 0.517281 | 13.3254                 |
| SOLUSDC | 30m       | atr_pct_high         | 240                       | 240                    | 11014  | 0.00109469  | 0.000158099             | 0.000936588        | 0.000694688   | 1.13641       | 0.521518 | 10.9469                 |
| XRPUSDC | 60m       | atr_pct_high         | 240                       | 240                    | 6334   | 0.00108096  | 0.000292591             | 0.000788372        | 0.000680963   | 1.13657       | 0.51263  | 10.8096                 |
| SOLUSDC | 60m       | atr_pct_high         | 240                       | 240                    | 5505   | 0.000992357 | 0.000165906             | 0.00082645         | 0.000592357   | 1.12452       | 0.524614 | 9.92357                 |
| SOLUSDC | 15m       | atr_pct_high         | 240                       | 240                    | 22032  | 0.0008957   | 0.000160198             | 0.000735501        | 0.0004957     | 1.10956       | 0.520243 | 8.957                   |
| SOLUSDC | 60m       | session_asia_00_07   | 240                       | 240                    | 6120   | 0.000842926 | 0.000165906             | 0.00067702         | 0.000442926   | 1.16128       | 0.509804 | 8.42926                 |
| SOLUSDC | 30m       | session_asia_00_07   | 240                       | 240                    | 12240  | 0.000834107 | 0.000158099             | 0.000676007        | 0.000434107   | 1.15891       | 0.51299  | 8.34107                 |
| SOLUSDC | 5m        | session_asia_00_07   | 240                       | 240                    | 73440  | 0.000818595 | 0.000160226             | 0.000658368        | 0.000418595   | 1.15537       | 0.513385 | 8.18595                 |
| SOLUSDC | 15m       | session_asia_00_07   | 240                       | 240                    | 24480  | 0.000816399 | 0.000160198             | 0.000656201        | 0.000416399   | 1.15549       | 0.512582 | 8.16399                 |
| BTCUSDC | 15m       | atr_pct_high         | 240                       | 240                    | 33727  | 0.000768131 | 0.000230039             | 0.000538092        | 0.000368131   | 1.18575       | 0.535891 | 7.68131                 |
| BNBUSDC | 15m       | atr_pct_high         | 240                       | 240                    | 22819  | 0.000742502 | 0.000330905             | 0.000411597        | 0.000342502   | 1.13356       | 0.536351 | 7.42502                 |
| XRPUSDC | 5m        | market_risk_off      | 240                       | 240                    | 71267  | 0.000737352 | 0.000293405             | 0.000443946        | 0.000337352   | 1.12286       | 0.513155 | 7.37352                 |
| BNBUSDC | 5m        | atr_pct_high         | 240                       | 240                    | 68464  | 0.000726805 | 0.000331066             | 0.000395739        | 0.000326805   | 1.13208       | 0.536589 | 7.26805                 |
| XRPUSDC | 60m       | momentum_20_positive | 240                       | 240                    | 10269  | 0.000726133 | 0.000292591             | 0.000433542        | 0.000326133   | 1.14186       | 0.47843  | 7.26133                 |
| XRPUSDC | 15m       | volume_z20_high      | 240                       | 240                    | 13254  | 0.000725997 | 0.000293699             | 0.000432298        | 0.000325997   | 1.13259       | 0.501886 | 7.25997                 |
| BTCUSDC | 30m       | atr_pct_high         | 240                       | 240                    | 16861  | 0.000725646 | 0.000230181             | 0.000495465        | 0.000325646   | 1.17898       | 0.535259 | 7.25646                 |
| XRPUSDC | 60m       | btc_20_positive      | 240                       | 240                    | 10962  | 0.000711704 | 0.000292591             | 0.000419112        | 0.000311704   | 1.14824       | 0.489418 | 7.11704                 |
| XRPUSDC | 30m       | volume_z20_high      | 240                       | 240                    | 6830   | 0.000703336 | 0.000295106             | 0.000408229        | 0.000303336   | 1.12304       | 0.505124 | 7.03336                 |
| ETHUSDC | 30m       | atr_pct_high         | 240                       | 240                    | 13043  | 0.000692936 | 0.000104118             | 0.000588818        | 0.000292936   | 1.11705       | 0.535613 | 6.92936                 |
| BTCUSDC | 5m        | atr_pct_high         | 240                       | 240                    | 101186 | 0.00068925  | 0.000229868             | 0.000459382        | 0.00028925    | 1.16099       | 0.531971 | 6.8925                  |
| SOLUSDC | 5m        | atr_pct_high         | 240                       | 240                    | 66102  | 0.000682839 | 0.000160226             | 0.000522613        | 0.000282839   | 1.08226       | 0.516565 | 6.82839                 |
| ADAUSDC | 60m       | atr_pct_high         | 240                       | 240                    | 6287   | 0.000672714 | 1.73168e-05             | 0.000655397        | 0.000272714   | 1.07829       | 0.510895 | 6.72714                 |
| BNBUSDC | 30m       | atr_pct_high         | 240                       | 240                    | 11408  | 0.000670617 | 0.000331721             | 0.000338897        | 0.000270617   | 1.11925       | 0.535063 | 6.70617                 |
| BNBUSDC | 60m       | session_asia_00_07   | 240                       | 240                    | 6344   | 0.000660997 | 0.000330822             | 0.000330176        | 0.000260997   | 1.18856       | 0.525536 | 6.60997                 |
| BNBUSDC | 15m       | session_asia_00_07   | 240                       | 240                    | 25376  | 0.000657193 | 0.000330905             | 0.000326288        | 0.000257193   | 1.18688       | 0.526915 | 6.57193                 |
| BNBUSDC | 5m        | session_asia_00_07   | 240                       | 240                    | 76128  | 0.000653809 | 0.000331066             | 0.000322744        | 0.000253809   | 1.18567       | 0.527861 | 6.53809                 |
| BNBUSDC | 30m       | session_asia_00_07   | 240                       | 240                    | 12688  | 0.000652529 | 0.000331721             | 0.000320808        | 0.000252529   | 1.1853        | 0.52459  | 6.52529                 |

## Top edge bruto por bucket de feature

| symbol  | timeframe | feature                  | bucket | requested_horizon_minutes | actual_horizon_minutes | events | gross_mean | baseline_all_gross_mean | excess_vs_all_mean | low_cost_mean | feature_mean | profit_factor | max_round_trip_cost_bps |
| ------- | --------- | ------------------------ | ------ | ------------------------- | ---------------------- | ------ | ---------- | ----------------------- | ------------------ | ------------- | ------------ | ------------- | ----------------------- |
| XRPUSDC | 5m        | atr_pct                  | q5     | 240                       | 240                    | 50697  | 0.00210042 | 0.000293405             | 0.00180701         | 0.00170042    | 0.00659663   | 1.24121       | 21.0042                 |
| XRPUSDC | 5m        | rolling_vol_20           | q5     | 240                       | 240                    | 50695  | 0.00207618 | 0.000293405             | 0.00178277         | 0.00167618    | 0.00446967   | 1.24497       | 20.7618                 |
| SOLUSDC | 15m       | rolling_vol_20           | q5     | 240                       | 240                    | 14681  | 0.00188406 | 0.000160198             | 0.00172386         | 0.00148406    | 0.00762499   | 1.2236        | 18.8406                 |
| XRPUSDC | 15m       | atr_pct                  | q5     | 240                       | 240                    | 16897  | 0.00186814 | 0.000293699             | 0.00157444         | 0.00146814    | 0.0116747    | 1.21247       | 18.6814                 |
| SOLUSDC | 30m       | atr_pct                  | q5     | 240                       | 240                    | 7340   | 0.0018177  | 0.000158099             | 0.0016596          | 0.0014177     | 0.0163972    | 1.21608       | 18.177                  |
| XRPUSDC | 30m       | atr_pct                  | q5     | 240                       | 240                    | 8447   | 0.0018017  | 0.000295106             | 0.00150659         | 0.0014017     | 0.0164256    | 1.20557       | 18.017                  |
| XRPUSDC | 60m       | rolling_vol_20           | q5     | 240                       | 240                    | 4221   | 0.00169295 | 0.000292591             | 0.00140036         | 0.00129295    | 0.0147313    | 1.20154       | 16.9295                 |
| XRPUSDC | 60m       | cumulative_return_20     | q5     | 240                       | 240                    | 4221   | 0.00169015 | 0.000292591             | 0.00139756         | 0.00129015    | 0.0535414    | 1.26645       | 16.9015                 |
| SOLUSDC | 30m       | rolling_vol_20           | q5     | 240                       | 240                    | 7339   | 0.0015753  | 0.000158099             | 0.0014172          | 0.0011753     | 0.0105393    | 1.18654       | 15.753                  |
| XRPUSDC | 30m       | rolling_vol_20           | q5     | 240                       | 240                    | 8446   | 0.00153855 | 0.000295106             | 0.00124345         | 0.00113855    | 0.0108097    | 1.18118       | 15.3855                 |
| SOLUSDC | 60m       | atr_pct                  | q5     | 240                       | 240                    | 3669   | 0.00150902 | 0.000165906             | 0.00134311         | 0.00110902    | 0.022877     | 1.17628       | 15.0902                 |
| SOLUSDC | 15m       | atr_pct                  | q5     | 240                       | 240                    | 14682  | 0.00149159 | 0.000160198             | 0.00133139         | 0.00109159    | 0.0116992    | 1.17263       | 14.9159                 |
| XRPUSDC | 60m       | atr_pct                  | q5     | 240                       | 240                    | 4222   | 0.00146976 | 0.000292591             | 0.00117717         | 0.00106976    | 0.0231088    | 1.16602       | 14.6976                 |
| SOLUSDC | 5m        | rolling_vol_20           | q5     | 240                       | 240                    | 44058  | 0.00140571 | 0.000160226             | 0.00124549         | 0.00100571    | 0.00450652   | 1.16236       | 14.0571                 |
| BNBUSDC | 5m        | rolling_vol_20           | q5     | 240                       | 240                    | 45636  | 0.00136612 | 0.000331066             | 0.00103505         | 0.000966117   | 0.00297446   | 1.23625       | 13.6612                 |
| XRPUSDC | 60m       | btc_cumulative_return_20 | q5     | 240                       | 240                    | 4225   | 0.00133195 | 0.000292591             | 0.00103936         | 0.000931947   | 0.031851     | 1.26872       | 13.3195                 |
| BTCUSDC | 30m       | rolling_beta_to_btc_50   | q2     | 240                       | 240                    | 11414  | 0.00132334 | 0.000230181             | 0.00109316         | 0.000923337   | 1            | 1.36438       | 13.2334                 |
| XRPUSDC | 60m       | volume_zscore_20         | q5     | 240                       | 240                    | 4218   | 0.00130172 | 0.000292591             | 0.00100913         | 0.000901719   | 1.83852      | 1.22925       | 13.0172                 |
| XRPUSDC | 15m       | rolling_vol_20           | q5     | 240                       | 240                    | 16896  | 0.00128518 | 0.000293699             | 0.000991483        | 0.000885182   | 0.00766206   | 1.14483       | 12.8518                 |
| SOLUSDC | 5m        | atr_pct                  | q5     | 240                       | 240                    | 44061  | 0.00124635 | 0.000160226             | 0.00108612         | 0.000846346   | 0.00659423   | 1.14111       | 12.4635                 |
| XRPUSDC | 30m       | cumulative_return_20     | q5     | 240                       | 240                    | 8446   | 0.00117078 | 0.000295106             | 0.000875672        | 0.000770778   | 0.0361265    | 1.18327       | 11.7078                 |
| ADAUSDC | 5m        | atr_pct                  | q5     | 240                       | 240                    | 50321  | 0.00116026 | 2.48453e-05             | 0.00113542         | 0.000760263   | 0.00677491   | 1.11863       | 11.6026                 |
| ADAUSDC | 5m        | rolling_vol_20           | q5     | 240                       | 240                    | 50319  | 0.00112626 | 2.48453e-05             | 0.00110142         | 0.000726264   | 0.0048161    | 1.11662       | 11.2626                 |
| ETHUSDC | 30m       | atr_pct                  | q5     | 240                       | 240                    | 8695   | 0.00111931 | 0.000104118             | 0.00101519         | 0.000719307   | 0.0121609    | 1.18308       | 11.1931                 |
| SOLUSDC | 5m        | rolling_corr_with_btc_20 | q5     | 240                       | 240                    | 44067  | 0.0011156  | 0.000160226             | 0.000955369        | 0.000715595   | 0.889818     | 1.17116       | 11.156                  |
| ADAUSDC | 30m       | cumulative_return_20     | q1     | 240                       | 240                    | 8384   | 0.00109489 | 2.35811e-05             | 0.00107131         | 0.000694893   | -0.0384765   | 1.15263       | 10.9489                 |
| BNBUSDC | 15m       | rolling_vol_20           | q5     | 240                       | 240                    | 15206  | 0.00108388 | 0.000330905             | 0.000752979        | 0.000683884   | 0.00510382   | 1.18188       | 10.8388                 |
| ETHUSDC | 30m       | rolling_vol_20           | q5     | 240                       | 240                    | 8694   | 0.00107742 | 0.000104118             | 0.000973298        | 0.000677416   | 0.00796561   | 1.17705       | 10.7742                 |
| SOLUSDC | 5m        | cumulative_return_20     | q1     | 240                       | 240                    | 44088  | 0.00106498 | 0.000160226             | 0.000904753        | 0.000664979   | -0.0154899   | 1.14991       | 10.6498                 |
| XRPUSDC | 15m       | cumulative_return_20     | q1     | 240                       | 240                    | 16896  | 0.00105363 | 0.000293699             | 0.000759931        | 0.00065363    | -0.0228178   | 1.1614        | 10.5363                 |

## Score monotonicity

| model_id                                                                         | symbol   | timeframe | requested_horizon_minutes | actual_horizon_minutes | events | bucket_mean_corr | top_bucket_mean | bottom_bucket_mean | top_minus_bottom | top_bucket_low_cost_mean |
| -------------------------------------------------------------------------------- | -------- | --------- | ------------------------- | ---------------------- | ------ | ---------------- | --------------- | ------------------ | ---------------- | ------------------------ |
| E_timeframe_regions_adausdc_17m_cross_market_tp050_sl025_h20_nofilter            | ADAUSDC  | 17m       | 240                       | 255                    | 40658  | 0.719298         | 0.00244112      | 0.000874092        | 0.00156703       | 0.00204112               |
| E_timeframe_regions_xrpusdc_30m_cross_market_tp080_sl040_h8_nofilter             | XRPUSDC  | 30m       | 240                       | 240                    | 23040  | 0.67318          | 0.00223282      | 0.000363829        | 0.00186899       | 0.00183282               |
| A_baseline_adausdc_31m_intraday_tp080_sl040_h8_nofilter                          | ADAUSDC  | 31m       | 240                       | 248                    | 22297  | 0.514714         | 0.00215592      | 0.00115504         | 0.00100088       | 0.00175592               |
| B_parlike_adausdc_31m_intraday_tp080_sl040_h8_nofilter                           | ADAUSDC  | 31m       | 240                       | 248                    | 22297  | 0.514714         | 0.00215592      | 0.00115504         | 0.00100088       | 0.00175592               |
| C_cross_market_adausdc_31m_cross_market_tp080_sl040_h8_nofilter                  | ADAUSDC  | 31m       | 240                       | 248                    | 22297  | 0.514714         | 0.00215592      | 0.00115504         | 0.00100088       | 0.00175592               |
| E_timeframe_regions_adausdc_31m_cross_market_tp080_sl040_h8_nofilter             | ADAUSDC  | 31m       | 240                       | 248                    | 22297  | 0.514714         | 0.00215592      | 0.00115504         | 0.00100088       | 0.00175592               |
| D_regime_filters_xrpusdc_31m_cross_market_tp080_sl040_h8_reversal_risk_flageq0   | XRPUSDC  | 31m       | 240                       | 248                    | 22095  | 0.835098         | 0.00212822      | 0.00041789         | 0.00171033       | 0.00172822               |
| D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | XRPUSDC  | 61m       | 240                       | 244                    | 5667   | 0.528317         | 0.0019805       | 0.000354647        | 0.00162585       | 0.0015805                |
| D_regime_filters_adausdc_31m_cross_market_tp080_sl040_h8_reversal_risk_flageq0   | ADAUSDC  | 31m       | 240                       | 248                    | 22122  | 0.52354          | 0.0018844       | 0.000861472        | 0.00102293       | 0.0014844                |
| A_baseline_xrpusdc_31m_intraday_tp080_sl040_h8_nofilter                          | XRPUSDC  | 31m       | 240                       | 248                    | 22297  | 0.846323         | 0.00177836      | 0.000474862        | 0.0013035        | 0.00137836               |
| B_parlike_xrpusdc_31m_intraday_tp080_sl040_h8_nofilter                           | XRPUSDC  | 31m       | 240                       | 248                    | 22297  | 0.846323         | 0.00177836      | 0.000474862        | 0.0013035        | 0.00137836               |
| C_cross_market_xrpusdc_31m_cross_market_tp080_sl040_h8_nofilter                  | XRPUSDC  | 31m       | 240                       | 248                    | 22297  | 0.846323         | 0.00177836      | 0.000474862        | 0.0013035        | 0.00137836               |
| E_timeframe_regions_xrpusdc_31m_cross_market_tp080_sl040_h8_nofilter             | XRPUSDC  | 31m       | 240                       | 248                    | 22297  | 0.846323         | 0.00177836      | 0.000474862        | 0.0013035        | 0.00137836               |
| A_baseline_xrpusdc_5m_intraday_tp050_sl025_h20_nofilter                          | XRPUSDC  | 5m        | 240                       | 240                    | 133966 | 0.944496         | 0.00169166      | 0.000531369        | 0.0011603        | 0.00129166               |
| B_parlike_xrpusdc_5m_intraday_tp050_sl025_h20_nofilter                           | XRPUSDC  | 5m        | 240                       | 240                    | 133966 | 0.944496         | 0.00169166      | 0.000531369        | 0.0011603        | 0.00129166               |
| C_cross_market_xrpusdc_5m_cross_market_tp050_sl025_h20_nofilter                  | XRPUSDC  | 5m        | 240                       | 240                    | 133966 | 0.944496         | 0.00169166      | 0.000531369        | 0.0011603        | 0.00129166               |
| D_regime_filters_xrpusdc_31m_cross_market_tp080_sl040_h8_market_risk_on_flageq1  | XRPUSDC  | 31m       | 240                       | 248                    | 7800   | 0.674891         | 0.00158809      | 0.000512089        | 0.001076         | 0.00118809               |
| D_regime_filters_adausdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | ADAUSDC  | 61m       | 240                       | 244                    | 5646   | 0.800092         | 0.00155651      | 0.000346731        | 0.00120978       | 0.00115651               |
| D_regime_filters_xrpusdc_15m_cross_market_tp050_sl025_h20_btc_stable_flageq1     | XRPUSDC  | 15m       | 240                       | 240                    | 9030   | 0.82265          | 0.00121639      | 0.000292824        | 0.000923565      | 0.000816389              |
| C_cross_market_dogeusdc_61m_cross_market_tp080_sl040_h8_nofilter                 | DOGEUSDC | 61m       | 240                       | 244                    | 11330  | 0.920405         | 0.00118152      | -9.80274e-05       | 0.00127954       | 0.000781516              |
| D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | XRPUSDC  | 61m       | 5                         | 61                     | 5667   | 0.734734         | 0.000862411     | 0.000230392        | 0.000632019      | 0.000462411              |
| D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | XRPUSDC  | 61m       | 15                        | 61                     | 5667   | 0.734734         | 0.000862411     | 0.000230392        | 0.000632019      | 0.000462411              |
| D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | XRPUSDC  | 61m       | 30                        | 61                     | 5667   | 0.734734         | 0.000862411     | 0.000230392        | 0.000632019      | 0.000462411              |
| D_regime_filters_xrpusdc_61m_cross_market_tp080_sl040_h8_market_risk_off_flageq0 | XRPUSDC  | 61m       | 60                        | 61                     | 5667   | 0.734734         | 0.000862411     | 0.000230392        | 0.000632019      | 0.000462411              |
| D_regime_filters_xrpusdc_15m_cross_market_tp050_sl025_h20_market_risk_on_flageq1 | XRPUSDC  | 15m       | 60                        | 60                     | 16102  | 0.538286         | 0.000742897     | 0.000123257        | 0.000619639      | 0.000342897              |
| A_baseline_btcusdc_5m_intraday_tp050_sl025_h20_nofilter                          | BTCUSDC  | 5m        | 240                       | 240                    | 138240 | 0.649627         | 0.000610555     | 0.000354019        | 0.000256536      | 0.000210555              |
| B_parlike_btcusdc_5m_intraday_tp050_sl025_h20_nofilter                           | BTCUSDC  | 5m        | 240                       | 240                    | 138240 | 0.649627         | 0.000610555     | 0.000354019        | 0.000256536      | 0.000210555              |
| A_baseline_xrpusdc_5m_intraday_tp050_sl025_h20_nofilter                          | XRPUSDC  | 5m        | 60                        | 60                     | 133966 | 0.938461         | 0.000597484     | 6.81408e-05        | 0.000529343      | 0.000197484              |
| B_parlike_xrpusdc_5m_intraday_tp050_sl025_h20_nofilter                           | XRPUSDC  | 5m        | 60                        | 60                     | 133966 | 0.938461         | 0.000597484     | 6.81408e-05        | 0.000529343      | 0.000197484              |
| C_cross_market_xrpusdc_5m_cross_market_tp050_sl025_h20_nofilter                  | XRPUSDC  | 5m        | 60                        | 60                     | 133966 | 0.938461         | 0.000597484     | 6.81408e-05        | 0.000529343      | 0.000197484              |

## Auditoria de candidatos recentes

| source                                   | symbol   | timeframe | trades | gross_expectancy | net_expectancy | net_profit_factor | max_round_trip_cost_bps_from_gross | estimated_cost_drag_bps | failure_mode                      |
| ---------------------------------------- | -------- | --------- | ------ | ---------------- | -------------- | ----------------- | ---------------------------------- | ----------------------- | --------------------------------- |
| old_meta_labeling_results                | SOLUSDC  | 31m       | 555    | NA               | 0.0209558      | 0.91369           | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| old_meta_labeling_results                | SOLUSDC  | 61m       | 24     | NA               | 0.016523       | 5.94426           | NA                                 | NA                      | gross_unknown_low_sample_positive |
| old_meta_labeling_results                | XRPUSDC  | 31m       | 155    | NA               | 0.0129719      | 0.782982          | NA                                 | NA                      | gross_unknown_low_sample_positive |
| old_meta_labeling_results                | XRPUSDC  | 31m       | 192    | NA               | 0.0118446      | 0.847354          | NA                                 | NA                      | gross_unknown_low_sample_positive |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 25     | 0.0112067        | 0.0108067      | 3.74428           | 112.067                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 30     | 0.0101524        | 0.0097524      | 3.3445            | 101.524                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 30     | 0.0101524        | 0.0097524      | 3.3445            | 101.524                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 30     | 0.0101524        | 0.0097524      | 3.3445            | 101.524                            | 4                       | low_sample_positive_after_cost    |
| old_meta_labeling_results                | XRPUSDC  | 15m       | 11     | NA               | 0.00912226     | 2.31537           | NA                                 | NA                      | gross_unknown_low_sample_positive |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 30m       | 1      | 0.00766111       | 0.00726111     | inf               | 76.6111                            | 4                       | low_sample_positive_after_cost    |
| old_meta_labeling_results                | SOLUSDC  | 15m       | 1039   | NA               | 0.00694331     | 0.881191          | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| old_meta_labeling_results                | SOLUSDC  | 61m       | 226    | NA               | 0.00685916     | 1.80369           | NA                                 | NA                      | gross_unknown_reported_positive   |
| old_meta_labeling_results                | XRPUSDC  | 15m       | 404    | NA               | 0.00673244     | 1.00476           | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| old_meta_labeling_results                | ADAUSDC  | 15m       | 51     | NA               | 0.00652377     | 2.2477            | NA                                 | NA                      | gross_unknown_low_sample_positive |
| old_meta_labeling_results                | ADAUSDC  | 15m       | 360    | NA               | 0.00625707     | 0.863467          | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| old_meta_labeling_results                | DOGEUSDC | 61m       | 55     | NA               | 0.00570537     | 1.93444           | NA                                 | NA                      | gross_unknown_low_sample_positive |
| old_meta_labeling_results                | DOGEUSDC | 61m       | 34     | NA               | 0.0056317      | 1.75308           | NA                                 | NA                      | gross_unknown_low_sample_positive |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 30m       | 1      | 0.00574583       | 0.00534583     | inf               | 57.4583                            | 4                       | low_sample_positive_after_cost    |
| old_meta_labeling_results                | SOLUSDC  | 61m       | 74     | NA               | 0.00527412     | 2.05016           | NA                                 | NA                      | gross_unknown_low_sample_positive |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 25     | 0.00563884       | 0.00523884     | 2.16701           | 56.3884                            | 4                       | low_sample_positive_after_cost    |
| old_meta_labeling_results                | ADAUSDC  | 61m       | 85     | NA               | 0.00514836     | 1.94929           | NA                                 | NA                      | gross_unknown_low_sample_positive |
| old_meta_labeling_results                | ADAUSDC  | 43m       | 595    | NA               | 0.00508161     | 0.968722          | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| old_meta_labeling_results                | ADAUSDC  | 15m       | 484    | NA               | 0.00475912     | 0.930786          | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| stage69_regime_crossmarket_atr_metalabel | ETHUSDC  | 60m       | 29     | 0.00507363       | 0.00467363     | 1.82728           | 50.7363                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | SOLUSDC  | 30m       | 13     | 0.00492719       | 0.00452719     | 2.6041            | 49.2719                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 15m       | 5      | 0.00492174       | 0.00452174     | 3.76851           | 49.2174                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | SOLUSDC  | 30m       | 13     | 0.00476739       | 0.00436739     | 2.25248           | 47.6739                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ETHUSDC  | 15m       | 22     | 0.00465987       | 0.00425987     | 2.40724           | 46.5987                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 60m       | 20     | 0.00459384       | 0.00419384     | 1.56032           | 45.9384                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ETHUSDC  | 60m       | 28     | 0.0045903        | 0.0041903      | 1.71615           | 45.903                             | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 25     | 0.00433808       | 0.00393808     | 1.95408           | 43.3808                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 60m       | 38     | 0.00426342       | 0.00386342     | 1.56977           | 42.6342                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 30m       | 5      | 0.00420991       | 0.00380991     | 3.61844           | 42.0991                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 60m       | 18     | 0.00410505       | 0.00370505     | 1.48936           | 41.0505                            | 4                       | low_sample_positive_after_cost    |
| old_meta_labeling_results                | ADAUSDC  | 43m       | 690    | NA               | 0.00362161     | 0.88231           | NA                                 | NA                      | gross_unknown_weak_pf_positive    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 60m       | 15     | 0.0039569        | 0.0035569      | 1.73765           | 39.569                             | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | ADAUSDC  | 15m       | 5      | 0.00388828       | 0.00348828     | 3.51366           | 38.8828                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | SOLUSDC  | 30m       | 19     | 0.00379702       | 0.00339702     | 1.68651           | 37.9702                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 30     | 0.00379188       | 0.00339188     | 1.69683           | 37.9188                            | 4                       | low_sample_positive_after_cost    |
| stage69_regime_crossmarket_atr_metalabel | XRPUSDC  | 60m       | 30     | 0.00379188       | 0.00339188     | 1.69683           | 37.9188                            | 4                       | low_sample_positive_after_cost    |

## Contagem por modo de falha

| failure_mode                      | count |
| --------------------------------- | ----- |
| no_gross_edge                     | 377   |
| low_sample_positive_after_cost    | 315   |
| no_reported_net_edge              | 227   |
| cost_destroyed_gross_edge         | 110   |
| gross_unknown_low_sample_positive | 71    |
| insufficient_gross_data           | 42    |
| gross_unknown_weak_pf_positive    | 16    |
| gross_unknown_reported_positive   | 7     |
| weak_pf_positive_after_cost       | 2     |

## Decisao operacional

Manter aggTrades congelado como linha principal. Nao iniciar paper trading ate haver um bolsao bruto simples que sobreviva a custos e uma regra minimalista validada fora da amostra.

Se houver continuidade, priorizar uma destas duas linhas: relative strength cross-pair ou previsao de volatilidade/breakout em timeframes maiores.
