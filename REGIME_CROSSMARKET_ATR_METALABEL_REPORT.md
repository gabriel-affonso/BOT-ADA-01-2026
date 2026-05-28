# Regime Cross-Market ATR Meta-Label Report

## Resumo executivo

Esta etapa encerra aggTrades como linha principal e testa setups long-only spot de maior horizonte com regime, contexto BTC/ETH, exits por ATR e meta-labeling simples.

Classificacao final: **d) meta-labeling melhora selecao, mas ainda insuficiente**.

Motivo: Meta-labeling gerou melhoria parcial, mas nao cumpriu todos os criterios de candidato vivo.

## Metodologia

- Pares principais: BTCUSDC, ETHUSDC, SOLUSDC, XRPUSDC, BNBUSDC, ADAUSDC.
- Timeframes principais: 15m, 30m e 60m.
- Setups: trend_breakout, trend_pullback e range_reversion.
- Exits: ATR TP/SL com timeout de 8, 12 e 16 candles.
- Entrada: proximo open apos o candle que gera o sinal.
- Splits: walk-forward temporal com train, valid e test.
- Meta-labeling: logistic_regression e random_forest_simple, threshold escolhido apenas em valid.

## Custos

| scenario | fee por lado | slippage por lado | custo round-trip |
|---|---:|---:|---:|
| gross_no_cost | 0.0 bps | 0.0 bps | 0.0000% |
| low_fee1_slip1 | 1.0 bps | 1.0 bps | 0.0400% |
| default_fee10_slip2 | 10.0 bps | 2.0 bps | 0.2400% |

## Inventario

| kind             | symbol | timeframe | rows        | columns | start_timestamp | end_timestamp | path                                                                        |
| ---------------- | ------ | --------- | ----------- | ------- | --------------- | ------------- | --------------------------------------------------------------------------- |
| aggtrade_reports | NA     | NA        | 0           | NA      | NA              | NA            | data/aggtrades/reports/BTCUSDC_feature_input_gap_report.csv                 |
| aggtrade_reports | NA     | NA        | 0           | NA      | NA              | NA            | data/aggtrades/reports/SOLUSDC_feature_input_gap_report.csv                 |
| aggtrade_reports | NA     | NA        | 3           | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_cost_comparison.csv |
| aggtrade_reports | NA     | NA        | 582         | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_daily.csv           |
| aggtrade_reports | NA     | NA        | 2           | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_raw_stats.csv       |
| aggtrade_reports | NA     | NA        | 6           | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_sensitivity.csv     |
| aggtrade_reports | NA     | NA        | 18          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_split_summary.csv   |
| aggtrade_reports | NA     | NA        | 12          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_summary.csv         |
| aggtrade_reports | NA     | NA        | 18357       | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_trades.csv          |
| aggtrade_reports | NA     | NA        | 84          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_exhaustion_confirmation_weekly.csv          |
| aggtrade_reports | NA     | NA        | 90          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_base_strategy_inventory.csv          |
| aggtrade_reports | NA     | NA        | 49185       | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_daily_summary.csv                    |
| aggtrade_reports | NA     | NA        | 216         | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_experiments_summary.csv              |
| aggtrade_reports | NA     | NA        | 3.04283e+06 | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_experiments_trades.csv               |
| aggtrade_reports | NA     | NA        | 540         | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_marginal_value.csv                   |
| aggtrade_reports | NA     | NA        | 432         | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_train_valid_test_summary.csv         |
| aggtrade_reports | NA     | NA        | 8253        | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_filter_weekly_summary.csv                   |
| aggtrade_reports | NA     | NA        | 60          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_analysis_summary.csv                   |
| aggtrade_reports | NA     | NA        | 60          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_summary.csv                   |
| aggtrade_reports | NA     | NA        | 60          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_summary_cost_default.csv      |
| aggtrade_reports | NA     | NA        | 60          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_summary_fee1_slip1.csv        |
| aggtrade_reports | NA     | NA        | 60          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_summary_gross_no_cost.csv     |
| aggtrade_reports | NA     | NA        | 5608        | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_trades.csv                    |
| aggtrade_reports | NA     | NA        | 5608        | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_trades_cost_default.csv       |
| aggtrade_reports | NA     | NA        | 5580        | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_trades_fee1_slip1.csv         |
| aggtrade_reports | NA     | NA        | 5515        | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_backtest_trades_gross_no_cost.csv      |
| aggtrade_reports | NA     | NA        | 96          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_by_hour.csv                            |
| aggtrade_reports | NA     | NA        | 4           | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_by_month.csv                           |
| aggtrade_reports | NA     | NA        | 14          | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_by_volatility_bucket.csv               |
| aggtrade_reports | NA     | NA        | 9048        | NA      | NA              | NA            | data/aggtrades/reports/aggtrade_flow_rejected_signals.csv                   |

## Top resultados em test low-cost

| strategy_family | symbol  | timeframe | setup           | regime_filter | exit_id             | variant              | model_name           | feature_set      | trades | expectancy_mean | profit_factor | cumulative_return | max_drawdown | profit_top2_day_share |
| --------------- | ------- | --------- | --------------- | ------------- | ------------------- | -------------------- | -------------------- | ---------------- | ------ | --------------- | ------------- | ----------------- | ------------ | --------------------- |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 25     | 0.0108067       | 3.74428       | 0.270168          | -0.0242035   | 0.49575               |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 30     | 0.0097524       | 3.3445        | 0.292572          | -0.0312131   | 0.450876              |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 30     | 0.0097524       | 3.3445        | 0.292572          | -0.0312131   | 0.450876              |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | cross_market     | 30     | 0.0097524       | 3.3445        | 0.292572          | -0.0312131   | 0.450876              |
| base_setup      | ADAUSDC | 30m       | range_reversion | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 1      | 0.00726111      | inf           | 0.00726111        | 0.00726111   | 1                     |
| base_setup      | ADAUSDC | 30m       | range_reversion | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 1      | 0.00534583      | inf           | 0.00534583        | 0.00534583   | 1                     |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 25     | 0.00523884      | 2.16701       | 0.130971          | -0.0362899   | 0.488418              |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 29     | 0.00467363      | 1.82728       | 0.135535          | -0.0672317   | 0.557603              |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 13     | 0.00452719      | 2.6041        | 0.0588535         | -0.0200325   | 0.638133              |
| base_setup      | ADAUSDC | 15m       | range_reversion | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 5      | 0.00452174      | 3.76851       | 0.0226087         | -0.00816638  | 0.768358              |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 13     | 0.00436739      | 2.25248       | 0.0567761         | -0.0296484   | 0.736395              |
| metalabel       | ETHUSDC | 15m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 22     | 0.00425987      | 2.40724       | 0.0937172         | -0.024502    | 0.502063              |
| base_setup      | ADAUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 20     | 0.00419384      | 1.56032       | 0.0838769         | -0.0514659   | 0.443491              |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 28     | 0.0041903       | 1.71615       | 0.117328          | -0.0672317   | 0.591471              |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 25     | 0.00393808      | 1.95408       | 0.0984521         | -0.0411449   | 0.43707               |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 38     | 0.00386342      | 1.56977       | 0.14681           | -0.184681    | 0.384905              |
| base_setup      | ADAUSDC | 30m       | range_reversion | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 5      | 0.00380991      | 3.61844       | 0.0190496         | -0.00727515  | 0.724171              |
| base_setup      | ADAUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 18     | 0.00370505      | 1.48936       | 0.066691          | -0.0517646   | 0.461132              |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | logistic_regression  | technical_regime | 15     | 0.0035569       | 1.73765       | 0.0533535         | -0.0209936   | 0.69209               |
| base_setup      | ADAUSDC | 15m       | range_reversion | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 5      | 0.00348828      | 3.51366       | 0.0174414         | -0.00693865  | 0.769359              |
| metalabel       | SOLUSDC | 30m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 19     | 0.00339702      | 1.68651       | 0.0645435         | -0.0252294   | 0.687476              |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 30     | 0.00339188      | 1.69683       | 0.101756          | -0.0538457   | 0.53364               |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | random_forest_simple | technical_regime | 30     | 0.00339188      | 1.69683       | 0.101756          | -0.0538457   | 0.53364               |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | random_forest_simple | cross_market     | 30     | 0.00339188      | 1.69683       | 0.101756          | -0.0538457   | 0.53364               |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 28     | 0.00335198      | 1.67905       | 0.0938554         | -0.056293    | 0.515837              |
| base_setup      | ADAUSDC | 60m       | trend_pullback  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 44     | 0.00333149      | 1.45709       | 0.146586          | -0.247714    | 0.385897              |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 31     | 0.00329112      | 1.49569       | 0.102025          | -0.141101    | 0.451457              |
| metalabel       | SOLUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 39     | 0.00304073      | 1.48879       | 0.118589          | -0.123703    | 0.38713               |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp1p5_sl1p0_t8  | base_setup           | none                 | manual           | 13     | 0.00303086      | 2.07391       | 0.0394012         | -0.0200325   | 0.595695              |
| metalabel       | SOLUSDC | 15m       | range_reversion | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 20     | 0.00298615      | 2.23953       | 0.059723          | -0.0290509   | 0.598241              |

## Test low-cost com amostra minima

Esta tabela aplica o corte minimo de 200 trades antes de olhar qualidade. Ela e o controle principal contra candidatos bonitos por baixa amostra.

| strategy_family | symbol  | timeframe | setup          | regime_filter | exit_id             | variant              | model_name           | feature_set      | trades | expectancy_mean | profit_factor | cumulative_return | max_drawdown | profit_top2_day_share |
| --------------- | ------- | --------- | -------------- | ------------- | ------------------- | -------------------- | -------------------- | ---------------- | ------ | --------------- | ------------- | ----------------- | ------------ | --------------------- |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 218    | 3.54133e-05     | 1.01231       | 0.0077201         | -0.187893    | 0.221722              |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | logistic_regression  | cross_market     | 214    | -6.80364e-05    | 0.965858      | -0.0145598        | -0.131615    | 0.289643              |
| metalabel       | BNBUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 516    | -0.000107774    | 0.955587      | -0.0556114        | -0.192502    | 0.194918              |
| base_setup      | BNBUSDC | 15m       | trend_pullback | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 519    | -0.000142801    | 0.941725      | -0.0741135        | -0.211004    | 0.194582              |
| base_setup      | BNBUSDC | 30m       | trend_pullback | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 220    | -0.000149452    | 0.959773      | -0.0328794        | -0.26923     | 0.243638              |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | logistic_regression  | technical_regime | 219    | -0.000180037    | 0.921709      | -0.0394282        | -0.162277    | 0.250596              |
| metalabel       | BNBUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | cross_market     | 516    | -0.000204207    | 0.917148      | -0.105371         | -0.227955    | 0.198025              |
| metalabel       | BNBUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 424    | -0.000206804    | 0.908193      | -0.0876847        | -0.147548    | 0.20868               |
| metalabel       | BNBUSDC | 15m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | logistic_regression  | cross_market     | 455    | -0.00021143     | 0.875692      | -0.0962007        | -0.133311    | 0.189352              |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | random_forest_simple | cross_market     | 228    | -0.000212326    | 0.893317      | -0.0484104        | -0.159745    | 0.284299              |
| base_setup      | BTCUSDC | 30m       | trend_pullback | none          | atr_tp1p5_sl1p0_t8  | base_setup           | none                 | manual           | 202    | -0.000290218    | 0.850296      | -0.058624         | -0.0995795   | 0.2609                |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 219    | -0.000341697    | 0.882118      | -0.0748317        | -0.194969    | 0.21944               |
| metalabel       | BTCUSDC | 30m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | random_forest_simple | technical_regime | 201    | -0.000344541    | 0.823155      | -0.0692527        | -0.110208    | 0.280558              |
| base_setup      | BNBUSDC | 15m       | trend_pullback | none          | atr_tp1p5_sl1p0_t8  | base_setup           | none                 | manual           | 519    | -0.000356069    | 0.810533      | -0.1848           | -0.23151     | 0.194682              |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | logistic_regression  | technical_regime | 218    | -0.000362149    | 0.82981       | -0.0789484        | -0.167425    | 0.268014              |
| metalabel       | BNBUSDC | 15m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | random_forest_simple | technical_regime | 516    | -0.00036729     | 0.804151      | -0.189522         | -0.236232    | 0.180453              |
| base_setup      | BTCUSDC | 30m       | trend_pullback | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 202    | -0.000370933    | 0.861372      | -0.0749285        | -0.115587    | 0.315234              |
| metalabel       | XRPUSDC | 15m       | trend_pullback | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | random_forest_simple | cross_market     | 211    | -0.000372036    | 0.840316      | -0.0784996        | -0.187371    | 0.303723              |
| metalabel       | BNBUSDC | 15m       | trend_pullback | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | random_forest_simple | cross_market     | 513    | -0.000381011    | 0.797866      | -0.195459         | -0.235631    | 0.177899              |
| base_setup      | XRPUSDC | 15m       | trend_pullback | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 365    | -0.000382268    | 0.830564      | -0.139528         | -0.219699    | 0.247846              |

## Top resultados brutos em test

| strategy_family | symbol  | timeframe | setup           | regime_filter | exit_id             | variant              | model_name           | feature_set      | trades | expectancy_mean | profit_factor | cumulative_return | max_drawdown |
| --------------- | ------- | --------- | --------------- | ------------- | ------------------- | -------------------- | -------------------- | ---------------- | ------ | --------------- | ------------- | ----------------- | ------------ |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 25     | 0.0112067       | 3.95387       | 0.280168          | -0.0234035   |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 30     | 0.0101524       | 3.53829       | 0.304572          | -0.0300131   |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 30     | 0.0101524       | 3.53829       | 0.304572          | -0.0300131   |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | cross_market     | 30     | 0.0101524       | 3.53829       | 0.304572          | -0.0300131   |
| base_setup      | ADAUSDC | 30m       | range_reversion | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 1      | 0.00766111      | inf           | 0.00766111        | 0.00766111   |
| base_setup      | ADAUSDC | 30m       | range_reversion | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 1      | 0.00574583      | inf           | 0.00574583        | 0.00574583   |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 25     | 0.00563884      | 2.31224       | 0.140971          | -0.0338899   |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 29     | 0.00507363      | 1.92752       | 0.147135          | -0.0656317   |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 13     | 0.00492719      | 2.84648       | 0.0640535         | -0.0188325   |
| base_setup      | ADAUSDC | 15m       | range_reversion | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 5      | 0.00492174      | 4.34068       | 0.0246087         | -0.00736638  |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 13     | 0.00476739      | 2.4303        | 0.0619761         | -0.0284484   |
| metalabel       | ETHUSDC | 15m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 22     | 0.00465987      | 2.63774       | 0.102517          | -0.023302    |
| base_setup      | ADAUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 20     | 0.00459384      | 1.63235       | 0.0918769         | -0.0498659   |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 28     | 0.0045903       | 1.81023       | 0.128528          | -0.0656317   |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 25     | 0.00433808      | 2.0978        | 0.108452          | -0.0387449   |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 38     | 0.00426342      | 1.64891       | 0.16201           | -0.179481    |
| base_setup      | ADAUSDC | 30m       | range_reversion | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 5      | 0.00420991      | 4.25082       | 0.0210496         | -0.00647515  |
| base_setup      | ADAUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 18     | 0.00410505      | 1.55859       | 0.073891          | -0.0501646   |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | logistic_regression  | technical_regime | 15     | 0.0039569       | 1.85365       | 0.0593535         | -0.0201936   |
| base_setup      | ADAUSDC | 15m       | range_reversion | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 5      | 0.00388828      | 4.16705       | 0.0194414         | -0.00613865  |

## Seleção de candidatos

| strategy_family | symbol  | timeframe | setup           | regime_filter | exit_id             | variant              | model_name           | feature_set      | trades | expectancy_mean | profit_factor | candidate_alive | passes_min_trades | passes_expectancy | passes_pf | passes_concentration | passes_stability |
| --------------- | ------- | --------- | --------------- | ------------- | ------------------- | -------------------- | -------------------- | ---------------- | ------ | --------------- | ------------- | --------------- | ----------------- | ----------------- | --------- | -------------------- | ---------------- |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 25     | 0.0108067       | 3.74428       | False           | False             | True              | True      | True                 | True             |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 30     | 0.0097524       | 3.3445        | False           | False             | True              | True      | True                 | True             |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 30     | 0.0097524       | 3.3445        | False           | False             | True              | True      | True                 | True             |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | cross_market     | 30     | 0.0097524       | 3.3445        | False           | False             | True              | True      | True                 | True             |
| base_setup      | ADAUSDC | 30m       | range_reversion | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 1      | 0.00726111      | inf           | False           | False             | True              | True      | False                | True             |
| base_setup      | ADAUSDC | 30m       | range_reversion | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 1      | 0.00534583      | inf           | False           | False             | True              | True      | False                | True             |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 25     | 0.00523884      | 2.16701       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 29     | 0.00467363      | 1.82728       | False           | False             | True              | True      | False                | True             |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 13     | 0.00452719      | 2.6041        | False           | False             | True              | True      | False                | True             |
| base_setup      | ADAUSDC | 15m       | range_reversion | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 5      | 0.00452174      | 3.76851       | False           | False             | True              | True      | False                | True             |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 13     | 0.00436739      | 2.25248       | False           | False             | True              | True      | False                | True             |
| metalabel       | ETHUSDC | 15m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 22     | 0.00425987      | 2.40724       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ADAUSDC | 60m       | trend_breakout  | none          | atr_tp2p5_sl1p2_t16 | base_setup           | none                 | manual           | 20     | 0.00419384      | 1.56032       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 28     | 0.0041903       | 1.71615       | False           | False             | True              | True      | False                | True             |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 25     | 0.00393808      | 1.95408       | False           | False             | True              | True      | True                 | True             |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 38     | 0.00386342      | 1.56977       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ADAUSDC | 30m       | range_reversion | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 5      | 0.00380991      | 3.61844       | False           | False             | True              | True      | False                | True             |
| base_setup      | ADAUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 18     | 0.00370505      | 1.48936       | False           | False             | True              | True      | True                 | True             |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | logistic_regression  | technical_regime | 15     | 0.0035569       | 1.73765       | False           | False             | True              | True      | False                | True             |
| base_setup      | ADAUSDC | 15m       | range_reversion | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 5      | 0.00348828      | 3.51366       | False           | False             | True              | True      | False                | True             |
| metalabel       | SOLUSDC | 30m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 19     | 0.00339702      | 1.68651       | False           | False             | True              | True      | False                | True             |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 30     | 0.00339188      | 1.69683       | False           | False             | True              | True      | True                 | True             |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | random_forest_simple | technical_regime | 30     | 0.00339188      | 1.69683       | False           | False             | True              | True      | True                 | True             |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | random_forest_simple | cross_market     | 30     | 0.00339188      | 1.69683       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 28     | 0.00335198      | 1.67905       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ADAUSDC | 60m       | trend_pullback  | manual_regime | atr_tp2p5_sl1p2_t16 | manual_regime_filter | none                 | manual           | 44     | 0.00333149      | 1.45709       | False           | False             | True              | True      | True                 | True             |
| metalabel       | ADAUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 31     | 0.00329112      | 1.49569       | False           | False             | True              | True      | True                 | True             |
| metalabel       | SOLUSDC | 60m       | trend_pullback  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | random_forest_simple | technical_regime | 39     | 0.00304073      | 1.48879       | False           | False             | True              | True      | True                 | True             |
| base_setup      | SOLUSDC | 30m       | range_reversion | none          | atr_tp1p5_sl1p0_t8  | base_setup           | none                 | manual           | 13     | 0.00303086      | 2.07391       | False           | False             | True              | True      | False                | True             |
| metalabel       | SOLUSDC | 15m       | range_reversion | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 20     | 0.00298615      | 2.23953       | False           | False             | True              | True      | False                | True             |
| base_setup      | ETHUSDC | 60m       | trend_breakout  | none          | atr_tp2p0_sl1p0_t12 | base_setup           | none                 | manual           | 29     | 0.00296596      | 1.58889       | False           | False             | True              | True      | True                 | True             |
| base_setup      | XRPUSDC | 60m       | trend_breakout  | none          | atr_tp1p5_sl1p0_t8  | base_setup           | none                 | manual           | 30     | 0.00257028      | 1.56287       | False           | False             | True              | True      | True                 | True             |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | random_forest_simple | technical_regime | 30     | 0.00257028      | 1.56287       | False           | False             | True              | True      | True                 | True             |
| metalabel       | XRPUSDC | 60m       | trend_breakout  | base_signal   | atr_tp1p5_sl1p0_t8  | metalabel            | random_forest_simple | cross_market     | 30     | 0.00257028      | 1.56287       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ADAUSDC | 60m       | trend_pullback  | manual_regime | atr_tp2p0_sl1p0_t12 | manual_regime_filter | none                 | manual           | 44     | 0.0025575       | 1.40802       | False           | False             | True              | True      | True                 | True             |
| metalabel       | ETHUSDC | 30m       | trend_breakout  | base_signal   | atr_tp2p0_sl1p0_t12 | metalabel            | logistic_regression  | technical_regime | 39     | 0.00247135      | 1.65962       | False           | False             | True              | True      | True                 | True             |
| base_setup      | ADAUSDC | 30m       | range_reversion | none          | atr_tp1p5_sl1p0_t8  | base_setup           | none                 | manual           | 5      | 0.00243368      | 2.67259       | False           | False             | True              | True      | False                | True             |
| base_setup      | ETHUSDC | 15m       | range_reversion | manual_regime | atr_tp1p5_sl1p0_t8  | manual_regime_filter | none                 | manual           | 2      | 0.00243198      | inf           | False           | False             | True              | True      | False                | True             |
| metalabel       | SOLUSDC | 15m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | technical_regime | 48     | 0.00242382      | 1.73704       | False           | False             | True              | True      | True                 | True             |
| metalabel       | SOLUSDC | 15m       | trend_breakout  | base_signal   | atr_tp2p5_sl1p2_t16 | metalabel            | logistic_regression  | cross_market     | 29     | 0.00240332      | 1.76113       | False           | False             | True              | True      | False                | True             |

## Controles anti-leakage

- Sinais usam apenas candle fechado e entram no candle seguinte.
- Exits usam barras futuras apenas para rotular/avaliar trades, nunca como feature.
- Indicadores rolling sao calculados de forma temporal; thresholds de meta-labeling sao escolhidos em validation.
- Test final nao e usado para escolher threshold nem treinar modelos.
- Configuracoes que falharam permanecem nos CSVs.

## Conclusao conservadora

Classificacao: **d) meta-labeling melhora selecao, mas ainda insuficiente**.

Meta-labeling gerou melhoria parcial, mas nao cumpriu todos os criterios de candidato vivo.

Nao declarar edge real sem nova confirmacao fora da amostra, robustez temporal e custo-realismo.

## Proximo passo recomendado

Investigar com parcimonia os filtros/modelos que melhoraram estabilidade, mas sem iniciar paper trading.
