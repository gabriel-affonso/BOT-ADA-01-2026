# AggTrade Flow Backtest Report

## Executive conclusion

No strategy family currently passes a minimal net-edge screen on the test split.
The default conclusion is: continue research, but do not paper trade this yet except as instrumentation.

Minimal screen used here: at least 30 test trades, positive net expectancy, profit factor above 1.05, and top 5% absolute-return share below 50%.

## Run scope

- Backfill: `2026-05-18` through `2026-05-24`.
- Symbols: `SOLUSDC`, `BTCUSDC`.
- Windows: `5s`, `10s`, `30s`, `60s`, `180s`.
- Strategy families: `flow_continuation`, `absorption_reversal`, `exhaustion_after_burst`.
- Spot mode: long-only execution; short signals remain theoretical/rejected.

## Cost Scenario Comparison

| Scenario | Trades | Mean return/trade | Test mean return/trade | Win rate | Test win rate | Profit factor | Conclusion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Default cost: fee 10 bps/side, slippage 2 bps/side, 250 ms delay | 5608 | -0.2343% | -0.2323% | 0.00% | 0.00% | 0.000 | No edge survives. The TP/SL scale is structurally too small for this fee assumption. |
| Low cost: fee 1 bps/side, slippage 1 bps/side, 0 ms delay | 5580 | -0.0344% | -0.0316% | 30.47% | 29.92% | 0.341 | Still negative overall. One small SOLUSDC 60s test row is positive but underpowered. |
| Gross/no cost: fee 0, slippage 0, 0 ms delay | 5515 | +0.0051% | +0.0075% | 49.08% | 50.24% | 1.177 | There is weak gross signal, mostly not large enough to pay realistic costs. |

The current interpretation is: the microstructure signal is not random noise, but its magnitude is too small for market-order spot execution under the tested parameters.

## Overall metrics

- trades: 5608
- trades_per_day: 802.2537826686325
- exposure: 1.188909767397194
- net_expectancy: -0.0023425941606598773
- median_net_return: -0.0024551365908377
- win_rate: 0.0
- profit_factor: 0.0
- max_drawdown: -13.136283997100445
- sharpe_like: -243.2768154061181
- total_net_return: -13.137268052980591
- top5_abs_return_share: 0.06636771205850968
- avg_holding_seconds: 128.04153264497148

## Best test rows

 symbol window                 family side split  trades  trades_per_day  exposure  net_expectancy  median_net_return  win_rate  profit_factor  max_drawdown  sharpe_like  total_net_return  top5_abs_return_share  avg_holding_seconds
SOLUSDC   180s      flow_continuation long  test       1             NaN       NaN       -0.000988          -0.000988       0.0            0.0      0.000000     0.000000         -0.000988               1.000000            54.548415
SOLUSDC    60s exhaustion_after_burst long  test      27       20.398132  0.025860       -0.002026          -0.002048       0.0            0.0     -0.051602   -11.551385         -0.054715               0.056899           109.533036
BTCUSDC    60s      flow_continuation long  test       5        7.870013  0.011194       -0.002134          -0.002260       0.0            0.0     -0.008888    -6.099429         -0.010672               0.284654           122.889604
SOLUSDC    10s      flow_continuation long  test      19       20.764869  0.035510       -0.002149          -0.002400       0.0            0.0     -0.037722   -11.887732         -0.040828               0.076085           147.752954
BTCUSDC    60s exhaustion_after_burst long  test      25       22.679603  0.032807       -0.002161          -0.002047       0.0            0.0     -0.051984   -14.579264         -0.054031               0.056091           124.981107
BTCUSDC    30s exhaustion_after_burst long  test      49       35.501622  0.058855       -0.002241          -0.002447       0.0            0.0     -0.108795   -23.175890         -0.109794               0.055004           143.235069
SOLUSDC    30s exhaustion_after_burst long  test      67       50.209510  0.065848       -0.002253          -0.002400       0.0            0.0     -0.150012   -21.313695         -0.150981               0.061906           113.310064
SOLUSDC     5s      flow_continuation long  test      46       33.401853  0.039272       -0.002260          -0.002458       0.0            0.0     -0.103014   -17.572882         -0.103983               0.059832           101.584757
BTCUSDC     5s      flow_continuation long  test     112       80.305850  0.147875       -0.002279          -0.002361       0.0            0.0     -0.253576   -42.952082         -0.255248               0.059536           159.096570
SOLUSDC    10s exhaustion_after_burst long  test     137       99.561500  0.125724       -0.002330          -0.002632       0.0            0.0     -0.316122   -32.461557         -0.319235               0.058534           109.104230

## Slippage sensitivity

 extra_one_way_slippage_bps  trades  trades_per_day  exposure  net_expectancy  median_net_return  win_rate  profit_factor  max_drawdown  sharpe_like  total_net_return  top5_abs_return_share  avg_holding_seconds
                        0.0    5608      802.253783   1.18891       -0.002343          -0.002455       0.0            0.0    -13.136284  -243.276815        -13.137268               0.066368           128.041533
                        1.0    5608      802.253783   1.18891       -0.002543          -0.002655       0.0            0.0    -14.257684  -264.046680        -14.258868               0.065075           128.041533
                        2.0    5608      802.253783   1.18891       -0.002743          -0.002855       0.0            0.0    -15.379084  -284.816544        -15.380468               0.063970           128.041533
                        5.0    5608      802.253783   1.18891       -0.003343          -0.003455       0.0            0.0    -18.743284  -347.126137        -18.745268               0.061450           128.041533
                       10.0    5608      802.253783   1.18891       -0.004343          -0.004455       0.0            0.0    -24.350284  -450.975459        -24.353268               0.058797           128.041533

## Robustness notes

- Positive month-group share: 0.000
- Positive hour-group share: 0.000
- Top 5% absolute-return share: 0.066
- If this share is high, any apparent edge may depend on a few outliers.

## Paper trading readiness

The setup is paper-tradable only after continuous websocket collection is stable, gap reports are clean, and the chosen candidate is frozen before forward testing.
Short signals are analytical only for spot unless the execution venue supports short exposure.

## Next steps

1. Backfill at least several weeks for SOLUSDC and BTCUSDC.
2. Run feature, label, backtest, and analysis scripts without changing test thresholds.
3. Freeze at most one candidate per family from train/validation only.
4. Run forward paper collection for 2-4 weeks and compare fills against the same event-driven assumptions.
5. Reject candidates that fail under 2x slippage or depend on one symbol/month.
