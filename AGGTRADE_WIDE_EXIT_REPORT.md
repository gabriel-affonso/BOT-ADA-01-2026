# AggTrade Wide Exit Report

## Conclusion

6 candidates passed the train/validation screen.
Only candidates with positive test behavior should be considered for a frozen forward test.

 symbol window filter_profile   exit_profile cost_scenario                 family side split  trades  net_expectancy  median_net_return  win_rate  profit_factor  max_drawdown  sharpe_like  total_net_return  avg_holding_seconds  top5_abs_return_share  train_net_expectancy  train_profit_factor  train_trades  test_net_expectancy  test_profit_factor  test_win_rate  test_trades  test_total_net_return  test_top5_abs_return_share
SOLUSDC    10s      strict_95 tp30_sl15_t300 gross_no_cost exhaustion_after_burst long valid      57        0.000250           0.000231  0.526316       1.421697     -0.010531     1.125331          0.014238           212.658375               0.075291              0.000299             1.610294           115            -0.000023            0.961614       0.446809           47              -0.001103                    0.109153
SOLUSDC    10s      strict_95 tp50_sl25_t900 gross_no_cost exhaustion_after_burst long valid      42        0.000234          -0.000177  0.428571       1.227625     -0.007598     0.555950          0.009848           624.455271               0.105981              0.000300             1.373809            93             0.000443            1.678880       0.621622           37               0.016385                    0.078964
SOLUSDC     5s      strict_95 tp30_sl15_t300 gross_no_cost exhaustion_after_burst long valid      71        0.000104           0.000000  0.492958       1.157174     -0.012839     0.523054          0.007350           198.532177               0.091309              0.000109             1.173905           141             0.000066            1.106293       0.377358           53               0.003479                    0.089778
BTCUSDC     5s     extreme_99 tp50_sl25_t900 gross_no_cost exhaustion_after_burst long valid      33        0.000094          -0.000095  0.484848       1.188457     -0.005007     0.350797          0.003095           789.598752               0.139230              0.000206             1.304560            86             0.000344            2.019212       0.521739           23               0.007903                    0.214026
BTCUSDC    30s      strict_95 tp30_sl15_t300 gross_no_cost exhaustion_after_burst long valid      37        0.000088           0.000086  0.540541       1.205542     -0.004500     0.445256          0.003250           267.553593               0.086051              0.000138             1.320075            88             0.000347            2.188456       0.483871           31               0.010755                    0.104286
BTCUSDC     5s      strict_95 tp30_sl15_t300 gross_no_cost exhaustion_after_burst long valid      94        0.000031           0.000058  0.521277       1.082862     -0.010216     0.281215          0.002879           267.100389               0.154087              0.000043             1.107521           256             0.000146            1.467643       0.578947           76               0.011092                    0.154274

## Best Test Rows By Scenario

 symbol window filter_profile    exit_profile       cost_scenario                 family  trades  net_expectancy  win_rate  profit_factor  total_net_return  top5_abs_return_share
BTCUSDC    60s     extreme_99 tp80_sl40_t1800 default_fee10_slip2 exhaustion_after_burst       4        0.000421  0.250000       1.409487          0.001685               0.584974
BTCUSDC    60s     extreme_99  tp50_sl25_t900 default_fee10_slip2 exhaustion_after_burst       4       -0.000575  0.250000       0.549423         -0.002300               0.354599
BTCUSDC   180s     extreme_99 tp80_sl40_t1800 default_fee10_slip2 exhaustion_after_burst       1       -0.000856  0.000000       0.000000         -0.000856               1.000000
SOLUSDC     5s     extreme_99  tp50_sl25_t900 default_fee10_slip2 exhaustion_after_burst      25       -0.001110  0.360000       0.435906         -0.027742               0.067707
BTCUSDC   180s     extreme_99  tp30_sl15_t300 default_fee10_slip2 exhaustion_after_burst       1       -0.001127  0.000000       0.000000         -0.001127               1.000000
SOLUSDC     5s     extreme_99 tp80_sl40_t1800 default_fee10_slip2 exhaustion_after_burst      20       -0.001211  0.250000       0.468816         -0.024225               0.093491
SOLUSDC     5s     extreme_99 tp80_sl40_t1800 default_fee10_slip2      flow_continuation       1       -0.001233  0.000000       0.000000         -0.001233               1.000000
BTCUSDC    60s      strict_95 tp80_sl40_t1800 default_fee10_slip2 exhaustion_after_burst      13       -0.001276  0.153846       0.411495         -0.016592               0.155787
BTCUSDC   180s     extreme_99  tp50_sl25_t900 default_fee10_slip2 exhaustion_after_burst       1       -0.001350  0.000000       0.000000         -0.001350               1.000000
BTCUSDC    30s      strict_95 tp80_sl40_t1800 default_fee10_slip2      flow_continuation       1       -0.001357  0.000000       0.000000         -0.001357               1.000000
BTCUSDC    60s     extreme_99 tp80_sl40_t1800       gross_no_cost exhaustion_after_burst       4        0.002756  1.000000            inf          0.011025               0.725728
SOLUSDC    60s     extreme_99 tp80_sl40_t1800       gross_no_cost exhaustion_after_burst       6        0.002063  0.666667       3.581260          0.012378               0.368484
SOLUSDC     5s     extreme_99 tp80_sl40_t1800       gross_no_cost exhaustion_after_burst      20        0.001858  0.700000       3.380151          0.037164               0.118660
BTCUSDC    60s     extreme_99  tp50_sl25_t900       gross_no_cost exhaustion_after_burst       4        0.001773  1.000000            inf          0.007091               0.705541
BTCUSDC   180s     extreme_99 tp80_sl40_t1800       gross_no_cost exhaustion_after_burst       1        0.001646  1.000000            inf          0.001646               1.000000
BTCUSDC   180s     extreme_99  tp30_sl15_t300       gross_no_cost exhaustion_after_burst       1        0.001374  1.000000            inf          0.001374               1.000000
SOLUSDC     5s     extreme_99 tp80_sl40_t1800       gross_no_cost      flow_continuation       1        0.001284  1.000000            inf          0.001284               1.000000
SOLUSDC     5s     extreme_99  tp50_sl25_t900       gross_no_cost exhaustion_after_burst      25        0.001164  0.600000       2.678876          0.029108               0.079896
BTCUSDC   180s     extreme_99  tp50_sl25_t900       gross_no_cost exhaustion_after_burst       1        0.001144  1.000000            inf          0.001144               1.000000
SOLUSDC    30s      strict_95  tp50_sl25_t900       gross_no_cost exhaustion_after_burst      30        0.001090  0.600000       2.394743          0.032694               0.064298
BTCUSDC    60s     extreme_99 tp80_sl40_t1800      low_fee1_slip1 exhaustion_after_burst       4        0.002381  1.000000            inf          0.009524               0.808554
SOLUSDC    60s     extreme_99 tp80_sl40_t1800      low_fee1_slip1 exhaustion_after_burst       6        0.001701  0.666667       2.863840          0.010209               0.369003
BTCUSDC    60s     extreme_99  tp50_sl25_t900      low_fee1_slip1 exhaustion_after_burst       4        0.001398  0.500000      10.995650          0.005590               0.700971
BTCUSDC   180s     extreme_99 tp80_sl40_t1800      low_fee1_slip1 exhaustion_after_burst       1        0.001245  1.000000            inf          0.001245               1.000000
BTCUSDC   180s     extreme_99  tp30_sl15_t300      low_fee1_slip1 exhaustion_after_burst       1        0.000974  1.000000            inf          0.000974               1.000000
SOLUSDC     5s     extreme_99 tp80_sl40_t1800      low_fee1_slip1      flow_continuation       1        0.000884  1.000000            inf          0.000884               1.000000
SOLUSDC     5s     extreme_99  tp50_sl25_t900      low_fee1_slip1 exhaustion_after_burst      25        0.000816  0.520000       1.967201          0.020393               0.076940
SOLUSDC     5s     extreme_99 tp80_sl40_t1800      low_fee1_slip1 exhaustion_after_burst      20        0.000797  0.600000       1.722677          0.015932               0.129380
BTCUSDC   180s     extreme_99  tp50_sl25_t900      low_fee1_slip1 exhaustion_after_burst       1        0.000744  1.000000            inf          0.000744               1.000000
BTCUSDC    60s      strict_95 tp80_sl40_t1800      low_fee1_slip1 exhaustion_after_burst      13        0.000677  0.615385       1.767608          0.008797               0.242787