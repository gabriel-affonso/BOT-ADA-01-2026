# Setup Definition Report

Fase: `diagnostic_meta_labeling_edge_research`.

## relative_momentum_btc_stable

Long only when BTC is stable and the asset shows positive relative strength.

Racional: If BTC is not forcing broad beta moves, relative strength plus volume can indicate asset-specific demand.

Condicoes:

- `btc_stable_flag == 1`
- `market_risk_off_flag == 0`
- `reversal_risk_flag == 0`
- `rel_return_vs_btc_5 > 0`
- `volume_zscore_20 > 0`
- `volatility_zscore_20 < 2.0`
- `liquidity_regime >= 1`

Eventos gerados: 13370

## risk_on_continuation

Long continuation during broad risk-on with positive local momentum.

Racional: Altcoin continuation is more plausible when BTC, ETH and breadth confirm the same direction.

Condicoes:

- `market_risk_on_flag == 1`
- `market_risk_off_flag == 0`
- `btc_adverse_jump_flag == 0`
- `cumulative_return_5 > 0`
- `rel_return_vs_btc_5 > -0.001`
- `market_positive_ratio_5 > 0.60`
- `liquidity_regime >= 1`

Eventos gerados: 91054

## post_jump_reversal_risk_avoid_long

Event where a positive asset jump with extreme volume/volatility may be a long entry to avoid unless meta-model confirms.

Racional: Post-jump exhaustion after extreme volume is often adverse for naive continuation entries.

Condicoes:

- `positive_jump_flag == 1`
- `reversal_risk_flag == 1`
- `volume_zscore_20 > 1.5`
- `volatility_zscore_20 > 1.0`
- `btc_adverse_jump_flag == 0`

Eventos gerados: 1347

## altcoin_catch_up

Long lagging asset when BTC/ETH and market breadth are positive but local volatility remains controlled.

Racional: In broad risk-on, lagging liquid alts can catch up if volume starts improving without extreme volatility.

Condicoes:

- `btc_cumulative_return_5 > 0`
- `eth_cumulative_return_5 > 0`
- `market_positive_ratio_5 > 0.60`
- `rel_return_vs_btc_5 < 0`
- `volume_zscore_20 > 0`
- `volatility_zscore_20 < 1.5`
- `market_risk_off_flag == 0`

Eventos gerados: 16115

