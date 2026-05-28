# AggTrade Flow Strategy Plan

## Objetivo

Criar uma frente de pesquisa diferente da abordagem OHLCV/cross-market anterior, usando o fluxo de negocios executados como fonte principal de informacao. A hipotese e que candles agregados perdem informacao sobre:

- direcao da agressao;
- intensidade e aceleracao do fluxo;
- concentracao de negocios grandes;
- exaustao apos bursts;
- absorcao inferida por fluxo agressor extremo sem deslocamento proporcional de preco;
- resposta imediata do preco apos desequilibrios.

O objetivo nao e prometer lucro. O objetivo e construir um pipeline simples, auditavel e executavel para testar se existe edge liquido de curtissimo prazo.

## Dados

Simbolos iniciais:

- Prioridade: `SOLUSDC`, `BTCUSDC`.
- Expansao: `ETHUSDC`, `XRPUSDC`, `ADAUSDC`, `DOGEUSDC`, `BNBUSDC`.

Estrutura:

```text
data/aggtrades/raw/
data/aggtrades/features/
data/aggtrades/labels/
data/aggtrades/reports/
```

Scripts:

- `60_collect_aggtrades_ws.py`: coleta realtime via websocket `aggTrade`.
- `61_download_historical_aggtrades.py`: backfill por Binance Vision e REST `aggTrades`.
- `62_build_aggtrade_features.py`: features em janelas de 5s, 10s, 30s, 60s e 180s.
- `63_build_aggtrade_labels.py`: labels de 30s, 60s, 180s e 300s.
- `64_backtest_aggtrade_flow_strategies.py`: backtest semi-event-driven.
- `65_analyze_aggtrade_results.py`: analise de robustez e relatorio.

## Interpretacao do agressor

Na Binance:

- `is_buyer_maker = true`: o comprador era maker; o vendedor foi taker; agressao vendedora.
- `is_buyer_maker = false`: o vendedor era maker; o comprador foi taker; agressao compradora.

Assim:

```text
buy_volume  = quantity se is_buyer_maker == false
sell_volume = quantity se is_buyer_maker == true
delta       = buy_volume - sell_volume
imbalance   = delta / total_volume
```

## Features

As janelas sao fechadas antes de qualquer entrada. As features minimas incluem:

- `total_volume`
- `buy_volume`
- `sell_volume`
- `delta_volume`
- `imbalance`
- `cvd`
- `cvd_slope`
- `trade_count`
- `buy_trade_count`
- `sell_trade_count`
- `avg_trade_size`
- `max_trade_size`
- `large_trade_count`
- `large_trade_volume`
- `price_change`
- `price_range`
- `volume_per_price_move`
- `delta_per_price_move`
- `absorption_score`
- `burst_score`
- `flow_acceleration`
- `imbalance_zscore`
- `volume_zscore`
- `trade_count_zscore`
- `rolling_volatility`
- `recent_high_breakout`
- `recent_low_breakout`
- `time_since_last_burst`
- `continuation_after_burst`

Os z-scores e quantis usam rolling windows deslocados com `shift(1)`, para evitar usar a propria janela do sinal como referencia historica.

## Familias de estrategia

### A. Flow continuation

Entrada long quando:

- delta comprador forte;
- imbalance acima do quantil historico;
- volume acima da media/quantil recente;
- preco rompe maxima recente ou mostra deslocamento favoravel;
- spread implicito por trades nao esta anormal.

Short teorico:

- condicoes simetricas para venda agressora e rompimento de minima;
- no spot, o backtest padrao registra como sinal rejeitado, nao como trade.

Saidas:

- take profit curto;
- stop loss curto;
- timeout;
- futura extensao: saida por reversao de delta em janela subsequente.

### B. Absorption reversal

Entrada long quando:

- ha forte agressao vendedora;
- sell volume/delta negativo e extremo;
- o preco nao cai proporcionalmente;
- `absorption_score` esta alto;
- aparece recuperacao curta ou delta menos negativo.

Interpretacao:

Venda agressiva pode estar sendo absorvida; se a pressao diminui, pode haver reversao curta.

### C. Exhaustion after burst

Entrada contraria quando:

- a janela anterior teve burst extremo de volume/trades em uma direcao;
- o preco perdeu continuidade;
- a janela atual mostra reducao da pressao agressora;
- para long spot, o caso inicial e exaustao de burst vendedor.

Uso adicional:

- detectar condicoes de saida ou filtro para evitar entrar em continuacao tarde demais.

## Labels

Horizontes:

- 30 segundos;
- 60 segundos;
- 180 segundos;
- 300 segundos.

Labels:

- retorno futuro bruto;
- retorno futuro liquido;
- TP-before-SL;
- MFE;
- MAE;
- adverse selection em 5 segundos;
- se o preco move pelo menos X bps antes de mover -Y bps.

Custos:

- fee spot one-way;
- slippage one-way;
- comparacao por sensibilidade em `65_analyze_aggtrade_results.py`;
- nenhum edge bruto deve ser aceito se desaparecer apos custos.

## Backtest

O backtest usa trades brutos:

- sinal fecha em `window_end`;
- entrada ocorre no primeiro trade disponivel em ou apos `window_end`, com atraso opcional;
- TP/SL/timeout sao avaliados no fluxo de trades;
- fee e slippage sao debitados;
- uma posicao por simbolo/janela por padrao;
- sinais short teoricos sao registrados como rejeitados no spot;
- todos os trades e sinais rejeitados sao salvos.

Metricas:

- retorno bruto;
- retorno liquido;
- win rate;
- profit factor;
- max drawdown;
- numero de trades;
- retorno medio por trade;
- distribuicao por simbolo, janela, familia, split, mes e hora;
- sensibilidade a slippage.

## Controle de overfitting

Regras:

- comecar com tres familias interpretaveis;
- poucos parametros globais;
- usar splits temporais: treino, validacao, teste;
- escolher qualquer candidato apenas por treino/validacao;
- congelar candidato antes do teste final e do forward paper;
- testar robustez por simbolo, mes, hora, volatilidade, slippage 2x e atraso de execucao.

Rejeitar candidato se:

- so funciona em um simbolo;
- depende de poucos outliers;
- perde edge com slippage 2x;
- so aparece no teste apos muitas mudancas de regra;
- nao gera trades suficientes para inferencia minima.

## Workflow sugerido

Backfill pequeno:

```bash
python3 61_download_historical_aggtrades.py --symbols SOLUSDC,BTCUSDC --start 2026-05-01 --end 2026-05-07
```

Features:

```bash
python3 62_build_aggtrade_features.py --symbols SOLUSDC,BTCUSDC
```

Labels:

```bash
python3 63_build_aggtrade_labels.py --symbols SOLUSDC,BTCUSDC
```

Backtest:

```bash
python3 64_backtest_aggtrade_flow_strategies.py --symbols SOLUSDC,BTCUSDC
```

Analise:

```bash
python3 65_analyze_aggtrade_results.py
```

Forward collection:

```bash
python3 60_collect_aggtrades_ws.py --symbols SOLUSDC,BTCUSDC
```

