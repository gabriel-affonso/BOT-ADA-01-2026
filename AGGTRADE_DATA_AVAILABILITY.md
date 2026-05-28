# AggTrade Data Availability

Data da verificacao: 2026-05-26.

Fontes principais consultadas:

- Binance Spot REST API docs: https://github.com/binance/binance-spot-api-docs/blob/master/rest-api.md
- Binance Spot websocket stream docs: https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md
- Binance market-data-only FAQ: https://github.com/binance/binance-spot-api-docs/blob/master/faqs/market_data_only.md
- Binance public historical data: https://github.com/binance/binance-public-data

## Resumo

Para esta linha de pesquisa, os dados gratuitos e suficientes sao:

- `GET /api/v3/aggTrades`: historico incremental de aggregate trades.
- `GET /api/v3/trades`: trades recentes publicos.
- `GET /api/v3/historicalTrades`: trades historicos, mas com API key segundo a documentacao principal da API Spot.
- `<symbol>@aggTrade` websocket: fluxo realtime de aggregate trades.
- `GET /api/v3/klines`: apoio para contexto/checagem, nao como fonte principal.
- Binance Vision zip files: arquivos historicos publicos de `aggTrades`, `trades` e `klines`, por dia ou mes.

## Endpoints e uso recomendado

| Fonte | Gratuito | API key | Historico | Backtest | Paper/forward | Observacoes |
| --- | --- | --- | --- | --- | --- | --- |
| `GET /api/v3/aggTrades` | Sim | Nao, quando usado via market-data-only/data-api | Desde listagem do simbolo via paginacao por tempo ou `fromId` | Sim | Apenas polling, nao ideal | Limite maximo de 1000 registros por chamada; peso documentado atual: 4 na API principal. |
| Binance Vision `spot/daily/aggTrades` | Sim | Nao | Arquivos diarios/mensais | Sim, preferencial para backfill | Nao realtime | Dados diarios geralmente ficam disponiveis no dia seguinte; mensais na primeira segunda-feira do mes. |
| `GET /api/v3/trades` | Sim | Nao via market-data-only | Recentes apenas | Nao para backtest longo | Sim, fallback pontual | Limite maximo 1000; peso documentado atual: 25. |
| `GET /api/v3/historicalTrades` | Sim | Sim na API principal | Historico por `fromId` | Sim, mas menos prioritario | Nao necessario | Peso documentado atual: 25; usar Binance Vision ou `aggTrades` antes. |
| `<symbol>@aggTrade` websocket | Sim | Nao | Realtime apenas | Nao sozinho | Sim, preferencial | Real-time; conexao valida por 24h; max 1024 streams por conexao. |
| `GET /api/v3/klines` | Sim | Nao via market-data-only | Historico por REST e Vision | Apoio | Apoio | Nao deve ser a fonte principal desta pesquisa. |

## Limites importantes

- As respostas REST publicas usam timestamps em milissegundos por padrao. Binance tambem documenta suporte a microsegundos via header/parametros; nos arquivos Binance Vision, Spot a partir de 2025 pode vir em microsegundos.
- O endpoint market-data-only `https://data-api.binance.vision` nao exige autenticacao e lista `aggTrades`, `trades`, `klines` e outros endpoints publicos.
- O websocket market-data-only `wss://data-stream.binance.vision` nao exige autenticacao e nao suporta User Data Streams.
- Websocket:
  - streams usam simbolos em minusculo;
  - uma conexao vale por ate 24 horas;
  - o servidor envia ping a cada 20 segundos e desconecta se nao receber pong dentro de 1 minuto;
  - limite de 5 mensagens de entrada por segundo por conexao;
  - limite de 1024 streams por conexao;
  - limite de 300 tentativas de conexao a cada 5 minutos por IP.
- REST:
  - `429` indica rate limit;
  - repetidos `429` sem backoff podem gerar ban HTTP `418`;
  - limites sao por IP, nao apenas por API key.

## Estrategia de coleta

1. Backfill inicial:
   - usar `61_download_historical_aggtrades.py` com `--source vision_then_rest`;
   - priorizar `SOLUSDC` e `BTCUSDC`;
   - salvar em `data/aggtrades/raw/symbol=<SYMBOL>/date=<YYYY-MM-DD>/aggtrades.parquet`.

2. Coleta realtime:
   - usar `60_collect_aggtrades_ws.py`;
   - flush em parquet a cada N linhas ou segundos;
   - deduplicar por `aggregate_trade_id`;
   - registrar gaps por simbolo.

3. Validacao:
   - verificar gaps em `data/aggtrades/reports/*gap_report.csv`;
   - rejeitar periodos com gaps relevantes para backtest de microestrutura;
   - rodar backtest apenas em periodos com coleta consistente.

