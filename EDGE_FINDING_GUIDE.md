# Edge Finding Strategy - Execution Guide

## Quick Start (TL;DR)

Se você quer encontrar edge AGORA, execute isto:

```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 25_orchestrate_edge_finding.py
```

Isto vai:
1. Rodar todos os 4 scripts de busca de edge
2. Consolidar resultados
3. Gerar relatório executivo em: `reports/EDGE_FINDING_EXECUTIVE_REPORT.txt`

**Tempo:** ~15-30 minutos
**Saída:** Um relatório claro que diz EXATAMENTE se há edge e o quê fazer

---

## Overview

Quatro scripts foram criados para encontrar edge de forma rigorosa e criativa, mais um orquestrador:

1. **21_find_edge_rigorous_multitimeframe.py** — Validação rigorosa com critérios duros
2. **22_creative_edge_search.py** — Busca criativa com hyperparâmetros e estratégias alternativas
3. **23_cross_timeframe_ensemble.py** — Ensemble entre múltiplos timeframes
4. **24_statistical_edge_finder.py** — Busca via estatísticas robustas e padrões simples
5. **25_orchestrate_edge_finding.py** — Orquestra todos os 4 scripts e gera relatório consolidado

## O Que Cada Script Faz

### Script 21: Rigorous Multitimeframe Validation

**Objetivo:** Encontrar edge que REALMENTE sustenta fora da amostra.

**O que faz:**
- Carrega todos os datasets 3m, 5m, 15m e variantes com contexto
- Roda walk-forward com validação estrita
- Aplica critérios duros (Expectancy > 0.0001, PF > 1.05, Min trades > 50, etc)
- Valida os motifs que resistiram no scan (XRPUSDC regime_filter, ADAUSDC breakout_volatility, etc)
- Gera relatório com recomendações PASS/WATCH/REJECT

**Como rodar:**
```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 21_find_edge_rigorous_multitimeframe.py
```

**Tempo esperado:** ~2-5 minutos

**Saída:**
- `reports/edge_search_rigorous_results.csv` — Todas as combinações testadas
  - Colunas: `dataset_id`, `oos_expectancy`, `oos_pf`, `oos_auc`, `recommendation`, `reasons`
- Log em stdout mostrando candidatos que passaram

**Como interpretar:**
- `recommendation = PASS`: Espectativa > 0.0005 + todos critérios duros
- `recommendation = WATCH`: Espectativa > 0.0002 + maioria dos critérios  
- `recommendation = REJECT`: Não passou nos critérios duros

→ Se houver PASS ou WATCH, você tem um candidato real para explorar

### Script 22: Creative Edge Search

**Objetivo:** Testar estratégias alternativas que o baseline pode ter perdido.

**O que faz:**
- Testa diferentes seletores de threshold (expectancy, Sharpe, precision-based)
- Testa hyperparâmetros XGBoost variados (não só default)
- Testa ensemble voting entre múltiplas configurações
- Para cada dataset, tenta 3 configurações diferentes de label

**Como rodar:**
```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 22_creative_edge_search.py
```

**Tempo esperado:** ~3-8 minutos (depende do número de datasets)

**Saída:**
- `reports/creative_edge_search_results.csv` — Estratégias por tipo
  - Colunas: `dataset`, `label_config`, `strategy` (threshold_expectancy, threshold_sharpe, ensemble, etc), `expectancy`, `profit_factor`
- Log mostrando top estratégias

**Como interpretar:**
- Procure por expectancias positivas + PF > 1.0
- "ensemble" é a estratégia mais robusta (menos overfit)
- Se uma estratégia tem muito melhor performance que outras, pode indicar overfitting

→ Se encontrar ensemble com exp > 0.0002, teste no script 21 com critérios duros

### Script 23: Cross-Timeframe Ensemble

**Objetivo:** Encontrar edge que EMERGE da combinação de timeframes, não em um só.

**O que faz:**
- Carrega dados 1m, 5m, 15m para cada par
- Alinha indices (válidos em todos os 3 timeframes)
- Treina modelos independentes para cada timeframe
- Combina previsões via:
  - Averaging (média de probabilidades)
  - Voting (votação de sinais)
  - Weighted by AUC (ponderado pela performance individual)
- Mede "consensus strength" (quando todos os modelos concordam)

**Como rodar:**
```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 23_cross_timeframe_ensemble.py
```

**Tempo esperado:** ~5-10 minutos

**Saída:**
- `reports/cross_timeframe_ensemble_results.csv` — Resultados de combinações
  - Colunas: `pair`, `timeframes`, `ensemble_exp`, `ensemble_pf`, `ensemble_auc`, `consensus_strength`, `recommendation`
- Log mostrando top combinações

**Como interpretar:**
- `consensus_strength > 0.7`: Modelos concordam frequentemente (mais robusto)
- `recommendation = PASS`: Exp > 0.0002 + PF > 1.05 + AUC > 0.52
- Se ensemble é muito melhor que individuais, indica que há complementaridade

→ Se encontrar PASS, é um candidato muito promissor (combina informação de múltiplas escalas)

### Script 24: Statistical Edge Finder

**Objetivo:** Encontrar edge através de padrões estatísticos e regimes simples, não ML complexo.

**O que faz:**
- Testa mean reversion (preços revertém à média mais que aleatório?)
- Testa momentum (movimentos forte continuam?)
- Testa efeito de volatilidade (alto vol vs baixo vol)
- Testa efeito de hora do dia (certas horas são melhores?)
- Testa efeito de nível de preço (certos ranges têm mais edge?)
- Testa efeito de volume
- Testa estratégias simples de threshold em features

**Como rodar:**
```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 24_statistical_edge_finder.py
```

**Tempo esperado:** ~2-4 minutos

**Saída:**
- `reports/statistical_edge_findings.csv` — Estatísticas para cada dataset
  - Colunas: Mean reversion p-value, momentum effect, hour effect, volume effect, etc
- Log mostrando datasets com padrões significativos

**Como interpretar:**
- `mean_reversion_pval < 0.05`: Reversão significativa (achado real)
- `momentum_effect > 0.05`: Momentum forte
- `hour_spread > 0.05`: Diferença entre melhor/pior hora é material
- `best_simple_exp > 0.0001`: Estratégia simples de threshold encontrou algo

→ Se múltiplas estatísticas são significativas, indica robustez

### Script 25: Orchestrate Edge Finding

**Objetivo:** Executar todos os 4 scripts e gerar relatório consolidado mostrando consenso.

**O que faz:**
- Roda scripts 21, 22, 23, 24 em sequência
- Consolida resultados em uma tabela master
- Identifica candidatos que passaram em MÚLTIPLOS métodos (alta confiança)
- Gera Executive Report com recomendações claras

**Como rodar:**
```bash
cd "/Users/gabriel.affonso/Documents/BOT/BOT ADA 01"
python3 25_orchestrate_edge_finding.py
```

**Tempo esperado:** ~15-30 minutos (roda todos os 4 scripts)

**Saída:**
- `reports/CONSOLIDATED_EDGE_CANDIDATES.csv` — Tabela master com:
  - Qual método passou cada candidato
  - Número de métodos que passaram
  - Expectancy máxima entre todos os métodos
  - Sorted por consenso + expectancy
- `reports/EDGE_FINDING_EXECUTIVE_REPORT.txt` — Relatório legível
  - Summary de resultados
  - Top 20 candidatos
  - Consenso winners (3+ métodos)
  - Próximos passos recomendados

**Como interpretar:**
- Candidato com `num_methods_passed = 4`: MUITO robusto (passou em todos os 4 métodos!)
- Candidato com `num_methods_passed = 3`: Robusto (achou consenso)
- Candidato com `num_methods_passed = 2`: Interessante (dois ângulos diferentes confirmam)
- Candidato com `num_methods_passed = 1`: Especulativo (só um método)

→ Foco em `num_methods_passed >= 2`. Ignore candidatos com apenas 1 método.

## Ordem de Execução Recomendada

### OPÇÃO A: Executar Tudo de Uma Vez (RECOMENDADO)

```bash
python3 25_orchestrate_edge_finding.py
```

Isso roda scripts 21, 22, 23, 24 em sequência e gera:
- `CONSOLIDATED_EDGE_CANDIDATES.csv` — Todos os candidatos com consenso
- `EDGE_FINDING_EXECUTIVE_REPORT.txt` — Relatório executivo pronto

**Tempo:** ~15-30 minutos
**Saída:** 1 relatório claro com top recommendations

---

### OPÇÃO B: Executar Um Script Por Vez (Para Debug/Exploração)

```
1. Execute 21_find_edge_rigorous_multitimeframe.py PRIMEIRO
   ↓ Verifique se há PASS/WATCH
   
2. Se há PASS em 21:
   → Foco: refinar o candidato e validar em dados frescos
   
3. Se há WATCH em 21 mas nenhum PASS:
   → Execute 22_creative_edge_search.py
   → Teste estratégias alternativas
   
4. Se 22 também não encontra nada concreto:
   → Execute 23_cross_timeframe_ensemble.py
   → Talvez o edge esteja em combinações
   
5. Se 23 também falha:
   → Execute 24_statistical_edge_finder.py
   → Busque por padrões estatísticos simples
   
6. Se nenhum dos 4 encontra edge real:
   → Conclusão: setup atual não tem edge tradeable fora da amostra
   → Próximos passos: mudar features, mudar pares, ou aceitar que não há edge
```

## Critérios Duros do Script 21

Estes são aplicados no holdout (fora da amostra):

| Critério | Valor | Significado |
|----------|-------|-------------|
| `net_expectancy` | > 0.0001 | Deve bater custos + slippage |
| `profit_factor` | > 1.05 | Brutal: 5% acima do break-even |
| `win_rate` | > 0.50 | Mínimo: 50% de acertos |
| `max_drawdown_pct` | < 0.15 | Máx 15% drawdown |
| `folds_positive` | > 60% | Maioria dos folds positivos |
| `min_oos_auc` | > 0.52 | Apenas ligeiramente melhor que aleatório |
| `min_oos_trades` | > 50 | Amostra mínima |

**Filosofia:** Esses critérios são MUITO duros. Se passar, provavelmente há algo real.

## O Que Fazer Com Cada Resultado

### Cenário A: Script 21 encontra PASS

```
→ Candidato: [DATASET] com [LABEL_CONFIG]
→ OOS Expectancy: [EXP], PF: [PF], AUC: [AUC]

Próximos passos:
1. Salve as previsões OOS e o modelo
2. Valide em 100+ candles novos (dados frescos)
3. Se mantém expectancy > 0.0001: candid validado
4. Então: backtest com slippage/commissions realistas
5. Se sobrevive: está pronto para trading
```

### Cenário B: Script 21 encontra WATCH

```
→ Candidato está perto. Próximos passos:

1. Anote quais folds foram positivos (70-80% dela)
2. Aumentar n_folds de 22 para 50+
3. Testar threshold estabilidade (muda muito entre folds?)
4. Se threshold estável + exp próxima de 0.00015: pode estar viável
5. Senão: descarte e passe para candidato seguinte
```

### Cenário C: Nenhum script encontra PASS

```
→ Conclusão: Não há edge tradeable no setup atual com esses critérios.

Opções:
1. Relaxar critérios? (não recomendado, é ilusão)
2. Explorar features novas?
3. Testar pares/timeframes diferentes?
4. Considerar que o edge está em regime/seasonality específica?
5. Aceitar: "Este sistema não tem edge real fora da amostra"
```

## Debug / Troubleshooting

### Script roda muito lentamente

```bash
# Opção 1: Reduzir número de datasets no loop
# (edite a linha de seleção de datasets)

# Opção 2: Usar menos folds (troca: 22 → 10)
# (edite n_folds no script)
```

### Erro: "Model columns not found"

```bash
# Verifique que existe: data/labels/[pair]_[timeframe]_model_columns.txt
# Se não existe, rode antes: 02_build_features.py ou 03_build_labels.py
```

### Erro: "Dataset too small"

```bash
# Alguns datasets têm poucos trades válidos
# Script vai skipá-los automaticamente
# Verifique reports/ para ver qual foi processado
```

### Resultado muito negativo

```bash
# Pode ser esperado! A maioria dos setups não tem edge real.
# Se todos os 3 scripts retornam expectancy < -0.0005:
# → Setup provavelmente não funciona
# → Mude features, pairs, ou timeframes
```

## Como Salvar um Candidato Aprovado

Quando você encontra um que passou em 21 com PASS:

```python
# Salve a configuração vencedora:
candidate = {
    "dataset_id": "XRPUSDC_5m_tp050_sl025_h30",
    "strategy": "xgboost_wf_regime_filter",
    "oos_expectancy": 0.000567,
    "oos_pf": 1.23,
    "oos_auc": 0.548,
    "threshold": 0.47,
    "n_folds": 22,
    "xgb_params": {
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 100,
    },
    "status": "VALIDATED_OOS",
    "ready_for_live": False,  # Precisa validar em dados frescos
}

# Salve em: configs/validated_candidates.yaml
```

Depois, crie um script de "live forward test" para validar em dados new antes de fazer live trading.

## Resumo Executivo

| Script | Foco | Tempo | Procure por |
|--------|------|-------|------------|
| 21 | Rigor | 2-5m | PASS / WATCH |
| 22 | Criatividade | 3-8m | Ensemble com exp > 0.0002 |
| 23 | Combinação | 5-10m | Consensus > 0.7 + PASS |
| 24 | Estatística | 2-4m | P-value < 0.05 + simple strategy exp > 0.0001 |
| 25 | Orquestração | 15-30m | CONSOLIDATED_EDGE_CANDIDATES.csv + EXECUTIVE_REPORT.txt |

**Recomendação:** Comece com script 25. Se encontrar consenso (2+ métodos), refine com scripts individuais.

Melhor do que tentar forçar um candidato fraco é:
1. Aceitar que esse período/setup não tem edge
2. Mudar features/pares/timeframes
3. Explorar novos domínios de estratégia

