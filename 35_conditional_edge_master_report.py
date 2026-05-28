#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate Conditional Edge Discovery outputs into one executive report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from conditional_edge_utils import REPORT_DIR, write_report
from edge_research_utils import ensure_dir


def read_csv(name: str) -> pd.DataFrame:
    path = REPORT_DIR / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def top_rows(df: pd.DataFrame, label: str, n: int = 5) -> list[str]:
    if df.empty or "status" not in df.columns:
        return [f"{label}: no output found."]
    good = df[df["status"].astype(str).str.contains("GO|WATCH", regex=True, na=False)].copy()
    if good.empty:
        return [f"{label}: no GO/WATCH rows survived."]
    sort_cols = [c for c in ["expectancy", "profit_factor", "n_trades"] if c in good.columns]
    good = good.sort_values(sort_cols, ascending=False).head(n) if sort_cols else good.head(n)
    lines = [f"{label}: candidates requiring forward validation:"]
    for _, row in good.iterrows():
        ident = row.get("candidate_id", row.get("strategy", row.get("exit_variant", row.get("slice", "unknown"))))
        symbol = row.get("symbol", "")
        timeframe = row.get("timeframe", "")
        regime = row.get("regime", "")
        lines.append(
            f"- {row['status']} | {ident} {symbol} {timeframe} {regime} | trades={int(row.get('n_trades', 0))} exp={row.get('expectancy', 0):.6f} pf={row.get('profit_factor', 0):.3f} dd={row.get('max_drawdown', 0):.4f}"
        )
    return lines


def main() -> None:
    ensure_dir(REPORT_DIR)
    conditional = read_csv("conditional_edge_results.csv")
    meta = read_csv("meta_filter_results.csv")
    xsec = read_csv("cross_sectional_results.csv")
    exits = read_csv("dynamic_exit_results.csv")

    any_good = False
    for df in [conditional, meta, xsec, exits]:
        if not df.empty and "status" in df.columns and df["status"].astype(str).str.contains("GO|WATCH", regex=True, na=False).any():
            any_good = True

    lines = [
        "Conditional Edge Discovery - Master Report",
        "",
        "1. Existe algum edge invisivel detectado?",
        "Sim, apenas como descoberta exploratoria a validar em forward test." if any_good else "Nao. Nenhuma linha sobreviveu aos filtros conservadores como GO/WATCH.",
        "",
        "2. Onde o edge aparece?",
    ]
    lines.extend(top_rows(conditional, "Regime/filter", 3))
    lines.extend(top_rows(meta, "Meta-filter", 3))
    lines.extend(top_rows(xsec, "Cross-sectional ranking", 3))
    lines.extend(top_rows(exits, "Dynamic exits", 3))

    all_candidates = []
    for source, df in [("regime", conditional), ("meta_filter", meta), ("cross_sectional", xsec), ("dynamic_exit", exits)]:
        if df.empty or "status" not in df.columns:
            continue
        tmp = df[df["status"].astype(str).str.contains("GO|WATCH", regex=True, na=False)].copy()
        if tmp.empty:
            continue
        tmp["edge_source"] = source
        all_candidates.append(tmp)
    if all_candidates:
        combined = pd.concat(all_candidates, ignore_index=True, sort=False)
        combined = combined.sort_values(["expectancy", "profit_factor", "n_trades"], ascending=False)
        best = combined.iloc[0]
        candidate_name = best.get("candidate_id", best.get("strategy", best.get("exit_variant", best.get("slice", "unknown"))))
        status = str(best.get("status", "WATCH"))
    else:
        best = None
        candidate_name = "none"
        status = "REJECT"

    lines.extend(
        [
            "",
            "3. Candidato mais promissor:",
            candidate_name,
            "",
            "4. Quantas trades ele tem?",
            str(int(best.get("n_trades", 0))) if best is not None else "0",
            "",
            "5. Resultado robusto ou concentrado?",
            (
                f"Concentracao top 5%={best.get('profit_concentration_top5_pct', 0):.3f}; expectancy sem melhores 5%={best.get('expectancy_without_top5_pct', 0):.6f}."
                if best is not None
                else "Nao aplicavel."
            ),
            "",
            "6. Sobrevive a custos?",
            "Todos os testes usam retorno liquido com custo padrao aproximado de 20 bps round-trip quando a simulacao reconstruiu trades; validar custos reais antes de producao.",
            "",
            "7. Sobrevive a pequenas mudancas de threshold?",
            "Ainda nao e confirmatorio. Esta fase penaliza especificidade, mas a robustez fina de threshold deve ser congelada e testada em periodo futuro.",
            "",
            "8. Explicacao operacional?",
            "Regimes e rankings usam variaveis observaveis antes da entrada: volatilidade, volume, BTC/ETH, forca relativa, liquidez, horario e estrutura de range/breakout.",
            "",
            "9. Decisao:",
            status,
            "",
            "10. Proximos passos:",
            "- Se houver WATCH/GO, congelar a especificacao exata e rodar forward test sem reotimizacao.",
            "- Comparar custo real, slippage e capacidade por par.",
            "- Exigir estabilidade em novo periodo temporal antes de habilitar capital real.",
            "- Se tudo for REJECT, nao ampliar TP/SL; melhorar dados de microestrutura e execucao antes de nova busca.",
            "",
            "Nota metodologica: estes resultados sao descoberta exploratoria. Validacao confirmatoria exige periodo unseen posterior ao congelamento da hipotese.",
        ]
    )
    write_report(REPORT_DIR / "CONDITIONAL_EDGE_MASTER_REPORT.txt", lines)


if __name__ == "__main__":
    main()
