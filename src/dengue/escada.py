"""Tabelas de cada degrau da escada e a regra de decisão.

    python -m dengue.escada 1        # tabela e vencedora do passo 1
    python -m dengue.escada 2a

Regra de decisão (sempre na validação, 3 seeds; o teste nunca entra):
- vence o menor **MAE médio**;
- se a diferença para uma opção mais simples for menor que o maior desvio entre as duas, é
  empate, e fica a **mais simples**. "Mais simples" é a ordem de `ESCADA`: primeiro a opção
  do degrau anterior, depois as novas.
"""

import argparse
from pathlib import Path

import pandas as pd

from dengue import baselines, dados

DIR_RESULTADOS = dados.RAIZ / "results"

# Ids de cada degrau, da opção mais simples para a mais complexa
ESCADA = {
    "0": ["d3"],
    "1": ["d3", "d3_huber", "d3_tweedie"],
    # vencedora do passo 1 (Huber) "à mão" primeiro: é a do degrau anterior
    "2a": ["d3_huber", "cru_curto", "cru_longo"],
    # vencedora do 2a (cru curto) com menos variáveis: a mais simples vem primeiro
    "2b": ["poucas", "cru_curto"],
    # vencedora do 2b sem grafo; no empate fica a do degrau anterior (com grafo)
    "3": ["poucas", "poucas_sem_grafo"],
}
ROTULOS = {
    "persistencia": "Persistência (sem treino)",
    "d3": "D3: MSE em log1p",
    "d3_huber": "D3 com Huber (δ = 1)",
    "d3_tweedie": "D3 com Tweedie (p = 1,5)",
    "cru_curto": "Cru curto (10 variáveis, W = 4)",
    "cru_longo": "Cru longo (10 variáveis, W = 16)",
    "poucas": "Poucas (taxa e clima, W = 4)",
    "poucas_sem_grafo": "Poucas sem grafo (L~ = I)",
}
METRICAS = ["mae", "rmse", "mae_surto", "mae_calmaria", "vies_surto", "vies_calmaria"]
HORIZONTES = [f"mae_h{h}" for h in range(1, dados.H + 1)]


def resumir(exp: pd.DataFrame, ids: list[str], colunas: list[str]) -> pd.DataFrame:
    """Média e desvio (amostral, ddof = 1) entre seeds: uma linha por id, na ordem de `ids`."""
    faltando = set(ids) - set(exp["id"])
    if faltando:
        raise ValueError(f"Sem resultados para {sorted(faltando)}")
    grupos = exp[exp["id"].isin(ids)].groupby("id")
    tabela = pd.concat(
        [grupos[colunas].mean().add_suffix("_media"), grupos[colunas].std().add_suffix("_desvio")],
        axis=1,
    )
    ordem = [f"{c}_{s}" for c in colunas for s in ("media", "desvio")]
    return tabela.loc[ids, ordem].assign(n_seeds=grupos.size().loc[ids])


def decidir(tabela: pd.DataFrame, ordem: list[str]) -> tuple[str, str]:
    """Aplica a regra de decisão. Devolve (id vencedor, explicação em uma frase)."""
    mae, desvio = tabela["mae_media"], tabela["mae_desvio"]
    melhor = mae.loc[ordem].idxmin()
    for candidato in ordem:  # da mais simples para a mais complexa
        if candidato == melhor:
            return melhor, f"{melhor} tem o menor MAE médio ({mae[melhor]:.4f})"
        diferenca = mae[candidato] - mae[melhor]
        tolerancia = max(desvio[candidato], desvio[melhor])
        if diferenca < tolerancia:
            return candidato, (
                f"empate: {candidato} fica {diferenca:.4f} acima de {melhor}, menos que o maior "
                f"desvio ({tolerancia:.4f}); fica {candidato}, que vem antes na ordem da escada "
                "(a mais simples ou a do degrau anterior)"
            )
    raise AssertionError("inalcançável: o melhor está sempre em `ordem`")


def tabela_passo(
    passo: str, dir_resultados: str | Path = DIR_RESULTADOS, df: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, str, str]:
    """Tabela do degrau (com a persistência na primeira linha), vencedora e explicação."""
    ids = ESCADA[passo]
    exp = pd.read_csv(Path(dir_resultados) / "experimentos.csv")
    tabela = resumir(exp, ids, METRICAS + HORIZONTES)
    vencedora, motivo = decidir(tabela, ids)

    df = dados.carregar_tabela() if df is None else df
    pers = baselines.avaliar(df, "validacao")
    linha_pers = pd.DataFrame(
        {f"{c}_media": [pers[c]] for c in METRICAS + HORIZONTES}, index=["persistencia"]
    )
    tabela = pd.concat([linha_pers, tabela])
    tabela.index.name = "id"
    return tabela, vencedora, motivo


def formatar(tabela: pd.DataFrame, colunas: list[str] = METRICAS) -> pd.DataFrame:
    """Tabela legível: cada métrica como "média ± desvio" (só a média na persistência)."""
    saida = pd.DataFrame(index=[ROTULOS.get(i, i) for i in tabela.index])
    for c in colunas:
        media, desvio = tabela[f"{c}_media"].to_numpy(), tabela[f"{c}_desvio"].to_numpy()
        saida[c] = [
            f"{m:.4f}" if pd.isna(d) else f"{m:.4f} ± {d:.4f}"
            for m, d in zip(media, desvio, strict=True)
        ]
    return saida


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tabela e vencedora de um degrau da escada.")
    parser.add_argument("passo", choices=sorted(ESCADA))
    parser.add_argument("--resultados", default=DIR_RESULTADOS)
    args = parser.parse_args(argv)
    tabela, vencedora, motivo = tabela_passo(args.passo, args.resultados)
    destino = Path(args.resultados) / "tabelas"
    destino.mkdir(parents=True, exist_ok=True)
    tabela.round(5).to_csv(destino / f"passo_{args.passo}.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(formatar(tabela).to_string())
        print()
        print(formatar(tabela, HORIZONTES).to_string())
    print(f"\nVencedora do passo {args.passo}: {vencedora} ({motivo})")


if __name__ == "__main__":
    main()
