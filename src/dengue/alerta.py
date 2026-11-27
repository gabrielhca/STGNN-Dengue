"""O modelo serve como alerta de surto? Análise descritiva, que não muda nenhuma decisão.

    python -m dengue.alerta              # validação, a partir de results/previsoes/

Tudo na escala **estadual**: a semana é de surto quando a média dos 79 municípios passa do
limiar (percentil 90 da média estadual do treino), a mesma definição das métricas. O modelo
"alerta" para uma semana-alvo quando a média estadual **prevista** passa do mesmo limiar.

Para cada horizonte h (a previsão feita h semanas antes):
- **sensibilidade**: das semanas de surto, quantas o modelo alertou;
- **precisão**: dos alertas, quantos eram mesmo surto (o resto é alarme falso);
- **início dos surtos**: em cada episódio (semanas de surto seguidas), se a primeira semana foi
  alertada com h semanas de antecedência.

Esta análise foi definida olhando só a validação, antes de abrir o teste.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dengue import dados, metricas

DIR_RESULTADOS = dados.RAIZ / "results"
MODELOS = ["d3", "poucas", "poucas_sem_grafo"]


def serie_persistencia(df: pd.DataFrame, particao: str = "validacao") -> pd.DataFrame:
    """Série estadual da persistência: a média estadual da última semana, repetida."""
    p = dados.preparar(df, "poucas", 4)[particao]
    S, H = p.datas_alvo.shape
    return pd.DataFrame(
        {
            "data_alvo": p.datas_alvo.ravel(),
            "h": np.tile(np.arange(1, H + 1), S),
            "real": p.y_bruto.mean(axis=-1).ravel(),
            "previsto": np.repeat(p.ultima_taxa.mean(axis=-1), H),
        }
    )


def por_horizonte(serie: pd.DataFrame, limiar: float) -> pd.DataFrame:
    """Acertos, alarmes falsos, perdas, sensibilidade e precisão por horizonte."""
    linhas = []
    for h, g in serie.groupby("h"):
        g = g.drop_duplicates("data_alvo")  # cada semana-alvo conta uma vez por horizonte
        surto, alerta = g["real"] > limiar, g["previsto"] > limiar
        acertos = int((surto & alerta).sum())
        linhas.append(
            {
                "h": h,
                "semanas_surto": int(surto.sum()),
                "alertas": int(alerta.sum()),
                "acertos": acertos,
                "alarmes_falsos": int((~surto & alerta).sum()),
                "surtos_perdidos": int((surto & ~alerta).sum()),
                "sensibilidade": acertos / surto.sum() if surto.any() else np.nan,
                "precisao": acertos / alerta.sum() if alerta.any() else np.nan,
            }
        )
    return pd.DataFrame(linhas)


def episodios(serie: pd.DataFrame, limiar: float) -> pd.DataFrame:
    """Episódios de surto: blocos de semanas seguidas com a média estadual real acima do limiar.

    `ja_comecou` marca o episódio que já estava em curso na primeira semana da partição (o
    início dele não pode ser avaliado).
    """
    real = serie.drop_duplicates("data_alvo").set_index("data_alvo")["real"].sort_index()
    surto = (real > limiar).to_numpy()
    blocos = []
    i = 0
    while i < len(surto):
        if surto[i]:
            j = i
            while j + 1 < len(surto) and surto[j + 1]:
                j += 1
            blocos.append(
                {
                    "inicio": real.index[i],
                    "fim": real.index[j],
                    "semanas": j - i + 1,
                    "ja_comecou": i == 0,
                }
            )
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(blocos)


def inicio_alertado(serie: pd.DataFrame, eps: pd.DataFrame, limiar: float) -> pd.DataFrame:
    """Para cada episódio e horizonte: a primeira semana do surto foi alertada?

    Episódios que já estavam em curso no começo da partição ficam de fora.
    """
    linhas = []
    for _, ep in eps[~eps["ja_comecou"]].iterrows():
        linha = {"inicio": ep["inicio"]}
        for h, g in serie.groupby("h"):
            alvo = g[g["data_alvo"] == ep["inicio"]]
            linha[f"h{h}"] = float((alvo["previsto"] > limiar).any()) if len(alvo) else np.nan
        linhas.append(linha)
    return pd.DataFrame(linhas)


def analisar(
    df: pd.DataFrame,
    dir_resultados: str | Path = DIR_RESULTADOS,
    modelos=MODELOS,
    seeds=(0, 1, 2),
    particao: str = "validacao",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devolve (alerta por horizonte, episódios, início alertado), com todos os modelos."""
    limiar = metricas.limiar_surto(dados.taxa_treino(df))
    series = {("persistencia", 0): serie_persistencia(df, particao)}
    for m in modelos:
        for s in seeds:
            caminho = Path(dir_resultados) / "previsoes" / f"{m}_s{s}_{particao}.csv"
            series[(m, s)] = pd.read_csv(caminho, parse_dates=["data_alvo"])
    series[("persistencia", 0)]["data_alvo"] = pd.to_datetime(
        series[("persistencia", 0)]["data_alvo"]
    )

    eps = episodios(series[("persistencia", 0)], limiar)
    tabelas, inicios = [], []
    for (m, s), serie in series.items():
        tabelas.append(por_horizonte(serie, limiar).assign(modelo=m, seed=s))
        inicios.append(inicio_alertado(serie, eps, limiar).assign(modelo=m, seed=s))
    return pd.concat(tabelas), eps, pd.concat(inicios)


def series_medias(
    df: pd.DataFrame,
    dir_resultados: str | Path = DIR_RESULTADOS,
    modelos=MODELOS,
    seeds=(0, 1, 2),
    particao: str = "validacao",
) -> pd.DataFrame:
    """Série estadual prevista (média das seeds) de cada modelo, com a real e a persistência.

    Uma linha por (data-alvo, h); uma coluna por modelo.
    """
    base = serie_persistencia(df, particao).rename(columns={"previsto": "persistencia"})
    base["data_alvo"] = pd.to_datetime(base["data_alvo"])
    for m in modelos:
        prev = [
            pd.read_csv(
                Path(dir_resultados) / "previsoes" / f"{m}_s{s}_{particao}.csv",
                parse_dates=["data_alvo"],
            ).set_index(["data_alvo", "h"])["previsto"]
            for s in seeds
        ]
        base = base.join(pd.concat(prev, axis=1).mean(axis=1).rename(m), on=["data_alvo", "h"])
    return base


def resumir(tabela: pd.DataFrame) -> pd.DataFrame:
    """Média entre seeds por (modelo, h); a persistência tem uma linha só."""
    colunas = [
        "alertas",
        "acertos",
        "alarmes_falsos",
        "surtos_perdidos",
        "sensibilidade",
        "precisao",
    ]
    ordem = ["persistencia", *MODELOS]
    resumo = tabela.groupby(["modelo", "h"])[["semanas_surto", *colunas]].mean()
    return resumo.reindex(ordem, level="modelo")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Análise de alerta de surto na validação.")
    parser.add_argument("--resultados", default=DIR_RESULTADOS)
    args = parser.parse_args(argv)
    df = dados.carregar_tabela()
    tabela, eps, inicios = analisar(df, args.resultados)
    destino = Path(args.resultados) / "tabelas"
    destino.mkdir(parents=True, exist_ok=True)
    resumo = resumir(tabela)
    resumo.round(3).to_csv(destino / "alerta_validacao.csv")
    inicios.to_csv(destino / "alerta_inicios_validacao.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(
            f"limiar de surto (média estadual): {metricas.limiar_surto(dados.taxa_treino(df)):.3f}"
        )
        print("\nEpisódios de surto na validação:\n", eps.to_string(index=False))
        print("\nAlerta por horizonte (média das seeds):\n", resumo.round(2).to_string())
        print(
            "\nInício de cada surto alertado (fração das seeds):\n",
            inicios.groupby(["modelo", "inicio"])[["h1", "h2", "h3", "h4"]].mean().to_string(),
        )


if __name__ == "__main__":
    main()
