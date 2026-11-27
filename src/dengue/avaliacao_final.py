"""Avaliação final no teste (2016 a 2021): **uma única vez**.

    python -m dengue.avaliacao_final

Modelos: a persistência, o D3 (ponto de partida), o modelo final da escada e o modelo final
sem grafo. Os modelos treinados **não são retreinados**: os pesos vêm de `results/modelos/`
(gerados por `python -m dengue.previsoes`, que confere o MAE da validação).

A trava: antes de olhar o teste, o script grava `results/teste/ABERTO.txt`. Se esse arquivo já
existe, ele se recusa a rodar. Assim o teste não pode ser aberto de novo, nem por engano.

Saídas em `results/teste/`: as métricas por modelo e seed, a tabela média ± desvio, o MAE por
horizonte e a mesma análise de alerta da validação. As séries estaduais previstas vão para
`results/previsoes/<id>_s<seed>_teste.csv`.
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

from dengue import alerta, baselines, dados, escada, experimento, metricas, previsoes

DIR_RESULTADOS = dados.RAIZ / "results"
CONFIGS = {
    "d3": dados.RAIZ / "configs" / "passo0" / "d3.yaml",
    "poucas": dados.RAIZ / "configs" / "passo2b" / "poucas.yaml",
    "poucas_sem_grafo": dados.RAIZ / "configs" / "passo3" / "poucas_sem_grafo.yaml",
}


class TesteJaAberto(RuntimeError):
    """O teste já foi usado uma vez."""


def abrir_trava(dir_resultados: Path) -> Path:
    """Grava a trava ou levanta `TesteJaAberto` se ela já existe."""
    trava = Path(dir_resultados) / "teste" / "ABERTO.txt"
    if trava.exists():
        raise TesteJaAberto(
            f"O teste já foi aberto ({trava.read_text(encoding='utf-8').strip()}). "
            "Ele é usado uma única vez; os resultados estão em results/teste/."
        )
    trava.parent.mkdir(parents=True, exist_ok=True)
    trava.write_text(f"aberto em {datetime.now():%Y-%m-%d %H:%M}\n", encoding="utf-8")
    return trava


def _carregar_modelo(cfg, df, seed, dir_resultados: Path) -> torch.nn.Module:
    caminho = dir_resultados / "modelos" / f"{cfg.id}_s{seed}.pt"
    if not caminho.exists():
        raise FileNotFoundError(
            f"Pesos ausentes: {caminho}. Rode `python -m dengue.previsoes` antes do teste."
        )
    experimento.fixar_seed(seed)
    modelo = experimento.criar_modelo(cfg, df)
    modelo.load_state_dict(torch.load(caminho))
    return modelo.eval()


def avaliar(
    df: pd.DataFrame | None = None,
    dir_resultados: str | Path = DIR_RESULTADOS,
    seeds=(0, 1, 2),
) -> pd.DataFrame:
    """Roda o teste uma vez. Devolve as métricas por (modelo, seed)."""
    dir_resultados = Path(dir_resultados)
    df = dados.carregar_tabela() if df is None else df
    cfgs = {i: experimento.carregar_config(c) for i, c in CONFIGS.items()}
    for cfg in cfgs.values():  # falha antes da trava se faltar algum peso
        for s in seeds:
            if not (dir_resultados / "modelos" / f"{cfg.id}_s{s}.pt").exists():
                _carregar_modelo(cfg, df, s, dir_resultados)
    abrir_trava(dir_resultados)

    limiar = metricas.limiar_surto(dados.taxa_treino(df))
    linhas = [{"id": "persistencia", "seed": 0, **baselines.avaliar(df, "teste")}]
    linhas[0].pop("config")
    for i, cfg in cfgs.items():
        p_teste = dados.preparar(df, cfg.entradas, cfg.w)["teste"]
        for s in seeds:
            y_hat = experimento.prever(_carregar_modelo(cfg, df, s, dir_resultados), p_teste)
            linhas.append({"id": i, "seed": s, **metricas.resumo(p_teste.y_bruto, y_hat, limiar)})
            destino = dir_resultados / "previsoes" / f"{i}_s{s}_teste.csv"
            previsoes.serie_estadual(p_teste, y_hat).to_csv(destino, index=False)

    saida = dir_resultados / "teste"
    exp = pd.DataFrame(linhas)
    exp.to_csv(saida / "metricas_por_seed.csv", index=False)
    tabela = escada.resumir(exp, ["persistencia", *cfgs], escada.METRICAS + escada.HORIZONTES)
    tabela.round(5).to_csv(saida / "tabela_teste.csv")

    tab_alerta, eps, inicios = alerta.analisar(df, dir_resultados, particao="teste")
    alerta.resumir(tab_alerta).round(3).to_csv(saida / "alerta_teste.csv")
    eps.to_csv(saida / "episodios_teste.csv", index=False)
    inicios.to_csv(saida / "alerta_inicios_teste.csv", index=False)
    return exp


def main(argv=None):
    parser = argparse.ArgumentParser(description="Avaliação única no teste.")
    parser.add_argument("--resultados", default=DIR_RESULTADOS)
    args = parser.parse_args(argv)
    avaliar(dir_resultados=args.resultados)
    tabela = pd.read_csv(Path(args.resultados) / "teste" / "tabela_teste.csv", index_col=0)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(escada.formatar(tabela).to_string())
        print()
        print(escada.formatar(tabela, escada.HORIZONTES).to_string())
        print()
        print(pd.read_csv(Path(args.resultados) / "teste" / "alerta_teste.csv").to_string())


if __name__ == "__main__":
    main()
