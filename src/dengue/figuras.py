"""Gráficos dos notebooks da escada. Só leem o que está em `results/` (nada é treinado aqui)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from dengue import dados, escada

DIR_LOGS = dados.RAIZ / "results" / "logs"
COR_PERSISTENCIA = "tab:gray"


def _rotulo(i: str) -> str:
    return escada.ROTULOS.get(i, i)


def barras(tabela: pd.DataFrame, metricas: dict[str, str], titulo: str = ""):
    """Um painel por métrica, uma barra por config (média ± desvio entre as seeds).

    `metricas` é {coluna: título do painel}. A persistência (sem desvio) fica em cinza.
    """
    fig, eixos = plt.subplots(1, len(metricas), figsize=(3.6 * len(metricas), 3.4), sharey=True)
    eixos = np.atleast_1d(eixos)
    cores = [
        COR_PERSISTENCIA if i == "persistencia" else f"C{k}" for k, i in enumerate(tabela.index)
    ]
    for ax, (m, nome) in zip(eixos, metricas.items(), strict=True):
        ax.barh(
            [_rotulo(i) for i in tabela.index],
            tabela[f"{m}_media"],
            xerr=tabela[f"{m}_desvio"].fillna(0),
            capsize=3,
            color=cores,
        )
        if tabela[f"{m}_media"].min() < 0:
            ax.axvline(0, color="k", lw=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(4))  # poucos números: não se sobrepõem
        ax.set_title(nome, fontsize=10)
    eixos[0].invert_yaxis()
    if titulo:
        fig.suptitle(titulo)
    fig.tight_layout()
    return fig


def por_horizonte(tabela: pd.DataFrame, titulo: str = "", rotulo_y: str = "MAE na validação"):
    """MAE por horizonte (h = 1 a 4), uma linha por config, com a faixa de ± desvio."""
    hs = np.arange(1, dados.H + 1)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for k, i in enumerate(tabela.index):
        media = tabela.loc[i, [f"mae_h{h}_media" for h in hs]].to_numpy(float)
        desvio = tabela.loc[i, [f"mae_h{h}_desvio" for h in hs]].to_numpy(float)
        cor = COR_PERSISTENCIA if i == "persistencia" else f"C{k}"
        estilo = "--" if i == "persistencia" else "-"
        ax.plot(hs, media, estilo, marker="o", color=cor, label=_rotulo(i))
        if not np.isnan(desvio).all():
            ax.fill_between(hs, media - desvio, media + desvio, color=cor, alpha=0.15)
    ax.set(xticks=hs, xlabel="semanas à frente (h)", ylabel=rotulo_y, title=titulo)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def curvas_validacao(ids: list[str], dir_logs: str | Path = DIR_LOGS, seeds=(0, 1, 2)):
    """Perda na validação por época (a própria perda de cada config), uma cor por config.

    As perdas têm escalas diferentes, então cada config ganha o próprio painel. O ponto marca a
    melhor época, cujos pesos são os usados nas métricas.
    """
    fig, eixos = plt.subplots(1, len(ids), figsize=(3.8 * len(ids), 3.2))
    eixos = np.atleast_1d(eixos)
    for k, (ax, i) in enumerate(zip(eixos, ids, strict=True)):
        for s in seeds:
            v = pd.read_csv(Path(dir_logs) / f"{i}_s{s}_val.csv")
            cor = f"C{k + 1}"  # mesma cor das barras (C0 é a persistência)
            ax.plot(v["epoca"], v["perda_val"], color=cor, alpha=0.4 + 0.2 * s, lw=1)
            melhor = v["perda_val"].idxmin()
            ax.plot(v.loc[melhor, "epoca"], v.loc[melhor, "perda_val"], "o", color=cor, ms=4)
        ax.set(title=_rotulo(i), xlabel="época", ylabel="perda na validação")
        ax.title.set_fontsize(10)
    fig.tight_layout()
    return fig


def sinais_treino(i: str, seed: int = 0, dir_logs: str | Path = DIR_LOGS):
    """Os sinais do treino que o executor registra: perda, ‖g‖ antes do clip, ‖θ‖ e η_t."""
    log = pd.read_csv(Path(dir_logs) / f"{i}_s{seed}.csv")
    paineis = {"perda": "perda no lote", "grad": "‖g‖ (antes do clip)", "theta": "‖θ‖", "lr": "η_t"}
    fig, eixos = plt.subplots(1, 4, figsize=(14, 2.8))
    for ax, (c, nome) in zip(eixos, paineis.items(), strict=True):
        ax.plot(log["passo"], log[c], color="C0")
        ax.set(title=nome, xlabel="passo")
    eixos[1].axhline(5.0, color="tab:red", ls="--", lw=0.8, label="clip = 5")
    eixos[1].legend(fontsize=8)
    fig.suptitle(f"{_rotulo(i)}, seed {seed}")
    fig.tight_layout()
    return fig


def serie_alerta(series: pd.DataFrame, limiar: float, modelos: list[str], h: int = 4):
    """Média estadual real e prevista h semanas antes, com o limiar de surto.

    `series` vem de `alerta.series_medias`. A faixa vermelha marca as semanas de surto reais.
    """
    s = series[series["h"] == h].sort_values("data_alvo")
    fig, ax = plt.subplots(figsize=(12, 3.8))
    surto = s["real"] > limiar
    ax.fill_between(s["data_alvo"], 0, 1, where=surto, color="tab:red", alpha=0.1,
                    transform=ax.get_xaxis_transform(), label="semanas de surto")  # fmt: skip
    ax.plot(s["data_alvo"], s["real"], color="k", lw=2, label="real")
    ax.plot(s["data_alvo"], s["persistencia"], color=COR_PERSISTENCIA, ls="--", lw=1.2,
            label=_rotulo("persistencia"))  # fmt: skip
    for k, m in enumerate(modelos, start=1):
        ax.plot(s["data_alvo"], s[m], color=f"C{k}", lw=1.4, label=_rotulo(m))
    ax.axhline(limiar, color="tab:red", ls=":", lw=1, label=f"limiar de surto ({limiar:.2f})")
    ax.set(ylabel="taxa média estadual", title=f"Previsão feita {h} semanas antes")
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    return fig
