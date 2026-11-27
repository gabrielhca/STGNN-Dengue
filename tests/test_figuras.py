"""As figuras dos notebooks saem sem erro a partir de resultados falsos."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dengue import escada, figuras  # noqa: E402


def _tabela():
    colunas = escada.METRICAS + escada.HORIZONTES
    linhas = {}
    for i, base in (("persistencia", 1.0), ("d3", 0.8), ("d3_huber", 0.7)):
        linha = {f"{c}_media": base for c in colunas}
        linha.update({f"{c}_desvio": np.nan if i == "persistencia" else 0.05 for c in colunas})
        linhas[i] = linha
    tabela = pd.DataFrame(linhas).T
    tabela["vies_surto_media"] = -0.5
    return tabela


def test_barras_e_horizonte():
    tabela = _tabela()
    fig = figuras.barras(tabela, {"mae": "MAE", "vies_surto": "viés em surto"})
    assert len(fig.axes) == 2
    assert len(figuras.por_horizonte(tabela).axes[0].lines) == 3


def test_curvas_e_sinais(tmp_path):
    for s in (0, 1, 2):
        pd.DataFrame({"epoca": [1, 2, 3], "perda_val": [0.3, 0.2, 0.25]}).to_csv(
            tmp_path / f"d3_s{s}_val.csv", index=False
        )
    log = pd.DataFrame({"passo": [20, 40], "perda": [1, 0.5], "grad": [3, 6], "theta": [9, 10]})
    log.assign(lr=[0.01, 0.009]).to_csv(tmp_path / "d3_s0.csv", index=False)
    assert len(figuras.curvas_validacao(["d3"], tmp_path).axes) == 1
    assert len(figuras.sinais_treino("d3", 0, tmp_path).axes) == 4
