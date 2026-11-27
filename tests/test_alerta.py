"""Análise de alerta: contagens, episódios e início do surto alertado."""

import numpy as np
import pandas as pd

from dengue import alerta


def _serie(real, previsto, h=1):
    datas = pd.date_range("2013-01-04", periods=len(real), freq="7D")
    return pd.DataFrame({"data_alvo": datas, "h": h, "real": real, "previsto": previsto})


def test_contagens_por_horizonte():
    serie = _serie([0, 2, 3, 0, 0], [0, 0, 3, 2, 0])  # limiar 1
    t = alerta.por_horizonte(serie, limiar=1.0).iloc[0]
    assert (t.semanas_surto, t.alertas, t.acertos) == (2, 2, 1)
    assert (t.alarmes_falsos, t.surtos_perdidos) == (1, 1)
    assert t.sensibilidade == 0.5 and t.precisao == 0.5


def test_sem_alerta_precisao_indefinida():
    t = alerta.por_horizonte(_serie([2, 0], [0, 0]), limiar=1.0).iloc[0]
    assert t.sensibilidade == 0 and np.isnan(t.precisao)


def test_episodios_e_inicio():
    serie = _serie([2, 0, 0, 3, 4, 0, 5], [0, 0, 0, 3, 0, 0, 0])
    eps = alerta.episodios(serie, limiar=1.0)
    assert list(eps["semanas"]) == [1, 2, 1]
    assert list(eps["ja_comecou"]) == [True, False, False]
    inicios = alerta.inicio_alertado(serie, eps, limiar=1.0)
    # o primeiro episódio já estava em curso: o início dele não é avaliado
    assert list(inicios["h1"]) == [1.0, 0.0]
