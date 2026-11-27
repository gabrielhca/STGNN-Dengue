"""Split, janelas e vazamento: o portão antes de qualquer modelo.

O teste central do plano: **todas as configs da escada têm as mesmas semanas-alvo** em
treino, validação e teste (W = 4, W = 16 e o D3 com atrasos de até 15 semanas).
"""

import numpy as np
import pandas as pd
import pytest
from conftest import fazer_bruto

from dengue import dados

sem_csv = pytest.mark.skipif(not dados.CAMINHO_CSV.exists(), reason="CSV real ausente")

# (entradas, W) de todas as configs da escada
CONFIGS_ESCADA = [("d3", 4), ("cru", 4), ("cru", 16), ("poucas", 4), ("poucas", 16)]


@pytest.fixture(scope="module")
def tabela_longa():
    # 1999 a 2021 inteiro, com 3 municípios: cobre as três partições
    return dados.limpar(fazer_bruto(n_municipios=3, n_semanas=1199))


def checar_mesmas_semanas_alvo(df):
    referencia = None
    for entradas, w in CONFIGS_ESCADA:
        particoes = dados.preparar(df, entradas, w)
        alvos = {nome: p.idx_alvo for nome, p in particoes.items()}
        if referencia is None:
            referencia = alvos
        for nome in alvos:
            np.testing.assert_array_equal(alvos[nome], referencia[nome], err_msg=f"{entradas}/{w}")
    return referencia


def test_mesmas_semanas_alvo_em_todas_as_configs_sintetico(tabela_longa):
    alvos = checar_mesmas_semanas_alvo(tabela_longa)
    assert alvos["treino"][0, 0] == dados.PRIMEIRA_SEMANA_ALVO


@sem_csv
def test_mesmas_semanas_alvo_em_todas_as_configs_real():
    alvos = checar_mesmas_semanas_alvo(dados.carregar_tabela())
    # 709 janelas no treino: o mesmo número do Desafio 3 original
    assert [len(a) for a in alvos.values()] == [709, 153, 309]


def test_primeira_semana_alvo_e_a_menor_que_serve_a_todas():
    # com uma semana a menos, alguma config ficaria sem passado (NaN ou índice negativo)
    precisa = max(w + dados.atraso_maximo(e) for e, w in CONFIGS_ESCADA)
    assert dados.PRIMEIRA_SEMANA_ALVO == precisa


def test_particoes_respeitam_os_anos(tabela_longa):
    _, _, datas = dados.colunas_brutas(tabela_longa, [dados.ALVO])
    idx = dados.indices_particoes(datas)
    assert datas[idx["treino"]].year.min() == 1999 and datas[idx["treino"]].year.max() == 2012
    assert set(datas[idx["validacao"]].year) == {2013, 2014, 2015}
    assert datas[idx["teste"]].year.min() == 2016
    todos = np.concatenate(list(idx.values()))
    assert len(todos) == len(np.unique(todos)) == len(datas)


def test_janelas_alinham_entrada_e_alvo():
    T, N = 30, 2
    y = np.arange(T * N, dtype=np.float32).reshape(T, N)
    x, alvo, idx_entrada, idx_alvo = dados.janelas(y[..., None], y, np.arange(10, T), w=4, h=4)
    # a partição começa na semana 10, mas a primeira semana-alvo possível é a 19
    assert idx_alvo[0, 0] == dados.PRIMEIRA_SEMANA_ALVO
    np.testing.assert_array_equal(idx_entrada[0], np.arange(15, 19))
    np.testing.assert_array_equal(alvo[0], y[19:23])
    assert (idx_alvo[:, 0] == idx_entrada[:, -1] + 1).all()
    assert idx_alvo[-1, -1] == T - 1  # o último bloco termina na última semana da partição


def test_janela_pode_comecar_antes_da_particao():
    y = np.zeros((60, 1), dtype=np.float32)
    _, _, idx_entrada, idx_alvo = dados.janelas(y[..., None], y, np.arange(40, 60), w=16)
    assert idx_alvo.min() == 40  # o alvo fica dentro da partição
    assert idx_entrada.min() == 24  # a entrada usa o passado anterior a ela


def test_janelas_rejeitam_particao_curta_buraco_ou_sem_passado():
    y = np.zeros((40, 1), dtype=np.float32)
    with pytest.raises(ValueError, match="curta"):
        dados.janelas(y[..., None], y, np.arange(30, 33), w=4)
    with pytest.raises(ValueError, match="consecutivas"):
        dados.janelas(y[..., None], y, np.array([20, 21, 22, 24, 25, 26, 27]), w=4)
    with pytest.raises(ValueError, match="semanas antes"):
        dados.janelas(y[..., None], y, np.arange(0, 40), w=4, primeira_alvo=2)


@pytest.mark.parametrize("entradas,w", CONFIGS_ESCADA)
def test_sem_vazamento_do_futuro(tabela_longa, entradas, w):
    """Mudar validação e teste não muda nada do que o modelo vê no treino."""
    a = dados.preparar(tabela_longa, entradas, w)
    alterada = tabela_longa.copy()
    futuro = alterada["data"] >= "2013-01-01"
    colunas = [c for c in dados.NOMES_COLUNAS.values() if c not in ("municipio", "data")]
    colunas = [c for c in colunas if c not in ("latitude", "longitude")]
    alterada.loc[futuro, colunas] = alterada.loc[futuro, colunas] * 1000 + 7
    b = dados.preparar(alterada, entradas, w)

    np.testing.assert_array_equal(a["treino"].x, b["treino"].x)
    np.testing.assert_array_equal(a["treino"].y, b["treino"].y)
    assert not np.array_equal(a["validacao"].x, b["validacao"].x)  # o teste não é trivial


@pytest.mark.parametrize("entradas,w", CONFIGS_ESCADA)
def test_cada_particao_so_preve_semanas_dela(tabela_longa, entradas, w):
    p = dados.preparar(tabela_longa, entradas, w)
    datas = {n: pd.DatetimeIndex(v.datas_alvo.ravel()) for n, v in p.items()}
    assert datas["treino"].max() <= pd.Timestamp("2012-12-31")
    assert datas["validacao"].min() >= pd.Timestamp("2013-01-01")
    assert datas["validacao"].max() <= pd.Timestamp("2015-12-31")
    assert datas["teste"].min() >= pd.Timestamp("2016-01-01")
    # e a entrada nunca passa da semana anterior ao primeiro alvo
    for v in p.values():
        assert (v.idx_entrada.max(axis=1) < v.idx_alvo.min(axis=1)).all()
        assert np.isfinite(v.x).all()


def test_alvo_e_persistencia_coerentes(tabela_longa):
    p = dados.preparar(tabela_longa, "cru", 4)["validacao"]
    np.testing.assert_allclose(dados.inverter_alvo(p.y), p.y_bruto, rtol=1e-4, atol=1e-5)
    _, y, _ = dados.colunas_brutas(tabela_longa, [dados.ALVO])
    np.testing.assert_array_equal(p.ultima_taxa, y[p.idx_alvo[:, 0] - 1])
