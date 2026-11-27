"""O STGCN do Desafio 3: formato, cabeça, campo receptivo e o controle sem grafo."""

import numpy as np
import pytest
import torch

from dengue import grafo, modelos

N, F = 6, 3


def lap_aleatoria(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.uniform(size=(N, N))
    a = (a + a.T) / 2
    np.fill_diagonal(a, 0)
    return grafo.laplaciana_escalada(a)


def modelo(w=4, cabeca="ultima", lap=None):
    torch.manual_seed(0)
    lap = lap_aleatoria() if lap is None else lap
    m = modelos.STGCN(lap, n_entradas=F, w=w, cabeca=cabeca)
    return m.eval()


@pytest.mark.parametrize("w,cabeca", [(4, "ultima"), (16, "ultima"), (16, "todas")])
def test_formato_de_saida(w, cabeca):
    x = torch.randn(5, w, N, F)
    assert modelo(w, cabeca)(x).shape == (5, 4, N)


def test_arquitetura_do_desafio_3():
    m = modelo()
    assert isinstance(m.bloco1.norma, torch.nn.BatchNorm2d)
    assert m.bloco1.dropout.p == 0.2 and m.bloco1.temp1.kt == 3
    assert m.bloco1.grafo.T.shape == (3, N, N)  # Chebyshev K = 3
    assert m.cabeca.in_features == 32  # cabeça na última semana
    assert modelo(16, "todas").cabeca.in_features == 32 * 16


def test_cabeca_invalida():
    with pytest.raises(ValueError, match="cabeca"):
        modelo(cabeca="media")


def _muda_saida(m, w, semana):
    x = torch.randn(2, w, N, F)
    x2 = x.clone()
    x2[:, semana] += 5.0
    with torch.no_grad():
        return not torch.allclose(m(x), m(x2), atol=1e-6)


def test_campo_receptivo_de_9_semanas_com_cabeca_na_ultima():
    """O motivo da cabeça em todas as semanas: com W = 16, as 7 primeiras não chegam à saída."""
    m = modelo(16, "ultima")
    assert not _muda_saida(m, 16, semana=6)  # 16 - 9 = 7 semanas fora do alcance (0 a 6)
    assert _muda_saida(m, 16, semana=7)
    assert _muda_saida(modelo(16, "todas"), 16, semana=0)


def test_causal_semana_futura_nao_existe_na_entrada():
    # mudar a última semana muda a saída; a saída só depende da janela de entrada
    assert _muda_saida(modelo(), 4, semana=3)


def test_sem_grafo_polinomios_viram_identidade_e_nos_ficam_independentes():
    m = modelo(lap=np.eye(N))
    for T in m.bloco1.grafo.T:
        torch.testing.assert_close(T, torch.eye(N))
    x = torch.randn(2, 4, N, F)
    x2 = x.clone()
    x2[..., 0, :] += 5.0  # mexe só no município 0
    with torch.no_grad():
        y, y2 = m(x), m(x2)
    torch.testing.assert_close(y[..., 1:], y2[..., 1:])  # os outros não mudam (modo eval)
    assert not torch.allclose(y[..., 0], y2[..., 0])


def test_com_grafo_vizinho_influencia():
    m = modelo()
    x = torch.randn(2, 4, N, F)
    x2 = x.clone()
    x2[..., 0, :] += 5.0
    with torch.no_grad():
        assert not torch.allclose(m(x)[..., 1:], m(x2)[..., 1:])
