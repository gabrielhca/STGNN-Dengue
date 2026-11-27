"""Os 12 canais do Desafio 3 (passo 0) e os conjuntos de entradas cru e poucas."""

import numpy as np
import pytest
from conftest import fazer_bruto

from dengue import dados


@pytest.fixture(scope="module")
def tabela_longa():
    return dados.limpar(fazer_bruto(n_municipios=3, n_semanas=1199))


def test_canais_de_cada_conjunto():
    assert len(dados.nomes_canais("d3")) == 12
    assert dados.nomes_canais("cru") == [
        "taxa", "temp_max", "precipitacao", "umidade_min", "ch4", "co2", "no2",
        "densidade", "pobreza", "urbanizacao",
    ]  # fmt: skip
    assert dados.nomes_canais("poucas") == ["taxa", "temp_max", "precipitacao", "umidade_min"]
    with pytest.raises(ValueError, match="entradas"):
        dados.nomes_canais("tudo")


def test_d3_canal_0_e_log1p_da_taxa_sem_zscore(tabela_longa):
    X, y, _ = dados.montar_entradas(tabela_longa, "d3")
    np.testing.assert_allclose(X[..., 0], np.log1p(y), rtol=1e-6)


def test_d3_zscore_com_estatisticas_do_treino(tabela_longa):
    X, _, datas = dados.montar_entradas(tabela_longa, "d3")
    treino = X[dados.indices_particoes(datas)["treino"]].reshape(-1, X.shape[-1])
    # canais 1 a 9 em z-score do treino (desvio amostral, como o pandas do original)
    np.testing.assert_allclose(treino[:, 1:10].mean(0), 0, atol=1e-5)
    np.testing.assert_allclose(treino[:, 1:10].std(0, ddof=1), 1, atol=1e-4)


def test_d3_log1p_nas_emissoes_e_socioeconomicas_menos_no2(tabela_longa):
    X, _, datas = dados.montar_entradas(tabela_longa, "d3")
    idx = dados.indices_particoes(datas)["treino"]
    bruto, _, _ = dados.colunas_brutas(tabela_longa, dados.D3_ZSCORE)
    for i, coluna in enumerate(dados.D3_ZSCORE, start=1):
        b = bruto[..., i - 1]
        b = np.log1p(b) if coluna in dados.D3_LOG1P else b
        esperado = (b - b[idx].mean()) / b[idx].std(ddof=1)
        np.testing.assert_allclose(X[..., i], esperado, rtol=1e-4, atol=1e-4, err_msg=coluna)
    assert "no2" not in dados.D3_LOG1P


def test_d3_clima_defasado_e_o_clima_de_semanas_antes(tabela_longa):
    X, _, _ = dados.montar_entradas(tabela_longa, "d3")
    nomes = dados.CANAIS_D3
    temp, chuva = nomes.index("temp_max"), nomes.index("precipitacao")
    np.testing.assert_array_equal(X[13:, :, nomes.index("temp_max_lag13")], X[:-13, :, temp])
    np.testing.assert_array_equal(X[15:, :, nomes.index("precipitacao_lag15")], X[:-15, :, chuva])
    assert np.isnan(X[:15, :, nomes.index("precipitacao_lag15")]).all()  # sem passado


@pytest.mark.parametrize("entradas", ["cru", "poucas"])
def test_cru_e_poucas_so_tem_log1p_na_taxa_e_zscore(tabela_longa, entradas):
    X, _, datas = dados.montar_entradas(tabela_longa, entradas)
    treino = X[dados.indices_particoes(datas)["treino"]]
    np.testing.assert_allclose(treino.mean(axis=(0, 1)), 0, atol=1e-5)
    np.testing.assert_allclose(treino.std(axis=(0, 1)), 1, atol=1e-4)
    bruto, _, _ = dados.colunas_brutas(tabela_longa, dados.nomes_canais(entradas))
    # uma variável crua é só uma transformação afim da coluna do CSV (sem log nem atraso)
    corr = np.corrcoef(X[..., 1].ravel(), bruto[..., 1].ravel())[0, 1]
    assert corr == pytest.approx(1.0)


def test_normalizador_nao_altera_a_entrada():
    X = np.ones((5, 2, 2))
    dados.Normalizador.ajustar(X).transformar(X)
    assert (X == 1).all()
    assert np.isfinite(dados.Normalizador.ajustar(X).transformar(X)).all()  # constante: ok


def test_log1p_ida_e_volta():
    y = np.array([0.0, 0.5, 3.0, 215.0])
    np.testing.assert_allclose(dados.inverter_alvo(dados.transformar_alvo(y)), y, rtol=1e-12)
    assert dados.inverter_alvo(np.array([-0.5]))[0] == 0.0
