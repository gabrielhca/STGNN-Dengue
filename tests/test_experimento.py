"""Executor YAML, configs do repositório, persistência e regra de decisão da escada."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import fazer_bruto

from dengue import baselines, dados, escada, experimento

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def tabela_longa():
    return dados.limpar(fazer_bruto(n_municipios=7, n_semanas=1199))


def test_yaml_com_chave_desconhecida_da_erro(tmp_path):
    caminho = tmp_path / "x.yaml"
    caminho.write_text("id: x\nperda: mse\notimizador: sgd\n", encoding="utf-8")
    with pytest.raises(ValueError, match="desconhecidas"):
        experimento.carregar_config(caminho)


@pytest.mark.parametrize(
    "campo,valor", [("entradas", "tudo"), ("cabeca", "media"), ("grafo", "x"), ("perda", "mae")]
)
def test_config_valida_os_campos(campo, valor):
    with pytest.raises(ValueError, match=campo):
        experimento.Config(id="x", **{campo: valor})


def test_todas_as_configs_seguem_o_protocolo_do_desafio_3():
    for caminho in sorted(CONFIGS.rglob("*.yaml")):
        cfg = experimento.carregar_config(caminho)
        assert (cfg.lr, cfg.weight_decay, cfg.frac_warmup) == (0.01, 0.01, 0.05), caminho
        assert (cfg.passos, cfg.lote, cfg.clip, cfg.seeds) == (920, 32, 5.0, [0, 1, 2]), caminho
        assert cfg.id == caminho.stem, caminho


def test_passo_1_so_muda_a_perda():
    base = experimento.carregar_config(CONFIGS / "passo0" / "d3.yaml")
    for nome in ("d3_huber", "d3_tweedie"):
        cfg = experimento.carregar_config(CONFIGS / "passo1" / f"{nome}.yaml")
        assert (cfg.entradas, cfg.w, cfg.cabeca, cfg.grafo) == (
            base.entradas, base.w, base.cabeca, base.grafo,
        )  # fmt: skip
        assert cfg.perda != base.perda


def test_warmup_cosseno():
    total = 920
    assert experimento.fator_lr(0, total) == 0.0
    assert experimento.fator_lr(46, total) == pytest.approx(1.0)  # fim do warmup (5%)
    assert experimento.fator_lr(23, total) == pytest.approx(0.5)
    assert experimento.fator_lr(total, total) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "entradas,w,cabeca,perda",
    [("d3", 4, "ultima", "mse"), ("cru", 16, "todas", "tweedie"), ("poucas", 4, "ultima", "huber")],
)
def test_executar_curto_grava_logs_e_metricas(tmp_path, tabela_longa, entradas, w, cabeca, perda):
    cfg = experimento.Config(
        id="mini", entradas=entradas, w=w, cabeca=cabeca, perda=perda, passos=30, log_cada=10,
        seeds=[0],
    )  # fmt: skip
    linhas = experimento.executar(cfg, tabela_longa, dir_resultados=tmp_path)
    assert len(linhas) == 1 and np.isfinite(linhas.loc[0, "mae"])
    assert linhas.loc[0, "n_passos_exec"] == 30
    log = pd.read_csv(tmp_path / "logs" / "mini_s0.csv")
    assert list(log["passo"]) == [10, 20, 30]
    assert {"grad", "theta", "lr"} <= set(log.columns)
    assert any(c.startswith("rho/") for c in log.columns)
    # retomável: rodar de novo pula a seed que já tem log
    assert experimento.executar(cfg, tabela_longa, dir_resultados=tmp_path).empty


def test_mesma_seed_mesmo_resultado(tmp_path, tabela_longa):
    cfg = experimento.Config(id="a", passos=15, log_cada=5, seeds=[1])
    a = experimento.executar(cfg, tabela_longa, dir_resultados=tmp_path / "a")
    b = experimento.executar(cfg, tabela_longa, dir_resultados=tmp_path / "b")
    assert a.loc[0, "mae"] == b.loc[0, "mae"]


def test_persistencia_repete_a_ultima_semana():
    ultima = np.array([[1.0, 2.0], [3.0, 4.0]])
    prev = baselines.persistencia(ultima, h=3)
    assert prev.shape == (2, 3, 2)
    np.testing.assert_array_equal(prev[:, 2], ultima)


def test_persistencia_recusa_treino(tabela_longa):
    with pytest.raises(ValueError, match="particao"):
        baselines.avaliar(tabela_longa, "treino")


def _tabela(maes, desvios):
    return pd.DataFrame({"mae_media": maes, "mae_desvio": desvios}, index=["a", "b", "c"])


def test_decidir_menor_mae_quando_a_diferenca_e_clara():
    tabela = _tabela([1.0, 0.8, 0.9], [0.01, 0.01, 0.01])
    assert escada.decidir(tabela, ["a", "b", "c"])[0] == "b"


def test_decidir_empate_fica_a_mais_simples():
    # b é o melhor, mas a diferença para a (0,05) é menor que o maior desvio (0,06)
    tabela = _tabela([0.85, 0.80, 0.90], [0.06, 0.01, 0.01])
    vencedora, motivo = escada.decidir(tabela, ["a", "b", "c"])
    assert vencedora == "a" and "empate" in motivo
    # com a ordem invertida, a mais simples passa a ser c, que não empata com b
    assert escada.decidir(tabela, ["c", "b", "a"])[0] == "b"


def test_resumir_media_e_desvio_amostral():
    exp = pd.DataFrame({"id": ["x", "x", "x", "y"], "mae": [1.0, 2.0, 3.0, 5.0]})
    t = escada.resumir(exp, ["y", "x"], ["mae"])
    assert list(t.index) == ["y", "x"]
    assert t.loc["x", "mae_media"] == 2.0 and t.loc["x", "mae_desvio"] == 1.0
    with pytest.raises(ValueError, match="Sem resultados"):
        escada.resumir(exp, ["z"], ["mae"])
