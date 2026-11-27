"""A trava do teste: ele só pode ser aberto uma vez.

As recusas vêm antes de qualquer uso dos dados, então basta um DataFrame vazio.
"""

import pandas as pd
import pytest

from dengue import avaliacao_final


def test_trava_recusa_segunda_abertura(tmp_path):
    trava = avaliacao_final.abrir_trava(tmp_path)
    assert trava.exists()
    with pytest.raises(avaliacao_final.TesteJaAberto):
        avaliacao_final.abrir_trava(tmp_path)


def test_avaliar_recusa_com_trava(tmp_path):
    avaliacao_final.abrir_trava(tmp_path)
    (tmp_path / "modelos").mkdir()
    for i in avaliacao_final.CONFIGS:  # pesos falsos: a recusa vem antes de carregá-los
        for s in (0, 1, 2):
            (tmp_path / "modelos" / f"{i}_s{s}.pt").write_bytes(b"")
    with pytest.raises(avaliacao_final.TesteJaAberto):
        avaliacao_final.avaliar(pd.DataFrame(), tmp_path)


def test_sem_pesos_nao_abre_o_teste(tmp_path):
    with pytest.raises(FileNotFoundError):
        avaliacao_final.avaliar(pd.DataFrame(), tmp_path)
    assert not (tmp_path / "teste" / "ABERTO.txt").exists()
