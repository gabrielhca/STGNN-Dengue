"""Persistência: a referência sem treino de toda a escada.

Repete nas H semanas seguintes a taxa da última semana observada. Usa as mesmas semanas-alvo
das configs treinadas (veja `dados.janelas`), então a comparação é justa.

    python -m dengue.baselines      # tabela da validação
"""

import numpy as np
import pandas as pd

from dengue import dados, metricas


def persistencia(ultima_taxa: np.ndarray, h: int = dados.H) -> np.ndarray:
    """`ultima_taxa` [S, N] (taxa bruta) repetida h vezes: devolve [S, h, N]."""
    ultima_taxa = np.asarray(ultima_taxa)
    if ultima_taxa.ndim != 2:
        raise ValueError(f"Esperado formato [S, N], recebido {ultima_taxa.shape}")
    return np.repeat(ultima_taxa[:, None, :], h, axis=1)


def avaliar(df: pd.DataFrame, particao: str = "validacao") -> dict[str, float]:
    """Métricas da persistência numa partição. O teste precisa ser pedido de propósito."""
    if particao not in ("validacao", "teste"):
        raise ValueError("particao deve ser 'validacao' ou 'teste'")
    p = dados.preparar(df, entradas="poucas", w=1)[particao]
    limiar = metricas.limiar_surto(dados.taxa_treino(df))
    y_hat = persistencia(p.ultima_taxa)
    return {"config": "persistencia", **metricas.resumo(p.y_bruto, y_hat, limiar)}


if __name__ == "__main__":
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(pd.Series(avaliar(dados.carregar_tabela())))
