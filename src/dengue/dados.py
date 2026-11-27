"""Carga, limpeza, conjuntos de entradas, split, normalização e janelas.

Fonte: dataset *Brazil-Dengue-Arboviral-Diseases* (Zenodo). Veja `data/README.md`.

Fluxo:
1. `carregar_tabela()`: tabela município × semana validada (gera a partir do CSV bruto);
2. `preparar(df, entradas, w)`: tensor de entradas normalizado só com o treino e as janelas
   de cada partição, todas com **as mesmas semanas-alvo**, qualquer que seja a config.

Os três conjuntos de entradas (`entradas` no YAML):
- `"d3"`: o tensor do Desafio 3 como ele rodou (12 canais, com clima defasado feito à mão);
- `"cru"`: as 10 variáveis do CSV, sem nenhuma coluna criada;
- `"poucas"`: a taxa e as três variáveis de clima.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Raiz do repositório (src/dengue/dados.py -> três níveis acima)
RAIZ = Path(__file__).resolve().parents[2]
CAMINHO_CSV = RAIZ / "data" / "dengue_33_rio_de_janeiro.csv"
CAMINHO_TABELA = RAIZ / "data" / "tabela_rj.csv"

N_MUNICIPIOS = 79
N_SEMANAS = 1199

# Nomes curtos, sem acento, para usar no código
NOMES_COLUNAS = {
    "CD_MUN": "municipio",
    "latitude": "latitude",
    "longitude": "longitude",
    "Data": "data",
    "Taxa de Internações por Dengue": "taxa",
    "Índice de Densidade Demográfica": "densidade",
    "Emissão de CH4": "ch4",
    "Emissão de CO2": "co2",
    "Emissão de NO2": "no2",
    "Índice de Pobreza": "pobreza",
    "Índice de Urbanização": "urbanizacao",
    "Temperatura Máxima": "temp_max",
    "Precipitação Média Mensal": "precipitacao",
    "Menor Umidade Relativa": "umidade_min",
}
ALVO = "taxa"
CLIMA = ["temp_max", "precipitacao", "umidade_min"]
EMISSOES = ["ch4", "co2", "no2"]
SOCIOECONOMICAS = ["densidade", "pobreza", "urbanizacao"]


# --- Carga e limpeza ---


def carregar_csv(caminho: str | Path = CAMINHO_CSV) -> pd.DataFrame:
    """Lê o CSV bruto do RJ. Cada linha é um município (`CD_MUN`) em uma semana (`Data`)."""
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"CSV não encontrado em {caminho}. Veja data/README.md para baixar os dados."
        )
    return pd.read_csv(caminho, parse_dates=["Data"], encoding="utf-8")


def limpar(bruto: pd.DataFrame) -> pd.DataFrame:
    """Transforma o CSV bruto na tabela município × semana usada no projeto.

    Renomeia as colunas (veja `NOMES_COLUNAS`), descarta `UF` (é sempre 33), fixa os tipos,
    ordena por (data, municipio) e valida. A ordem dos nós é a dos códigos IBGE crescentes.
    """
    faltando = set(NOMES_COLUNAS) - set(bruto.columns)
    if faltando:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(faltando)}")

    df = bruto[list(NOMES_COLUNAS)].rename(columns=NOMES_COLUNAS)
    df["municipio"] = df["municipio"].astype("int64")
    df["data"] = pd.to_datetime(df["data"])
    numericas = [c for c in df.columns if c not in ("municipio", "data")]
    df[numericas] = df[numericas].astype("float64")
    df = df.sort_values(["data", "municipio"]).reset_index(drop=True)
    validar(df)
    return df


def validar(df: pd.DataFrame) -> None:
    """Confere a tabela limpa e levanta `ValueError` explicando o primeiro problema."""
    colunas = list(NOMES_COLUNAS.values())
    if list(df.columns) != colunas:
        raise ValueError(f"Colunas diferentes do esperado: {list(df.columns)}")
    if df.isna().any().any():
        raise ValueError(f"Há NAs nas colunas: {df.columns[df.isna().any()].tolist()}")
    if df.duplicated(["data", "municipio"]).any():
        raise ValueError("Há pares (data, municipio) repetidos")

    n_mun, n_sem = df["municipio"].nunique(), df["data"].nunique()
    if len(df) != n_mun * n_sem:
        raise ValueError("A grade não está completa: falta algum município em alguma semana")
    passos = np.diff(np.sort(df["data"].unique())).astype("timedelta64[D]")
    if len(passos) and not (passos == np.timedelta64(7, "D")).all():
        raise ValueError("As semanas não são consecutivas (intervalo diferente de 7 dias)")
    if not df.equals(df.sort_values(["data", "municipio"]).reset_index(drop=True)):
        raise ValueError("A tabela precisa estar ordenada por (data, municipio)")
    if (df.groupby("municipio")[["latitude", "longitude"]].nunique() > 1).any().any():
        raise ValueError("Coordenadas mudam ao longo do tempo para algum município")
    if (df[ALVO] < 0).any():
        raise ValueError("O alvo tem valores negativos")


def municipios(df: pd.DataFrame) -> np.ndarray:
    """Códigos IBGE na ordem dos nós (crescente). O índice i do tensor é o município i."""
    return np.sort(df["municipio"].unique())


def pivotar(df: pd.DataFrame, coluna: str) -> pd.DataFrame:
    """Matriz semanas × municípios de uma coluna (linhas = datas, colunas = nós em ordem)."""
    return df.pivot(index="data", columns="municipio", values=coluna).reindex(
        columns=municipios(df)
    )


def salvar_tabela(df: pd.DataFrame, caminho: str | Path = CAMINHO_TABELA) -> Path:
    """Salva a tabela limpa em CSV (fica em `data/`, fora do git)."""
    validar(df)
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False)
    return caminho


def carregar_tabela(caminho: str | Path = CAMINHO_TABELA) -> pd.DataFrame:
    """Lê a tabela limpa. Se ela ainda não existir, gera a partir do CSV bruto e salva."""
    caminho = Path(caminho)
    if not caminho.exists():
        df = limpar(carregar_csv())
        salvar_tabela(df, caminho)
        return df
    df = pd.read_csv(caminho, parse_dates=["data"])
    validar(df)
    return df


def correlacao_defasada(df: pd.DataFrame, coluna: str, lags=range(27)) -> pd.Series:
    """Correlação de Pearson entre `coluna` na semana t - lag e o alvo na semana t.

    É calculada dentro de cada município e depois tirada a média entre eles. Municípios em
    que o alvo é constante (sem variância) no trecho são ignorados.
    """
    x = pivotar(df, coluna).to_numpy()
    y = pivotar(df, ALVO).to_numpy()
    resultado = {}
    for lag in lags:
        a, b = x[: len(x) - lag], y[lag:]
        a = (a - a.mean(0)) / a.std(0)
        desvio_b = b.std(0)
        b = (b - b.mean(0)) / np.where(desvio_b == 0, np.nan, desvio_b)
        resultado[lag] = np.nanmean((a * b).mean(0))
    return pd.Series(resultado, name=coluna)


# --- Split temporal ---

H = 4  # semanas previstas (horizonte)

# Partições por ano, em ordem cronológica, sem sobreposição
PARTICOES = {
    "treino": ("1999-01-01", "2012-12-31"),
    "validacao": ("2013-01-01", "2015-12-31"),
    "teste": ("2016-01-01", "2021-12-31"),
}


def indices_particoes(datas: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Índices (no eixo do tempo) das semanas de cada partição."""
    datas = pd.DatetimeIndex(datas)
    return {
        nome: np.flatnonzero((datas >= inicio) & (datas <= fim))
        for nome, (inicio, fim) in PARTICOES.items()
    }


# --- Conjuntos de entradas ---

TIPOS_ENTRADAS = ("d3", "cru", "poucas")
CRU = [ALVO, *CLIMA, *EMISSOES, *SOCIOECONOMICAS]  # as 10 variáveis do CSV
POUCAS = [ALVO, *CLIMA]

# Desafio 3 (01_preprocessamento antigo + `CANAIS = [0, 5..15]` do treino.py):
# log1p nestas colunas antes do z-score (o NO2 ficou sem log1p no original)
D3_LOG1P = ["co2", "ch4", "densidade", "pobreza", "urbanizacao"]
D3_ZSCORE = [*CLIMA, "co2", "ch4", "no2", *SOCIOECONOMICAS]  # ordem dos canais 1 a 9
# atrasos escolhidos pela correlação no treino, mantidos fixos como no original
D3_ATRASOS = {"temp_max": 13, "precipitacao": 15}
CANAIS_D3 = [
    "taxa_log1p",
    *D3_ZSCORE,
    *(f"{c}_lag{lag}" for c, lag in D3_ATRASOS.items()),
]


def colunas_brutas(df: pd.DataFrame, colunas) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """`(X, y, datas)`: X [T, N, F] com `colunas` sem transformar, y [T, N] = taxa bruta."""
    X = np.stack([pivotar(df, c).to_numpy() for c in colunas], axis=-1)
    alvo = pivotar(df, ALVO)
    return X.astype(np.float64), alvo.to_numpy().astype(np.float64), pd.DatetimeIndex(alvo.index)


def atraso_maximo(entradas: str) -> int:
    """Quantas semanas antes da janela uma entrada pode olhar (as colunas defasadas do D3)."""
    return max(D3_ATRASOS.values()) if entradas == "d3" else 0


def nomes_canais(entradas: str) -> list[str]:
    _checar_entradas(entradas)
    return {"d3": CANAIS_D3, "cru": CRU, "poucas": POUCAS}[entradas]


def _checar_entradas(entradas: str) -> None:
    if entradas not in TIPOS_ENTRADAS:
        raise ValueError(f"entradas deve ser um de {TIPOS_ENTRADAS}, recebido {entradas!r}")


def transformar_alvo(y: np.ndarray) -> np.ndarray:
    """log1p(y): comprime a cauda longa do alvo e mantém os zeros em zero."""
    return np.log1p(y)


def inverter_alvo(y_log: np.ndarray) -> np.ndarray:
    """Volta da escala log1p para a taxa bruta. Previsões negativas viram zero."""
    return np.clip(np.expm1(y_log), 0, None)


@dataclass
class Normalizador:
    """z-score por variável, com média e desvio calculados **só no treino**.

    O canal do alvo recebe `log1p` antes do z-score, igual ao alvo dos modelos.
    """

    media: np.ndarray  # [F]
    desvio: np.ndarray  # [F]
    canal_alvo: int = 0

    @classmethod
    def ajustar(cls, X_treino: np.ndarray, canal_alvo: int = 0) -> "Normalizador":
        """Calcula média e desvio de cada variável a partir de X_treino [T_treino, N, F]."""
        X_log = cls._log_no_alvo(X_treino, canal_alvo)
        media = X_log.mean(axis=(0, 1))
        desvio = X_log.std(axis=(0, 1))
        desvio = np.where(desvio == 0, 1.0, desvio)  # variável constante: não divide por zero
        return cls(media, desvio, canal_alvo)

    def transformar(self, X: np.ndarray) -> np.ndarray:
        """Aplica log1p no canal do alvo e o z-score do treino em X [..., F]."""
        return (self._log_no_alvo(X, self.canal_alvo) - self.media) / self.desvio

    @staticmethod
    def _log_no_alvo(X: np.ndarray, canal_alvo: int) -> np.ndarray:
        X = np.array(X, dtype=np.float64)  # cópia: nunca altera o array original
        X[..., canal_alvo] = transformar_alvo(X[..., canal_alvo])
        return X


def _tensor_d3(df: pd.DataFrame, idx_treino: np.ndarray) -> np.ndarray:
    """Os 12 canais do Desafio 3, na ordem de `CANAIS_D3`.

    - canal 0: `log1p(taxa)`, **sem** z-score (como no `treino.py` original);
    - canais 1 a 9: clima, emissões e socioeconômicas, com `log1p` nas colunas de
      `D3_LOG1P` e z-score com média e desvio (amostral, como o pandas) do treino;
    - canais 10 e 11: temperatura 13 semanas antes e chuva 15 semanas antes, já em z-score.
      As primeiras semanas da série ficam `NaN` (não há passado); as janelas nunca as usam.
    """
    Z, y, _ = colunas_brutas(df, D3_ZSCORE)
    for i, coluna in enumerate(D3_ZSCORE):
        if coluna in D3_LOG1P:
            Z[..., i] = np.log1p(np.clip(Z[..., i], 0, None))
    treino = Z[idx_treino].reshape(-1, Z.shape[-1])
    desvio = treino.std(axis=0, ddof=1)
    Z = (Z - treino.mean(axis=0)) / np.where(desvio == 0, 1.0, desvio)

    defasados = []
    for coluna, atraso in D3_ATRASOS.items():
        d = np.full(Z.shape[:2], np.nan)
        d[atraso:] = Z[:-atraso, :, D3_ZSCORE.index(coluna)]
        defasados.append(d)
    return np.concatenate([transformar_alvo(y)[..., None], Z, np.stack(defasados, -1)], axis=-1)


def montar_entradas(df: pd.DataFrame, entradas: str = "cru"):
    """Tensor de entradas normalizado, com estatísticas **só do treino**.

    Devolve `(X, y, datas)`: X [T, N, F] (canais de `nomes_canais(entradas)`), y [T, N] com a
    taxa bruta e as T datas.
    """
    _checar_entradas(entradas)
    _, y, datas = colunas_brutas(df, [ALVO])
    idx_treino = indices_particoes(datas)["treino"]
    if entradas == "d3":
        X = _tensor_d3(df, idx_treino)
    else:
        X_bruto, _, _ = colunas_brutas(df, nomes_canais(entradas))
        X = Normalizador.ajustar(X_bruto[idx_treino], canal_alvo=0).transformar(X_bruto)
    return X.astype(np.float32), y, datas


# --- Janelas com as mesmas semanas-alvo para todas as configs ---

# Primeira semana que pode ser alvo (índice a partir de 0, ou seja, a 20ª semana da série).
# É a menor que serve para todas as configs da escada:
# - W = 16 precisa de 16 semanas antes do alvo (índice >= 16);
# - o D3 (W = 4 e chuva com atraso de 15) precisa de 4 + 15 = 19 semanas antes (índice >= 19).
# No treino isso dá 709 janelas, o mesmo número do Desafio 3 original.
PRIMEIRA_SEMANA_ALVO = 19


def janelas(
    X: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    w: int,
    h: int = H,
    primeira_alvo: int = PRIMEIRA_SEMANA_ALVO,
):
    """Janelas definidas pelas **semanas-alvo**, que ficam inteiras dentro da partição.

    Cada amostra prevê as semanas s..s+h-1 (todas na partição e com s >= `primeira_alvo`)
    a partir das w semanas anteriores, s-w..s-1. A entrada pode cair antes do início da
    partição: é só passado. Assim o conjunto de semanas-alvo não depende de w.

    Devolve `(x, alvo, idx_entrada, idx_alvo)`: x [S, w, N, F], alvo [S, h, N] e os índices
    das semanas no tempo total, [S, w] e [S, h].
    """
    indices = np.asarray(indices)
    if len(indices) and not (np.diff(indices) == 1).all():
        raise ValueError("Os índices da partição precisam ser semanas consecutivas")
    inicio = max(int(indices[0]), primeira_alvo)
    alvos = np.arange(inicio, int(indices[-1]) - h + 2)
    if len(alvos) == 0:
        raise ValueError(f"Partição curta demais para h={h}")
    if alvos[0] - w < 0:
        raise ValueError(f"A primeira semana-alvo {alvos[0]} não tem {w} semanas antes")
    idx_entrada = alvos[:, None] - w + np.arange(w)
    idx_alvo = alvos[:, None] + np.arange(h)
    return X[idx_entrada], y[idx_alvo], idx_entrada, idx_alvo


@dataclass
class Particao:
    """Janelas prontas de uma partição."""

    x: np.ndarray  # [S, W, N, F] entradas normalizadas
    y: np.ndarray  # [S, H, N] alvo em log1p (o que os modelos aprendem)
    y_bruto: np.ndarray  # [S, H, N] alvo na escala original (para as métricas)
    ultima_taxa: np.ndarray  # [S, N] taxa bruta na última semana da entrada (persistência)
    idx_entrada: np.ndarray  # [S, W]
    idx_alvo: np.ndarray  # [S, H]
    datas_alvo: np.ndarray  # [S, H]


def preparar(df: pd.DataFrame, entradas: str = "cru", w: int = 4, h: int = H):
    """Pipeline completo: entradas normalizadas -> partições -> janelas.

    Devolve um dict {"treino", "validacao", "teste"} -> `Particao`. Levanta erro se alguma
    janela precisar de uma semana sem passado (os `NaN` das colunas defasadas).
    """
    X, y, datas = montar_entradas(df, entradas)
    y_log = transformar_alvo(y).astype(np.float32)
    particoes = {}
    for nome, idx in indices_particoes(datas).items():
        x, alvo_log, idx_entrada, idx_alvo = janelas(X, y_log, idx, w, h)
        if not np.isfinite(x).all():
            raise ValueError(f"Há entradas sem valor (NaN) nas janelas de {nome}")
        particoes[nome] = Particao(
            x=x,
            y=alvo_log,
            y_bruto=y[idx_alvo],
            ultima_taxa=y[idx_entrada[:, -1]],
            idx_entrada=idx_entrada,
            idx_alvo=idx_alvo,
            datas_alvo=datas.to_numpy()[idx_alvo],
        )
    return particoes


def taxa_treino(df: pd.DataFrame) -> np.ndarray:
    """Taxa bruta [T_treino, N] de todas as semanas do treino (para o limiar de surto)."""
    _, y, datas = colunas_brutas(df, [ALVO])
    return y[indices_particoes(datas)["treino"]]
