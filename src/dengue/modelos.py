"""O STGCN do Desafio 3.

Formato:
- entrada `x`: [B, W, N, F] (lote de janelas, semanas, municípios, variáveis), já normalizada;
- saída: [B, H, N], a previsão do alvo em `log1p` para as H semanas seguintes.

Arquitetura (a mesma do `treino.py` do Desafio 3):
- 2 blocos ST, cada um com GLU temporal (kt = 3) -> Chebyshev (K = 3) -> GLU temporal,
  conexão residual, BatchNorm e dropout 0,2, com 32 canais ocultos;
- cabeça `Linear(32, H)` que lê **só a última semana** (`cabeca="ultima"`).

A única variação permitida é `cabeca="todas"`: `Linear(32·W, H)` lendo as W semanas. Ela
existe para a janela longa: cada GLU com kt = 3 enxerga 2 semanas a mais, então 4 GLUs
enxergam 9 semanas, e com W = 16 a última semana não "vê" as 7 primeiras.
"""

import numpy as np
import torch
from torch import nn

CABECAS = ("ultima", "todas")


class ConvTemporal(nn.Module):
    """Convolução no tempo com porta (GLU), causal: a saída em t só vê t, t-1, ..., t-kt+1.

    Metade dos canais é o sinal e a outra metade é uma porta entre 0 e 1 (sigmoide) que
    decide quanto do sinal passa. Entrada e saída: [B, C, N, T], com o mesmo T.
    """

    def __init__(self, c_entrada: int, c_saida: int, kt: int = 3):
        super().__init__()
        self.kt = kt
        self.conv = nn.Conv2d(c_entrada, 2 * c_saida, kernel_size=(1, kt))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.pad(x, (self.kt - 1, 0))  # preenche só o passado (causal)
        sinal, porta = self.conv(x).chunk(2, dim=1)
        return sinal * torch.sigmoid(porta)


class ConvChebyshev(nn.Module):
    """Convolução no grafo com polinômios de Chebyshev de ordem K-1.

    `T_0 = I`, `T_1 = L~`, `T_k = 2 L~ T_{k-1} - T_{k-2}`. O termo `T_k` mistura cada nó
    com os vizinhos até k saltos, então K = 3 olha até 2 saltos. Com `L~ = I` (sem grafo),
    todos os `T_k` viram I e cada município só vê a si mesmo. Entrada/saída: [B, C, N, T].
    """

    def __init__(self, c_entrada: int, c_saida: int, lap_escalada, K: int = 3):
        super().__init__()
        lap = torch.as_tensor(np.asarray(lap_escalada), dtype=torch.float32)
        polinomios = [torch.eye(lap.shape[0])]
        if K > 1:
            polinomios.append(lap)
        for _ in range(2, K):
            polinomios.append(2 * lap @ polinomios[-1] - polinomios[-2])
        self.register_buffer("T", torch.stack(polinomios))  # [K, N, N], fixo (não treina)
        self.theta = nn.Parameter(torch.empty(K, c_entrada, c_saida))
        nn.init.xavier_uniform_(self.theta)
        self.vies = nn.Parameter(torch.zeros(c_saida))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        vizinhanca = torch.einsum("knm,bcmt->kbcnt", self.T, x)  # x espalhado pelo grafo
        saida = torch.einsum("kbcnt,kco->bont", vizinhanca, self.theta)
        return saida + self.vies.view(1, -1, 1, 1)


class BlocoST(nn.Module):
    """Tempo (GLU) -> grafo (Chebyshev) -> tempo (GLU), com residual, BatchNorm e dropout."""

    def __init__(self, c_entrada: int, oculto: int, lap_escalada, K: int, kt: int, dropout: float):
        super().__init__()
        self.temp1 = ConvTemporal(c_entrada, oculto, kt)
        self.grafo = ConvChebyshev(oculto, oculto, lap_escalada, K)
        self.temp2 = ConvTemporal(oculto, oculto, kt)
        self.norma = nn.BatchNorm2d(oculto)
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Conv2d(c_entrada, oculto, kernel_size=1) if c_entrada != oculto else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.temp2(self.grafo(self.temp1(x)))
        return self.dropout(self.norma(h + self.residual(x)))


class STGCN(nn.Module):
    """STGCN de 2 blocos do Desafio 3. Os pesos são os mesmos para todos os municípios."""

    def __init__(
        self,
        lap_escalada,
        n_entradas: int,
        w: int = 4,
        h: int = 4,
        oculto: int = 32,
        K: int = 3,
        kt: int = 3,
        dropout: float = 0.2,
        cabeca: str = "ultima",
    ):
        super().__init__()
        if cabeca not in CABECAS:
            raise ValueError(f"cabeca deve ser uma de {CABECAS}, recebido {cabeca!r}")
        self.cabeca_tipo = cabeca
        self.bloco1 = BlocoST(n_entradas, oculto, lap_escalada, K, kt, dropout)
        self.bloco2 = BlocoST(oculto, oculto, lap_escalada, K, kt, dropout)
        self.cabeca = nn.Linear(oculto if cabeca == "ultima" else oculto * w, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.bloco2(self.bloco1(x.permute(0, 3, 2, 1)))  # [B, F, N, W] -> [B, C, N, W]
        if self.cabeca_tipo == "ultima":
            h = h[..., -1].transpose(1, 2)  # [B, N, C]: só a última semana
        else:
            h = h.permute(0, 2, 3, 1).flatten(2)  # [B, N, W·C]: todas as semanas
        return self.cabeca(h).transpose(1, 2)  # [B, H, N]
