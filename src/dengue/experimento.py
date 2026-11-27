"""Executor de experimentos por YAML, com o protocolo de treino do Desafio 3.

    python -m dengue.experimento configs/passo0/d3.yaml
    python -m dengue.experimento configs/passo0/d3.yaml --seeds 0     # só uma seed

Protocolo (igual em todos os passos da escada):
- AdamW, η = 0,01, weight decay 0,01, agenda warmup (5%) + cosseno;
- **orçamento fixo** de 920 passos com lote 32 e clip 5, sem early stopping;
- a perda na validação (a própria perda da config) é medida a cada época, e no fim valem os
  pesos da **melhor época**;
- a cada `log_cada` passos o log guarda: perda, ‖g‖ (antes do clip), ‖θ‖, η_t e, por
  camada, ‖g‖, ‖θ‖ e ρ = ‖θ_depois − θ_antes‖ / ‖θ_antes‖ (o tamanho relativo do passo).

Saídas (o teste nunca é usado aqui):
- `results/logs/<id>_s<seed>.csv`: o log por passo;
- `results/logs/<id>_s<seed>_val.csv`: a perda na validação por época;
- `results/experimentos.csv`: uma linha por (experimento, seed), com config e métricas.
Se o log de um (id, seed) já existe, a execução é pulada (dá para retomar).

Várias configs podem rodar ao mesmo tempo, em processos separados:

    python -m dengue.experimento configs/passo1/d3_huber.yaml --threads 2
"""

import argparse
import copy
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from dengue import dados, grafo, metricas, modelos, perdas

DIR_RESULTADOS = dados.RAIZ / "results"


@dataclass
class Config:
    id: str
    passo: str = ""  # degrau da escada (só para organizar as tabelas)
    entradas: str = "d3"  # d3 | cru | poucas
    w: int = 4  # semanas de entrada
    cabeca: str = "ultima"  # ultima | todas
    grafo: str = "geo"  # geo | identidade (sem grafo)
    perda: str = "mse"  # mse | huber | tweedie
    huber_delta: float = 1.0
    tweedie_p: float = 1.5
    lr: float = 0.01
    weight_decay: float = 0.01
    frac_warmup: float = 0.05
    passos: int = 920
    lote: int = 32
    clip: float = 5.0
    log_cada: int = 20
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])

    def __post_init__(self):
        for nome, valor, validos in [
            ("entradas", self.entradas, dados.TIPOS_ENTRADAS),
            ("cabeca", self.cabeca, modelos.CABECAS),
            ("grafo", self.grafo, grafo.TIPOS_GRAFO),
            ("perda", self.perda, perdas.PERDAS),
        ]:
            if valor not in validos:
                raise ValueError(f"{nome} deve ser um de {validos}, recebido {valor!r}")
        if min(self.passos, self.lote, self.w) <= 0 or self.lr <= 0:
            raise ValueError("passos, lote, w e lr precisam ser positivos")


def carregar_config(caminho: str | Path) -> Config:
    """Lê o YAML e valida. Chaves desconhecidas dão erro (pega erro de digitação)."""
    conteudo = yaml.safe_load(Path(caminho).read_text(encoding="utf-8")) or {}
    desconhecidas = set(conteudo) - {f.name for f in fields(Config)}
    if desconhecidas:
        raise ValueError(f"Chaves desconhecidas no YAML: {sorted(desconhecidas)}")
    return Config(**conteudo)


def fixar_seed(seed: int) -> None:
    """Fixa as seeds de Python, NumPy e PyTorch para o resultado ser reproduzível."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fator_lr(passo: int, total: int, frac_warmup: float = 0.05) -> float:
    """Warmup + cosseno: sobe linearmente de 0 a 1 nos primeiros `frac_warmup` do treino e
    depois cai até 0 em meio cosseno. Multiplica o η base no passo `passo` (0..total)."""
    warmup = int(frac_warmup * total)
    if passo < warmup:
        return passo / warmup
    return 0.5 * (1 + math.cos(math.pi * (passo - warmup) / max(1, total - warmup)))


def criar_modelo(cfg: Config, df: pd.DataFrame) -> nn.Module:
    return modelos.STGCN(
        grafo.laplaciana_do_projeto(df, cfg.grafo),
        n_entradas=len(dados.nomes_canais(cfg.entradas)),
        w=cfg.w,
        h=dados.H,
        cabeca=cfg.cabeca,
    )


def _tensores(p: dados.Particao) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(np.asarray(p.x, np.float32)), torch.from_numpy(
        np.asarray(p.y, np.float32)
    )


def _norma(tensores) -> float:
    return float(torch.sqrt(sum((t.detach() ** 2).sum() for t in tensores)))


def _perda(cfg: Config, z: torch.Tensor, y: torch.Tensor, reducao: str = "mean") -> torch.Tensor:
    return perdas.calcular(cfg.perda, z, y, cfg.huber_delta, cfg.tweedie_p, reducao)


@torch.no_grad()
def perda_particao(modelo: nn.Module, p: dados.Particao, cfg: Config, lote: int = 256) -> float:
    """Perda média da config (a mesma do treino) numa partição inteira.

    A melhor época é escolhida por ela: escolher pelo MSE favoreceria a perda MSE.
    """
    modelo.eval()
    x, y = _tensores(p)
    soma = sum(
        float(_perda(cfg, modelo(x[i : i + lote]), y[i : i + lote], "sum"))
        for i in range(0, len(x), lote)
    )
    return soma / y.numel()


@torch.no_grad()
def prever(modelo: nn.Module, p: dados.Particao, lote: int = 256) -> np.ndarray:
    """Previsão na escala **bruta** da taxa, [S, H, N], pronta para as métricas."""
    modelo.eval()
    x, _ = _tensores(p)
    saida = torch.cat([modelo(x[i : i + lote]) for i in range(0, len(x), lote)])
    return dados.inverter_alvo(saida.numpy())


def treinar_por_passos(
    modelo: nn.Module,
    p_treino: dados.Particao,
    p_val: dados.Particao,
    cfg: Config,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Treina por exatamente `cfg.passos` passos. Devolve (log por passo, log por época, info).

    Ao final, `modelo` fica com os pesos da época de menor perda na validação.
    """
    fixar_seed(seed)
    x, y = _tensores(p_treino)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    agenda = torch.optim.lr_scheduler.LambdaLR(
        otimizador, lambda t: fator_lr(t, cfg.passos, cfg.frac_warmup)
    )
    gerador = torch.Generator().manual_seed(seed)  # ordem dos lotes reproduzível
    nomes = [n for n, p in modelo.named_parameters() if p.ndim >= 2]

    log, log_val = [], []
    melhor, melhor_estado, melhor_epoca, divergiu, clip_hits = float("inf"), None, 0, False, 0
    passo, epoca = 0, 0
    while passo < cfg.passos and not divergiu:
        epoca += 1
        ordem = torch.randperm(len(x), generator=gerador)
        for i in range(0, len(x), cfg.lote):
            if passo >= cfg.passos:
                break
            modelo.train()
            idx = ordem[i : i + cfg.lote]
            otimizador.zero_grad()
            perda = _perda(cfg, modelo(x[idx]), y[idx])
            if not torch.isfinite(perda):
                divergiu = True
                break
            perda.backward()

            registrar = (passo + 1) % cfg.log_cada == 0
            params = dict(modelo.named_parameters())
            if registrar:
                antes = {n: params[n].detach().clone() for n in nomes}
                grads = {n: float(params[n].grad.norm()) for n in nomes}
            norma_g = float(nn.utils.clip_grad_norm_(modelo.parameters(), cfg.clip))
            clip_hits += norma_g > cfg.clip
            otimizador.step()
            eta = otimizador.param_groups[0]["lr"]  # η_t usado neste passo
            agenda.step()
            passo += 1

            if registrar:
                linha = {
                    "passo": passo,
                    "epoca": epoca,
                    "perda": perda.item(),
                    "grad": norma_g,
                    "theta": _norma(modelo.parameters()),
                    "lr": eta,
                }
                for n in nomes:
                    p = params[n].detach()
                    linha[f"rho/{n}"] = float((p - antes[n]).norm() / (antes[n].norm() + 1e-12))
                    linha[f"gn/{n}"] = grads[n]
                    linha[f"thn/{n}"] = float(p.norm())
                log.append(linha)

        if divergiu:
            break
        perda_val = perda_particao(modelo, p_val, cfg)
        log_val.append({"epoca": epoca, "passo": passo, "perda_val": perda_val})
        if not math.isfinite(perda_val):
            divergiu = True
        elif perda_val < melhor:
            melhor, melhor_epoca = perda_val, epoca
            melhor_estado = copy.deepcopy(modelo.state_dict())

    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    info = {
        "melhor_val_loss": melhor,
        "melhor_epoca": melhor_epoca,
        "val_loss_final": log_val[-1]["perda_val"] if log_val else float("nan"),
        "divergiu": divergiu,
        "clip_hits": int(clip_hits),
        "n_passos_exec": passo,
        "n_epocas": epoca,
    }
    return pd.DataFrame(log), pd.DataFrame(log_val), info


def anexar_linha(caminho: Path, linha: dict, espera_max_s: float = 60.0) -> None:
    """Acrescenta uma linha ao CSV. Uma trava (arquivo `.lock`) deixa vários processos
    rodarem configs em paralelo sem perder linhas."""
    trava = caminho.with_suffix(".lock")
    inicio = time.time()
    while True:
        try:
            os.close(os.open(trava, os.O_CREAT | os.O_EXCL))
            break
        except FileExistsError:
            if time.time() - inicio > espera_max_s:
                msg = f"Trava presa em {trava}; apague-a se nada estiver rodando"
                raise TimeoutError(msg) from None
            time.sleep(0.2)
    try:
        novo = pd.DataFrame([linha])
        if caminho.exists():
            novo = pd.concat([pd.read_csv(caminho), novo], ignore_index=True)
        novo.to_csv(caminho, index=False)
    finally:
        trava.unlink()


def executar(
    cfg: Config,
    df: pd.DataFrame | None = None,
    seeds=None,
    dir_resultados: str | Path = DIR_RESULTADOS,
) -> pd.DataFrame:
    """Roda a config para cada seed e devolve as linhas adicionadas ao `experimentos.csv`."""
    df = dados.carregar_tabela() if df is None else df
    dir_resultados = Path(dir_resultados)
    dir_logs = dir_resultados / "logs"
    dir_logs.mkdir(parents=True, exist_ok=True)
    caminho_exp = dir_resultados / "experimentos.csv"

    particoes = dados.preparar(df, cfg.entradas, cfg.w)
    p_treino, p_val = particoes["treino"], particoes["validacao"]
    limiar = metricas.limiar_surto(dados.taxa_treino(df))

    linhas = []
    for seed in cfg.seeds if seeds is None else seeds:
        nome = f"{cfg.id}_s{seed}"
        if (dir_logs / f"{nome}.csv").exists():
            print(f"[pula] {nome} já tem log")
            continue
        inicio = time.time()
        fixar_seed(seed)
        modelo = criar_modelo(cfg, df)
        log, log_val, info = treinar_por_passos(modelo, p_treino, p_val, cfg, seed)
        y_hat = prever(modelo, p_val)
        config = {k: v for k, v in asdict(cfg).items() if k != "seeds"}
        linha = {
            **config,
            "seed": seed,
            "n_parametros": sum(p.numel() for p in modelo.parameters()),
            **info,
            **metricas.resumo(p_val.y_bruto, y_hat, limiar),
            "tempo_s": round(time.time() - inicio, 1),
        }
        log.to_csv(dir_logs / f"{nome}.csv", index=False)
        log_val.to_csv(dir_logs / f"{nome}_val.csv", index=False)
        anexar_linha(caminho_exp, linha)
        linhas.append(linha)
        print(
            f"[ok] {nome}: val MAE {linha['mae']:.4f} | val loss {info['melhor_val_loss']:.4f}"
            f" | {linha['tempo_s']:.0f} s"
        )
    return pd.DataFrame(linhas)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Roda um experimento descrito num YAML.")
    parser.add_argument("configs", nargs="+", help="caminho de um ou mais YAML")
    parser.add_argument("--seeds", type=int, nargs="*", help="sobrescreve as seeds do YAML")
    parser.add_argument(
        "--resultados", default=DIR_RESULTADOS, help="pasta de saída (padrão: results/)"
    )
    parser.add_argument(
        "--threads", type=int, help="threads do PyTorch (útil ao rodar várias configs juntas)"
    )
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    df = dados.carregar_tabela()
    for caminho in args.configs:
        executar(carregar_config(caminho), df, seeds=args.seeds, dir_resultados=args.resultados)


if __name__ == "__main__":
    main()
