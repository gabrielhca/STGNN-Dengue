"""Pesos treinados e previsões salvas, para analisar os modelos sem treinar de novo.

    python -m dengue.previsoes configs/passo3/poucas_sem_grafo.yaml --threads 2

Para cada seed da config:
1. treina com o mesmo protocolo do executor (ou carrega os pesos, se já existem) e guarda em
   `results/modelos/<id>_s<seed>.pt` (fora do git);
2. confere que o MAE na validação é o mesmo do `experimentos.csv` (o treino é determinístico);
3. salva a série **estadual** prevista na validação em
   `results/previsoes/<id>_s<seed>_validacao.csv`: data-alvo, horizonte, média estadual real
   e prevista (é o que a análise de alerta usa).

O teste nunca passa por aqui.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dengue import dados, experimento, metricas

DIR_RESULTADOS = dados.RAIZ / "results"


def serie_estadual(p: dados.Particao, y_hat: np.ndarray) -> pd.DataFrame:
    """Média dos 79 municípios, real e prevista, por (data-alvo, horizonte)."""
    S, H = p.datas_alvo.shape
    return pd.DataFrame(
        {
            "data_alvo": p.datas_alvo.ravel(),
            "h": np.tile(np.arange(1, H + 1), S),
            "real": p.y_bruto.mean(axis=-1).ravel(),
            "previsto": y_hat.mean(axis=-1).ravel(),
        }
    )


def treinar_ou_carregar(
    cfg: experimento.Config,
    df: pd.DataFrame,
    particoes: dict[str, dados.Particao],
    seed: int,
    dir_resultados: Path = DIR_RESULTADOS,
) -> torch.nn.Module:
    """Modelo treinado da (config, seed), com os pesos guardados em `results/modelos/`."""
    caminho = Path(dir_resultados) / "modelos" / f"{cfg.id}_s{seed}.pt"
    experimento.fixar_seed(seed)
    modelo = experimento.criar_modelo(cfg, df)
    if caminho.exists():
        modelo.load_state_dict(torch.load(caminho))
        return modelo.eval()
    experimento.treinar_por_passos(modelo, particoes["treino"], particoes["validacao"], cfg, seed)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    torch.save(modelo.state_dict(), caminho)
    return modelo.eval()


def gerar(
    cfg: experimento.Config,
    df: pd.DataFrame,
    seeds=None,
    dir_resultados: str | Path = DIR_RESULTADOS,
    tolerancia_mae: float = 1e-3,
) -> list[Path]:
    """Treina (ou carrega) cada seed e salva a série estadual da validação."""
    dir_resultados = Path(dir_resultados)
    particoes = dados.preparar(df, cfg.entradas, cfg.w)
    p_val = particoes["validacao"]
    caminho_exp = dir_resultados / "experimentos.csv"
    registrado = pd.read_csv(caminho_exp) if caminho_exp.exists() else pd.DataFrame()
    saidas = []
    for seed in cfg.seeds if seeds is None else seeds:
        modelo = treinar_ou_carregar(cfg, df, particoes, seed, dir_resultados)
        y_hat = experimento.prever(modelo, p_val)
        mae = metricas.mae(p_val.y_bruto, y_hat)
        linha = (
            registrado[(registrado["id"] == cfg.id) & (registrado["seed"] == seed)]
            if not registrado.empty
            else registrado
        )
        if not linha.empty and abs(linha["mae"].iloc[0] - mae) > tolerancia_mae:
            raise RuntimeError(
                f"{cfg.id} seed {seed}: MAE {mae:.4f} difere do registrado "
                f"{linha['mae'].iloc[0]:.4f}; o retreino não reproduziu o experimento"
            )
        destino = dir_resultados / "previsoes" / f"{cfg.id}_s{seed}_validacao.csv"
        destino.parent.mkdir(parents=True, exist_ok=True)
        serie_estadual(p_val, y_hat).to_csv(destino, index=False)
        saidas.append(destino)
        print(f"[ok] {cfg.id}_s{seed}: val MAE {mae:.4f} -> {destino.name}", flush=True)
    return saidas


def main(argv=None):
    parser = argparse.ArgumentParser(description="Guarda pesos e previsões da validação.")
    parser.add_argument("configs", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--resultados", default=DIR_RESULTADOS)
    args = parser.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    df = dados.carregar_tabela()
    for caminho in args.configs:
        gerar(experimento.carregar_config(caminho), df, args.seeds, args.resultados)


if __name__ == "__main__":
    main()
