# STGCN-Dengue: do Desafio 3 às melhorias

**[Página interativa dos experimentos](https://gabrielhca.github.io/STGNN-Dengue-v2/)**: a escada de degraus, previsto × real na validação e no teste e a arquitetura de cada modelo. O arquivo está em [`docs/index.html`](docs/index.html).

Previsão semanal da taxa de internações por dengue nos 79 municípios do Rio de Janeiro (1999 a 2021), 4 semanas à frente, com um STGCN (rede neural em grafo espaço-temporal).

O ponto de partida é a configuração a que chegamos no **Desafio 3**. A partir dela, seguimos as dicas do professor, um degrau de cada vez:

1. investir primeiro no sinal de treino (a **perda**);
2. testar **dados crus contra features feitas à mão** e cortar o que não ajuda;
3. verificar se o **grafo** faz diferença.

Em cada degrau muda uma coisa só, e a vencedora segue para o próximo. Toda escolha é feita na validação (2013 a 2015), com 3 seeds. O teste (2016 a 2021) é usado uma única vez, no final.

## A escada

| Passo | Pergunta | Configs |
|---|---|---|
| 0 | De onde partimos? | D3: o Desafio 3 como foi. Persistência como referência |
| 1 | Qual perda? | D3 com Huber e D3 com Tweedie |
| 2a | Como dar o passado ao modelo? | à mão (D3), cru longo (W = 16) e cru curto (W = 4) |
| 2b | Quais variáveis bastam? | só taxa e clima |
| 3 | O grafo ajuda? | a vencedora sem grafo (L~ = I) |

## Como rodar

```bash
pip install -e ".[dev]"
# copie data/dengue_33_rio_de_janeiro.csv (veja data/README.md)
python -m dengue.experimento configs/passo0/d3.yaml
python -m dengue.escada 1            # tabela e vencedora do passo 1
ruff check . && pytest
```

## Estrutura

```
src/dengue/   dados · grafo · modelos · perdas · metricas · baselines · experimento · escada
configs/      um YAML por config, separados por passo
notebooks/    01_dados · 02_grafo · 03_ponto_de_partida_e_perda · 04_entradas · 05_grafo_e_teste
results/      experimentos.csv, logs por passo e tabelas
tests/        alinhamento das semanas-alvo, vazamento, modelo, executor
```
