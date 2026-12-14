# Previsão de dengue nos municípios do Ceará com LSTM e redes neurais em grafos

Projeto da disciplina RPAD (modalidade 1, dados públicos).

Toda semana, para cada um dos 184 municípios do Ceará, o código prevê os casos
prováveis de dengue no próximo mês (semanas t+1..t+4) e compara modelos com e
sem informação de outros municípios (LSTM, LSTM + GCN/GAT/GraphSAGE/GIN,
LightGBM, XGBoost, Random Forest, regressão linear, ARIMA), sempre contra a
referência "4 × a última semana".

Modelo final: média de uma LSTM (26 semanas) e um LightGBM, 3 sementes cada;
erra 15,7% menos que a referência no teste (nov./2023–ago./2026).

## Estrutura

```
prepare_data.py          baixa o SINAN (Ceará), a malha do IBGE e o clima; gera o
                         painel semanal de confirmados e o grafo de vizinhança
experiments/             pipeline dos experimentos (ver experiments/README.md)
  build_panel.py         painel completo (casos, prováveis, clima, população, grafos)
  build_regic.py         grafos de deslocamento (REGIC 2018)
  download_extra.py      clima extra (NASA POWER)
  build_extra.py         umidade, uso do solo (MapBiomas), saneamento (Censo 2022)
  core.py                painel, divisão por data, métricas, bootstrap, registro
  tabular.py             variáveis, linhas de base e LightGBM
  nn.py                  LSTM / GRU e camadas de grafo
  state.py               modelo próprio para o total do estado
  outros_modelos.py      regressão linear, Random Forest, XGBoost
  arima.py               ARIMA por município
  probabilistic.py       intervalos de previsão e classificador de alerta
  realtime.py            simulação do atraso de notificação
  run.py                 todos os lotes de experimentos
  compare.py, ...        comparações pareadas, combinações, resumos
dengue_gcn/, notebooks/  primeira versão (LSTM + GCN, notebook Marimo)
```

## Reproduzir

Requer Python 3.12+. Tudo roda em CPU.

```bash
python3 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -r experiments/requirements.txt

# 1. dados (baixados para data/, fora do Git)
.venv/bin/python prepare_data.py
.venv/bin/python experiments/build_panel.py
.venv/bin/python experiments/build_regic.py        # requer o REGIC 2018 em data/raw/regic/

# 2. modelo final (casos prováveis, próximo mês)
cd experiments
DENGUE_TARGET=prob_m4 ../.venv/bin/python run.py D03a   # linhas de base, LightGBM, modelo estadual
DENGUE_TARGET=prob_m4 ../.venv/bin/python run.py D03b   # LSTM
```

Cada execução acrescenta uma linha com parâmetros e métricas em
`experiments/resultados/registros.jsonl` e salva as previsões em `runs/exp/`;
`compare.py` faz as comparações pareadas (bootstrap em blocos de 8 semanas).
Os lotes disponíveis estão no dicionário `BATCHES` de `experiments/run.py`.

## Dados

| Dado | Fonte |
|---|---|
| Notificações de dengue 2007–2026 | SINAN, microdados abertos (DATASUS / OpenDataSUS) |
| Chuva, temperatura, umidade | NASA POWER (API diária) |
| População | IBGE, SIDRA tabela 6579 |
| Malha municipal | IBGE, malha 2025 |
| Deslocamentos | IBGE, REGIC 2018 |
| Uso do solo / saneamento | MapBiomas coleção 11 / Censo 2022 (SIDRA 9397) |
