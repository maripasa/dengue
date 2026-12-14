# Experimentos

| Arquivo | Função |
|---|---|
| `build_panel.py` | Monta `data/processed/exp_v1/panel.npz` (casos, prováveis, clima, população, grafos) |
| `build_regic.py` | Grafos de deslocamento do REGIC 2018 → `regic.npz` |
| `download_extra.py`, `build_extra.py` | Umidade, temperatura máx./mín., uso do solo, saneamento → `extra.npz` |
| `analyze_data.py` | Análise descritiva dos dados |
| `core.py` | Painel, divisão por data, referência, métricas com bootstrap, registro |
| `tabular.py` | Variáveis, linhas de base e LightGBM |
| `nn.py` | LSTM/GRU, camadas GCN, GAT, GraphSAGE, GIN; saída como fator sobre a referência |
| `state.py` | Modelo próprio para o total do Ceará |
| `outros_modelos.py` | Regressão linear (ridge), Random Forest, XGBoost |
| `arima.py` | ARIMA por município (com termos de Fourier) |
| `probabilistic.py` | Intervalos de previsão (quantis + calibração) e alerta |
| `realtime.py` | Simulação do atraso de notificação |
| `run.py` | Lotes de experimentos (`python run.py <lote>`) |
| `compare.py` | Comparação pareada de dois modelos (IC por bootstrap em blocos) |
| `ensemble.py`, `by_year.py`, `rescore.py`, `summarize.py` | Combinações, métricas por ano, recálculo, tabelas |
| `f01_analise.py`, `f02_resumo.py`, `f02_blend.py`, `figuras_relatorio.py` | Resumos e figuras |

## Variável `DENGUE_TARGET`

Escolhe a série-alvo para todo o código: `cases` (confirmados semanais), `m4`
(confirmados no próximo mês), `prob`, `prob_m4` (prováveis no próximo mês,
alvo final). `run.py` recusa um lote rodado com o alvo errado. No alvo mensal,
a referência é 4 × a última semana.

## Divisão

Pela data da semana-alvo: treino até 2020-11-08, validação até 2023-10-29,
teste até 2026-08-30. Toda escolha é feita na validação; o teste só é
calculado nos lotes com `test=True`.

## Saídas

- `resultados/registros.jsonl`: uma linha por execução (parâmetros, métricas
  de validação e teste, tempo).
- `runs/exp/<lote>/<id>_h<h>.npz`: previsões, usadas por `compare.py` e
  `ensemble.py`.
- `logs/`: saída de cada lote.
