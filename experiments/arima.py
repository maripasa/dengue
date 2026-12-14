"""Fase 5 (F03): ARIMA por município, a referência mais comum na literatura de previsão de dengue.

Para cada município: série semanal log(1 + prováveis) com 2 pares de termos de Fourier anuais como
variáveis exógenas (sazonalidade). Ordem escolhida pelo AIC no treino entre (1,0,0), (2,0,0), (1,0,1),
(2,0,1), (1,1,1). Parâmetros estimados uma vez no treino e mantidos fixos; em cada origem da validação o
filtro de Kalman é atualizado com os dados até t (sem re-estimar) e prevê as 4 semanas seguintes; a
previsão mensal é a soma de expm1 das previsões semanais. Municípios sem variação no treino usam
4 × última semana.
"""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ORDERS = [(1, 0, 0), (2, 0, 0), (1, 0, 1), (2, 0, 1), (1, 1, 1)]


def _fourier(T, weeks_per_year=52.18, K=2):
    t = np.arange(T)
    return np.column_stack([f(2 * np.pi * k * t / weeks_per_year) for k in range(1, K + 1) for f in (np.sin, np.cos)])


def _one(args):
    x, n_train, origins, h = args
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    warnings.filterwarnings("ignore")
    y = np.log1p(np.nan_to_num(x))
    ex = _fourier(len(y))
    if y[:n_train].std() < 1e-6:
        return None, None
    best, best_aic = None, np.inf
    for order in ORDERS:
        try:
            trend = "c" if order[1] == 0 else "n"
            r = SARIMAX(y[:n_train], exog=ex[:n_train], order=order, trend=trend).fit(disp=False, maxiter=200)
            if r.aic < best_aic:
                best, best_aic = (order, trend, r.params), r.aic
        except Exception:
            continue
    if best is None:
        return None, None
    order, trend, params = best
    out = np.zeros(len(origins))
    for i, o in enumerate(origins):
        m = SARIMAX(y[:o + 1], exog=ex[:o + 1], order=order, trend=trend)
        r = m.filter(params)
        f = r.forecast(4, exog=ex[o + 1:o + 5])
        out[i] = np.clip(np.expm1(f), 0, None).sum()
    return out, order


def run_arima(p, batch, h=4, workers=None):
    from core import Timer, evaluate, log_result, save_preds
    assert h == 4 and p.target == "prob_m4", "ARIMA implementado para prováveis, próximo mês"
    workers = workers or int(os.environ.get("SK_THREADS", 8))
    with Timer() as tm:
        tgt = p.targets("val", h)
        origins = tgt - h
        n_train = p.val_start - h                  # só semanas conhecidas antes da primeira origem de validação
        jobs = [(p.probable[:, i], n_train, origins, h) for i in range(p.N)]
        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_one, jobs, chunksize=4))
        pred = np.zeros((len(tgt), p.N))
        orders = {}
        for i, (o, order) in enumerate(res):
            pred[:, i] = o if o is not None else p.naive_series[origins, i]
            orders[str(order)] = orders.get(str(order), 0) + 1
    m = evaluate(p, pred, "val", h)
    save_preds(batch, "arima", h, val=pred)
    return log_result(batch, "arima", "arima", {"orders": orders, "fourier_pairs": 2}, h, m, None, tm.seconds)
