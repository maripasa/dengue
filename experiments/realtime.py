"""Simulação do atraso de notificação (fase 4, E03).

Em tempo real, na semana t, a semana t − j só tem uma fração c(j) das notificações digitadas
(resultados/completude.json, medido com DT_DIGITA − DT_NOTIFIC, 2021–2026):
c = 0,29 (j = 0), 0,61, 0,76, 0,83, 0,87, 0,90, 0,92, 0,93, 0,94 (j = 8); depois disso ~ completo.
Cada origem t vê sua própria "fotografia": L_j[t] ~ Binomial(x[t − j], c(j)), sorteada de forma
independente por origem (como na realidade, a mesma semana aparece mais completa em origens
posteriores). O alvo continua sendo o valor final.

Variáveis só a partir do que existiria em tempo real: defasagens e médias das semanas recentes
(da fotografia), semanas mais antigas (≥ 9 semanas, ~completas), vizinhos e total estadual da
fotografia, calendário, clima e população. Mesmo conjunto com c = 1 ("oráculo") isola o efeito do
atraso. Referências em tempo real: 4 × última semana como aparece (L_0), corrigida (L_0 / c(0)),
penúltima corrigida (L_1 / c(1)) e média corrigida das semanas 1–2.
"""
import json
from pathlib import Path

import numpy as np

from core import SEED, Timer, evaluate, log_result, save_preds

COMP = Path(__file__).resolve().parent / "resultados" / "completude.json"
J = 9


def snapshots(x, comp, seed, thin=True):
    """L[j] = fotografia da semana t − j vista na origem t (array [J, T, N])."""
    rng = np.random.default_rng(seed)
    T, N = x.shape
    L = np.full((J, T, N), np.nan)
    xi = np.nan_to_num(x).astype(np.int64)
    for j in range(J):
        src = np.zeros_like(xi)
        src[j:] = xi[:T - j]
        L[j] = rng.binomial(src, comp[j]) if thin else src
        L[j][:j] = np.nan
    return L


def rt_features(p, h, L, comp):
    from tabular import lag, roll, spatial_weights
    wk = p.probable if p.target.startswith("prob") else p.cases
    ly = np.log1p
    f = {}
    for j in range(J):
        f[f"rt_l{j}"] = ly(L[j])
    corr = np.stack([L[j] / comp[j] for j in range(J)])            # fotografias corrigidas pela completude
    for k in [2, 4, 8]:
        f[f"rt_ma{k}"] = ly(np.nanmean(L[:k], 0))
        f[f"rt_cma{k}"] = ly(np.nanmean(corr[:k], 0))
    f["rt_cma4_shift"] = ly(np.nanmean(corr[1:5], 0))              # sem a semana atual (a mais incompleta)
    f["rt_trend"] = ly(np.nanmean(corr[1:3], 0)) - ly(np.nanmean(corr[3:5], 0))
    old = lag(wk, J)                                                # semanas ≥ 9 atrás: ~completas
    for k in [4, 13, 26, 52]:
        f[f"rt_old_ma{k}"] = ly(roll(old, k))
    f["rt_lastyear"] = ly(lag(roll(wk, 4), 52 - h))
    w = spatial_weights(p, "adj")
    f["rt_nb_cma4"] = ly(np.nan_to_num(np.nanmean(corr[1:5], 0)) @ w.T)
    st = np.nansum(corr[1:5], 0).sum(1, keepdims=True)
    f["rt_state_cma4"] = np.repeat(ly(st), p.N, 1)
    from datetime import date
    doy = np.array([date.fromisoformat(x).timetuple().tm_yday for x in p.weeks])
    ang = 2 * np.pi * ((doy + 7 * h) % 365.25) / 365.25
    f["sin_w"], f["cos_w"] = [np.repeat(v[:, None], p.N, 1) for v in (np.sin(ang), np.cos(ang))]
    for k, s in [(4, 0), (4, 4), (13, 0)]:
        f[f"prec_ma{k}_l{s}"] = lag(roll(p.prec, k), s)
        f[f"temp_ma{k}_l{s}"] = lag(roll(p.temp, k), s)
    f["log_pop"] = np.log(p.pop)
    f["rt_inc_old52"] = ly(roll(old, 52) * 52 * 1e5 / p.pop)
    return f


def run_rt(p, batch, exp_id, h, thin=True, seed=SEED, test=False):
    import lightgbm as lgb
    import os
    from tabular import design
    comp = json.load(open(COMP))["completude"] if thin else [1.0] * J
    with Timer() as tm:
        L = snapshots(p.probable if p.target.startswith("prob") else p.cases, comp, seed=seed + 1000, thin=thin)
        f = rt_features(p, h, L, comp)
        tr, va = p.targets("train", h), p.targets("val", h)
        Xtr, _ = design(f, tr - h)
        Xva, _ = design(f, va - h)
        # base multiplicativa (l1ratio): média corrigida das semanas 1–2, × 4
        base = 4 * np.nanmean(np.stack([L[j] / comp[j] for j in [1, 2]]), 0)
        s = lambda tgt: np.nan_to_num(base[tgt - h]).reshape(-1) + 1
        r = lambda tgt: (p.y[tgt].reshape(-1) + 1) / s(tgt)
        m = lgb.LGBMRegressor(objective="l1", n_estimators=3000, learning_rate=0.03, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=seed, n_jobs=int(os.environ.get("LGBM_THREADS", 14)), verbose=-1)
        m.fit(Xtr, r(tr), sample_weight=s(tr), eval_set=[(Xva, r(va))], eval_sample_weight=[s(va)],
              eval_metric="l1", callbacks=[lgb.early_stopping(200, verbose=False)])
        splits = ["val"] + (["test"] if test else [])
        preds, res = {}, {}
        for sp in splits:
            tgt = p.targets(sp, h)
            X, _ = design(f, tgt - h)
            preds[sp] = np.clip(m.predict(X, num_iteration=m.best_iteration_) * s(tgt) - 1, 0, None).reshape(len(tgt), p.N)
            res[sp] = evaluate(p, preds[sp], sp, h)       # skill contra 4 × última semana FINAL (referência comum)
            y = p.y[tgt]
            naive = {"as_seen": 4 * L[0][tgt - h], "corr_l0": 4 * L[0][tgt - h] / comp[0],
                     "corr_l1": 4 * L[1][tgt - h] / comp[1], "corr_l12": base[tgt - h]}
            for k, v in naive.items():
                res[sp][f"rt_naive_{k}_mae"] = float(np.abs(np.nan_to_num(v) - y).mean())
            best = min(res[sp][f"rt_naive_{k}_mae"] for k in naive)
            res[sp]["skill_vs_best_rt_naive"] = 1 - res[sp]["mae"] / best
    save_preds(batch, exp_id, h, **preds)
    return log_result(batch, exp_id, "lgbm_tempo_real", {"thin": thin, "seed": seed, "completude": comp}, h,
                      res["val"], res.get("test"), tm.seconds,
                      "skill = contra 4 × última semana final; skill_vs_best_rt_naive = contra a melhor regra em tempo real")
