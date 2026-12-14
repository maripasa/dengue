"""Modelos próprios para o total do Ceará (fase 3).

Prevê a soma estadual da série-alvo (p.y.sum(1)) a partir de variáveis agregadas do estado.
Saída como fator sobre a referência estadual (4 × total da última semana, no alvo mensal):
  r = (Y + 1) / (B + 1)
- ridge: regressão ridge em log r (alpha escolhido na validação)
- lgbm:  LightGBM L1 em r, ponderado por B + 1 (= MAE em casos), árvores pequenas
"""
import os

import numpy as np

from core import SEED, Timer, log_result, persistence, save_preds, state_metrics
from tabular import lag as _lag, roll as _roll


def roll(x, k):  # versões 1-D de tabular.roll/lag
    return _roll(x[:, None], k)[:, 0]


def lag(x, k):
    return _lag(x[:, None], k)[:, 0]


def state_features(p, h):
    Y = p.y.sum(1)                                   # série-alvo estadual
    w = p.cases.sum(1) if not p.target.startswith("prob") else p.probable.sum(1)  # semanal
    ly = np.log1p
    f = {}
    for k in range(8):
        f[f"w_lag{k}"] = ly(lag(w, k))
    for k in [4, 8, 13, 26, 52]:
        f[f"w_ma{k}"] = ly(roll(w, k))
    f["w_trend4"] = ly(roll(w, 4)) - ly(lag(roll(w, 4), 4))
    f["w_trend2"] = ly(roll(w, 2)) - ly(lag(roll(w, 2), 2))
    f["y_lastyear"] = ly(lag(Y, 52 - h))            # mesma janela do ano anterior
    f["y_lastyear_ratio"] = ly(lag(Y, 52 - h)) - ly(lag(Y, 52))
    active = (_roll(p.cases, 4) > 0).sum(1).astype(float)   # municípios com casos nas últimas 4 semanas
    f["n_active"] = active
    f["n_active_trend"] = active - lag(active, 4)
    f["lab_frac8"] = roll(p.lab.sum(1), 8) / np.maximum(roll(p.cases.sum(1), 8), 1)
    pw = p.pop / p.pop.sum(1, keepdims=True)         # clima ponderado pela população
    prec, temp = (np.nan_to_num(p.prec) * pw).sum(1), (np.nan_to_num(p.temp) * pw).sum(1)
    for k, s in [(4, 0), (4, 4), (4, 8), (13, 0)]:
        f[f"prec_ma{k}_l{s}"] = lag(roll(prec, k), s)
        f[f"temp_ma{k}_l{s}"] = lag(roll(temp, k), s)
    f["inc52"] = ly(roll(w, 52) * 52 * 1e5 / p.pop.sum(1))
    from datetime import date
    doy = np.array([date.fromisoformat(x).timetuple().tm_yday for x in p.weeks])
    ang = 2 * np.pi * ((doy + 7 * h) % 365.25) / 365.25
    f["sin_w"], f["cos_w"] = np.sin(ang), np.cos(ang)
    names = sorted(f)
    return np.stack([f[n] for n in names], -1), names


def run_state(p, batch, exp_id, h, kind="lgbm", params=None, test=False):
    params = params or {}
    with Timer() as tm:
        X, names = state_features(p, h)
        Y = p.y.sum(1)
        B = lambda tgt: persistence(p, tgt, h).sum(1)
        splits = ["val"] + (["test"] if test else [])
        tr, va = p.targets("train", h), p.targets("val", h)
        Xtr, Xva = np.nan_to_num(X[tr - h]), np.nan_to_num(X[va - h])
        rtr, rva = (Y[tr] + 1) / (B(tr) + 1), (Y[va] + 1) / (B(va) + 1)
        if kind == "ridge":
            from sklearn.linear_model import Ridge
            from sklearn.preprocessing import StandardScaler
            sc = StandardScaler().fit(Xtr)
            best = None
            for alpha in [0.1, 1, 10, 100, 1000]:
                m = Ridge(alpha=alpha).fit(sc.transform(Xtr), np.log(rtr))
                pr = (B(va) + 1) * np.exp(m.predict(sc.transform(Xva))) - 1
                e = np.abs(np.clip(pr, 0, None) - Y[va]).mean()
                if best is None or e < best[0]:
                    best = (e, alpha, m)
            _, alpha, model = best
            fit_info = {"alpha": alpha}
            predict = lambda Xs: np.exp(model.predict(sc.transform(Xs)))
        else:
            import lightgbm as lgb
            model = lgb.LGBMRegressor(objective="l1", n_estimators=2000, learning_rate=params.get("lr", 0.02),
                                      num_leaves=params.get("leaves", 7), min_child_samples=params.get("min_child", 20),
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      random_state=params.get("seed", SEED), n_jobs=int(os.environ.get("LGBM_THREADS", 4)),
                                      verbose=-1)
            model.fit(Xtr, rtr, sample_weight=B(tr) + 1, eval_set=[(Xva, rva)], eval_sample_weight=[B(va) + 1],
                      eval_metric="l1", callbacks=[lgb.early_stopping(200, verbose=False)])
            fit_info = {"best_iter": model.best_iteration_}
            predict = lambda Xs: model.predict(Xs, num_iteration=model.best_iteration_)
        preds = {}
        for s in splits:
            tgt = p.targets(s, h)
            preds[f"{s}_state"] = np.clip((B(tgt) + 1) * predict(np.nan_to_num(X[tgt - h])) - 1, 0, None)
    res = {s: state_metrics(p, preds[f"{s}_state"], s, h) for s in splits}
    for s in splits:
        res[s].update({"mae": res[s]["state_mae"], "skill": res[s]["state_skill"], "skill_ge10": 0.0})
    save_preds(batch, exp_id, h, **preds)
    return log_result(batch, exp_id, f"estadual_{kind}", {**params, **fit_info}, h, res["val"], res.get("test"),
                      tm.seconds, "métricas do total estadual (mae/skill = state_mae/state_skill)")
