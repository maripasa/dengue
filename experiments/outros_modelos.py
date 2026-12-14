"""Fase 5 (F02): outros modelos tabulares sobre exatamente as mesmas variáveis do LightGBM (grupos "all",
histórico padrão), mesma divisão e mesmas métricas.

- Regressão linear (ridge):
  * "log": alvo log(1 + y), previsão expm1;
  * "fator": alvo log((y + 1) / (b + 1)), b = 4 × última semana; previsão (b + 1)·exp(ŷ) − 1
    (a mesma forma de saída das redes).
  Ausentes imputados pela mediana do treino; variáveis padronizadas com média e desvio do treino.
  α escolhido na validação.
- Random Forest (scikit-learn): alvo fator em log (o erro quadrático em log se comporta como uma
  previsão do tipo mediana, mais próxima do MAE) e alvo em contagens; mesma imputação.
- XGBoost: perda L1 (reg:absoluteerror) em contagens, histograma, parada antecipada de 200 rodadas
  pelo MAE da validação — o equivalente direto do LightGBM L1.
"""
import os

import numpy as np

from core import SEED, Timer, evaluate, log_result, persistence, save_preds
from tabular import build_features, design

ALL = ["local", "season", "notif", "spatial", "climate", "pop"]
THREADS = int(os.environ.get("SK_THREADS", 14))


def _data(p, h):
    f = build_features(p, ALL, h)
    out = {}
    for sp in ["train", "val"]:
        tgt = p.targets(sp, h)
        X, names = design(f, tgt - h)
        b = persistence(p, tgt, h).reshape(-1)
        out[sp] = (X, p.y[tgt].reshape(-1), b, tgt)
    return out, names


def _impute_scale(Xtr, *others):
    med = np.nanmedian(Xtr, 0)
    med = np.where(np.isnan(med), 0, med)
    fill = lambda X: np.where(np.isnan(X), med, X)
    Xtr = fill(Xtr)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    return [(Xtr - mu) / sd] + [(fill(X) - mu) / sd for X in others]


def _finish(p, batch, exp_id, model, params, h, pv, tm):
    tgt = p.targets("val", h)
    pred = np.clip(pv, 0, None).reshape(len(tgt), p.N)
    res = evaluate(p, pred, "val", h)
    save_preds(batch, exp_id, h, val=pred)
    return log_result(batch, exp_id, model, params, h, res, None, tm.seconds)


def run_linear(p, batch, h, alphas=(0.1, 1, 10, 100, 1000)):
    from sklearn.linear_model import Ridge
    d, _ = _data(p, h)
    (Xtr, ytr, btr, _), (Xva, yva, bva, _) = d["train"], d["val"]
    Xtr_s, Xva_s = _impute_scale(Xtr, Xva)
    for kind in ["log", "fator"]:
        for a in alphas:
            with Timer() as tm:
                if kind == "log":
                    m = Ridge(alpha=a).fit(Xtr_s, np.log1p(ytr))
                    pv = np.expm1(m.predict(Xva_s))
                else:
                    m = Ridge(alpha=a).fit(Xtr_s, np.log((ytr + 1) / (btr + 1)))
                    pv = (bva + 1) * np.exp(np.clip(m.predict(Xva_s), -6, 6)) - 1
            _finish(p, batch, f"linear_{kind}_a{a:g}", "ridge", {"kind": kind, "alpha": a}, h, pv, tm)


def run_rf(p, batch, h, configs, seeds=(42,)):
    from sklearn.ensemble import RandomForestRegressor
    d, _ = _data(p, h)
    (Xtr, ytr, btr, _), (Xva, yva, bva, _) = d["train"], d["val"]
    Xtr_s, Xva_s = _impute_scale(Xtr, Xva)
    for kind, leaf, mf in configs:
        for seed in seeds:
            with Timer() as tm:
                m = RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf, max_features=mf,
                                          n_jobs=THREADS, random_state=seed)
                if kind == "fator":
                    m.fit(Xtr_s, np.log((ytr + 1) / (btr + 1)))
                    pv = (bva + 1) * np.exp(m.predict(Xva_s)) - 1
                else:
                    m.fit(Xtr_s, ytr)
                    pv = m.predict(Xva_s)
            _finish(p, batch, f"rf_{kind}_leaf{leaf}_mf{mf}_s{seed}", "random_forest",
                    {"kind": kind, "min_samples_leaf": leaf, "max_features": mf, "seed": seed}, h, pv, tm)


def run_xgb(p, batch, h, configs, seeds=(42,), n_estimators=3000, tag=""):
    import xgboost as xgb
    d, _ = _data(p, h)
    (Xtr, ytr, _, _), (Xva, yva, _, _) = d["train"], d["val"]
    for depth, lr, mcw in configs:
        for seed in seeds:
            with Timer() as tm:
                m = xgb.XGBRegressor(objective="reg:absoluteerror", tree_method="hist", n_estimators=n_estimators,
                                     learning_rate=lr, max_depth=depth, min_child_weight=mcw, subsample=0.8,
                                     colsample_bytree=0.8, reg_lambda=1.0, early_stopping_rounds=200,
                                     eval_metric="mae", n_jobs=THREADS, random_state=seed)
                m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
                pv = m.predict(Xva, iteration_range=(0, m.best_iteration + 1))
            _finish(p, batch, f"xgb{tag}_d{depth}_lr{lr:g}_mcw{mcw}_s{seed}", "xgboost",
                    {"max_depth": depth, "lr": lr, "min_child_weight": mcw, "seed": seed,
                     "best_iter": int(m.best_iteration), "n_estimators": n_estimators}, h, pv, tm)


def run_xgb_fator(p, batch, h, configs, seeds=(42,)):
    """XGBoost com o alvo como fator sobre 4 × última semana (como as redes e o RF):
    "l1fator": L1 em r = (y + 1)/(b + 1) com peso b + 1 (equivale ao MAE em contagens, igual ao l1ratio do LightGBM);
    "logfator": erro quadrático em log r."""
    import xgboost as xgb
    d, _ = _data(p, h)
    (Xtr, ytr, btr, _), (Xva, yva, bva, _) = d["train"], d["val"]
    for kind, depth, lr in configs:
        for seed in seeds:
            with Timer() as tm:
                if kind == "l1fator":
                    obj, ztr, zva, wtr, wva = ("reg:absoluteerror", (ytr + 1) / (btr + 1), (yva + 1) / (bva + 1),
                                               btr + 1, bva + 1)
                else:
                    obj, ztr, zva, wtr, wva = ("reg:squarederror", np.log((ytr + 1) / (btr + 1)),
                                               np.log((yva + 1) / (bva + 1)), None, None)
                m = xgb.XGBRegressor(objective=obj, tree_method="hist", n_estimators=5000, learning_rate=lr,
                                     max_depth=depth, min_child_weight=20, subsample=0.8, colsample_bytree=0.8,
                                     reg_lambda=1.0, early_stopping_rounds=200, n_jobs=THREADS, random_state=seed,
                                     base_score=1.0 if kind == "l1fator" else 0.0)
                m.fit(Xtr, ztr, sample_weight=wtr, eval_set=[(Xva, zva)],
                      sample_weight_eval_set=[wva] if wva is not None else None, verbose=False)
                z = m.predict(Xva, iteration_range=(0, m.best_iteration + 1))
                pv = z * (bva + 1) - 1 if kind == "l1fator" else (bva + 1) * np.exp(z) - 1
            _finish(p, batch, f"xgb_{kind}_d{depth}_lr{lr:g}_s{seed}", "xgboost",
                    {"kind": kind, "max_depth": depth, "lr": lr, "seed": seed, "best_iter": int(m.best_iteration)},
                    h, pv, tm)
