"""Previsões probabilísticas (fase 4): intervalos por quantis e alerta de limiar epidêmico.

Intervalos: LightGBM com perda quantílica (pinball) no fator r = (y + 1) / (b + 1), ponderada por b + 1
(a pinball é homogênea, então isso equivale à pinball em casos). Quantis 0,1 / 0,5 / 0,9 → intervalo
de 80%. Calibração conformal (CQR, Romano et al. 2019) com os resíduos da validação: o intervalo é
alargado (ou estreitado) por um fator multiplicativo em r até cobrir 80% na validação.
Referência ingênua: b × quantis empíricos de r no treino (intervalo em torno de 4 × última semana).

Alerta: classificador LightGBM para "incidência de prováveis no próximo mês ≥ limiar (por 100 mil)".
Comparado com regras simples: 4 × última semana ≥ limiar, e a previsão pontual do LightGBM ≥ limiar.
Métricas: Brier, AUC, precisão, sensibilidade e F1 com o corte escolhido na validação.
"""
import os

import numpy as np

from core import SEED, Timer, log_result, persistence, save_preds
from tabular import build_features, design


def _lgb(objective, params, **extra):
    import lightgbm as lgb
    kw = dict(n_estimators=3000, learning_rate=params.get("lr", 0.03), num_leaves=params.get("leaves", 31),
              min_child_samples=params.get("min_child", 50), subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=1.0, random_state=params.get("seed", SEED),
              n_jobs=int(os.environ.get("LGBM_THREADS", 14)), verbose=-1)
    if objective == "binary":
        return lgb.LGBMClassifier(objective="binary", **kw, **extra)
    return lgb.LGBMRegressor(objective=objective, **kw, **extra)


def interval_score(lo, hi, y, alpha=0.2):
    """Interval score (Gneiting & Raftery 2007): largura + penalidade 2/α pelo que fica fora."""
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def interval_metrics(lo, hi, y, pop, prefix=""):
    w = 1e5 / pop
    return {prefix + "coverage": float(((y >= lo) & (y <= hi)).mean()),
            prefix + "width": float((hi - lo).mean()),
            prefix + "is": float(interval_score(lo, hi, y).mean()),
            prefix + "is_inc": float((interval_score(lo, hi, y) * w).mean()),
            prefix + "coverage_ge10": float(((y >= lo) & (y <= hi))[y >= 10].mean())}


def run_quantiles(p, batch, exp_id, h, groups, params=None, test=False, spatial_kinds=("adj", "gauss50")):
    import lightgbm as lgb
    params = params or {}
    with Timer() as tm:
        f = build_features(p, groups, h, spatial_kinds)
        tr, va = p.targets("train", h), p.targets("val", h)
        Xtr, _ = design(f, tr - h)
        Xva, _ = design(f, va - h)
        s = lambda tgt: persistence(p, tgt, h).reshape(-1) + 1
        r = lambda tgt: (p.y[tgt].reshape(-1) + 1) / s(tgt)
        splits = ["val"] + (["test"] if test else [])
        q = {}
        for a in [0.1, 0.5, 0.9]:
            m = _lgb("quantile", params, alpha=a)
            m.fit(Xtr, r(tr), sample_weight=s(tr), eval_set=[(Xva, r(va))], eval_sample_weight=[s(va)],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
            for sp in splits:
                tgt = p.targets(sp, h)
                X, _ = design(f, tgt - h)
                q[(sp, a)] = m.predict(X, num_iteration=m.best_iteration_)
        for sp in splits:  # quantis não cruzados
            stack = np.sort(np.stack([q[(sp, a)] for a in [0.1, 0.5, 0.9]]), 0)
            for k, a in enumerate([0.1, 0.5, 0.9]):
                q[(sp, a)] = stack[k]
        # CQR multiplicativa em r: fator c tal que [lo/c, hi·c] cobre 80% na validação
        rv = r(va)
        score = np.maximum(q[("val", 0.1)] / rv, rv / q[("val", 0.9)])
        n = len(score)
        c = float(np.quantile(score, min(1, np.ceil(0.8 * (n + 1)) / n)))
        # referência ingênua: quantis empíricos de r no treino
        rq = {a: float(np.quantile(r(tr), a)) for a in [0.1, 0.5, 0.9]}
        res, preds = {}, {}
        for sp in splits:
            tgt = p.targets(sp, h)
            y, pop, sv = p.y[tgt].reshape(-1), p.pop[tgt].reshape(-1), s(tgt)
            to_cases = lambda rr: np.clip(rr * sv - 1, 0, None)
            lo, mid, hi = to_cases(q[(sp, 0.1)]), to_cases(q[(sp, 0.5)]), to_cases(q[(sp, 0.9)])
            clo, chi = to_cases(q[(sp, 0.1)] / c), to_cases(q[(sp, 0.9)] * c)
            nlo, nhi = to_cases(np.full_like(sv, rq[0.1])), to_cases(np.full_like(sv, rq[0.9]))
            m = {"mae": float(np.abs(mid - y).mean()),
                 "skill": float(1 - np.abs(mid - y).mean() / np.abs(sv - 1 - y).mean()), "skill_ge10": 0.0,
                 "conformal_factor": c}
            m.update(interval_metrics(lo, hi, y, pop, "raw_"))
            m.update(interval_metrics(clo, chi, y, pop, "cqr_"))
            m.update(interval_metrics(nlo, nhi, y, pop, "naive_"))
            m["cqr_is_skill"] = 1 - m["cqr_is"] / m["naive_is"]
            res[sp] = m
            shape = (len(tgt), p.N)
            preds.update({f"{sp}_lo": clo.reshape(shape), f"{sp}_mid": mid.reshape(shape), f"{sp}_hi": chi.reshape(shape)})
    save_preds(batch, exp_id, h, **preds)
    return log_result(batch, exp_id, "lgbm_quantis", {"groups": groups, **params, "rq_naive": rq}, h,
                      res["val"], res.get("test"), tm.seconds, "mae/skill da mediana; intervalos de 80%")


def alert_metrics(prob, cut, event, prefix=""):
    from sklearn.metrics import roc_auc_score
    pred = prob >= cut
    tp, fp, fn = (pred & event).sum(), (pred & ~event).sum(), (~pred & event).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    out = {prefix + "precision": float(prec), prefix + "recall": float(rec),
           prefix + "f1": float(2 * prec * rec / max(prec + rec, 1e-9)), prefix + "alerts": int(pred.sum()),
           prefix + "events": int(event.sum())}
    if prob.min() != prob.max():
        out[prefix + "auc"] = float(roc_auc_score(event, prob))
        out[prefix + "brier"] = float(((prob - event) ** 2).mean())
    return out


def best_cut(prob, event):
    cuts = np.unique(np.quantile(prob, np.linspace(0.5, 0.999, 200)))
    f1 = [alert_metrics(prob, c, event)["f1"] for c in cuts]
    return float(cuts[int(np.argmax(f1))])


def run_alert(p, batch, exp_id, h, groups, thr, params=None, test=False, point_spec=None,
              spatial_kinds=("adj", "gauss50")):
    """thr: limiar de incidência mensal por 100 mil. point_spec: previsões pontuais salvas (lote/id) para a
    regra 'previsão ≥ limiar'."""
    import lightgbm as lgb
    params = params or {}
    with Timer() as tm:
        f = build_features(p, groups, h, spatial_kinds)
        inc = p.y * 1e5 / p.pop
        tr, va = p.targets("train", h), p.targets("val", h)
        Xtr, _ = design(f, tr - h)
        Xva, _ = design(f, va - h)
        ev = lambda tgt: (inc[tgt] >= thr).reshape(-1)
        m = _lgb("binary", params)
        m.fit(Xtr, ev(tr), eval_set=[(Xva, ev(va))], callbacks=[lgb.early_stopping(200, verbose=False)])
        splits = ["val"] + (["test"] if test else [])
        probs = {}
        for sp in splits:
            tgt = p.targets(sp, h)
            X, _ = design(f, tgt - h)
            probs[sp] = m.predict_proba(X, num_iteration=m.best_iteration_)[:, 1]
        cut = best_cut(probs["val"], ev(va))
        naive_inc = lambda tgt: (persistence(p, tgt, h) * 1e5 / p.pop[tgt]).reshape(-1)
        res = {}
        for sp in splits:
            tgt = p.targets(sp, h)
            e = ev(tgt)
            r = {"mae": 0.0, "skill": 0.0, "skill_ge10": 0.0, "cut": cut, "base_rate": float(e.mean())}
            r.update(alert_metrics(probs[sp], cut, e, "clf_"))
            r["clf_brier_skill"] = 1 - r["clf_brier"] / float(((e.mean() - e) ** 2).mean())
            r.update(alert_metrics((naive_inc(tgt) >= thr).astype(float), 0.5, e, "naive_"))
            if point_spec:
                from compare import load
                pt = load(point_spec, h, sp)
                r.update(alert_metrics(((pt * 1e5 / p.pop[tgt]).reshape(-1) >= thr).astype(float), 0.5, e, "point_"))
            # alertas novos: o município está abaixo do limiar hoje (pela referência) e passa no próximo mês
            new = naive_inc(tgt) < thr
            r.update(alert_metrics(probs[sp][new], cut, e[new], "new_clf_"))
            r.update(alert_metrics((naive_inc(tgt) >= thr).astype(float)[new], 0.5, e[new], "new_naive_"))
            res[sp] = r
    save_preds(batch, exp_id, h, **{sp: probs[sp].reshape(-1, p.N) for sp in splits})
    return log_result(batch, exp_id, "lgbm_alerta", {"groups": groups, "thr": thr, **params}, h,
                      res["val"], res.get("test"), tm.seconds, "alerta de limiar; mae/skill não se aplicam")
