"""Variáveis por município-semana, linhas de base e modelos tabulares."""
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=Warning, module="lightgbm")

from core import SEED, Timer, evaluate, log_result, save_preds

FEATURE_GROUPS = ["local", "season", "notif", "spatial", "climate", "pop"]


def roll(x, k):
    """Média de x[t-k+1..t] ao longo do eixo 0; NaN nas primeiras k-1 semanas."""
    c = np.cumsum(np.nan_to_num(x), axis=0)
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[k - 1:] = c[k - 1:] - np.vstack([np.zeros((1,) + x.shape[1:]), c[:-k]])
    return out / k


def lag(x, k):
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[k:] = x[:-k] if k else x
    if k == 0:
        out = x.astype(np.float64).copy()
    return out


def row_norm(w):
    s = w.sum(1, keepdims=True)
    return w / np.where(s > 0, s, 1)


def spatial_weights(p, kind):
    if kind == "adj":
        return row_norm(p.adj)
    if kind.startswith("gauss"):
        bw = float(kind[5:])
        w = np.exp(-(p.dist / bw) ** 2)
        np.fill_diagonal(w, 0)
        return row_norm(w)
    if kind.startswith("rg_"):
        # REGIC: rg_out = para onde os moradores de i vão; rg_in = de onde vêm os que visitam i
        theme = kind.split("_")[2] if kind.count("_") > 1 else "geral"
        m = p.regic[theme]
        return row_norm(m if kind.startswith("rg_out") else m.T)
    if kind.startswith("knn"):
        k = int(kind[3:])
        w = np.zeros_like(p.dist)
        order = np.argsort(p.dist, 1)[:, 1:k + 1]
        np.put_along_axis(w, order, 1, 1)
        return row_norm(w)
    raise ValueError(kind)


def build_features(p, groups, h, spatial_kinds=("adj", "gauss50"), hist=None):
    """Retorna dict nome -> array [T, N] com valores conhecidos na origem t.

    hist (fase 5) controla o histórico próprio do município:
      src  = "cases" (confirmados; padrão das fases 1–4) ou "target" (a série semanal do alvo:
             prováveis quando o alvo é de prováveis); vale para os grupos local, spatial e pop.
      W    = alcance máximo em semanas (padrão 52): médias móveis só com janela ≤ W; "mesma época
             do ano anterior" só se W ≥ 52.
      lags = nº de semanas individuais (padrão 8, limitado a W).
      raw  = True: só as W semanas individuais, sem médias (a janela inteira como variáveis).
    Com hist=None o resultado é idêntico às fases 1–4."""
    hist = hist or {}
    yc = p.cases
    y = p.probable if hist.get("src", "cases") == "target" and p.target.startswith("prob") else yc
    W, K, raw = hist.get("W", 52), hist.get("lags", 8), hist.get("raw", False)
    ly = np.log1p
    f = {}
    if "local" in groups:
        for k in range(W if raw else min(K, W)):
            f[f"y_lag{k}"] = ly(lag(y, k))
        if not raw:
            for k in [2, 4, 8, 13, 26, 52, 104]:
                if k <= W:
                    f[f"y_ma{k}"] = ly(roll(y, k))
            if W >= 8:
                f["y_max8"] = ly(np.maximum.reduce([lag(y, k) for k in range(8)]))
                f["y_trend4"] = ly(roll(y, 4)) - ly(lag(roll(y, 4), 4))
        if W >= 52:
            f["y_ma52_lag"] = ly(lag(roll(y, 4), 52 - h))  # mesma época do ano anterior
    if "season" in groups:
        from datetime import date
        doy = np.array([date.fromisoformat(w).timetuple().tm_yday for w in p.weeks])
        ang = 2 * np.pi * ((doy + 7 * h) % 365.25) / 365.25  # dia do ano da semana-alvo
        f["sin_w"] = np.repeat(np.sin(ang)[:, None], p.N, 1)
        f["cos_w"] = np.repeat(np.cos(ang)[:, None], p.N, 1)
    if "notif" in groups:
        n = p.probable  # prováveis = notificações - descartados (consistente entre anos)
        for k in range(4):
            f[f"n_lag{k}"] = ly(lag(n, k))
        f["n_ma4"] = ly(roll(n, 4))
        f["n_ma13"] = ly(roll(n, 13))
        f["conf_ratio4"] = roll(yc, 4) / np.maximum(roll(n, 4), 1)
        f["lab_frac8"] = roll(p.lab, 8) / np.maximum(roll(yc, 8), 1)
    if "spatial" in groups:
        for kind in spatial_kinds:
            w = spatial_weights(p, kind)
            for name, base in [("lag0", y), ("ma4", roll(y, 4)), ("trend", None)]:
                if base is None:
                    f[f"s_{kind}_trend"] = ly(roll(y, 4) @ w.T) - ly(lag(roll(y, 4), 4) @ w.T)
                else:
                    f[f"s_{kind}_{name}"] = ly(np.nan_to_num(base) @ w.T)
            if "notif" in groups:
                f[f"s_{kind}_n_ma4"] = ly(np.nan_to_num(roll(p.probable, 4)) @ w.T)
        tot = y.sum(1, keepdims=True)
        f["state_lag0"] = np.repeat(ly(tot), p.N, 1)
        f["state_ma4"] = np.repeat(ly(roll(tot, 4)), p.N, 1)
        f["state_trend"] = np.repeat(ly(roll(tot, 4)) - ly(lag(roll(tot, 4), 4)), p.N, 1)
    if "climate" in groups:
        for k, s in [(4, 0), (4, 4), (4, 8), (13, 0)]:
            f[f"prec_ma{k}_l{s}"] = lag(roll(p.prec, k), s)
            f[f"temp_ma{k}_l{s}"] = lag(roll(p.temp, k), s)
    if "pop" in groups:
        per = 1e5 / p.pop
        f["log_pop"] = np.log(p.pop)
        f["inc_ma4"] = ly(roll(y, 4) * per)
        f["inc_cum52"] = ly(roll(y, 52) * 52 * per)
        f["inc_cum104"] = ly(roll(y, 104) * 104 * per)
    if "fe" in groups:
        f.update(engineered(p, h))
    if "climfe" in groups:
        f.update(climate_engineered(p))
    if "extra" in groups:
        f.update(extra_features(p))
    return f


def _season_start_cumsum(x, weeks, start_month=11):
    """Soma acumulada desde o último 1º de novembro (início da temporada no Ceará)."""
    out = np.zeros_like(x, dtype=np.float64)
    acc = np.zeros(x.shape[1:])
    for t, w in enumerate(weeks):
        if w[5:7] == f"{start_month:02d}" and int(w[8:10]) <= 7:
            acc = np.zeros(x.shape[1:])
        acc = acc + np.nan_to_num(x[t])
        out[t] = acc
    return out


def climatology(x, weeks_back=52, years=5, agg=np.median):
    """Para cada t, agregação de x[t − 52k] (k = 1..years): o mesmo período em anos anteriores."""
    T = len(x)
    out = np.full_like(x, np.nan, dtype=np.float64)
    for t in range(weeks_back, T):
        ks = [t - weeks_back * k for k in range(1, years + 1) if t - weeks_back * k >= 0]
        out[t] = agg(np.stack([x[k] for k in ks]), 0)
    return out


def engineered(p, h):
    """Engenharia de variáveis (fase 4): crescimento, aceleração, fase da temporada, comparação com anos
    anteriores, memória de epidemias, dinâmica dos vizinhos e da capital. Tudo conhecido na origem t."""
    from core import FORTALEZA
    wk = p.probable if p.target.startswith("prob") else p.cases     # série semanal do alvo
    ly = np.log1p
    f = {}
    m4 = roll(wk, 4) * 4
    f["fe_g1"] = ly(wk) - ly(lag(wk, 1))
    f["fe_g2"] = ly(roll(wk, 2)) - ly(lag(roll(wk, 2), 2))
    f["fe_g4"] = ly(m4) - ly(lag(m4, 4))
    f["fe_accel"] = f["fe_g4"] - lag(f["fe_g4"], 4)
    f["fe_g8"] = ly(roll(wk, 8)) - ly(lag(roll(wk, 8), 8))
    # temporada: semanas desde 1º de novembro e casos acumulados na temporada
    f["fe_season_cum"] = ly(_season_start_cumsum(wk, p.weeks))
    f["fe_season_cum_inc"] = ly(_season_start_cumsum(wk, p.weeks) * 1e5 / p.pop)
    # comparação com anos anteriores: a mesma janela-alvo (t+h−3..t+h) e a janela atual
    clim_target = climatology_shift(m4, h)                          # mesma janela-alvo, anos anteriores
    f["fe_clim_target"] = ly(np.nan_to_num(clim_target))
    clim_now = climatology(m4)
    f["fe_anom_now"] = ly(m4) - ly(np.nan_to_num(clim_now))          # acima/abaixo do normal agora
    f["fe_clim_ratio"] = f["fe_clim_target"] - ly(np.nan_to_num(clim_now))   # o que a sazonalidade "promete"
    # memória: incidência nos últimos 1, 2, 3 anos e pico anual (proxy de imunidade/sorotipo)
    inc = wk * 1e5 / p.pop
    for k in [52, 104, 156]:
        f[f"fe_inc_cum{k}"] = ly(roll(inc, k) * k)
    f["fe_inc_peak52"] = ly(lag_max(roll(inc, 4) * 4, 52))
    # vizinhos: crescimento médio e fração de vizinhos com casos subindo
    w = spatial_weights(p, "adj")
    f["fe_nb_g4"] = np.nan_to_num(f["fe_g4"]) @ w.T
    f["fe_nb_rising"] = (np.nan_to_num(f["fe_g4"]) > 0).astype(float) @ w.T
    f["fe_nb_active"] = (np.nan_to_num(roll(wk, 4)) > 0).astype(float) @ w.T
    # capital e estado
    fort = wk[:, FORTALEZA:FORTALEZA + 1]
    f["fe_fort_ma4"] = np.repeat(ly(roll(fort, 4)), p.N, 1)
    f["fe_fort_g4"] = np.repeat(ly(roll(fort, 4)) - ly(lag(roll(fort, 4), 4)), p.N, 1)
    st = wk.sum(1, keepdims=True)
    f["fe_state_g4"] = np.repeat(ly(roll(st, 4)) - ly(lag(roll(st, 4), 4)), p.N, 1)
    f["fe_state_anom"] = np.repeat(ly(roll(st, 4) * 4) - ly(np.nan_to_num(climatology(roll(st, 4) * 4))), p.N, 1)
    # nível típico do município no treino (codificação do alvo sem vazamento: só o período de treino)
    base_inc = np.nanmean((inc[:p.val_start]), 0)
    f["fe_muni_inc_train"] = np.repeat(ly(base_inc * 52)[None], p.T, 0)
    return f


def climatology_shift(x, h, years=5):
    """Para a origem t: mediana de x[t + h − 52k], k = 1..years (a janela-alvo em anos anteriores)."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    for t in range(len(x)):
        ks = [t + h - 52 * k for k in range(1, years + 1) if 0 <= t + h - 52 * k <= t]
        if ks:
            out[t] = np.median(np.stack([x[k] for k in ks]), 0)
    return out


def lag_max(x, k):
    """Máximo de x[t−k+1..t]."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    for t in range(len(x)):
        out[t] = np.nanmax(x[max(0, t - k + 1):t + 1], 0)
    return out


def climate_engineered(p):
    """Clima trabalhado: anomalias em relação ao normal do município, chuva com defasagem longa
    (ciclo do mosquito), adequação térmica, umidade e extremos de temperatura (se disponíveis)."""
    f = {}
    prec4, temp4 = roll(p.prec, 4), roll(p.temp, 4)
    f["cf_prec4_anom"] = prec4 - climatology(prec4, agg=np.mean)
    f["cf_temp4_anom"] = temp4 - climatology(temp4, agg=np.mean)
    f["cf_prec_lag6_10"] = lag(roll(p.prec, 5), 6)          # chuva de 6 a 10 semanas atrás
    f["cf_prec_ma13_anom"] = roll(p.prec, 13) - climatology(roll(p.prec, 13), agg=np.mean)
    T4 = np.nan_to_num(temp4)
    f["cf_temp_suit"] = np.clip((T4 - 14) * (34 - T4), 0, None)  # curva térmica (máximo perto de 24–29 °C)
    ex = getattr(p, "extra", {})
    if "rh2m" in ex and not np.isnan(ex["rh2m"]).all():
        rh4 = roll(ex["rh2m"], 4)
        f["cf_rh4"] = rh4
        f["cf_rh4_anom"] = rh4 - climatology(rh4, agg=np.mean)
        f["cf_tmax4"] = roll(ex["t2m_max"], 4)
        f["cf_tmin4"] = roll(ex["t2m_min"], 4)
        f["cf_dtr4"] = f["cf_tmax4"] - f["cf_tmin4"]
    return f


def extra_features(p):
    """Uso do solo (MapBiomas, ano anterior), saneamento (Censo 2022) e densidade populacional."""
    ex = getattr(p, "extra", {})
    f = {}
    for k, v in ex.items():
        if k.startswith("lu_"):
            f["ex_" + k] = v
        elif k.startswith("san_"):
            f["ex_" + k] = np.repeat(v[None], p.T, 0)
    if "density" in ex:
        f["ex_log_density"] = np.log(ex["density"])
    return f


def design(f, origins):
    names = sorted(f)
    X = np.stack([f[n][origins] for n in names], -1)  # [W, N, K]
    return X.reshape(-1, len(names)), names


def run_baselines(p, batch, h, test=False):
    out = []
    y = p.y  # as linhas de base aplicam-se à série-alvo
    for name, fn in [
        ("persistencia", lambda o: p.naive_series[o]),
        ("soma4", lambda o: y[o]),
        ("sazonal", lambda o: y[o + h - 52]),   # mesma janela do ano anterior
        ("zero", lambda o: np.zeros_like(y[o])),
        ("media2", lambda o: roll(y, 2)[o]),
        ("media3", lambda o: roll(y, 3)[o]),
        ("media4", lambda o: roll(y, 4)[o]),
        ("mediana3", lambda o: np.median(np.stack([lag(y, k)[o] for k in range(3)]), 0)),
        ("ewm05", lambda o: ewm(y, 0.5)[o]),
        ("ewm07", lambda o: ewm(y, 0.7)[o]),
    ]:
        res = {}
        for split in ["val"] + (["test"] if test else []):
            tgt = p.targets(split, h)
            res[split] = evaluate(p, fn(tgt - h), split, h)
        out.append(log_result(batch, f"base_{name}", name, {}, h, res["val"], res.get("test")))
    return out


def ewm(y, alpha):
    out = np.zeros_like(y)
    out[0] = y[0]
    for t in range(1, len(y)):
        out[t] = alpha * y[t] + (1 - alpha) * out[t - 1]
    return out


def fit_predict_lgbm(p, f, h, objective, params, splits):
    import lightgbm as lgb
    tr = p.targets("train", h)
    Xtr, names = design(f, tr - h)
    ytr = p.y[tr].reshape(-1)
    va = p.targets("val", h)
    Xva, _ = design(f, va - h)
    yva = p.y[va].reshape(-1)
    kw = dict(n_estimators=3000, learning_rate=params.get("lr", 0.03),
              num_leaves=params.get("leaves", 31), min_child_samples=params.get("min_child", 50),
              subsample=params.get("subsample", 0.8), subsample_freq=1, colsample_bytree=params.get("colsample", 0.8),
              reg_lambda=params.get("l2", 1.0), random_state=params.get("seed", SEED), n_jobs=int(os.environ.get("LGBM_THREADS", 14)), verbose=-1)
    if params.get("base") == "naive":   # fase 5: fator sobre a referência atual (4 × última semana no alvo mensal)
        scale = lambda tgt: p.naive_series[tgt - h].reshape(-1) + 1
    else:                               # fases 1–4: s = y_t + 1 (série-alvo na origem; no alvo mensal, soma das 4 últimas)
        scale = lambda tgt: p.y[tgt - h].reshape(-1) + 1
    wtr = wva = None
    if objective == "l2log":
        model = lgb.LGBMRegressor(objective="l2", **kw)
        tf, inv = (lambda v, s: np.log1p(v)), (lambda v, s: np.expm1(v))
    elif objective == "l1ratio":
        # |y - ŷ| = s·|r - r̂| com r = (y+1)/s: L1 ponderado por s no alvo razão = MAE em contagens
        model = lgb.LGBMRegressor(objective="l1", **kw)
        tf, inv = (lambda v, s: (v + 1) / s), (lambda v, s: v * s - 1)
        wtr, wva = scale(tr), scale(va)
    else:
        extra = {"tweedie_variance_power": params.get("tvp", 1.3)} if objective == "tweedie" else {}
        model = lgb.LGBMRegressor(objective=objective, **kw, **extra)
        tf, inv = (lambda v, s: v), (lambda v, s: v)
    model.fit(Xtr, tf(ytr, scale(tr)), sample_weight=wtr,
              eval_set=[(Xva, tf(yva, scale(va)))], eval_sample_weight=[wva] if wva is not None else None,
              eval_metric="l1", callbacks=[lgb.early_stopping(200, verbose=False)])
    preds = {}
    for split in splits:
        tgt = p.targets(split, h)
        X, _ = design(f, tgt - h)
        raw = model.predict(X, num_iteration=model.best_iteration_)
        preds[split] = np.clip(inv(raw, scale(tgt)), 0, None).reshape(len(tgt), p.N)
    imp = dict(zip(names, model.booster_.feature_importance("gain").round(1).tolist()))
    return preds, model.best_iteration_, imp


def run_lgbm(p, batch, exp_id, h, groups, objective="l1", params=None, test=False,
             spatial_kinds=("adj", "gauss50"), note=None):
    params = params or {}
    with Timer() as tm:
        f = build_features(p, groups, h, spatial_kinds, hist=params.get("hist"))
        splits = ["val"] + (["test"] if test else [])
        preds, best_it, imp = fit_predict_lgbm(p, f, h, objective, params, splits)
    res = {}
    for split in splits:
        res[split] = evaluate(p, preds[split], split, h)
    save_preds(batch, exp_id, h, **preds)
    top = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:12])
    return log_result(batch, exp_id, "lightgbm",
                      {"groups": groups, "objective": objective, "spatial": list(spatial_kinds),
                       **params, "best_iter": best_it, "top_gain": top},
                      h, res["val"], res.get("test"), tm.seconds, note)
