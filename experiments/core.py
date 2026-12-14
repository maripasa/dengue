"""Dados, divisões, métricas e registro comuns a todos os experimentos."""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data/processed/exp_v1/panel.npz"
RESULTS = Path(__file__).resolve().parent / "resultados" / "registros.jsonl"
RUNS = ROOT / "runs/exp"

CUT = "2026-08-30"          # última semana usada (ver metodologia, corte da cauda)
VAL_START = "2020-11-15"
TEST_START = "2023-11-05"
V2_START = "2022-05-01"     # divisão interna da validação (B06): V1 antes, V2 depois
FIRST_TARGET = 53            # primeira semana-alvo de treino: 1 ano de histórico
SEED = 42
FORTALEZA = 58               # índice de 2304400 na lista ordenada de códigos (verificado em Panel)
REGIC = ROOT / "data/processed/exp_v1/regic.npz"

# Alvo da previsão (fase 2; ver metodologia). Escolhido por variável de ambiente para que
# todo o código (modelos, linhas de base, conjuntos, comparações) use a mesma série.
#   cases     casos confirmados na semana t+h                      (fase 1)
#   m4        casos confirmados somados nas 4 semanas até t+h      (fase 2: com h=4, "o próximo mês")
#   prob      casos prováveis (notificações não descartadas) na semana t+h
#   prob_m4   casos prováveis somados nas 4 semanas até t+h
TARGET = os.environ.get("DENGUE_TARGET", "cases")


class Panel:
    def __init__(self):
        z = np.load(PANEL)
        weeks = [str(w) for w in z["weeks"]]
        T = weeks.index(CUT) + 1
        self.weeks = weeks[:T]
        self.codes = [str(c) for c in z["codes"]]
        self.names = [str(c) for c in z["names"]]
        for k in ["cases", "notif", "pending", "discarded", "lab", "probable", "temp", "prec", "pop"]:
            setattr(self, k, z[k][:T].astype(np.float64))
        base = self.probable if TARGET.startswith("prob") else self.cases
        if TARGET.endswith("m4"):
            c = np.cumsum(base, 0)
            self.y = c - np.vstack([np.zeros((4, base.shape[1])), c[:-4]])   # soma de t-3..t
        else:
            self.y = base
        self.target = TARGET
        # referência ingênua: no alvo mensal, 4 × a última semana (mais forte que a soma das últimas 4
        # semanas na validação: skill +0,17 sobre ela; ver registro C01)
        self.naive_series = 4 * base if TARGET.endswith("m4") else base
        self.adj = z["adj"].astype(np.float64)
        if REGIC.exists():
            r = np.load(REGIC)
            assert [str(x) for x in r["codes"]] == [str(x) for x in z["codes"]]
            self.regic = {k: r[k].astype(np.float64) for k in ["geral", "saude", "transp", "ia"]}
        ex = ROOT / "data/processed/exp_v1/extra.npz"
        if ex.exists():
            e = np.load(ex)
            self.extra = {k: (e[k][:T] if e[k].ndim == 2 else e[k]).astype(np.float64) for k in e.files if k != "codes"}
        self.dist = z["dist"].astype(np.float64)
        self.T, self.N = self.cases.shape
        assert self.codes[FORTALEZA] == "2304400", self.codes.index("2304400")
        self.val_start = self.weeks.index(VAL_START)
        self.test_start = self.weeks.index(TEST_START)
        self.v2_start = self.weeks.index(V2_START)

    def targets(self, split, h):
        """Índices das semanas-alvo de um conjunto (válidos para o horizonte h)."""
        lo = {"train": FIRST_TARGET, "val": self.val_start, "test": self.test_start,
              "v1": self.val_start, "v2": self.v2_start, "trainv1": FIRST_TARGET,
              "trainval": FIRST_TARGET}[split]
        hi = {"train": self.val_start, "val": self.test_start, "test": self.T,
              "v1": self.v2_start, "v2": self.test_start, "trainv1": self.v2_start,
              "trainval": self.test_start}[split]
        return np.arange(max(lo, FIRST_TARGET + h - 1), hi)


def metrics(pred, y, base, pop=None, bootstrap=True, block=8, reps=2000):
    """pred, y, base: [semanas, municípios]. base = persistência. pop: população [semanas, municípios]
    para o MAE em incidência (casos por 100 mil), que dá o mesmo peso a cada habitante-município."""
    pred = np.clip(pred, 0, None)
    err, berr = np.abs(pred - y), np.abs(base - y)
    out = {}
    keep = np.ones_like(y, bool)
    keep[:, FORTALEZA] = False
    for name, mask in [("", np.ones_like(y, bool)), ("_nz", y >= 1), ("_ge10", y >= 10),
                       ("_orig10", base >= 10),       # condicionado na origem: sem viés de seleção
                       ("_semfor", keep)]:            # sem Fortaleza
        if not mask.any():
            continue
        m, b = err[mask].mean(), berr[mask].mean()
        out["mae" + name] = float(m)
        out["persist_mae" + name] = float(b)
        out["skill" + name] = float(1 - m / b)
    if pop is not None:
        w = 1e5 / pop
        out["mae_inc"] = float((err * w).mean())
        out["skill_inc"] = float(1 - out["mae_inc"] / (berr * w).mean())
    out["rmse"] = float(np.sqrt(((pred - y) ** 2).mean()))
    out["r2"] = float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    out["mae_state"] = float(np.abs(pred.sum(1) - y.sum(1)).mean())
    out["skill_state"] = float(1 - out["mae_state"] / np.abs(base.sum(1) - y.sum(1)).mean())
    if bootstrap:
        d = err.mean(1) - berr.mean(1)  # diferença semanal
        rng = np.random.default_rng(0)
        W = len(d)
        nb = int(np.ceil(W / block))
        starts = rng.integers(0, W - block + 1, size=(reps, nb))
        idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :W]
        boots = d[idx].mean(1)
        out["dmae"] = float(d.mean())
        out["dmae_lo"], out["dmae_hi"] = [float(x) for x in np.percentile(boots, [2.5, 97.5])]
    return out


def persistence(panel, tgt, h):
    return panel.naive_series[tgt - h]


def evaluate(panel, pred, split, h, **kw):
    tgt = panel.targets(split, h)
    return metrics(pred, panel.y[tgt], persistence(panel, tgt, h), panel.pop[tgt], **kw)


def state_metrics(panel, pred_state, split, h, prefix="state_", block=8, reps=2000):
    """Métricas do total estadual previsto diretamente (vetor [semanas]); referência = soma da
    referência municipal (4 × total da última semana no alvo mensal)."""
    tgt = panel.targets(split, h)
    y = panel.y[tgt].sum(1)
    base = persistence(panel, tgt, h).sum(1)
    e, be = np.abs(np.clip(pred_state, 0, None) - y), np.abs(base - y)
    out = {prefix + "mae": float(e.mean()), prefix + "skill": float(1 - e.mean() / be.mean()),
           prefix + "mape": float(np.mean(e / np.maximum(y, 1)))}
    d = e - be
    rng = np.random.default_rng(0)
    W = len(d)
    starts = rng.integers(0, W - block + 1, size=(reps, int(np.ceil(W / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :W]
    out[prefix + "dmae_lo"], out[prefix + "dmae_hi"] = [float(x) for x in np.percentile(d[idx].mean(1), [2.5, 97.5])]
    return out


def log_result(batch, exp_id, model, params, h, val, test=None, seconds=None, note=None):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "batch": batch, "id": exp_id, "model": model, "h": h, "target": TARGET, "params": params,
        "val": val, "test": test, "seconds": seconds, "note": note,
    }
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    s = f"[{batch}|{TARGET}] {exp_id} h={h} val MAE={val['mae']:.4f} skill={val['skill']:+.3f} skill_ge10={val["skill_ge10"]:+.3f} skill_o10={val.get("skill_orig10", 0):+.3f}"
    if test:
        s += f" | test MAE={test['mae']:.4f} skill={test['skill']:+.3f} skill_ge10={test['skill_ge10']:+.3f}"
    print(s, flush=True)
    return row


def save_preds(batch, exp_id, h, **arrays):
    path = RUNS / batch
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / f"{exp_id}_h{h}.npz", **arrays)


class Timer:
    def __enter__(self):
        self.t = time.monotonic()
        return self

    def __exit__(self, *a):
        self.seconds = round(time.monotonic() - self.t, 2)
