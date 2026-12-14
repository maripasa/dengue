"""Comparação pareada de dois experimentos: IC95% bootstrap (blocos de 8 semanas) de MAE_A − MAE_B.

python compare.py <h> <lote/idA> <lote/idB> [--split val|test] [--mask todos|ge10|orig10|semfor]
Também aceita listas separadas por vírgula (média das previsões).
"""
import argparse
import json

import numpy as np

from core import FORTALEZA, RUNS, Panel


def load(spec, h, split):
    return np.mean([np.load(RUNS / s.split("/")[0] / f"{s.split('/')[1]}_h{h}.npz")[split] for s in spec.split(",")], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h", type=int)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()
    p = Panel()
    tgt = p.targets(a.split, a.h)
    y, base = p.y[tgt], p.naive_series[tgt - a.h]
    pa, pb = load(a.a, a.h, a.split), load(a.b, a.h, a.split)
    out = {}
    keep = np.ones_like(y, bool)
    keep[:, FORTALEZA] = False
    for name, mask in [("todos", np.ones_like(y, bool)), ("ge10", y >= 10), ("orig10", base >= 10), ("semfor", keep)]:
        ea = np.where(mask, np.abs(pa - y), 0).sum(1)
        eb = np.where(mask, np.abs(pb - y), 0).sum(1)
        n = mask.sum(1)
        d = ea - eb  # diferença de erro absoluto somado por semana
        rng = np.random.default_rng(0)
        W, block, reps = len(d), 8, 2000
        starts = rng.integers(0, W - block + 1, size=(reps, int(np.ceil(W / block))))
        idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :W]
        boots = d[idx].sum(1) / n[idx].sum(1)
        out[name] = {"dmae": float(d.sum() / n.sum()), "lo": float(np.percentile(boots, 2.5)),
                     "hi": float(np.percentile(boots, 97.5)), "mae_a": float(ea.sum() / n.sum()),
                     "mae_b": float(eb.sum() / n.sum())}
    print(json.dumps({"a": a.a, "b": a.b, "h": a.h, "split": a.split, **out}))


if __name__ == "__main__":
    main()
