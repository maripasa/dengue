"""Métricas por ano-calendário da semana-alvo: python by_year.py <h> <lote/id[,lote/id...]> [--split test]."""
import argparse
import json

import numpy as np

from compare import load
from core import Panel, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h", type=int)
    ap.add_argument("spec")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    p = Panel()
    tgt = p.targets(a.split, a.h)
    pred = load(a.spec, a.h, a.split)
    years = np.array([int(p.weeks[t][:4]) for t in tgt])
    out = {}
    for yr in sorted(set(years)):
        m = years == yr
        if m.sum() < 8:
            continue
        r = metrics(pred[m], p.y[tgt[m]], p.naive_series[tgt[m] - a.h], p.pop[tgt[m]], bootstrap=m.sum() >= 16)
        out[int(yr)] = {k: round(v, 4) for k, v in r.items()
                        if k in ("mae", "persist_mae", "skill", "skill_ge10", "skill_orig10", "skill_semfor", "skill_inc", "dmae_lo", "dmae_hi")}
        out[int(yr)]["semanas"] = int(m.sum())
    print(json.dumps({"spec": a.spec, "h": a.h, "split": a.split, "por_ano": out}, ensure_ascii=False))


if __name__ == "__main__":
    main()
