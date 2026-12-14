"""Resumo da fase 5 (F01) e F01d: peso da combinação LSTM + LightGBM escolhido na validação.

DENGUE_TARGET=prob_m4 python f01_analise.py
"""
import json
from collections import defaultdict

import numpy as np

from compare import load
from core import RESULTS, Panel, evaluate

recs = [json.loads(l) for l in open(RESULTS)]
f01 = [r for r in recs if r["batch"] == "F01"]


def group(prefix, h=4):
    acc = defaultdict(list)
    for r in f01:
        if r["id"].startswith(prefix) and r["h"] == h:
            acc[r["id"].rsplit("_s", 1)[0]].append(r["val"])
    return acc


def show(title, acc, keys=("skill", "skill_ge10", "skill_inc")):
    print(f"\n== {title}")
    rows = sorted(acc.items(), key=lambda kv: -np.mean([v["skill"] for v in kv[1]]))
    for k, vs in rows:
        m = {x: np.mean([v.get(x, np.nan) for v in vs]) for x in keys}
        sd = np.std([v["skill"] for v in vs])
        print(f"{k:32s} n={len(vs)} " + " ".join(f"{x}={m[x]:+.4f}" for x in keys) + f" sd={sd:.4f}")
    return rows


show("F01a LightGBM histórico h=4", group("lgbm_hist_", 4))
show("F01a LightGBM histórico h=8", group("lgbm_hist_", 8))
busca = group("lgbm_busca")
rows = show("F01b busca (semente 42), 10 melhores", dict(sorted(busca.items(), key=lambda kv: -kv[1][0]["skill"])[:10]))
print("busca: pior / mediana / melhor skill:",
      [round(float(np.quantile([v[0]["skill"] for v in busca.values()], q)), 4) for q in (0, 0.5, 1)])
top = show("F01b top-5 com sementes novas vs padrão", {**group("lgbm_top"), **group("lgbm_padrao")})
lstm = show("F01c LSTM janelas e ajuste", group("lstm_"))
for r in f01:
    if r["id"].startswith("lgbm_top") and r["id"].endswith("_s1"):
        print("  ", r["id"], r["params"].get("objective"), {k: r["params"].get(k) for k in
              ["leaves", "min_child", "lr", "colsample", "subsample", "l2"]}, "best_iter", r["params"].get("best_iter"))

# F01d: combinação com peso escolhido na validação
p = Panel()
best_l = top[0][0]
best_n = lstm[0][0]
seeds_l = sorted({r["id"].rsplit("_s", 1)[1] for r in f01 if r["id"].startswith(best_l + "_s")})
seeds_n = sorted({r["id"].rsplit("_s", 1)[1] for r in f01 if r["id"].startswith(best_n + "_s")})
spec_l = ",".join(f"F01/{best_l}_s{s}" for s in seeds_l)
spec_n = ",".join(f"F01/{best_n}_s{s}" for s in seeds_n)
print(f"\n== F01d combinação: {best_n} + {best_l}")
L, N = load(spec_l, 4, "val"), load(spec_n, 4, "val")
for w in np.round(np.arange(0, 1.01, 0.1), 1):
    m = evaluate(p, w * N + (1 - w) * L, "val", 4)
    print(f"peso LSTM {w:.1f}: skill={m['skill']:+.4f} ge10={m['skill_ge10']:+.4f} inc={m['skill_inc']:+.4f}")
g1 = load("D03/G1", 4, "val")
m = evaluate(p, g1, "val", 4)
print(f"G1 atual (fase 3): skill={m['skill']:+.4f} ge10={m['skill_ge10']:+.4f} inc={m['skill_inc']:+.4f}")
