"""Figuras do relatório final (docs/relatorio/figuras). Rodar com DENGUE_TARGET=prob_m4."""
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import FORTALEZA, RUNS, Panel

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figuras")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"obs": "#222222", "naive": "#c0504d", "model": "#2f6db5", "val": "#f1e6c8", "test": "#d9e6f2"}

p = Panel()
d = np.array([date.fromisoformat(w) for w in p.weeks])
h = 4
va, te = p.targets("val", h), p.targets("test", h)

# 1. Série semanal estadual de prováveis e divisão
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.axvspan(d[va[0]], d[va[-1]], color=C["val"], lw=0, label="validação")
ax.axvspan(d[te[0]], d[te[-1]], color=C["test"], lw=0, label="teste")
ax.plot(d, p.probable.sum(1), color=C["obs"], lw=0.8, label="Ceará")
ax.plot(d, p.probable[:, FORTALEZA], color=C["naive"], lw=0.7, label="Fortaleza")
ax.set_ylabel("casos prováveis / semana")
ax.legend(frameon=False, ncol=4, loc="upper right")
fig.tight_layout(); fig.savefig(OUT / "serie_estadual.pdf"); plt.close(fig)

# 2. Total estadual do próximo mês: observado, 4 × última semana, modelo estadual e soma de G1 (teste)
y = p.y
for sp, tg in [("test", te), ("val", va)]:
    st = np.mean([np.load(RUNS / "D03" / f"estadual_lgbm_s{s}_h4.npz")[f"{sp}_state"] for s in [42, 1, 2]], 0)
    g1 = np.load(RUNS / "D03" / "G1_h4.npz")[sp].sum(1)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(d[tg], y[tg].sum(1), color=C["obs"], lw=1.2, label="observado")
    ax.plot(d[tg], p.naive_series[tg - h].sum(1), color=C["naive"], lw=0.9, ls="--", label="4 × última semana")
    ax.plot(d[tg], st, color=C["model"], lw=1.0, label="modelo estadual")
    ax.plot(d[tg], g1, color="#7a9a3a", lw=0.8, ls=":", label="soma municipal (G1)")
    ax.set_ylabel("prováveis nas 4 semanas")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(OUT / f"estadual_{sp}.pdf"); plt.close(fig)

# 3. Fortaleza e um município médio: previsão G1 vs referência (validação + teste)
tg = np.concatenate([va, te])
g1 = np.concatenate([np.load(RUNS / "D03" / "G1_h4.npz")[s] for s in ["val", "test"]])
order = np.argsort(-p.probable[: te[0]].sum(0))
fig, axs = plt.subplots(1, 2, figsize=(7, 2.5))
for ax, i, name in [(axs[0], FORTALEZA, "Fortaleza"), (axs[1], order[2], "3º município em casos")]:
    ax.axvspan(d[te[0]], d[te[-1]], color=C["test"], lw=0)
    ax.plot(d[tg], y[tg, i], color=C["obs"], lw=1.1, label="observado")
    ax.plot(d[tg], p.naive_series[tg - h, i], color=C["naive"], lw=0.8, ls="--", label="4 × última")
    ax.plot(d[tg], g1[:, i], color=C["model"], lw=0.9, label="G1")
    ax.set_title(name, fontsize=9)
axs[0].set_ylabel("prováveis nas 4 semanas")
axs[1].legend(frameon=False, loc="upper left")
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(OUT / "municipios.pdf"); plt.close(fig)

# 4. Curva de completude
comp = json.load(open(Path(__file__).parent / "resultados" / "completude.json"))
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for yr, v in comp["por_ano"].items():
    ax.plot(range(9), v, color="#bbbbbb", lw=0.7)
ax.plot(range(9), comp["completude"], color=C["model"], lw=1.6, marker="o", ms=3, label="2021–2026")
ax.set_xlabel("semanas após a semana de notificação"); ax.set_ylabel("fração digitada")
ax.set_ylim(0, 1); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "completude.pdf"); plt.close(fig)

# 5. E01: skill no teste por arquitetura (média de sementes) com IC pareado vs LSTM
recs = [json.loads(l) for l in open(Path(__file__).parent / "resultados" / "registros.jsonl")]
names = [("lstm", "LSTM"), ("gcn_adj", "GCN adj."), ("sage_adj", "GraphSAGE adj."), ("gat_adj", "GAT adj."),
         ("gcn_dist", "GCN 8-vizinhos"), ("gin_adj", "GIN adj."), ("gcn_regic", "GCN REGIC")]
vals = []
for k, _ in names:
    s = [r["test"]["skill"] for r in recs if r["batch"] == "E01" and r["id"].rsplit("_s", 1)[0] == k]
    vals.append(100 * np.mean(s))
fig, ax = plt.subplots(figsize=(4.6, 2.4))
ax.barh(range(len(names))[::-1], vals, color=[C["naive"] if v < vals[0] - 1 else C["model"] for v in vals])
ax.set_yticks(range(len(names))[::-1]); ax.set_yticklabels([n for _, n in names])
ax.axvline(vals[0], color="#555555", lw=0.7, ls="--")
ax.set_xlabel("skill no teste sobre 4 × última semana (%)")
fig.tight_layout(); fig.savefig(OUT / "e01_arquiteturas.pdf"); plt.close(fig)
print("ok", sorted(x.name for x in OUT.iterdir()))
