"""Tabela markdown de um lote: python summarize.py B02 [--h 1] [--sort skill] [--test]."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import statistics

RESULTS = Path(__file__).resolve().parent / "resultados" / "registros.jsonl"


def fmt(v, d=3, sign=True):
    if v is None:
        return "–"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--h", type=int)
    ap.add_argument("--sort", default="skill")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--seeds", action="store_true", help="agrupa ids que terminam em _sN")
    a = ap.parse_args()
    rows = [json.loads(l) for l in RESULTS.open()]
    rows = [r for r in rows if r["batch"] == a.batch and (a.h is None or r["h"] == a.h)]
    split = "test" if a.test else "val"
    rows = [r for r in rows if r.get(split)]
    keys = ["skill", "skill_nz", "skill_ge10", "skill_orig10", "skill_semfor", "skill_inc", "skill_state"]
    if a.seeds:
        groups = defaultdict(list)
        for r in rows:
            base = r["id"].rsplit("_s", 1)[0] if r["id"].rsplit("_s", 1)[-1].isdigit() else r["id"]
            groups[(base, r["h"])].append(r[split])
        print(f"| id | h | n | MAE | " + " | ".join(keys) + " |")
        print("|---|---:|---:|---:|" + "---:|" * len(keys))
        out = []
        for (base, h), ms in groups.items():
            mean = {k: statistics.fmean([m.get(k, float('nan')) for m in ms]) for k in ["mae"] + keys}
            sd = {k: statistics.pstdev([m.get(k, float('nan')) for m in ms]) for k in keys}
            out.append((mean.get(a.sort, 0), base, h, len(ms), mean, sd))
        for _, base, h, n, mean, sd in sorted(out, key=lambda x: -x[0]):
            cells = [f"{mean[k]:+.3f} ± {sd[k]:.3f}" if n > 1 else fmt(mean[k]) for k in keys]
            print(f"| {base} | {h} | {n} | {mean['mae']:.4f} | " + " | ".join(cells) + " |")
        return
    print("| id | h | MAE | " + " | ".join(keys) + " | IC95% ΔMAE |")
    print("|---|---:|---:|" + "---:|" * len(keys) + "---|")
    for r in sorted(rows, key=lambda r: (r["h"], -(r[split].get(a.sort) or -9))):
        m = r[split]
        ci = f"[{m['dmae_lo']:+.3f}, {m['dmae_hi']:+.3f}]" if "dmae_lo" in m else "–"
        print(f"| {r['id']} | {r['h']} | {m['mae']:.4f} | " + " | ".join(fmt(m.get(k)) for k in keys) + f" | {ci} |")


if __name__ == "__main__":
    main()
