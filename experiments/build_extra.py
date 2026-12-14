"""Variáveis extras por município (fase 4): umidade e extremos de temperatura, uso do solo e saneamento.

Entradas (data/raw):
  climate_ce/nasa_power_extra_<ano>.json.gz   RH2M, T2M_MAX, T2M_MIN diários (download_extra.py)
  climate_ce/nasa_power_municipios_ce_2024.csv.gz   célula da grade associada a cada município
  mapbiomas/col11/MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.xlsx   área por classe e ano
  censo2022/esgoto_9397.json   % de moradores por tipo de esgotamento (SIDRA 9397)
Saída: data/processed/exp_v1/extra.npz, arrays [T, N] (semanas do painel) ou [N].
O uso do solo de cada semana é o do ano anterior (conhecido na origem); depois de 2025, o de 2025.
"""
import csv
import gzip
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUT = ROOT / "data/processed/exp_v1/extra.npz"


def week_of(day):
    return day - timedelta(days=(day.weekday() + 1) % 7)


def climate(codes, weeks):
    cell = {}
    with gzip.open(RAW / "climate_ce/nasa_power_municipios_ce_2024.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            cell.setdefault(r["municipio_ibge"], (float(r["latitude_grade"]), float(r["longitude_grade"])))
    widx = {w: i for i, w in enumerate(weeks)}
    T, N = len(weeks), len(codes)
    acc = {k: np.zeros((T, N)) for k in ["RH2M", "T2M_MAX", "T2M_MIN"]}
    cnt = np.zeros((T, N))
    for y in range(2006, 2027):
        f = RAW / f"climate_ce/nasa_power_extra_{y}.json.gz"
        if not f.exists():
            print("faltando", f.name)
            continue
        d = json.load(gzip.open(f, "rt"))
        series = {}
        for par in acc:
            for feat in d[par]["features"]:
                lon, lat = feat["geometry"]["coordinates"][:2]
                series[(par, round(lat, 3), round(lon, 3))] = feat["properties"]["parameter"][par]
        days = sorted(d["RH2M"]["features"][0]["properties"]["parameter"]["RH2M"])
        for i, c in enumerate(codes):
            lat, lon = cell[c]
            for ds in days:
                w = week_of(date(int(ds[:4]), int(ds[4:6]), int(ds[6:]))).isoformat()
                t = widx.get(w)
                if t is None:
                    continue
                vals = [series[(par, round(lat, 3), round(lon, 3))][ds] for par in acc]
                if any(v is None or v <= -900 for v in vals):
                    continue
                for par, v in zip(acc, vals):
                    acc[par][t, i] += v
                cnt[t, i] += 1
    out = {k.lower(): np.where(cnt > 0, a / np.maximum(cnt, 1), np.nan).astype(np.float32) for k, a in acc.items()}
    print("clima extra: semanas sem dado", float(np.isnan(out["rh2m"]).mean()))
    return out


def landuse(codes, weeks):
    import openpyxl
    ws = openpyxl.load_workbook(RAW / "mapbiomas/col11/MAPBIOMAS_BRAZIL-COL.11-BIOME_STATE_MUNICIPALITY.xlsx",
                                read_only=True)["COVERAGE_11"]
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    ycols = {int(h[1:]): j for j, h in enumerate(head) if isinstance(h, str) and h.startswith("y")}
    ig, icl, il1 = head.index("geocode"), head.index("class"), head.index("class_level_1")
    groups = defaultdict(lambda: defaultdict(float))   # (code, grupo) -> ano -> ha
    for r in rows:
        g = str(r[ig])
        if not g.startswith("23"):
            continue
        l1, cl = str(r[il1]), int(r[icl])
        keys = ["total"]
        keys.append({"1": "forest", "2": "natural_other", "3": "farming", "4": "nonveg", "5": "water"}.get(l1[:1], "other"))
        if cl == 24:
            keys.append("urban")
        for k in keys:
            for y, j in ycols.items():
                groups[(g, k)][y] += float(r[j] or 0)
    yrs = sorted(ycols)
    out = {}
    for k in ["urban", "forest", "farming", "natural_other", "water"]:
        a = np.zeros((len(weeks), len(codes)), np.float32)
        for t, w in enumerate(weeks):
            y = min(int(w[:4]) - 1, yrs[-1])
            for i, c in enumerate(codes):
                tot = groups[(c, "total")][y]
                a[t, i] = groups[(c, k)][y] / tot if tot else np.nan
        out[f"lu_{k}"] = a
    print("uso do solo: fração urbana média", float(np.nanmean(out["lu_urban"][-1])))
    return out


def sanitation(codes):
    d = json.load(open(RAW / "censo2022/esgoto_9397.json"))[1:]
    v = defaultdict(dict)
    for r in d:
        v[r["D1C"]][r["D5C"]] = float(r["V"]) / 100 if r["V"] not in ("-", "...", "X") else np.nan
    names = {"46290": "san_rede", "72112": "san_fossa_septica", "72113": "san_fossa_rudimentar",
             "92858": "san_vala", "72114": "san_corpo_dagua", "92861": "san_sem_banheiro"}
    return {n: np.array([v[c].get(k, np.nan) for c in codes], np.float32) for k, n in names.items()}


def main():
    z = np.load(ROOT / "data/processed/exp_v1/panel.npz")
    codes, weeks = [str(c) for c in z["codes"]], [str(w) for w in z["weeks"]]
    out = {"codes": np.array(codes)}
    out.update(sanitation(codes))
    out.update(landuse(codes, weeks))
    out.update(climate(codes, weeks))
    out["density"] = (z["pop"] / z["area"][None]).astype(np.float32)
    np.savez_compressed(OUT, **out)
    print({k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    main()
