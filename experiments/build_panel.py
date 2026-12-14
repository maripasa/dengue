"""Monta o painel semanal ampliado usado pelos experimentos (data/processed/exp_v1).

Entradas (já baixadas em data/raw e data/processed):
- casos confirmados por município-semana (prepare_data.py);
- notificações SINAN brutas (todas as classificações) para contar notificações
  totais e a fração ainda sem classificação final;
- clima diário NASA POWER por município;
- estimativas de população do IBGE (SIDRA 6579);
- malha municipal do IBGE (centroides e distâncias).
"""
import csv
import gzip
import io
import json
import math
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapefile
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/exp_v1"


def sunday(day):
    return day - timedelta(days=(day.weekday() + 1) % 7)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "data/processed/dengue_v1/municipios.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    codes = sorted(r["municipio_ibge"] for r in rows)
    names = {r["municipio_ibge"]: r["municipio_nome"] for r in rows}
    idx = {c: i for i, c in enumerate(codes)}
    six = {c[:6]: c for c in codes}
    N = len(codes)

    # Casos confirmados (painel oficial do projeto)
    rec = {}
    with gzip.open(ROOT / "data/processed/dengue_confirmed_weekly/casos_municipio_semana.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            rec.setdefault(r["semana_inicio"], {})[r["municipio_ibge"]] = float(r["casos_dengue"])
    weeks = sorted(rec)
    widx = {w: i for i, w in enumerate(weeks)}
    T = len(weeks)
    cases = np.array([[rec[w][c] for c in codes] for w in weeks], dtype=np.float32)

    # Notificações totais e pendentes (sem classificação final)
    notif = np.zeros((T, N), np.float32)
    pending = np.zeros((T, N), np.float32)
    discarded = np.zeros((T, N), np.float32)
    lab = np.zeros((T, N), np.float32)
    for path in sorted((ROOT / "data/raw/sinan_dengue_ce").glob("dengue_ce_*.csv.gz")):
        if int(path.stem.split("_")[-1].split(".")[0]) < 2006:
            continue
        with gzip.open(path, "rt", encoding="latin-1", newline="") as f:
            for r in csv.DictReader(f):
                if r["SG_UF"].strip().upper() not in {"CE", "23", "23.0"}:
                    continue
                raw = r["ID_MN_RESI"].strip().removesuffix(".0")
                code = raw if raw in idx else six.get(raw)
                if code is None:
                    continue
                try:
                    w = sunday(date.fromisoformat(r["DT_NOTIFIC"].strip())).isoformat()
                except ValueError:
                    continue
                t = widx.get(w)
                if t is None:
                    continue
                notif[t, idx[code]] += 1
                cl = r["CLASSI_FIN"].strip().removesuffix(".0")
                if cl in {"", "8"}:
                    pending[t, idx[code]] += 1
                elif cl == "5":
                    discarded[t, idx[code]] += 1
                year = int(r["DT_NOTIFIC"][:4])
                positive = cl in ({"1", "2", "3", "4"} if year <= 2013 else {"10", "11", "12"})
                if positive and r["CRITERIO"].strip().removesuffix(".0") == "1":
                    lab[t, idx[code]] += 1

    # Clima semanal: temperatura média e precipitação acumulada
    temp_sum = np.zeros((T, N)); temp_n = np.zeros((T, N)); prec = np.zeros((T, N))
    for path in sorted((ROOT / "data/raw/climate_ce").glob("nasa_power_municipios_ce_*.csv.gz")):
        with gzip.open(path, "rt") as f:
            for r in csv.DictReader(f):
                t = widx.get(sunday(date.fromisoformat(r["data"])).isoformat())
                if t is None or r["municipio_ibge"] not in idx:
                    continue
                i = idx[r["municipio_ibge"]]
                try:
                    tv, pv = float(r["temperatura_media_c"]), float(r["precipitacao_mm"])
                except ValueError:
                    continue
                if tv < -900 or pv < -900:
                    continue
                temp_sum[t, i] += tv; temp_n[t, i] += 1; prec[t, i] += pv
    temp = np.where(temp_n > 0, temp_sum / np.maximum(temp_n, 1), np.nan).astype(np.float32)
    prec = np.where(temp_n > 0, prec * 7 / np.maximum(temp_n, 1), np.nan).astype(np.float32)

    # População anual interpolada
    pop_raw = json.load(open(ROOT / "data/raw/ibge/pop_estimativas_6579.json"))[1:]
    by = {}
    for r in pop_raw:
        if r["D1C"] in idx and r["V"].isdigit():
            by.setdefault(r["D1C"], {})[int(r["D3C"])] = float(r["V"])
    years = np.arange(2006, 2027)
    pop_year = np.zeros((len(years), N))
    for c, i in idx.items():
        ys = sorted(by[c]); vs = [by[c][y] for y in ys]
        pop_year[:, i] = np.interp(years, ys, vs)
    pop = np.array([pop_year[int(w[:4]) - 2006] for w in weeks], dtype=np.float32)

    # Grafos: adjacência e distância entre centroides
    adj = np.zeros((N, N), np.float32)
    with (ROOT / "data/processed/dengue_v1/arestas_vizinhos.csv").open() as f:
        for r in csv.DictReader(f):
            a, b = idx[r["municipio_origem"]], idx[r["municipio_destino"]]
            adj[a, b] = adj[b, a] = 1
    with ZipFile(ROOT / "data/raw/ibge/CE_Municipios_2025.zip") as z:
        nm = z.namelist()
        mem = lambda s: io.BytesIO(z.read(next(n for n in nm if n.endswith(s))))
        rd = shapefile.Reader(shp=mem(".shp"), shx=mem(".shx"), dbf=mem(".dbf"))
        fields = [fl[0] for fl in rd.fields[1:]]
        cent = np.zeros((N, 2)); area = np.zeros(N)
        for feat in rd.iterShapeRecords():
            at = dict(zip(fields, feat.record))
            g = shape(feat.shape.__geo_interface__)
            p = g.representative_point()
            cent[idx[at["CD_MUN"]]] = (p.y, p.x)
            area[idx[at["CD_MUN"]]] = at.get("AREA_KM2", 0) or 0
    lat, lon = np.radians(cent[:, 0]), np.radians(cent[:, 1])
    dlat = lat[:, None] - lat[None]; dlon = lon[:, None] - lon[None]
    h = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin(dlon / 2) ** 2
    dist = (2 * 6371 * np.arcsin(np.sqrt(h))).astype(np.float32)

    np.savez_compressed(
        OUT / "panel.npz", cases=cases, notif=notif, pending=pending, discarded=discarded, lab=lab,
        probable=notif - discarded, temp=temp, prec=prec,
        pop=pop, adj=adj, dist=dist, centroid=cent.astype(np.float32), area=area.astype(np.float32),
        weeks=np.array(weeks), codes=np.array(codes), names=np.array([names[c] for c in codes]),
    )
    tot_c, tot_n, tot_p = cases.sum(1), notif.sum(1), pending.sum(1)
    tail = [{"semana": weeks[t], "confirmados": int(tot_c[t]), "notificacoes": int(tot_n[t]),
             "pendentes": int(tot_p[t]), "frac_pendente": round(float(tot_p[t] / max(tot_n[t], 1)), 3)}
            for t in range(T - 30, T)]
    manifest = {
        "weeks": T, "municipalities": N, "first_week": weeks[0], "last_week": weeks[-1],
        "cases_total": float(cases.sum()), "notif_total": float(notif.sum()),
        "climate_missing_frac": float(np.isnan(temp).mean()),
        "pending_frac_by_year": {y: round(float(tot_p[[w[:4] == y for w in weeks]].sum() / max(tot_n[[w[:4] == y for w in weeks]].sum(), 1)), 4)
                                 for y in sorted({w[:4] for w in weeks})},
        "tail": tail,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in manifest.items() if k != "tail"}, indent=1))
    for r in tail:
        print(r)


if __name__ == "__main__":
    main()
