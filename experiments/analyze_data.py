"""Análise descritiva dos dados: notificação, classificação, esparsidade e sazonalidade.

Saída: experiments/resultados/analise_dados.json (e resumo no terminal).
"""
import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from core import Panel, ROOT

OUT = Path(__file__).resolve().parent / "resultados" / "analise_dados.json"
CLASS_2007 = {"1": "dengue_classico", "2": "dengue_complicacoes", "3": "fhd", "4": "scd",
              "5": "descartado", "8": "inconclusivo", "": "em_branco"}
CLASS_2014 = {"10": "dengue", "11": "dengue_sinais_alarme", "12": "dengue_grave",
              "5": "descartado", "8": "inconclusivo", "13": "chikungunya", "": "em_branco"}


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def raw_stats():
    by_year = defaultdict(Counter)
    delay_close = defaultdict(list)
    delay_onset = defaultdict(list)
    for path in sorted((ROOT / "data/raw/sinan_dengue_ce").glob("dengue_ce_*.csv.gz")):
        year = int(path.stem.split("_")[-1].split(".")[0])
        with gzip.open(path, "rt", encoding="latin-1", newline="") as f:
            for r in csv.DictReader(f):
                if r["SG_UF"].strip().upper() not in {"CE", "23", "23.0"}:
                    by_year[year]["residencia_fora_ce"] += 1
                    continue
                c = by_year[year]
                c["notificacoes"] += 1
                cl = (r.get("CLASSI_FIN") or r.get("CON_CLASSI") or "").strip().removesuffix(".0")
                table = CLASS_2007 if year <= 2013 else CLASS_2014
                c["classe_" + table.get(cl, "outro_" + cl)] += 1
                crit = (r.get("CRITERIO") or r.get("CON_CRITER") or "").strip().removesuffix(".0")
                c["criterio_" + {"1": "laboratorial", "2": "clinico_epidemiologico",
                                 "3": "em_investigacao", "": "em_branco"}.get(crit, "outro")] += 1
                pos = cl in ({"1", "2", "3", "4"} if year <= 2013 else {"10", "11", "12"})
                if pos:
                    c["confirmados_qualquer_criterio"] += 1
                    if crit in {"1", "2"}:
                        c["confirmados_painel"] += 1
                        c["confirmados_lab" if crit == "1" else "confirmados_clinico"] += 1
                c["sistema_" + (r.get("TP_SISTEMA", "").strip().removesuffix(".0") or "vazio")] += 1
                c["hospitalizado"] += r.get("HOSPITALIZ", "").strip().removesuffix(".0") == "1"
                c["obito_dengue"] += r.get("EVOLUCAO", "").strip().removesuffix(".0") == "2"
                try:
                    dn = date.fromisoformat(r["DT_NOTIFIC"].strip())
                    if r.get("DT_ENCERRA", "").strip():
                        delay_close[year].append((date.fromisoformat(r["DT_ENCERRA"].strip()) - dn).days)
                    if r.get("DT_SIN_PRI", "").strip():
                        delay_onset[year].append((dn - date.fromisoformat(r["DT_SIN_PRI"].strip())).days)
                except ValueError:
                    c["data_invalida"] += 1
    out = {}
    for y in sorted(by_year):
        c = dict(by_year[y])
        n = max(c.get("notificacoes", 0), 1)
        dc, do = np.array(delay_close[y]), np.array(delay_onset[y])
        c.update({
            "frac_confirmado": round(c.get("confirmados_painel", 0) / n, 4),
            "frac_descartado": round(c.get("classe_descartado", 0) / n, 4),
            "frac_sem_classificacao": round((c.get("classe_em_branco", 0) + c.get("classe_inconclusivo", 0)) / n, 4),
            "frac_lab_entre_confirmados": round(c.get("confirmados_lab", 0) / max(c.get("confirmados_painel", 0), 1), 4),
            "dias_ate_encerramento_mediana": pct(dc, 50), "dias_ate_encerramento_p90": pct(dc, 90),
            "dias_sintoma_notificacao_mediana": pct(do, 50), "dias_sintoma_notificacao_p90": pct(do, 90),
        })
        out[y] = c
    return out


def panel_stats(p):
    y = p.cases
    years = np.array([int(w[:4]) for w in p.weeks])
    res = {"geral": {
        "frac_zeros": float((y == 0).mean()),
        "frac_ge1": float((y >= 1).mean()), "frac_ge10": float((y >= 10).mean()),
        "frac_ge100": float((y >= 100).mean()),
        "max": float(y.max()), "p99": pct(y, 99), "p999": pct(y, 99.9),
    }}
    tot = y.sum(0)
    order = np.argsort(-tot)
    res["concentracao"] = {
        "top": [{"municipio": p.names[i], "casos": float(tot[i]), "frac": float(tot[i] / tot.sum())} for i in order[:10]],
        "frac_top1": float(tot[order[0]] / tot.sum()), "frac_top10": float(tot[order[:10]].sum() / tot.sum()),
        "municipios_frac_zero_semanas": {
            "p10": pct((y == 0).mean(0), 10), "mediana": pct((y == 0).mean(0), 50), "p90": pct((y == 0).mean(0), 90)},
        "municipios_nunca_ge10": int(((y >= 10).sum(0) == 0).sum()),
    }
    # erros da persistência por faixa
    err = np.abs(y[1:] - y[:-1])
    res["persistencia_contribuicao_erro"] = {
        "frac_erro_em_pares_y0": float(err[y[1:] == 0].sum() / err.sum()),
        "frac_erro_em_pares_ge10": float(err[y[1:] >= 10].sum() / err.sum()),
        "frac_erro_fortaleza": float(err[:, order[0]].sum() / err.sum()),
        "frac_erro_top10": float(err[:, order[:10]].sum() / err.sum()),
    }
    # autocorrelação de defasagem 1 em log1p por município (mediana)
    ly = np.log1p(y)
    ac = []
    for i in range(p.N):
        a, b = ly[:-1, i], ly[1:, i]
        if a.std() > 0 and b.std() > 0:
            ac.append(np.corrcoef(a, b)[0, 1])
    res["autocorr_lag1_log_mediana"] = float(np.median(ac))
    per_year = {}
    for yr in sorted(set(years)):
        m = years == yr
        s = y[m].sum(1)
        wk = [p.weeks[t] for t in np.where(m)[0]]
        per_year[int(yr)] = {
            "casos": float(y[m].sum()), "frac_zeros": float((y[m] == 0).mean()),
            "municipios_com_caso": int((y[m].sum(0) > 0).sum()),
            "semana_pico": wk[int(s.argmax())], "casos_semana_pico": float(s.max()),
            "frac_fortaleza": float(y[m][:, order[0]].sum() / max(y[m].sum(), 1)),
            "incidencia_100k": float(y[m].sum() / p.pop[m][0].sum() * 1e5),
        }
    res["por_ano"] = per_year
    # sazonalidade: mês médio da proporção de casos
    months = np.array([int(w[5:7]) for w in p.weeks])
    res["frac_casos_por_mes"] = {int(mo): float(y[months == mo].sum() / y.sum()) for mo in range(1, 13)}
    # set de validação vs teste
    for name, lo, hi in [("treino", 53, p.val_start), ("validacao", p.val_start, p.test_start), ("teste", p.test_start, p.T)]:
        res["split_" + name] = {"frac_zeros": float((y[lo:hi] == 0).mean()), "media": float(y[lo:hi].mean()),
                                "frac_ge10": float((y[lo:hi] >= 10).mean()), "semanas": int(hi - lo)}
    return res


if __name__ == "__main__":
    p = Panel()
    out = {"sinan_por_ano": raw_stats(), "painel": panel_stats(p)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out["painel"], indent=1, ensure_ascii=False))
    keys = ["notificacoes", "confirmados_painel", "frac_confirmado", "frac_descartado", "frac_sem_classificacao",
            "frac_lab_entre_confirmados", "dias_ate_encerramento_mediana", "dias_sintoma_notificacao_mediana"]
    for yr, c in out["sinan_por_ano"].items():
        print(yr, {k: c.get(k) for k in keys}, {k: v for k, v in c.items() if k.startswith("sistema_")})
