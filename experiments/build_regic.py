"""Matrizes de deslocamento entre municípios do Ceará a partir do REGIC 2018 (IBGE).

Fonte: REGIC2018_Quest_Ligacoes_entre_Municipios.xlsx (questionário por município,
dentro de REGIC2018_Municipios_Ligacoes_e_atracao_xlsx.zip). Cada linha é uma
ligação origem -> destino com o percentual estimado dos deslocamentos dos
moradores da origem que vão ao destino, por tema.

Saída: data/processed/exp_v1/regic.npz com matrizes [N, N] na ordem de códigos do
painel (linha = origem, coluna = destino), valores em fração (0-1):
  geral  PERC_LIG (bens e serviços em geral; a planilha já traz fração)
  saude  Q3 (saúde de baixa e média complexidade)
  transp Q10 (transporte público coletivo)
  ia     IA (índice de atração geral; proporcional a pessoas deslocadas)
"""
import zipfile
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/regic"
OUT = ROOT / "data/processed/exp_v1/regic.npz"


def main():
    codes = [str(c) for c in np.load(ROOT / "data/processed/exp_v1/panel.npz")["codes"]]
    idx = {c: i for i, c in enumerate(codes)}
    N = len(codes)
    xl = RAW / "ligacoes_atracao/REGIC2018_Quest_Ligacoes_entre_Municipios.xlsx"
    if not xl.exists():
        zipfile.ZipFile(RAW / "REGIC2018_Municipios_Ligacoes_e_atracao_xlsx.zip").extractall(RAW / "ligacoes_atracao")
    ws = openpyxl.load_workbook(xl, read_only=True)["BD_LIG_MUN_QUEST"]
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    col = {k: head.index(k) for k in ["MUN_ORIGEM", "MUN_DESTINO", "Q3", "Q10", "PERC_LIG", "IA"]}
    mats = {k: np.zeros((N, N)) for k in ["geral", "saude", "transp", "ia"]}
    n_ce, n_out = 0, 0
    for r in rows:
        o, d = str(r[col["MUN_ORIGEM"]]), str(r[col["MUN_DESTINO"]])
        if not o.startswith("23"):
            continue
        if d not in idx:
            n_out += 1  # destino fora do Ceará
            continue
        i, j = idx[o], idx[d]
        n_ce += 1
        mats["geral"][i, j] = r[col["PERC_LIG"]] or 0  # já em fração (0-1)
        mats["saude"][i, j] = (r[col["Q3"]] or 0) / 100
        mats["transp"][i, j] = (r[col["Q10"]] or 0) / 100
        mats["ia"][i, j] = r[col["IA"]] or 0
    for m in mats.values():
        np.fill_diagonal(m, 0)
    np.savez_compressed(OUT, codes=np.array(codes), **mats)
    print(f"ligações CE->CE: {n_ce}; CE->fora: {n_out}")
    for k, m in mats.items():
        out_deg = (m > 0).sum(1)
        print(f"{k}: arestas={int((m > 0).sum())} municípios sem saída={int((out_deg == 0).sum())} "
              f"grau médio={out_deg.mean():.2f} soma média por linha={m.sum(1).mean():.3f}")
    fort = idx["2304400"]
    print("fração de municípios com ligação geral para Fortaleza:", round(float((mats['geral'][:, fort] > 0).mean()), 3))


if __name__ == "__main__":
    main()
