"""Recalcula as métricas de previsões já salvas com a referência atual e grava um novo registro.

python rescore.py <lote_origem> <lote_destino> [--test]   (usa DENGUE_TARGET do ambiente)
Usado quando a referência (persistência) muda depois de um lote rodar (ver registro C01).
"""
import sys

import numpy as np

from core import RUNS, Panel, evaluate, log_result


def main():
    src, dst = sys.argv[1], sys.argv[2]
    p = Panel()
    for f in sorted((RUNS / src).glob("*_h*.npz")):
        exp_id, h = f.stem.rsplit("_h", 1)
        h = int(h)
        z = np.load(f)
        splits = [s for s in ["val", "test"] if s in z and ("--test" in sys.argv or s == "val")]
        if "val" not in splits:
            continue
        res = {s: evaluate(p, z[s], s, h) for s in splits}
        log_result(dst, exp_id, "rescore", {"source_batch": src}, h, res["val"], res.get("test"),
                   note=f"métricas recalculadas de {src}/{exp_id} com a referência atual")


if __name__ == "__main__":
    main()
