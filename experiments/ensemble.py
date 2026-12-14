"""Combina previsões salvas: média ou mediana de experimentos já executados.

python ensemble.py <lote_saida> <id_saida> <h> <lote/id> [<lote/id> ...] [--median] [--test]
As previsões de teste só existem para experimentos rodados com --test.
"""
import sys

import numpy as np

from core import RUNS, Panel, evaluate, log_result, save_preds


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    batch, exp_id, h, members = args[0], args[1], int(args[2]), args[3:]
    agg = np.median if "--median" in sys.argv else np.mean
    p = Panel()
    splits = ["val"] + (["test"] if "--test" in sys.argv else [])
    preds = {}
    for s in splits:
        stack = [np.load(RUNS / m.split("/")[0] / f"{m.split('/')[1]}_h{h}.npz")[s] for m in members]
        preds[s] = agg(np.stack(stack), 0)
    res = {s: evaluate(p, preds[s], s, h) for s in splits}
    save_preds(batch, exp_id, h, **preds)
    log_result(batch, exp_id, "ensemble", {"members": members, "agg": agg.__name__}, h,
               res["val"], res.get("test"))


if __name__ == "__main__":
    main()
