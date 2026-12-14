"""Resumo de F02 (outros modelos tabulares) com a referência LightGBM de F01."""
import json
from collections import defaultdict

import numpy as np

from core import RESULTS

acc = defaultdict(list)
for line in open(RESULTS):
    r = json.loads(line)
    if r["batch"] == "F02" or (r["batch"] == "F01" and r["id"].startswith(("lgbm_hist_base_confirmados", "lgbm_padrao"))):
        if r["h"] == 4:
            acc[r["id"].rsplit("_s", 1)[0] if "_s" in r["id"] else r["id"]].append(r)
for k, rs in sorted(acc.items(), key=lambda kv: -np.mean([r["val"]["skill"] for r in kv[1]])):
    v = lambda x: np.mean([r["val"].get(x, np.nan) for r in rs])
    it = [r["params"].get("best_iter") for r in rs if r["params"].get("best_iter") is not None]
    print(f"{k:34s} n={len(rs)} skill={v('skill'):+.4f} ge10={v('skill_ge10'):+.4f} o10={v('skill_orig10'):+.4f} "
          f"inc={v('skill_inc'):+.4f} semfor={v('skill_semfor'):+.4f} s={np.mean([r['seconds'] for r in rs]):.0f} it={it[:3]}")
