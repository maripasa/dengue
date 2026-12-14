"""F02: combinação LSTM + XGBoost (validação), comparada com G1 e LSTM + LightGBM."""
import numpy as np

from compare import load
from core import Panel, evaluate

p = Panel()
S3 = lambda name, b="F01", seeds=(42, 1, 2): ",".join(f"{b}/{name}_s{s}" for s in seeds)
lstm = load(S3("lstm_lb26_h64"), 4, "val")
xgbm = load(S3("xgb_l1fator_d8_lr0.05", "F02"), 4, "val")
lgb = load(S3("lgbm_top28", seeds=(1, 2, 3)), 4, "val")
g1 = load("D03/G1", 4, "val")
show = lambda name, pr: print(f"{name:40s}", {k: round(v, 4) for k, v in evaluate(p, pr, 'val', 4).items()
                                             if k in ('skill', 'skill_ge10', 'skill_orig10', 'skill_inc', 'skill_semfor', 'skill_state')})
show("G1 (fase 3)", g1)
show("XGBoost l1 fator d8", xgbm)
show("LSTM26 h64 + LightGBM (50/50)", (lstm + lgb) / 2)
for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
    show(f"LSTM26 h64 x {w} + XGBoost", w * lstm + (1 - w) * xgbm)
