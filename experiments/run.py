"""Executa um lote de experimentos: python run.py <lote> [--test]."""
import sys

import numpy as np

from core import Panel

ALL = ["local", "season", "notif", "spatial", "climate", "pop"]


def b01(p, test):
    """Linhas de base e LightGBM: funções de perda e ablação por grupos de variáveis."""
    from tabular import run_baselines, run_lgbm
    for h in [1, 2, 4]:
        run_baselines(p, "B01", h, True)  # linhas de base fixas: teste como referência
    for obj in ["l1", "poisson", "tweedie", "l2log", "huber"]:
        run_lgbm(p, "B01", f"lgbm_all_{obj}", 1, ALL, obj)
    ablation = [
        ["local"],
        ["local", "season"],
        ["local", "season", "notif"],
        ["local", "season", "notif", "spatial"],
        ["local", "season", "notif", "spatial", "climate"],
        ["local", "season", "notif", "climate", "pop"],  # tudo menos espacial
        ["local", "season", "spatial"],                  # espacial sem notificações
    ]
    for obj in ["l1", "poisson"]:
        for g in ablation:
            run_lgbm(p, "B01", f"lgbm_{'+'.join(g)}_{obj}", 1, g, obj)


def b02(p, test):
    """Após a análise dos dados: notificações -> prováveis; ruído entre sementes; Tweedie; horizontes."""
    from tabular import run_lgbm
    run_baselines_new_metrics(p)
    groups = {
        "local+season": ["local", "season"],
        "local+season+prov": ["local", "season", "notif"],
        "local+season+spatial": ["local", "season", "spatial"],
        "local+season+prov+spatial": ["local", "season", "notif", "spatial"],
        "all": ALL,
        "all-spatial": ["local", "season", "notif", "climate", "pop"],
    }
    for obj, extra in [("l1", {}), ("tweedie", {"tvp": 1.2}), ("tweedie", {"tvp": 1.5})]:
        for gname, g in groups.items():
            for seed in [42, 1, 2]:
                run_lgbm(p, "B02", f"lgbm_{gname}_{obj}{extra.get('tvp', '')}_s{seed}", 1, g, obj,
                         {**extra, "seed": seed})
    for h in [2, 4]:
        for obj, extra in [("l1", {}), ("tweedie", {"tvp": 1.2})]:
            for gname in ["local+season", "all", "all-spatial"]:
                run_lgbm(p, "B02", f"lgbm_{gname}_{obj}{extra.get('tvp', '')}", h, groups[gname], obj, extra)


def run_baselines_new_metrics(p):
    from tabular import run_baselines
    for h in [1, 2, 4]:
        run_baselines(p, "B02", h, True)


FULL_CH = ("cases", "prob", "labfrac", "state", "prec", "temp", "inc52", "pop")


def b03a(p, test):
    """LightGBM com alvo razão (y+1)/(y_t+1) e L1 ponderado por y_t+1 (= MAE em contagens)."""
    from tabular import run_lgbm
    groups = {
        "local+season": ["local", "season"],
        "local+season+prov": ["local", "season", "notif"],
        "local+season+spatial": ["local", "season", "spatial"],
        "all": ALL,
        "all-spatial": ["local", "season", "notif", "climate", "pop"],
    }
    for gname, g in groups.items():
        for seed in [42, 1, 2]:
            run_lgbm(p, "B03", f"lgbm_{gname}_l1ratio_s{seed}", 1, g, "l1ratio", {"seed": seed})


def b03b(p, test):
    """Redes: LSTM sem grafo vs. LSTM+GCN vs. LSTM+GAT vs. GCN→LSTM; só casos vs. entradas completas."""
    from nn import run_nn
    for ch_name, ch in [("casos", ("cases",)), ("completo", FULL_CH)]:
        for arch in ["lstm", "lstm_gcn", "lstm_gat", "gcn_lstm"]:
            for seed in [42, 1]:
                run_nn(p, "B03", f"nn_{arch}_{ch_name}_s{seed}", 1, arch=arch, channels=ch, seed=seed)


def b04a(p, test):
    """Hiperparâmetros do LightGBM para as três perdas que funcionaram."""
    import itertools
    from tabular import run_lgbm
    setups = [("l1", ["local", "season"], {}), ("tweedie", ALL, {"tvp": 1.2}), ("l1ratio", ALL, {})]
    for (obj, g, extra), leaves, mc, lr in itertools.product(setups, [15, 63], [20, 200], [0.01, 0.05]):
        params = {**extra, "leaves": leaves, "min_child": mc, "lr": lr}
        run_lgbm(p, "B04", f"lgbm_{obj}_lv{leaves}_mc{mc}_lr{lr}", 1, g, obj, params)


def _nn_variants(p, archs, tag, threads):
    from nn import run_nn
    variants = {
        "lb8": dict(lookback=8), "lb26": dict(lookback=26), "h64": dict(hidden=64),
        "emb8": dict(emb=8), "lr3e-4": dict(lr=3e-4),
    }
    for arch in archs:
        for vname, kw in variants.items():
            run_nn(p, "B04", f"nn_{arch}_completo_{vname}", 1, arch=arch, channels=FULL_CH,
                   threads=threads, **kw)


def b04b(p, test):
    """Variações de LSTM+GCN (janela, largura, embedding, lr, camadas e grafo)."""
    from nn import run_nn
    _nn_variants(p, ["lstm_gcn"], "gcn", 7)
    for vname, kw in {"gl2": dict(glayers=2), "knn8": dict(graph_kind="knn8"), "knn4": dict(graph_kind="knn4")}.items():
        run_nn(p, "B04", f"nn_lstm_gcn_completo_{vname}", 1, arch="lstm_gcn", channels=FULL_CH, threads=7, **kw)


def b04c(p, test):
    """As mesmas variações para a LSTM sem grafo (comparação justa)."""
    _nn_variants(p, ["lstm"], "lstm", 7)


def b05a(p, test):
    """Teste (consulta única): LSTM+GCN base em 3 sementes, e h = 4."""
    from nn import run_nn
    for seed in [42, 1, 2]:
        run_nn(p, "B05", f"M1_lstm_gcn_s{seed}", 1, arch="lstm_gcn", channels=FULL_CH, seed=seed,
               test=True, threads=7)
    run_nn(p, "B05", "M1h4_lstm_gcn_s42", 4, arch="lstm_gcn", channels=FULL_CH, test=True, threads=7)


def b05b(p, test):
    """Teste (consulta única): LSTM sem grafo em 3 sementes e os dois LightGBM."""
    from nn import run_nn
    from tabular import run_lgbm
    run_lgbm(p, "B05", "lgbm_tweedie", 1, ALL, "tweedie",
             {"tvp": 1.2, "leaves": 15, "min_child": 200, "lr": 0.01}, test=True)
    run_lgbm(p, "B05", "lgbm_l1", 1, ["local", "season"], "l1",
             {"leaves": 15, "min_child": 20, "lr": 0.05}, test=True)
    run_lgbm(p, "B05", "lgbm_l1_h4", 4, ["local", "season", "notif", "climate", "pop"], "l1", test=True)
    for seed in [42, 1, 2]:
        run_nn(p, "B05", f"M1sg_lstm_s{seed}", 1, arch="lstm", channels=FULL_CH, seed=seed,
               test=True, threads=7)


def _b06(p, seeds):
    """Política de re-treino, avaliada dentro da validação: treino→V1 (parada) vs treino+V1 (épocas fixas), ambos em V2."""
    from nn import run_nn
    for seed in seeds:
        a = run_nn(p, "B06", f"A_lstm_gcn_s{seed}", 1, arch="lstm_gcn", channels=FULL_CH, seed=seed,
                   threads=7, train_split="train", es_split="v1", eval_splits=["v2"])
        ep = a["params"]["best_epoch"]
        run_nn(p, "B06", f"B_lstm_gcn_s{seed}", 1, arch="lstm_gcn", channels=FULL_CH, seed=seed,
               threads=7, train_split="trainv1", fixed_epochs=ep, eval_splits=["v2"])


# ---------------------------------------------------------------------------------------------
# Fase 2 (2026-12-13): alvo "próximo mês" = casos somados nas semanas t+1..t+4 (DENGUE_TARGET=m4,
# h=4); grafos de deslocamento do REGIC 2018. Só validação até a declaração dos candidatos.
FULL2 = FULL_CH + ("y",)
RG_SPATIAL = ("adj", "gauss50", "rg_out", "rg_in")
GROUPS2 = {
    "local+season": (["local", "season"], ("adj", "gauss50")),
    "all-spatial": (["local", "season", "notif", "climate", "pop"], ("adj", "gauss50")),
    "all": (ALL, ("adj", "gauss50")),
    "all+regic": (ALL, RG_SPATIAL),
}


def c01a(p, test):
    """Linhas de base e LightGBM para o alvo mensal; variáveis espaciais com e sem REGIC."""
    from tabular import run_baselines, run_lgbm
    run_baselines(p, "C01", 4)
    for obj in ["l1", "l1ratio"]:
        for gname, (g, sk) in GROUPS2.items():
            for seed in [42, 1, 2]:
                run_lgbm(p, "C01", f"lgbm_{gname}_{obj}_s{seed}", 4, g, obj, {"seed": seed}, spatial_kinds=sk)
    run_lgbm(p, "C01", "lgbm_all_tweedie1.2", 4, ALL, "tweedie", {"tvp": 1.2})


def _c01_nn(p, specs, threads=7, batch="C01", seeds=(42, 1), **kw):
    from nn import run_nn
    for name, arch, gk in specs:
        for seed in seeds:
            run_nn(p, batch, f"nn_{name}_s{seed}", 4, arch=arch, channels=FULL2, graph_kind=gk,
                   seed=seed, threads=threads, **kw)


def c01b(p, test):
    """Redes: sem grafo, adjacência e três temas do REGIC."""
    _c01_nn(p, [("lstm", "lstm", "adj"), ("gcn_adj", "lstm_gcn", "adj"),
                ("gcn_rg_geral", "lstm_gcn", "regic_geral"), ("gcn_rg_transp", "lstm_gcn", "regic_transp")])


def c01c(p, test):
    """Redes: REGIC saúde, só os 3 destinos principais, pesos e união com adjacência."""
    _c01_nn(p, [("gcn_rg_saude", "lstm_gcn", "regic_saude"), ("gcn_rg_top3", "lstm_gcn", "regic_geral_top3"),
                ("gcn_rg_w", "lstm_gcn", "regic_geral_w"), ("gcn_adj+rg_top3", "lstm_gcn", "adj+regic_geral_top3")])


def c02a(p, test):
    """Alvo alternativo: casos prováveis no próximo mês (DENGUE_TARGET=prob_m4), mesmos modelos."""
    from tabular import run_baselines, run_lgbm
    run_baselines(p, "C02P", 4)
    for gname in ["local+season", "all", "all+regic"]:
        g, sk = GROUPS2[gname]
        for seed in [42, 1, 2]:
            run_lgbm(p, "C02P", f"lgbm_{gname}_l1_s{seed}", 4, g, "l1", {"seed": seed}, spatial_kinds=sk)
    _c01_nn(p, [("lstm", "lstm", "adj"), ("gcn_adj", "lstm_gcn", "adj")], batch="C02P")


def c03a(p, test):
    """Base da saída = 4 × última semana; janela de 26 semanas; 3 sementes (sem grafo, adjacência, REGIC geral)."""
    specs = [("lstm", "lstm", "adj"), ("gcn_adj", "lstm_gcn", "adj"), ("gcn_rg_geral", "lstm_gcn", "regic_geral")]
    _c01_nn(p, specs, batch="C03", seeds=(42, 1, 2), base="naive")


def c03b(p, test):
    specs = [("lstm_lb26", "lstm", "adj"), ("gcn_adj_lb26", "lstm_gcn", "adj"), ("gcn_rg_geral_lb26", "lstm_gcn", "regic_geral")]
    _c01_nn(p, specs, batch="C03", seeds=(42, 1, 2), base="naive", lookback=26)


def c03c(p, test):
    """Mais sementes para os grafos da C01 (variância entre sementes grande): sementes 2 e 3, base y."""
    specs = [("lstm", "lstm", "adj"), ("gcn_adj", "lstm_gcn", "adj"), ("gcn_rg_geral", "lstm_gcn", "regic_geral"),
             ("gcn_rg_saude", "lstm_gcn", "regic_saude")]
    _c01_nn(p, specs, batch="C01", seeds=(2, 3))


def c05a(p, test):
    """Teste da fase 2 (consulta 3, candidatos declarados no registro): redes, base 4 × última semana."""
    from tabular import run_baselines
    run_baselines(p, "C05", 4, True)
    _c01_nn(p, [("lstm_lb26", "lstm", "adj")], batch="C05", seeds=(42, 1, 2), base="naive", lookback=26, test=True)
    _c01_nn(p, [("gcn_rg_geral", "lstm_gcn", "regic_geral")], batch="C05", seeds=(42, 1, 2), base="naive", test=True)


def c05b(p, test):
    """Teste da fase 2: comparações espaciais (LSTM sem grafo e GCN com adjacência, janela 12) e LightGBM."""
    from tabular import run_lgbm
    for gname in ["all", "all-spatial"]:
        g, sk = GROUPS2[gname]
        for seed in [42, 1, 2]:
            run_lgbm(p, "C05", f"lgbm_{gname}_l1_s{seed}", 4, g, "l1", {"seed": seed}, spatial_kinds=sk, test=True)
    _c01_nn(p, [("lstm", "lstm", "adj"), ("gcn_adj", "lstm_gcn", "adj")], batch="C05", seeds=(42, 1, 2),
            base="naive", test=True)


# ---------------------------------------------------------------------------------------------
# Fase 3 (2026-12-13): alvo = casos prováveis (decisão do grupo), mensal; antecedência e total estadual.
# h = 4: semanas t+1..t+4; h = 8: t+5..t+8 (o mês seguinte ao próximo); h = 12: t+9..t+12.

def d01a(p, test):
    """Antecedência: linhas de base e LightGBM em h = 4, 8, 12."""
    from tabular import run_baselines, run_lgbm
    for h in [4, 8, 12]:
        run_baselines(p, "D01", h)
        g, sk = GROUPS2["all"]
        for seed in [42, 1, 2]:
            run_lgbm(p, "D01", f"lgbm_all_l1_s{seed}", h, g, "l1", {"seed": seed}, spatial_kinds=sk)


def _d01_nn(p, hs):
    from nn import run_nn
    for h in hs:
        for seed in [42, 1]:
            run_nn(p, "D01", f"nn_lstm_lb26_s{seed}", h, arch="lstm", channels=FULL2, lookback=26,
                   base="naive", seed=seed, threads=7)
            run_nn(p, "D01", f"nn_gcn_adj_s{seed}", h, arch="lstm_gcn", channels=FULL2, graph_kind="adj",
                   base="naive", seed=seed, threads=7)


def d02(p, test):
    """Total estadual: modelos próprios (ridge, LightGBM) e GCN com cabeça estadual, h = 4 e 8."""
    from nn import run_nn
    from state import run_state
    for h in [4, 8]:
        run_state(p, "D02", "estadual_ridge", h, "ridge")
        for seed in [42, 1, 2]:
            run_state(p, "D02", f"estadual_lgbm_s{seed}", h, "lgbm", {"seed": seed})
    for h in [4, 8]:
        for sw in [1.0, 5.0]:
            for seed in [42, 1]:
                run_nn(p, "D02", f"nn_gcn_adj_state{sw:g}_s{seed}", h, arch="lstm_gcn", channels=FULL2,
                       graph_kind="adj", base="naive", seed=seed, threads=7, state_w=sw)


def d03a(p, test):
    """Teste da fase 3 (consulta 4): LightGBM e linhas de base (h = 4, 8) e modelos estaduais."""
    from state import run_state
    from tabular import run_baselines, run_lgbm
    for h in [4, 8]:
        run_baselines(p, "D03", h, True)
        g, sk = GROUPS2["all"]
        for seed in [42, 1, 2]:
            run_lgbm(p, "D03", f"lgbm_all_l1_s{seed}", h, g, "l1", {"seed": seed}, spatial_kinds=sk, test=True)
            run_state(p, "D03", f"estadual_lgbm_s{seed}", h, "lgbm", {"seed": seed}, test=True)
        run_state(p, "D03", "estadual_ridge", h, "ridge", test=True)


def d03b(p, test):
    """Teste da fase 3: redes h = 4 (LSTM26) e h = 8 (GCN adjacência), 3 sementes."""
    from nn import run_nn
    for seed in [42, 1, 2]:
        run_nn(p, "D03", f"nn_lstm_lb26_s{seed}", 4, arch="lstm", channels=FULL2, lookback=26,
               base="naive", seed=seed, threads=7, test=True)


def d03c(p, test):
    from nn import run_nn
    for seed in [42, 1, 2]:
        run_nn(p, "D03", f"nn_gcn_adj_s{seed}", 8, arch="lstm_gcn", channels=FULL2, graph_kind="adj",
               base="naive", seed=seed, threads=7, test=True)
    for seed in [42, 1]:
        run_nn(p, "D03", f"nn_gcn_adj_state1_s{seed}", 4, arch="lstm_gcn", channels=FULL2, graph_kind="adj",
               base="naive", seed=seed, threads=7, state_w=1.0, test=True)


def d04(p, test):
    """Ablação do clima (pedido do grupo), prováveis mensais. Relatório, não seleção: inclui o teste."""
    from nn import run_nn
    from tabular import run_lgbm
    noclim = [g for g in ALL if g != "climate"]
    for h in [4, 8]:
        for seed in [42, 1, 2]:
            run_lgbm(p, "D04", f"lgbm_all_l1_s{seed}", h, ALL, "l1", {"seed": seed}, test=True)
            run_lgbm(p, "D04", f"lgbm_semclima_l1_s{seed}", h, noclim, "l1", {"seed": seed}, test=True)
    ch_noclim = tuple(c for c in FULL2 if c not in ("prec", "temp"))
    for seed in [42, 1]:
        run_nn(p, "D04", f"nn_gcn_adj_s{seed}", 4, arch="lstm_gcn", channels=FULL2, graph_kind="adj",
               base="naive", seed=seed, threads=14, test=True)
        run_nn(p, "D04", f"nn_gcn_adj_semclima_s{seed}", 4, arch="lstm_gcn", channels=ch_noclim, graph_kind="adj",
               base="naive", seed=seed, threads=14, test=True)


# ---------------------------------------------------------------------------------------------
# Fase 4 (2026-12-13). E01: comparação fiel à proposta, todas as configurações reportadas (sem seleção),
# teste calculado junto e declarado antes. Prováveis, próximo mês (h = 4), janela 26, base 4 × última.
CH_H = ("cases", "prob", "labfrac", "y")                    # histórico epidemiológico
CH_HC = CH_H + ("prec", "temp")                             # + clima
CH_HCP = CH_HC + ("pop", "inc52")                           # + população / imunidade
CH_MAIN = CH_H + ("pop", "inc52", "state")                  # entradas da comparação principal (sem clima: D04)


def _e01(p, specs, seeds=(42, 1, 2)):
    from nn import run_nn
    for name, arch, gk, ch in specs:
        for seed in seeds:
            run_nn(p, "E01", f"{name}_s{seed}", 4, arch=arch, channels=ch, graph_kind=gk, lookback=26,
                   base="naive", seed=seed, threads=7, test=True)


def e01a(p, test):
    _e01(p, [("lstm", "lstm", "adj", CH_MAIN), ("gcn_adj", "lstm_gcn", "adj", CH_MAIN),
             ("gcn_dist", "lstm_gcn", "knn8", CH_MAIN), ("gcn_regic", "lstm_gcn", "regic_geral", CH_MAIN)])


def e01b(p, test):
    _e01(p, [("gat_adj", "lstm_gat", "adj", CH_MAIN), ("sage_adj", "lstm_sage", "adj", CH_MAIN),
             ("gin_adj", "lstm_gin", "adj", CH_MAIN)])


def e01c(p, test):
    """Escada de ablação da proposta: histórico → + clima → + população → + espacial (grafo e total estadual)."""
    _e01(p, [("lad_H_lstm", "lstm", "adj", CH_H), ("lad_HC_lstm", "lstm", "adj", CH_HC),
             ("lad_HCP_lstm", "lstm", "adj", CH_HCP), ("lad_HCPS_lstm", "lstm", "adj", CH_HCP + ("state",))],
         seeds=(42, 1))


def e01d(p, test):
    _e01(p, [("lad_H_gcn", "lstm_gcn", "adj", CH_H), ("lad_HC_gcn", "lstm_gcn", "adj", CH_HC),
             ("lad_HCP_gcn", "lstm_gcn", "adj", CH_HCP), ("lad_HCPS_gcn", "lstm_gcn", "adj", CH_HCP + ("state",))],
         seeds=(42, 1))


def e02a(p, test):
    """Engenharia de variáveis no LightGBM (validação): todas vs todas + fe, h = 4 e 8."""
    from tabular import run_lgbm
    for h in [4, 8]:
        for gname, g in [("all", ALL), ("all+fe", ALL + ["fe"])]:
            for seed in [42, 1, 2]:
                run_lgbm(p, "E02", f"lgbm_{gname}_l1_s{seed}", h, g, "l1", {"seed": seed})


def e02b(p, test):
    """Intervalos (quantis + conformal) e alertas de limiar (validação), h = 4."""
    from probabilistic import run_alert, run_quantiles
    for gname, g in [("all", ALL), ("all+fe", ALL + ["fe"])]:
        run_quantiles(p, "E02", f"quant_{gname}", 4, g)
        for thr in [50, 100, 300]:
            run_alert(p, "E02", f"alert{thr}_{gname}", 4, g, thr,
                      point_spec="D03/lgbm_all_l1_s42,D03/lgbm_all_l1_s1,D03/lgbm_all_l1_s2")


def e02c(p, test):
    """Clima trabalhado e bases novas (umidade, uso do solo, saneamento) no LightGBM (validação)."""
    from tabular import run_lgbm
    for h in [4, 8]:
        for gname, g in [("all+fe+climfe", ALL + ["fe", "climfe"]), ("all+fe+extra", ALL + ["fe", "extra"]),
                         ("all+fe+climfe+extra", ALL + ["fe", "climfe", "extra"]),
                         ("nocl+fe+climfe+extra", [x for x in ALL if x != "climate"] + ["fe", "climfe", "extra"])]:
            for seed in [42, 1, 2]:
                run_lgbm(p, "E02", f"lgbm_{gname}_l1_s{seed}", h, g, "l1", {"seed": seed})


def e03(p, test):
    """Atraso de notificação simulado (validação): mesmo modelo com dados finais (oráculo) e em tempo real."""
    from realtime import run_rt
    for h in [4, 8]:
        for seed in [42, 1, 2]:
            run_rt(p, "E03", f"rt_oraculo_s{seed}", h, thin=False, seed=seed)
            run_rt(p, "E03", f"rt_tempo_real_s{seed}", h, thin=True, seed=seed)


BATCH_TARGET = {"E03": "prob_m4", "E02a": "prob_m4", "E02b": "prob_m4", "E02c": "prob_m4", "E01a": "prob_m4", "E01b": "prob_m4", "E01c": "prob_m4", "E01d": "prob_m4", "D04": "prob_m4", "D03a": "prob_m4", "D03b": "prob_m4", "D03c": "prob_m4", "D01a": "prob_m4", "D01b": "prob_m4", "D01c": "prob_m4", "D02": "prob_m4",
                "C05a": "m4", "C05b": "m4", "C03a": "m4", "C03b": "m4", "C03c": "m4", "C01a": "m4", "C01b": "m4", "C01c": "m4", "C02a": "prob_m4"}

BATCHES = {"E03": e03, "E02a": e02a, "E02b": e02b, "E02c": e02c, "E01a": e01a, "E01b": e01b, "E01c": e01c, "E01d": e01d, "D04": d04, "D03a": d03a, "D03b": d03b, "D03c": d03c, "D01a": d01a, "D01b": lambda p, t: _d01_nn(p, [4, 8]), "D01c": lambda p, t: _d01_nn(p, [12]),
           "D02": d02, "C05a": c05a, "C05b": c05b, "C03a": c03a, "C03b": c03b, "C03c": c03c, "C02a": c02a, "C01a": c01a, "C01b": c01b, "C01c": c01c,
           "B01": b01, "B02": b02, "B03a": b03a, "B03b": b03b, "B04a": b04a, "B04b": b04b, "B04c": b04c,
           "B05a": b05a, "B05b": b05b,
           "B06a": lambda p, t: _b06(p, [42, 1]), "B06b": lambda p, t: _b06(p, [2, 3])}

# ---------------- Fase 5: janelas de histórico e busca de hiperparâmetros (só validação) ----------------
F01_HIST = {
    "base_confirmados": None,                                   # como nas fases 1–4
    "alvo_W52": {"src": "target"},
    "alvo_W4": {"src": "target", "W": 4},
    "alvo_W8": {"src": "target", "W": 8},
    "alvo_W13": {"src": "target", "W": 13},
    "alvo_W26": {"src": "target", "W": 26},
    "alvo_W104": {"src": "target", "W": 104},
    "alvo_lags26": {"src": "target", "lags": 26},
    "bruto13": {"src": "target", "W": 13, "raw": True},
    "bruto26": {"src": "target", "W": 26, "raw": True},
    "bruto52": {"src": "target", "W": 52, "raw": True},
}


def _f01a(p, h):
    from tabular import run_lgbm
    for name, hist in F01_HIST.items():
        for seed in [42, 1, 2]:
            run_lgbm(p, "F01", f"lgbm_hist_{name}_s{seed}", h, ALL, "l1", {"seed": seed, "hist": hist})


def _best_hist(h=4):
    """Histórico com maior skill média de validação em F01a (h = 4)."""
    import json
    from collections import defaultdict
    from core import RESULTS
    acc = defaultdict(list)
    for line in open(RESULTS):
        r = json.loads(line)
        if r["batch"] == "F01" and r["id"].startswith("lgbm_hist_") and r["h"] == h:
            acc[r["id"][len("lgbm_hist_"):].rsplit("_s", 1)[0]].append(r["val"]["skill"])
    name = max(acc, key=lambda k: np.mean(acc[k]))
    return name, F01_HIST[name]


def f01b(p, test):
    """Busca aleatória de hiperparâmetros do LightGBM (h = 4), com o melhor histórico de F01a.
    48 configurações com semente 42; as 5 melhores são refeitas com 3 sementes novas (1, 2, 3)
    para não escolher pelo ruído da semente da busca."""
    import json
    from core import RESULTS
    from tabular import run_lgbm
    hname, hist = _best_hist(4)
    rng = np.random.default_rng(2026)
    space = {"leaves": [7, 15, 31, 63, 127], "min_child": [10, 20, 50, 100, 200, 400],
             "lr": [0.01, 0.02, 0.03, 0.05], "colsample": [0.3, 0.5, 0.8, 1.0],
             "subsample": [0.5, 0.7, 0.8, 1.0], "l2": [0.0, 1.0, 10.0, 100.0], "obj": ["l1", "l1ratio"]}
    cfgs = [{k: v[rng.integers(len(v))] for k, v in space.items()} for _ in range(48)]
    cfgs[0] = {"leaves": 31, "min_child": 50, "lr": 0.03, "colsample": 0.8, "subsample": 0.8, "l2": 1.0, "obj": "l1"}
    for i, c in enumerate(cfgs):
        c = {k: (v.item() if hasattr(v, "item") else v) for k, v in c.items()}
        prm = {k: v for k, v in c.items() if k != "obj"}
        run_lgbm(p, "F01", f"lgbm_busca{i:02d}_s42", 4, ALL, c["obj"], {"seed": 42, "hist": hist, **prm},
                 note=f"busca; histórico {hname}")
    sk = {}
    for line in open(RESULTS):
        r = json.loads(line)
        if r["batch"] == "F01" and r["id"].startswith("lgbm_busca") and r["id"].endswith("_s42"):
            sk[int(r["id"][10:12])] = r["val"]["skill"]
    top = sorted(sk, key=lambda i: -sk[i])[:5]
    for i in top:
        c = {k: (v.item() if hasattr(v, "item") else v) for k, v in cfgs[i].items()}
        prm = {k: v for k, v in c.items() if k != "obj"}
        for seed in [1, 2, 3]:
            run_lgbm(p, "F01", f"lgbm_top{i:02d}_s{seed}", 4, ALL, c["obj"], {"seed": seed, "hist": hist, **prm},
                     note=f"top-5 da busca; histórico {hname}")
    for seed in [1, 2, 3]:   # referência: configuração padrão com as mesmas sementes novas
        run_lgbm(p, "F01", f"lgbm_padrao_s{seed}", 4, ALL, "l1", {"seed": seed, "hist": hist},
                 note=f"padrão; histórico {hname}")


def _f01_lstm(p, specs, seeds=(42, 1, 2)):
    from nn import run_nn
    for name, kw in specs:
        for seed in seeds:
            run_nn(p, "F01", f"{name}_s{seed}", 4, "lstm", channels=CH_MAIN, base="naive", seed=seed,
                   threads=6, **kw)


BATCH_TARGET.update({"F01a4": "prob_m4", "F01a8": "prob_m4", "F01b": "prob_m4", "F01c1": "prob_m4",
                     "F01c2": "prob_m4", "F01c3": "prob_m4"})
BATCHES.update({
    "F01a4": lambda p, t: _f01a(p, 4),
    "F01a8": lambda p, t: _f01a(p, 8),
    "F01b": f01b,
    "F01c1": lambda p, t: _f01_lstm(p, [(f"lstm_lb{L}", {"lookback": L}) for L in [4, 8, 12]]),
    "F01c2": lambda p, t: _f01_lstm(p, [(f"lstm_lb{L}", {"lookback": L}) for L in [26, 52]]),
    "F01c3": lambda p, t: _f01_lstm(p, [("lstm_lb26_h64", {"lookback": 26, "hidden": 64}),
                                         ("lstm_lb26_h128", {"lookback": 26, "hidden": 128}),
                                         ("lstm_lb26_lr3e-4", {"lookback": 26, "lr": 3e-4})]),
})

# ---------------- Fase 5 (F02): outros modelos tabulares nas mesmas variáveis (só validação) ----------------
BATCH_TARGET.update({"F02a": "prob_m4", "F02b": "prob_m4", "F02c": "prob_m4"})
BATCHES.update({
    "F02a": lambda p, t: __import__("outros_modelos").run_linear(p, "F02", 4),
    "F02b": lambda p, t: __import__("outros_modelos").run_rf(
        p, "F02", 4, [("fator", 20, 0.3), ("fator", 50, 0.3), ("fator", 20, 0.6), ("contagens", 50, 0.3)],
        seeds=(42, 1, 2)),
    "F02c": lambda p, t: __import__("outros_modelos").run_xgb(
        p, "F02", 4, [(6, 0.1, 20), (8, 0.1, 20), (6, 0.3, 20), (8, 0.3, 50)],
        seeds=(42, 1, 2), n_estimators=10000, tag="10k"),
})

# ---------------- Fase 5 (F03): revanche dos grafos com o melhor ajuste, GRU, dropout e ARIMA ----------------
def _f03(p, specs, seeds=(42, 1, 2)):
    from nn import run_nn
    for name, arch, kw in specs:
        for seed in seeds:
            run_nn(p, "F01", f"{name}_s{seed}", 4, arch, channels=CH_MAIN, base="naive", seed=seed, threads=6,
                   graph_kind="adj", **kw)


BATCH_TARGET.update({"F03b_gcn": "prob_m4", "F03b_sage": "prob_m4", "F02e": "prob_m4", "F02d": "prob_m4", "F03a": "prob_m4", "F03b": "prob_m4", "F03c": "prob_m4", "F03d": "prob_m4"})
BATCHES.update({
    "F03a": lambda p, t: _f03(p, [("gcn_lb26_h64", "lstm_gcn", {"lookback": 26, "hidden": 64}),
                                  ("sage_lb26_h64", "lstm_sage", {"lookback": 26, "hidden": 64})]),
    "F03b": lambda p, t: _f03(p, [("lstm_lb52_h64", "lstm", {"lookback": 52, "hidden": 64}),
                                  ("gcn_lb52_h64", "lstm_gcn", {"lookback": 52, "hidden": 64}),
                                  ("sage_lb52_h64", "lstm_sage", {"lookback": 52, "hidden": 64})]),
    "F03c": lambda p, t: _f03(p, [("gru_lb26_h64", "lstm", {"lookback": 26, "hidden": 64, "rnn": "gru"}),
                                  ("lstm_lb26_h64_do0.2", "lstm", {"lookback": 26, "hidden": 64, "dropout": 0.2}),
                                  ("lstm_lb26_h64_do0.5", "lstm", {"lookback": 26, "hidden": 64, "dropout": 0.5})]),
    "F03d": lambda p, t: __import__("arima").run_arima(p, "F02", 4),
    "F03b_gcn": lambda p, t: _f03(p, [("gcn_lb52_h64", "lstm_gcn", {"lookback": 52, "hidden": 64})]),
    "F03b_sage": lambda p, t: _f03(p, [("sage_lb52_h64", "lstm_sage", {"lookback": 52, "hidden": 64})]),
    "F02e": lambda p, t: [__import__("tabular").run_lgbm(p, "F02", f"lgbm_l1fator_{n}_s{s}", 4, ALL, "l1ratio",
                                                         {"seed": s, "base": "naive", **kw})
                          for n, kw in [("padrao", {}), ("f63", {"leaves": 63, "lr": 0.05}),
                                        ("f127", {"leaves": 127, "min_child": 20, "lr": 0.05, "l2": 100.0}),
                                        ("f15", {"leaves": 15, "min_child": 20, "lr": 0.05})]
                          for s in (42, 1, 2)],
    "F02d": lambda p, t: __import__("outros_modelos").run_xgb_fator(
        p, "F02", 4, [("l1fator", 6, 0.05), ("l1fator", 8, 0.05), ("logfator", 6, 0.05), ("logfator", 8, 0.05)],
        seeds=(42, 1, 2)),
})

if __name__ == "__main__":
    import core
    name = sys.argv[1]
    want = BATCH_TARGET.get(name, "cases")
    assert core.TARGET == want, f"{name} exige DENGUE_TARGET={want} (atual: {core.TARGET})"
    BATCHES[name](Panel(), "--test" in sys.argv)
