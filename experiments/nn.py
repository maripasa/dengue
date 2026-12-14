"""Modelos neurais: LSTM sem grafo, LSTM + GCN, LSTM + GAT e GCN antes da LSTM.

Saída multiplicativa: ŷ = (y_t + 1)·exp(o) − 1, treinada com L1 em contagens
(o mesmo MAE da avaliação). Com o = 0 o modelo reproduz a persistência.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from core import SEED, Timer, evaluate, log_result, save_preds


def node_features(p, channels):
    """Retorna [T, N, C] padronizado (estatísticas do treino)."""
    from tabular import lag, roll
    ly = np.log1p
    feats = []
    for c in channels:
        if c == "cases":
            feats.append(ly(p.cases))
        elif c == "prob":
            feats.append(ly(p.probable))
        elif c == "labfrac":
            feats.append(np.nan_to_num(roll(p.lab, 8) / np.maximum(roll(p.cases, 8), 1)))
        elif c == "prec":
            feats.append(np.nan_to_num(roll(p.prec, 4)))
        elif c == "temp":
            feats.append(np.nan_to_num(roll(p.temp, 4)))
        elif c == "pop":
            feats.append(np.log(p.pop))
        elif c == "inc52":
            feats.append(np.nan_to_num(ly(roll(p.cases, 52) * 52 * 1e5 / p.pop)))
        elif c == "y":
            feats.append(ly(p.y))  # a própria série-alvo (soma de 4 semanas ou prováveis, na fase 2)
        elif c == "state":
            feats.append(np.repeat(ly(p.cases.sum(1, keepdims=True)), p.N, 1))
        else:
            raise ValueError(c)
    x = np.stack(feats, -1)
    tr = slice(0, p.val_start)
    mu, sd = x[tr].mean((0, 1)), x[tr].std((0, 1)) + 1e-6
    return ((x - mu) / sd).astype(np.float32)


def season(p, h):
    from datetime import date
    doy = np.array([date.fromisoformat(w).timetuple().tm_yday for w in p.weeks])
    ang = 2 * np.pi * ((doy + 7 * h) % 365.25) / 365.25
    return np.stack([np.sin(ang), np.cos(ang)], -1).astype(np.float32)  # [T, 2] para a semana-alvo


def norm_adj(a):
    a = a + np.eye(len(a))
    d = 1 / np.sqrt(a.sum(1))
    return (d[:, None] * a * d[None]).astype(np.float32)


def regic_graph(p, kind):
    """Grafos REGIC 2018 (simétricos). regic_<tema>[_top<k>][_w]; tema: geral, saude, transp.
    _topk mantém só os k destinos principais de cada origem; _w usa os percentuais como pesos."""
    parts = kind.split("_")
    m = p.regic[parts[1]].copy()
    for part in parts[2:]:
        if part.startswith("top"):
            k = int(part[3:])
            keep = np.zeros_like(m, bool)
            np.put_along_axis(keep, np.argsort(-m, 1)[:, :k], True, 1)
            m = np.where(keep & (m > 0), m, 0)
    w = m + m.T if "w" in parts else ((m + m.T) > 0).astype(float)
    return w


def graph(p, kind):
    from tabular import spatial_weights
    if kind == "adj":
        return norm_adj(p.adj), (p.adj + np.eye(p.N)) > 0
    if kind.startswith("adj+"):
        w = np.maximum(p.adj, (graph_w(p, kind[4:]) > 0).astype(float))
        return norm_adj(w), (w + np.eye(p.N)) > 0
    if kind.startswith("regic"):
        w = regic_graph(p, kind)
        return norm_adj(w), (w + np.eye(p.N)) > 0
    w = spatial_weights(p, kind)
    w = (w > 0).astype(float)
    w = np.maximum(w, w.T)
    return norm_adj(w), (w + np.eye(p.N)) > 0


def graph_w(p, kind):
    return regic_graph(p, kind)


class GCN(nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.lin = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))

    def forward(self, h, a):
        for lin in self.lin:
            h = h + F.relu(a @ lin(h))
        return h


class GAT(nn.Module):
    def __init__(self, d, layers, heads=4):
        super().__init__()
        self.heads = heads
        self.w = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(layers))
        self.a_src = nn.ParameterList(nn.Parameter(torch.randn(heads, d // heads) * 0.1) for _ in range(layers))
        self.a_dst = nn.ParameterList(nn.Parameter(torch.randn(heads, d // heads) * 0.1) for _ in range(layers))

    def forward(self, h, mask):
        B, N, D = h.shape
        H = self.heads
        for w, a_s, a_d in zip(self.w, self.a_src, self.a_dst):
            z = w(h).view(B, N, H, D // H)
            e = (z * a_s).sum(-1).unsqueeze(2) + (z * a_d).sum(-1).unsqueeze(1)  # [B, N(dst), N(src), H]
            e = F.leaky_relu(e.permute(0, 1, 2, 3), 0.2)
            e = e.masked_fill(~mask[None, :, :, None], float("-inf"))
            att = torch.softmax(e, dim=2)
            out = torch.einsum("bijh,bjhd->bihd", att, z).reshape(B, N, D)
            h = h + F.elu(out)
        return h


class SAGE(nn.Module):
    """GraphSAGE (média dos vizinhos, sem o próprio nó, com projeções separadas)."""
    def __init__(self, d, layers):
        super().__init__()
        self.self_lin = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.nb_lin = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(layers))

    def forward(self, h, a_mean):
        for ls, ln in zip(self.self_lin, self.nb_lin):
            h = h + F.relu(ls(h) + ln(a_mean @ h))
        return h


class GIN(nn.Module):
    """GIN: MLP((1 + eps)·h + soma dos vizinhos)."""
    def __init__(self, d, layers):
        super().__init__()
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d)) for _ in range(layers))
        self.eps = nn.Parameter(torch.zeros(layers))

    def forward(self, h, a_sum):
        for k, mlp in enumerate(self.mlp):
            h = h + F.relu(mlp((1 + self.eps[k]) * h + a_sum @ h))
        return h


class Model(nn.Module):
    def __init__(self, cin, hidden, arch, glayers, n_nodes, emb, state_head=False, rnn="lstm", dropout=0.0):
        super().__init__()
        self.arch = arch
        R = nn.GRU if rnn == "gru" else nn.LSTM          # fase 5: GRU como alternativa
        self.drop = nn.Dropout(dropout)                   # fase 5: dropout antes da cabeça
        self.emb = nn.Embedding(n_nodes, emb) if emb else None
        extra = emb + 2
        if arch == "gcn_lstm":
            self.inp = nn.Linear(cin, hidden)
            self.spatial_in = GCN(hidden, glayers)
            self.rnn = R(hidden, hidden, batch_first=True)
        else:
            self.rnn = R(cin, hidden, batch_first=True)
        if arch == "lstm_gcn":
            self.spatial = GCN(hidden, glayers)
        elif arch == "lstm_gat":
            self.spatial = GAT(hidden, glayers)
        elif arch == "lstm_sage":
            self.spatial = SAGE(hidden, glayers)
        elif arch == "lstm_gin":
            self.spatial = GIN(hidden, glayers)
        self.head = nn.Sequential(nn.Linear(hidden + extra, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        # cabeça estadual (fase 3): agrega os estados dos 184 nós (média e máximo) e prevê o total do
        # Ceará como fator sobre a referência estadual; treinada junto com a cabeça municipal
        self.state_head = None
        if state_head:
            self.state_head = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.state_head[-1].weight)
            nn.init.zeros_(self.state_head[-1].bias)

    def forward(self, x, seas, a, mask):
        B, N, L, C = x.shape
        if self.arch == "gcn_lstm":
            z = self.inp(x).permute(0, 2, 1, 3).reshape(B * L, N, -1)
            z = self.spatial_in(z, a).reshape(B, L, N, -1).permute(0, 2, 1, 3)
            _, hN = self.rnn(z.reshape(B * N, L, -1))
        else:
            _, hN = self.rnn(x.reshape(B * N, L, C))
        if isinstance(hN, tuple):                         # LSTM devolve (h, c)
            hN = hN[0]
        h = hN[-1].reshape(B, N, -1)
        if self.arch == "lstm_gcn":
            h = self.spatial(h, a)
        elif self.arch == "lstm_gat":
            h = self.spatial(h, mask)
        elif self.arch in ("lstm_sage", "lstm_gin"):
            nb = mask.float() - torch.eye(mask.shape[0])          # vizinhos sem o próprio nó
            if self.arch == "lstm_sage":
                nb = nb / nb.sum(1, keepdim=True).clamp_min(1)    # média
            h = self.spatial(h, nb)
        parts = [self.drop(h), seas[:, None, :].expand(B, N, 2)]
        if self.emb is not None:
            parts.append(self.emb.weight[None].expand(B, N, -1))
        o = self.head(torch.cat(parts, -1)).squeeze(-1)
        os_ = None
        if self.state_head is not None:
            pooled = torch.cat([h.mean(1), h.max(1).values, seas], -1)
            os_ = self.state_head(pooled).squeeze(-1)
        return o, os_


def run_nn(p, batch, exp_id, h, arch="lstm", channels=("cases",), lookback=12, hidden=32,
           glayers=1, graph_kind="adj", emb=0, lr=1e-3, epochs=80, patience=12, bs=16,
           seed=SEED, test=False, note=None, threads=14,
           train_split="train", es_split="val", fixed_epochs=None, eval_splits=None, base="y", state_w=0.0, rnn="lstm", dropout=0.0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    with Timer() as tm:
        X = torch.from_numpy(node_features(p, channels))           # [T, N, C]
        S = torch.from_numpy(season(p, h))                         # [T, 2]
        Y = torch.from_numpy(p.y.astype(np.float32))   # série-alvo (fase 2: pode ser soma de 4 semanas)
        # base da saída multiplicativa: a série-alvo na origem ("y") ou a referência ingênua ("naive",
        # 4 × última semana no alvo mensal)
        Bser = torch.from_numpy((p.naive_series if base == "naive" else p.y).astype(np.float32))
        a_np, m_np = graph(p, graph_kind)
        A, M = torch.from_numpy(a_np), torch.from_numpy(m_np)
        model = Model(X.shape[-1], hidden, arch, glayers, p.N, emb, state_head=state_w > 0, rnn=rnn, dropout=dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        def batch_of(targets):
            o = torch.as_tensor(targets - h)
            idx = o[:, None] - torch.arange(lookback - 1, -1, -1)[None]   # [B, L]
            x = X[idx.clamp_min(0)].permute(0, 2, 1, 3)                 # [B, N, L, C]
            return x, S[o], Bser[o], Y[torch.as_tensor(targets)]

        def outputs(o_, os_, last):
            pred = (last + 1) * torch.exp(o_.clamp(-6, 6)) - 1
            pst = None if os_ is None else (last.sum(1) + 1) * torch.exp(os_.clamp(-6, 6)) - 1
            return pred, pst

        def predict(targets, state=False):
            model.eval()
            out, outs = [], []
            with torch.no_grad():
                for i in range(0, len(targets), 64):
                    x, s, last, _ = batch_of(targets[i:i + 64])
                    pred, pst = outputs(*model(x, s, A, M), last)
                    out.append(pred.clamp_min(0))
                    if pst is not None:
                        outs.append(pst.clamp_min(0))
            if state:
                return torch.cat(outs).numpy()
            return torch.cat(out).numpy()

        tr = p.targets(train_split, h)
        tr = tr[tr - h - lookback + 1 >= 0]
        va = p.targets(es_split, h)
        best, best_state, best_ep, stale = np.inf, None, 0, 0
        for ep in range(1, (fixed_epochs or epochs) + 1):
            model.train()
            perm = np.random.permutation(tr)
            for i in range(0, len(perm), bs):
                x, s, last, y = batch_of(perm[i:i + bs])
                pred, pst = outputs(*model(x, s, A, M), last)
                loss = (pred - y).abs().mean()
                if pst is not None:  # L1 do total estadual, na escala de um município
                    loss = loss + state_w * (pst - y.sum(1)).abs().mean() / p.N
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if fixed_epochs:
                best_ep = ep
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
                continue
            v = np.abs(predict(va) - p.y[va]).mean()
            if state_w > 0:
                v += state_w * np.abs(predict(va, True) - p.y[va].sum(1)).mean() / p.N
            if v < best - 1e-5:
                best, best_ep, stale = v, ep, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        model.load_state_dict(best_state)
        splits = eval_splits or (["val"] + (["test"] if test else []))
        preds = {s: predict(p.targets(s, h)) for s in splits}
        if state_w > 0:
            preds.update({f"{s}_state": predict(p.targets(s, h), True) for s in splits})
    res = {s: evaluate(p, preds[s], s, h) for s in splits}
    if state_w > 0:
        from core import state_metrics
        for s in splits:
            res[s].update(state_metrics(p, preds[f"{s}_state"], s, h, prefix="statehead_"))
    save_preds(batch, exp_id, h, **preds)
    params = dict(arch=arch, channels=list(channels), lookback=lookback, hidden=hidden, glayers=glayers,
                  graph=graph_kind, emb=emb, lr=lr, seed=seed, best_epoch=best_ep, epochs_ran=ep,
                  train_split=train_split, es_split=es_split, fixed_epochs=fixed_epochs,
                  eval_splits=splits, base=base, state_w=state_w, rnn=rnn, dropout=dropout)
    first = splits[0]
    return log_result(batch, exp_id, "nn", params, h, res[first], res.get("test"), tm.seconds,
                      note or (f"métricas 'val' referem-se a {first}" if first != "val" else None))
