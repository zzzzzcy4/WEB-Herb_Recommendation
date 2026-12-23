"""Cross-fitted DeepFM and DCN-V2. Entire prescription groups are kept together in the rx fits."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from collections import Counter
from records import dense as matrix
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from records import cov

DEVICE = "cuda"


def fields(d, tr, ev):
    assert not set(tr) & set(ev)
    keys = [d.keys[i] for i in tr]
    groups = sorted(set(keys))
    index = {k: j for j, k in enumerate(groups)}
    query = sorted({d.keys[i] for i in ev})
    pos = {k: j for j, k in enumerate(query)}
    back = np.array([pos[d.keys[i]] for i in ev])
    b = np.array([index[k] for k in keys])
    q = matrix(query, 390)
    x = matrix(groups, 390)
    n = np.bincount(b).astype("f4")
    y = matrix([d.y[i] for i in tr], 805)
    # F1@5 decomposes into 2/(5+length) for each correct herb.
    reward = y * (2 / (5 + y.sum(1, keepdims=True)))
    pair = Counter((k, d.y[i]) for k, i in zip(keys, tr))
    w = np.array([1 / pair[k, d.y[i]] for k, i in zip(keys, tr)], "f4")

    def reduce(weights):
        return csr_matrix((weights, (b, np.arange(len(tr)))), shape=(len(n), len(tr)))

    a = reduce(np.ones_like(w))
    u = reduce(w)
    total = a @ reward
    distinct = u @ reward
    prior = total.sum(0, keepdims=True) / len(tr)
    size = q.sum(1, keepdims=True)
    f = x.T @ n
    marginal = (x.T @ total + 8 * prior) / (f[:, None] + 8)
    mean = q @ marginal / size
    peak = np.array([marginal[list(k)].max(0) for k in query])
    overlap = q @ x.T
    j = overlap / (size + x.sum(1) - overlap)
    sim = (unit(q @ d.vectors) @ unit(x @ d.vectors).T).clip(0, 1).astype("f4")
    exact = (j == 1).astype("f4")
    support = (exact @ n)[:, None]

    def smooth(k, t=total, count=n, alpha=1.0):
        return (k @ t + alpha * prior) / ((k @ count)[:, None] + alpha)

    # Main effects and similarity, computed within the training partition.
    close = smooth(j**4)
    semantic = smooth(sim**7)
    dedup = smooth(j**6, distinct, u @ np.ones(len(tr), "f4"), 0.2)
    j[exact > 0] = 0
    outside = smooth(j**3)
    e = exact @ total
    raw = exact @ (a @ y)
    features = [
        np.log(size),
        np.log1p(support) / 4,
        np.log1p(q @ f[:, None] / size) / 6,
        np.log1p(raw),
        raw / support.clip(1),
        np.log1p(50 * e / support.clip(1)),
        np.log1p(100 * prior),
        np.log1p(100 * mean),
        np.log1p(100 * peak),
        np.log1p(100 * close),
        np.log1p(100 * dedup),
        np.log1p(100 * outside),
        np.log1p(100 * semantic),
        np.log1p(100 * (e + 3 * outside) / (support + 3)),
        np.log1p(100 * mean) - np.log1p(100 * prior),
        np.broadcast_to(j.max(1, keepdims=True), e.shape),
    ]
    return q / size, np.stack(np.broadcast_arrays(*features), -1).astype("f4"), back


class Ranker(nn.Module):
    def __init__(self, kind, names):
        super().__init__()
        self.kind = kind
        self.sx, self.hx = names
        self.S = nn.Parameter(torch.randn(390, 8) * 0.08)
        self.H = nn.Parameter(torch.randn(805, 8) * 0.08)
        self.se = nn.Linear(512, 8, bias=False)
        self.he = nn.Linear(512, 8, bias=False)
        self.deep = nn.Sequential(
            nn.Linear(48, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.linear = nn.Linear(16, 1)
        self.hbias = nn.Parameter(torch.zeros(805))
        self.sbias = nn.Parameter(torch.zeros(390))
        if kind == "dcnv2":
            self.layers = nn.ModuleList([nn.Linear(48, 48) for _ in range(2)])
            self.head = nn.Linear(48, 1, bias=False)
        if kind == "deepfm":
            self.V = nn.Parameter(torch.randn(16, 8) * 0.055)

    def forward(self, q, h):
        u = q @ self.S
        v = self.se(q @ self.sx) * 3
        r = self.he(self.hx) * 3
        s = torch.cat([u, v], 1)[:, None, :].expand(-1, 805, -1)
        t = torch.cat([self.H, r], 1)[None, :, :].expand(len(q), -1, -1)
        base = torch.cat([s, t, h], 2)
        score = (
            self.deep(base).squeeze(-1)
            + self.linear(h).squeeze(-1)
            + self.hbias
            + (q @ self.sbias)[:, None]
        )
        if self.kind == "dcnv2":
            z = base
            for layer in self.layers:
                z = z + base * layer(z)
            score = score + self.head(z).squeeze(-1)
        elif self.kind == "deepfm":
            # Exact pair sum over four embedded fields and sixteen numeric fields.
            summed = (u + v)[:, None, :] + (self.H + r)[None, :, :] + h @ self.V
            diagonal = (u.square() + v.square()).sum(1)[:, None] + (
                self.H.square() + r.square()
            ).sum(1)[None, :]
            diagonal = diagonal + h.square() @ self.V.square().sum(1)
            score = score + 0.5 * (summed.square().sum(2) - diagonal)
        return score


@torch.no_grad()
def predict(model, ev):
    q, h, ix = ev
    model.eval()
    s = torch.cat([model(q[i : i + 96], h[i : i + 96]) for i in range(0, len(q), 96)]).cpu().numpy()
    assert np.isfinite(s).all()
    return s[ix]


def train(kind, data, names, epochs, seed):
    torch.manual_seed(seed)
    net = Ranker(kind, names).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.015)
    q, h, y, w = data
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        net.train()
        for batch in torch.as_tensor(rng.permutation(len(q)), device=DEVICE).split(96):
            score = net(q[batch], h[batch])
            loss = -(y[batch] * F.log_softmax(score, dim=1)).sum(1)
            loss = (loss * w[batch]).mean() / w.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
    return net


def split(d, tr, kind, seed):
    if kind == "row":
        for a, b in KFold(4, shuffle=True, random_state=seed).split(tr):
            yield [tr[i] for i in a], [tr[i] for i in b]
    else:
        groups = sorted({d.y[i] for i in tr})
        order = np.random.default_rng(seed).permutation(len(groups))
        tag = {groups[g]: p % 4 for p, g in enumerate(order)}
        for k in range(4):
            a = [i for i in tr if tag[d.y[i]] != k]
            b = [i for i in tr if tag[d.y[i]] == k]
            assert {d.y[i] for i in a}.isdisjoint(d.y[i] for i in b)
            yield a, b


def tensors(d, tr, mode, seed):
    X = []
    U = []
    Y = []
    W = []
    allids = []
    for a, b in split(d, tr, mode, seed):
        assert not set(a) & set(b) and sorted(a + b) == sorted(tr)
        q, h, ix = fields(d, a, b)
        y = matrix([d.y[i] for i in b], 805)
        w = np.bincount(ix).astype("f4")
        gain = csr_matrix((np.ones(len(ix), "f4"), (ix, np.arange(len(ix))))) @ (
            y * (2 / (5 + y.sum(1, keepdims=True)))
        )
        X.append(q)
        U.append(h)
        Y.append(gain / w[:, None])
        W.append(w)
        allids += b
    assert sorted(allids) == sorted(tr)
    return [gpu(np.concatenate(z)) for z in [X, U, Y, W]]


def gpu(a):
    return torch.as_tensor(a, dtype=torch.float32, device="cuda")


def heads(d, h):
    names = gpu(d.vectors), gpu(cov(d.hv))
    q, t, index = fields(d, h.tr, h.q)
    ev = gpu(q), gpu(t), index
    for seed in [141230, 141231]:
        for mode in ["row", "rx"]:
            data = tensors(d, h.tr, mode, seed)
            for kind, epochs in [("dcnv2", 8), ("deepfm", 4)]:
                if kind == "deepfm" and seed != 141230:
                    continue
                net = train(kind, data, names, epochs, seed)
                yield f"{kind}_{mode}_{seed}", predict(net, ev).astype(float)
                del net
            del data


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
