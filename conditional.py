"""All-item conditional scorers with distinct formula and co-prescription features."""

import numpy as np
import torch
from torch import nn
from collections import Counter, defaultdict
from scipy.sparse import csr_matrix
from scipy.linalg import solve
from records import matrix as sparse


def unit(x):
    return x / x.sum(1, keepdims=True).clip(1e-12)


def group_split(d, tr, mode, seed):
    rng = np.random.default_rng(seed)
    if mode == "rx":
        items = sorted({d.y[t] for t in tr})
        split = {items[l]: j % 4 for j, l in enumerate(rng.permutation(len(items)))}
        tag = np.array([split[d.y[t]] for t in tr])
    elif mode == "row":
        tag = rng.permutation(len(tr)) % 4
    tr = np.array(tr)
    for i in range(4):
        a, b = tr[tag != i].tolist(), tr[tag == i].tolist()
        if mode != "row":
            assert {d.y[t] for t in a}.isdisjoint(d.y[t] for t in b)
        yield a, b


class Net(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(width, 48),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )
        self.coeff = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.coeff.weight)

    def forward(self, x, o):
        return o + (self.coeff(x) + self.body(x)).squeeze(-1)


def gpu(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def make_batch(d, tr, ev, mode, *, use_context):
    assert set(tr).isdisjoint(ev)
    groups = defaultdict(list)
    for i in ev:
        groups[d.keys[i]].append(i)
    query = list(groups)
    pairs = Counter((d.keys[i], d.y[i]) for i in tr)
    K = sorted({k for k, b in pairs})
    V = sorted({b for k, b in pairs})
    idx = {k: i for i, k in enumerate(K)}
    r = {k: i for i, k in enumerate(V)}
    i, j, n = np.array([(idx[k], r[b], v) for (k, b), v in pairs.items()]).T
    A = csr_matrix((n.astype(float), (i, j)), shape=(len(K), len(V)))
    S = sparse(K, 390)
    Q = sparse(query, 390)
    Y = sparse(V, 805)
    T = Y.sum(1).A1
    W = Y.multiply((2 / (5 + T))[:, None]).tocsr()
    col = A.sum(0).A1
    l = Q.sum(1).A1
    size = S.sum(1).A1
    U = Q @ S.T
    u = U.tocoo()
    a, b = u.row, u.col
    overlap = u.data
    sim = overlap / (l[a] + size[b] - overlap)

    def graph(w):
        x = csr_matrix((np.asarray(w, float), (a, b)), shape=U.shape)
        x.eliminate_zeros()
        return x

    E = graph(sim == 1)
    exact = E @ A
    d0 = exact.sum(1).A1
    power = A.power(0.5)
    total = power @ W
    p = unit((np.sqrt(col) @ W)[None, :] + 0.002)
    near = graph((sim < 1) * sim**3)
    donors = near @ power
    donors = donors - donors.multiply(exact.sign())
    donors.eliminate_zeros()

    def smooth(x, base, strength):
        return unit(x.toarray() + strength * base)

    outside = smooth(donors @ W, p, 5)
    main = smooth(E @ total, outside, 7)
    # Count the same Rx once, and discount formulas receiving support in many different contexts.
    discount = W.multiply((1 / np.sqrt(col))[:, None])
    outsider = smooth(donors @ discount, p, 5)
    diff = smooth(exact.sign() @ discount, outsider, 7)

    def ridge():
        X = S.multiply((1 / np.sqrt(size))[:, None]).tocsr()
        B = Q.multiply((1 / np.sqrt(l))[:, None]).tocsr()
        weight = total.sum(1).A1
        G = X.T.multiply(weight) @ X
        coef = solve(
            G.toarray() + 8 * np.eye(390),
            (X.T @ total).toarray() - (X.T @ weight)[:, None] * p,
            assume_a="pos",
        )
        return unit((B @ coef + p).clip(0) + 0.2 * p)

    linear = ridge()
    prior = unit((S.T @ total).toarray() + 12 * p)
    mean = unit(Q @ prior)
    mx = np.maximum.reduceat(prior[Q.indices], Q.indptr[:-1], axis=0)
    mn = np.minimum.reduceat(prior[Q.indices], Q.indptr[:-1], axis=0)
    baseline = unit(main + diff + 0.5 * linear + 0.5 * mean)
    idx = np.argpartition(-baseline, 79, axis=1)[:, :80]
    if mode == "query":
        # Full catalogue predictions.
        idx = np.broadcast_to(np.arange(805), (len(query), 805))
        assert [groups[q][0] for q in query] == ev

    def at(x):
        if x.shape[0] == 1:
            return x[0, idx]
        return np.take_along_axis(x, idx, 1)

    offset = log(at(baseline))
    features = []

    def add(x):
        diff = log(at(x)) - offset
        features.append(diff.clip(-4.0, 4.0))

    for xx in [main, diff, linear, mean, mx, mn, p, outside, outsider]:
        if mode != "combo":
            add(xx)
    for w in [
        sim * (sim < 1),
        sim**6 * (sim < 1),
        sim**2 * (size[b] > 1) * (sim < 1),
        (size[b] == 1) * (sim < 1),
        (overlap >= 2) * sim**2 * (sim < 1),
        (overlap == size[b]) * (sim < 1) * sim,
        (overlap == l[a]) * (sim < 1) * sim,
    ]:
        add(smooth(graph(w) @ total, p, 5))
    add(smooth(exact @ W, outside, 5))
    add(smooth(exact.sign() @ W, outside, 5))
    add(smooth(donors @ W.multiply((T < 5)[:, None]), p, 4))
    add(smooth(donors @ W.multiply((T > 8)[:, None]), p, 4))
    for arr in [l, d0, exact.sign().sum(1).A1, donors.sum(1).A1]:
        features.append(np.broadcast_to(np.log1p(arr[:, None]) / 3, offset.shape))
    features.extend(
        [
            offset + 5,
            np.log1p(5 * at((exact @ W).toarray())),
            np.log1p(5 * at((donors @ W).toarray())),
        ]
    )
    if use_context:
        # Mask the scored herb's own contribution to its context. No observed label of a query is used.
        # Two sources of anchors: the best conditional mean and the linear fit outside exact matches.
        priors = []
        for scale in (np.sqrt(col), np.ones(len(col))):
            B = Y.T @ W.multiply(scale[:, None])
            co = B.toarray()
            total = co.diagonal().copy()
            prior = (scale @ W) / np.sum(scale * 2 / (5 + T))
            trans = (co + 12 * prior[None, :]) / (total[:, None] + 12)
            np.fill_diagonal(trans, 0.0)
            priors.append((prior, trans))
        for signal in (baseline, unit(linear + mean)):
            aa = np.argsort(-signal, 1, kind="stable")[:, :10]
            choice = np.take_along_axis(signal, aa, axis=1)
            choice = unit(choice.clip(1e-12))
            w = np.zeros_like(signal)
            np.put_along_axis(w, aa, choice, axis=1)
            for prior, trans in priors:
                fc = w @ trans / np.maximum(1 - w, 0.05)
                imp = log(fc + 0.002) - log(prior[None, :] + 0.002)
                features.append(at(imp).clip(-3, 3))
                add(unit(fc + 0.0002))
            occ = Y.sum(0).A1
        rec = col @ Y
        features.append(at(np.log1p((rec / (1 + occ))[None, :])))
        # Effective number of different supporting formulae. Exclude repeated exact donors above.
        for J in (exact.power(0.5), donors):
            a1 = (J @ W).toarray()
            a2 = (J.power(2) @ W.power(2)).toarray()
            features.append(at(np.log1p(a1 * a1 / (a2 + 1.0e-7)) / 3))
            f1 = (J @ Y).toarray()
            features.append(at(np.log((a1 + 0.05) / (0.16 * f1 + 0.05))).clip(-2.0, 2.0))
        for zz in (main, diff, linear, outside):
            kk = np.argsort(-zz, axis=1, kind="stable")
            pos = np.empty_like(kk)
            np.put_along_axis(pos, kk, np.broadcast_to(np.arange(805), kk.shape), axis=1)
            features.append(np.log1p(at(pos)) / 3)
    x = np.stack(features, -1).astype("f4")
    if mode == "query":
        return x, offset.astype("f4")
    y = np.zeros((len(query), 805), dtype="f4")
    for j, key in enumerate(query):
        for t in groups[key]:
            y[j, list(d.y[t])] += 2 / (5 + len(d.y[t]))
    return x, offset.astype("f4"), at(y)


def fit(d, h, batch, mode, seed, ev):
    rows = []
    for a, b in group_split(d, h.tr, mode, seed):
        rows.append(batch(d, a, b, "fit"))
    x, o, y = [gpu(np.concatenate(m)) for m in zip(*rows)]
    del rows
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net(x.shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.02)
    hist = []
    for epoch in range(14):
        net.train()
        for idx in gpu(rng.permutation(len(y))).long().split(96):
            z = net(x[idx], o[idx])
            loss = -(y[idx] * z.log_softmax(1)).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
        if epoch in (7, 10, 13):
            with torch.no_grad():
                net.eval()
                hist.append(
                    torch.cat([net(a, b) for a, b in zip(ev[0].split(96), ev[1].split(96))])
                    .cpu()
                    .numpy()
                )
    out = np.mean(hist, axis=0)
    assert np.isfinite(out).all()

    return out.astype(float)


def heads(d, h):
    from functools import partial

    for label in ("statistics", "context"):
        batch = partial(make_batch, use_context=(label == "context"))
        ev = tuple(map(gpu, batch(d, h.tr, h.q, "query")))
        for seed in (251218, 251219):
            for mode in ["rx"] if label == "context" else ["row", "rx"]:
                yield f"{label}_{mode}_{seed}", fit(d, h, batch, mode, seed, ev)
        del ev


def log(x):
    return np.log(x.clip(1.0e-10))
