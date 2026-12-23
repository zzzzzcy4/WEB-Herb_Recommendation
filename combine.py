"""Symptom-conditioned blending, deduplication and unseen-combination inference."""

from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from records import dense as matrix
from scipy.linalg import solve, inv
from scipy.sparse import vstack


def unit(x):
    return x / x.sum(1, keepdims=True).clip(1e-12)


def priors(d, h):
    # Reconstruct the exact P20 novelty coefficient.
    tr = h.tr
    keys = [d.keys[i] for i in tr]
    rx = [d.y[i] for i in tr]
    size = np.array(list(map(len, rx)))
    rep = Counter(zip(keys, rx))
    freq = Counter(rx)
    w = np.array([1 / rep[k, y] for k, y in zip(keys, rx)])
    rare = np.array([freq[y] == 1 for y in rx], float)
    gp = np.unique(list(map(str, keys)), return_inverse=True)[1] * 4 + np.digitize(size, [4, 7, 11])
    mu = np.bincount(gp, weights=w * rare) / np.bincount(gp, weights=w).clip(1e-10)
    z = rare - mu[gp]
    Y = csr_matrix(
        (np.ones(size.sum()), np.concatenate(rx), np.r_[0, size.cumsum()]), shape=(len(tr), 805)
    )
    u = 2 * w / (size + 5.0)
    beta = ((u * z) @ Y) / (2 + (u * z * z) @ Y)
    return np.exp(0.075 * beta.clip(-1.5, 1.5))


def alter(h, early, beta):
    s = h.champ.copy()
    effect = 0.9 * (early - h.early)
    old = 0.90 * h.early + 0.10 * h.neural
    new = old + effect
    low = (h.l == 1) & (h.n < 24)
    mid = (h.l == 1) & (h.n >= 24) & (h.n < 90)
    high = (h.l == 1) & (h.n >= 90)
    multi = h.l >= 2
    novel = multi & (h.n == 0)
    dense = multi & (h.n >= 5)
    s[low] += 0.88 * 0.76 * effect[low]
    s[high] += effect[high]

    def tie(t):
        first = 0.76 * t + 0.24 * h.graph
        return unit(np.sqrt(t.clip(1e-10) * first.clip(1e-10)))

    s[mid] += 0.75 * 0.85 * 0.76 * effect[mid] + 0.25 * (tie(new)[mid] - tie(old)[mid])
    a = h.champ.copy()
    a[dense] = (a[dense] - 0.15 * h.kernel[dense]) / 0.85
    lab = unit(a / beta)
    # A1 contains an extra 30% reverse retrieval for unseen queries with at least 3 symptoms.
    alpha = np.where(novel, 0.7, 1.0) * np.where((h.l >= 3) & novel, 0.7, 1.0)
    x = lab + alpha[:, None] * effect
    assert x[multi].min() > -1e-6
    b = unit(x.clip(0) * beta)
    b[dense] = 0.85 * b[dense] + 0.15 * h.kernel[dense]
    s[multi] = b[multi]
    assert s.min() > -1e-6
    return unit(s.clip(0))


def champions(h):
    # Rebuild the E recipe at the unique-set level.
    t, g, k = h.neural, h.graph, h.kernel
    mix = unit((g.clip(1e-10) * t.clip(1e-10) * k.clip(1e-10)) ** (1 / 3))
    alpha = (0.30 * ((h.n > 0) & (h.l > 1)))[:, None]
    old = unit(h.champ + alpha * (mix - h.champ))

    def scale(x):
        return x / np.partition(x, -5, axis=1)[:, -5, None].clip(1e-7)

    yes = sum((scale(s) > scale(old)).astype(int) for s in [k, t, g])
    agree = np.where(h.shift > 0, yes == 3, yes == 0)
    extra = (h.shift.clip(-0.85, 0.85) - h.shift.clip(-0.45, 0.45)) * agree
    E = unit(old * np.exp(0.34 * h.shift.clip(-0.45, 0.45) + 0.34 * (alpha > 0) * extra))
    E[h.mask] = h.D[h.mask]
    assert np.isfinite(E).all()
    return E


def fit_priors(d, h, use):
    q = [d.keys[i] for i in np.array(h.q)[use]]
    keys = [d.keys[i] for i in h.tr]
    labels = [d.y[i] for i in h.tr]
    same = Counter(zip(keys, labels))
    rx = Counter(labels)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if len(key) == 1:
            groups[key].append(i)
    ss = sorted(groups)
    rng = np.random.default_rng(221218)
    # Purely a function of training symptom sets. No held-out records in the assignment.
    block = {
        ss[i]: f for f, ix in enumerate(np.array_split(rng.permutation(len(ss)), 5)) for i in ix
    }
    order = {k: j for j, k in enumerate(q)}
    rr = []
    cc = []
    values = []
    for k in q:
        for i in groups[k]:
            rr.append(order[k])
            cc.append(i)
            values.append(2 / (5 + len(labels[i])) / np.sqrt(same[k, labels[i]]))
    A = csr_matrix((values, (rr, cc)), shape=(len(q), len(keys)))
    Y = csr_matrix(matrix(labels, 805).astype(float))
    hist = (A @ Y).toarray()
    count = np.asarray(A.sum(axis=1))
    assert np.array_equal(np.array([len(groups[k]) for k in q]), h.n[use])
    prior = np.zeros_like(hist)
    joint = np.zeros_like(hist)
    for fold in range(5):
        j = np.array([block[k] == fold for k in q])
        if not j.any():
            continue
        exc = {v for k, v in zip(keys, labels) if block.get(k) == fold}
        kept = sorted(set(rx) - exc)
        assert not exc.intersection(kept)
        train = csr_matrix(matrix(kept, 805), dtype="f8")
        weight = np.array([2 / (5 + len(v)) for v in kept])
        weight /= weight.mean()
        mu = np.asarray(weight @ train)[None, :] / weight.sum()
        G = (train.T @ train.multiply(weight[:, None])).toarray() - weight.sum() * (mu.T @ mu)
        # Linear prediction of each herb from all the others, with a zero diagonal.
        H = inv(G + np.diag(36 + 0.1 * G.diagonal()))
        B = -H / H.diagonal()[None, :]
        np.fill_diagonal(B, 0)
        assert not np.diag(B).any()
        raw = hist[j] / count[j]
        cond = mu + (raw - mu) @ B
        prior[j] = unit(mu + 0.00001)
        joint[j] = unit(cond.clip(0) + 0.15 * mu + 0.00001)
    return hist, prior, joint


def candidates(d, h, e, use):
    a = e[use]
    n = h.n[use, None]
    hist, global_p, c = fit_priors(d, h, use)
    direct = unit(hist + 10 * global_p)

    # Lower information => higher reliance on the new prediction. Keep the dose fixed across experts.
    def combine(prior, ref=direct):
        return np.log((prior + a + ref) / (ref + a + ref)).clip(-0.6, 0.6) * np.sqrt(24 / (n + 24))

    def push(v, mask):
        return np.where(mask, unit(a * np.exp(0.35 * v)), a)

    delta = combine(c)
    return push(delta, n < 24)


def _norm(x):
    return x / x.sum(1, keepdims=True).clip(1e-12)


def predict(d, h, e):
    """Input P22 E with distinct query rows. All other cases are returned exactly as received."""
    mask = (h.n > 0) & (h.l > 1)
    counts = Counter((d.keys[i], d.y[i]) for i in h.tr)
    hist = defaultdict(list)
    for (k, y), n in counts.items():
        hist[k].append((y, n))
    out = e.copy()
    for j in np.flatnonzero(mask):
        pairs = hist[d.keys[h.q[j]]]
        if len(pairs) == h.n[j]:
            continue
        raw = np.zeros(805)
        one = np.zeros(805)
        for y, n in pairs:
            weight = 2 / (5 + len(y))
            raw[list(y)] += weight * np.sqrt(n)
            one[list(y)] += weight
        a = e[j : j + 1]
        z = np.log(_norm(one + 4 * a).clip(1e-9) / _norm(raw + 4 * a).clip(1e-9)).clip(-0.8, 0.8)
        out[j] = _norm(a * np.exp(0.18 * z))[0]
    return out


def coefficient(T, weight):
    w = weight / weight.mean()
    mu = (T.T @ w) / w.sum()
    G = (T.T @ T.multiply(w[:, None])).toarray() - w.sum() * np.outer(mu, mu)
    H = solve(G + np.diag(36 + 0.1 * G.diagonal()), np.eye(805), assume_a="pos")
    B = -H / H.diagonal()
    np.fill_diagonal(B, 0)
    return mu, B


def features(d, h):
    K = [d.keys[i] for i in h.tr]
    Y = [d.y[i] for i in h.tr]
    repeat = Counter(zip(K, Y))
    unique = sorted(set(Y))
    rx = {v: j for j, v in enumerate(unique)}
    Q = [d.keys[i] for i in np.array(h.q)[h.mask]]
    assert not set(Q).intersection(K)
    X = csr_matrix(matrix(K, 390))
    q = csr_matrix(matrix(Q, 390))
    Yfull = csr_matrix(matrix(unique, 805), dtype=float)
    index = np.array([rx[y] for y in Y])
    W = 2 / (5 + Yfull.sum(1).A1)
    mass = W[index] / np.sqrt(np.array([repeat[k, y] for k, y in zip(K, Y)]))
    hit = (q @ X.T).tocoo()
    jac = hit.data / (q.sum(1).A1[hit.row] + X.sum(1).A1[hit.col] - hit.data)
    bank = csr_matrix(
        (mass[hit.col] * jac.astype(float) ** 3, (hit.row, index[hit.col])),
        shape=(len(Q), len(unique)),
    )
    hist = (bank @ Yfull).toarray()
    count = bank.sum(1).A
    # Three disjoint whole-prescription holdouts. Each donor uses a conditional model excluding it.
    src = np.zeros_like(hist)
    rng = np.random.default_rng(231216)
    for item in np.array_split(rng.permutation(len(unique)), 3):
        keep = np.ones(len(unique), bool)
        keep[item] = False
        mu, B = coefficient(Yfull[keep], W[keep])
        a = bank[:, item]
        m = a.sum(1).A
        src += m * mu + ((a @ Yfull[item]).toarray() - m * mu) @ B
    mu, B = coefficient(Yfull, W)
    p = unit((mu + 0.00001)[None, :])
    joint = unit(np.maximum(src, 0) + (0.15 * count + 0.01) * mu + 0.00001)
    direct = unit(hist + 10 * p)

    def cond(scores):
        return unit((mu + (scores * mu.sum() - mu) @ B).clip(0) + 0.15 * mu + 0.00001)

    return count, joint, direct, p, cond


def variants(d, h, e):
    a = e[h.mask]
    count, c, r, p, cond = features(d, h)
    g = h.graph[h.mask]
    k = h.kernel[h.mask]
    n = h.neural[h.mask]
    mix = cond(unit((g.clip(1e-9) * k.clip(1e-9) * n.clip(1e-9)) ** (1 / 3)))

    def lograt(v, ref):
        return np.log((v + a + ref) / (a + ref * 2)).clip(-0.6, 0.6)

    def alt(v):
        out = e.copy()
        out[h.mask] = unit(a * np.exp(0.35 * v))
        return out

    weak = np.sqrt(24 / (24 + count * 6))
    contrast = lograt(c, r)
    return alt(contrast * (contrast * lograt(mix, a) > 0) * weak)


def independent(d, h):
    K = [d.keys[i] for i in h.tr]
    Y = [d.y[i] for i in h.tr]
    repeat = Counter(zip(K, Y))
    unique = sorted(set(Y))
    rx = {v: j for j, v in enumerate(unique)}
    Q = [d.keys[i] for i in np.array(h.q)[h.mask]]
    assert not set(Q).intersection(K)
    X = csr_matrix(matrix(K, 390))
    q = csr_matrix(matrix(Q, 390))
    Yfull = csr_matrix(matrix(unique, 805), dtype=float)
    index = np.array([rx[y] for y in Y])
    W = 2 / (5 + Yfull.sum(1).A1)
    mass = W[index] / np.sqrt(np.array([repeat[k, y] for k, y in zip(K, Y)]))
    hit = (q @ X.T).tocoo()
    L = X.sum(1).A1[hit.col]
    jac = hit.data / (q.sum(1).A1[hit.row] + L - hit.data)
    # For a prescription occurring in several contexts keep it only in its closest matching class.
    stage = np.where(hit.data >= 2, 2, np.where(L == 1, 0, 1))
    ix = hit.row.astype("i8") * len(unique) + index[hit.col]
    values, back = np.unique(ix, return_inverse=True)
    best = np.zeros(len(values), dtype=int)
    np.maximum.at(best, back, stage)
    weight = mass[hit.col] * jac.astype(float) ** 3

    def mat(mask):
        return csr_matrix(
            (weight[mask], (hit.row[mask], index[hit.col[mask]])), shape=(len(Q), len(unique))
        )

    masks = [(best[back] == j) & (stage == j) for j in range(3)]
    bank = vstack([mat(m) for m in masks])
    hist = (bank @ Yfull).toarray()
    count = bank.sum(1).A
    src = np.zeros_like(hist)
    rng = np.random.default_rng(231216)
    for item in np.array_split(rng.permutation(len(unique)), 3):
        keep = np.ones(len(unique), bool)
        keep[item] = False
        mu, B = coefficient(Yfull[keep], W[keep])
        part = bank[:, item]
        n = part.sum(1).A
        src += n * mu + ((part @ Yfull[item]).toarray() - n * mu) @ B
    mu = (W @ Yfull)[None, :] / W.sum()
    p = unit(mu + 0.00001)
    c = unit(np.maximum(src, 0) + (0.15 * count + 0.01) * mu + 0.00001)
    direct = unit(hist + 10 * p)
    return [np.stack(np.split(v, 3)) for v in [c, direct, count]]


def separate(d, h, e):
    a = e[h.mask]
    c, r, n = independent(d, h)
    v = np.log((c + a + r) / (a + 2 * r)).clip(-0.6, 0.6)
    v *= np.sqrt(24 / (24 + n * 6)) * (n / (n + 0.25))
    # A nonzero median requires support from at least two sources.
    m = np.median(v, axis=0)

    def alt(z):
        out = e.copy()
        out[h.mask] = unit(a * np.exp(0.35 * z))
        return out

    active = np.log(a.clip(1e-12) / h.D[h.mask].clip(1e-12))
    active -= np.median(active, axis=1, keepdims=True)
    fresh = abs(active) < 1e-6
    return alt(m * (m * active > 0) * ~fresh)


def calibrated(d, h, early):
    # Changing the neural branch keeps the graph, kernel and novelty terms fixed.
    from copy import copy

    x = copy(h)
    x.champ = alter(h, early, priors(d, h))
    x.D = unit(x.champ * np.exp(0.34 * x.shift.clip(-0.45, 0.45)))
    e = champions(x)
    use = (x.l == 1) & (x.n > 0)
    e[use] = candidates(d, x, e, use)
    return separate(d, x, variants(d, x, predict(d, x, e)))
