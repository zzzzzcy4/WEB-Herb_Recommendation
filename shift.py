"""Learn a formula-disjoint vs random change in expected rank using training records only."""

from collections import Counter, defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from records import dense as matrix
from scipy.optimize import minimize
from scipy.special import logsumexp


def norm(x):
    return x / x.sum(1, keepdims=True).clip(1e-12)


def onehot(ix, width):
    return csr_matrix((np.ones(len(ix)), (np.arange(len(ix)), ix)), shape=(len(ix), width))


def design(d, tr, q, subset=None):
    # Aggregate exact and partial matches once per distinct symptom set.
    features = [d.keys[i] for i in tr]
    prescriptions = [d.y[i] for i in tr]
    distinct = sorted(set(features))
    ix = {k: j for j, k in enumerate(distinct)}
    idx = np.array([ix[k] for k in features])
    binning = onehot(idx, len(ix)).T.tocsr()
    n = np.bincount(idx)
    H = matrix(distinct, 390)
    Q = matrix(q, 390)
    Y = csr_matrix(matrix(prescriptions, 805), dtype=np.float64)
    size = np.array(list(map(len, prescriptions)))
    weight = 2 / (5 + size)
    dupe = Counter(zip(features, prescriptions))
    f = Counter(prescriptions)
    rep = np.array([dupe[k, y] for k, y in zip(features, prescriptions)])
    cnt = np.array([f[y] for y in prescriptions])
    P = Y.multiply(weight[:, None]).tocsr()
    global_mass = np.asarray(P.sum(axis=0))
    p = global_mass / global_mass.sum()
    p = p + 0.000003

    def agg(w):
        return (binning @ P.multiply(w[:, None])).tocsr()

    raw = agg(np.ones(len(tr)))
    light = agg(rep ** (-0.5))
    exact = np.array([ix.get(k, len(ix)) for k in q])

    def lookup(v):
        return np.vstack([v.toarray(), np.zeros((1, 805))])[exact]

    E = lookup(raw)
    L = lookup(light)
    count = np.r_[n, 0][exact]
    hit = csr_matrix(Q) @ csr_matrix(H.T)
    row, col = hit.nonzero()
    left = Q.sum(1)
    right = H.sum(1)
    jacc = hit.data / (left[row] + right[col] - hit.data)

    def retrieve(power):
        rel = (jacc**power) * (jacc < 0.999999)
        return (csr_matrix((rel, (row, col)), shape=hit.shape) @ light).toarray()

    near = retrieve(3)
    far = retrieve(1)
    donor = norm(near + 5 * p)
    ref = norm(L + 10 * donor + 1.5 * p)
    if subset is None:
        subset = np.argpartition(-ref, 31, axis=1)[:, :32]

    def sel(x):
        return np.take_along_axis(x, subset, axis=1)

    def log(x):
        return np.log(np.maximum(x, 1e-8))

    def ratio(x, y):
        return np.clip(log(x) - log(y), -2.5, 2.5)

    old = sel(ref)
    prior = p[0, subset]
    donor = sel(donor)

    def smoothed(data, base, clamp):
        return (sel(data) + clamp * base) / (data.sum(1, keepdims=True) + clamp)

    matched = smoothed(E, donor, 6)
    duplicate = smoothed(lookup(agg(1.0 / rep)), donor, 6)
    global_unique = smoothed(lookup(agg(1.0 / cnt)), donor, 6)
    novel = smoothed(lookup(agg((cnt == 1) * 1.0)), donor, 6)
    short = smoothed(lookup(agg((size <= 3) * 1.0)), donor, 6)
    long = smoothed(lookup(agg((size >= 9) * 1.0)), donor, 6)
    weak = smoothed(far, prior, 10)
    c = sel(E)

    def contrast(z):
        avg = (weight @ z) / weight.sum()
        return (((weight * z) @ Y).reshape(-1)[subset] + 4 * avg) / (
            global_mass[0, subset] + 4
        ) - avg

    shared = contrast((cnt > 1).astype(float))
    succinct = contrast((size <= 3).astype(float))
    pop = log(prior / 0.01)
    spread = contrast(1.0 / rep)
    pair = ratio(matched, duplicate)
    across = ratio(duplicate, global_unique)
    delta = ratio(global_unique, novel)
    sample = ratio(matched, donor)
    denom = np.log1p(count[:, None]) / 6
    vector = [
        log(old / 0.01),
        pop,
        ratio(donor, weak),
        ratio(weak, prior),
        sample,
        pair,
        across,
        delta,
        ratio(long, matched),
        ratio(short, matched),
        np.log1p(c * 6),
        np.exp(-c * 6),
        shared,
        succinct,
        spread,
        denom * sample,
        denom * pop,
        denom * shared,
        denom * pair,
        (left[:, None] > 1) * sample,
        (left[:, None] > 1) * pop,
        (left[:, None] > 1) * shared,
    ]
    fe = np.stack(vector, axis=2)
    fe -= fe.mean(axis=1, keepdims=True)
    return subset, fe, log(old)


def groups(d, ids):
    bag = defaultdict(list)
    for i in ids:
        bag[d.keys[i]].append(i)
    return list(bag), bag


def inner(d, tr, mode, seed=211208):
    rng = np.random.default_rng(seed)
    if mode == "random":
        parts = np.array_split(rng.permutation(tr), 4)
    else:
        presc = defaultdict(list)
        for i in tr:
            presc[d.y[i]].append(i)
        keys = sorted(presc)
        parts = [
            [j for k in idx for j in presc[keys[k]]]
            for idx in np.array_split(rng.permutation(len(keys)), 4)
        ]
    for val in parts:
        train = sorted(set(tr) - set(val))
        assert set(train).isdisjoint(val)
        if mode == "blocked":
            assert not {d.y[i] for i in val} & {d.y[i] for i in train}
        yield train, sorted(val)


def train(d, tr, mode):
    xx = []
    yy = []
    offset = []
    for a, b in inner(d, tr, mode):
        q, bag = groups(d, b)
        subset, features, baseline = design(d, a, q)
        target = np.zeros_like(baseline)
        for j, k in enumerate(q):
            mass = np.zeros(805)
            for i in bag[k]:
                rx = d.y[i]
                mass[list(rx)] += 2 / (5 + len(rx))
            target[j] = mass[subset[j]]
        xx.append(features)
        yy.append(target)
        offset.append(baseline)
    X = np.concatenate(xx)
    z = np.concatenate(yy)
    u = np.concatenate(offset)
    total = z.sum(1, keepdims=True)
    width = X.shape[2]
    xx = X.reshape(-1, width)

    def loss(theta):
        raw = (xx @ theta).reshape(z.shape) + u
        prob = raw - logsumexp(raw, axis=1, keepdims=True)
        err = total * np.exp(prob) - z
        grad = err.ravel() @ xx
        return -np.sum(z * prob) + 8 * theta @ theta, grad + 16 * theta

    result = minimize(
        loss, np.zeros(width), jac=True, method="L-BFGS-B", options=dict(maxiter=200, ftol=1e-11)
    )
    assert result.success, result.message
    return result.x


def estimate(d, tr, q):
    theta = np.stack([train(d, tr, m) for m in ["random", "blocked"]])
    # All 805 herbs get the same features at inference. Process in batches.
    outs = []
    for pos in range(0, len(q), 190):
        qq = q[pos : pos + 190]
        _, feat, offset = design(d, tr, qq, np.tile(np.arange(805), (len(qq), 1)))
        uv = feat @ theta.T
        avg = (np.exp(offset) * (uv[:, :, 1] - uv[:, :, 0])).sum(1, keepdims=True)
        shift = uv[:, :, 1] - uv[:, :, 0] - avg
        outs.append(shift)
    return np.vstack(outs)
