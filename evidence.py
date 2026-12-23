"""Training-only statistics for the 805-way expected-reward network."""

from collections import Counter
import numpy as np
import scipy.linalg as la
from scipy.sparse import csr_matrix
from records import matrix, groups, cov

DT = np.float32


def index_maps(d, tr, query):
    keys = [d.keys[t] for t in tr]
    ix, tab = groups(keys)
    raw = {k: i for i, k in enumerate(tab)}
    pos = np.array([raw.get(k, len(tab)) for k in query])
    return keys, ix, tab, pos


def blank(f):
    return np.vstack([f, np.zeros((1, f.shape[1]), dtype=f.dtype)])


def evidence(d, tr, query):
    keys, ix, tab, pos = index_maps(d, tr, query)
    X = matrix(tab, 390).astype(DT)
    Q = matrix(query, 390).astype(DT)
    xlen = X.sum(1).A1
    qlen = Q.sum(1).A1
    G = csr_matrix((np.ones(len(tr), DT), (ix, np.arange(len(tr)))), shape=(len(tab), len(tr)))
    Y = d.labels(tr).astype(DT)
    size = Y.sum(1).A1
    glob = np.asarray(Y.sum(0)).ravel()
    # Squared-error Bayes action is expected per-drug utility. A common factor 5 cannot affect ranking.
    YR = Y.multiply((10 / (5 + size))[:, None]).tocsr()
    prior = np.asarray(YR.sum(0)).ravel() / len(tr)
    base = prior + 0.00008
    root = np.sqrt(prior + 0.007)
    rx = [d.y[t] for t in tr]
    rid, types = groups(rx)
    mult = np.bincount(rid)[rid].astype(DT)
    freq = Counter(zip(ix, rid))
    dup = np.array([freq[a, b] for a, b in zip(ix, rid)], DT)
    # Build input statistics with and without repeated complete prescriptions.
    w = 1 / dup
    weights = G @ w
    counts = G.sum(1).A1
    clean = G @ YR.multiply(w[:, None])
    exact = blank(clean.toarray())[pos]
    num = np.r_[weights, DT(0)][pos]
    nraw = np.r_[counts, DT(0)][pos]
    regular = G @ YR
    trait = np.log((glob + 2) / len(tr))
    pop = (Y @ trait) / size
    # Neighbours based on symptom intersection. Work on distinct symptom sets.
    ov = (Q @ X.T).tocoo()
    a = ov.row
    b = ov.col
    jac = ov.data / (qlen[a] + xlen[b] - ov.data)

    def mat(val):
        return csr_matrix((val.astype(DT), (a, b)), shape=ov.shape)

    full = mat(jac**3)
    neigh = mat(jac**3 * (jac < 0.999))
    norm = mat(jac**1.3 * (jac < 0.999))
    pair = mat((ov.data >= 2) * (jac < 0.999) * jac)
    feats = []
    shape = (len(query), 805)

    def add(key, z, scale=1):
        feats.append(np.broadcast_to(np.asarray(z, dtype=DT), shape) / DT(scale))

    def ln(x):
        return np.log1p(x)

    def support(key, n):
        add(key, ln(n)[:, None], 4.0)

    def adjust(z, n, c):
        return (z + c * base) / (n[:, None] + c)

    def lograte(z):
        return np.log((z + 0.00035) / (base + 0.00035)).clip(-6, 6)

    def score(key, z, n, c):
        support(key + "_n", n)
        add(key, lograte(adjust(z, n, c)), 2.0)

    def assoc(key, M, c, weighted=clean, den=weights):
        num = (M @ weighted).toarray()
        count = M @ den
        score(key, num, count, c)
        return num, count

    add("background", np.log(base).clip(-9, 0) + 3, 3)
    add("symptoms", ln(qlen)[:, None])
    add("relative_size", (qlen == 1)[:, None])
    add("typical_size", ((Y.T @ size) / (glob + 1) - 6) / 4)
    support("total", nraw)
    score("exact", exact, num, 7)
    add("exact_hits", ln(exact), 2)
    add(
        "raw_contrast",
        lograte(adjust(blank(regular.toarray())[pos], nraw, 7)) - lograte(adjust(exact, num, 7)),
    )
    hit = blank((G @ Y.multiply(w[:, None])).toarray())[pos]
    add("exact_size", (exact - hit) / (hit + 1) * 3)
    neighbor, nN = assoc("neighbours", neigh, 9)
    wide, nW = assoc("broad", norm, 25)
    joint, nJ = assoc("shared_pairs", pair, 7)
    raw = (full @ clean).toarray()
    raw_n = full @ weights
    classical = adjust(raw, raw_n, 4)
    add("simple", lograte(classical), 2.0)
    add("partial_strength", ln(neighbor), 2.0)
    match = np.zeros(len(query), DT)
    np.maximum.at(match, a, jac * (jac < 0.999))
    add("nonexact_match", match[:, None])
    # Conditional independence, max-term and geometric pooling. Remove the exact group from the term statistics.
    cnt = X.T @ weights
    tokens = (X.T @ clean).toarray()
    term = Q.tocoo()
    row = term.row
    col = term.col
    local = np.maximum(0, tokens[col] - exact[row])
    nc = np.maximum(cnt[col] - num[row], 0)
    rate = adjust(local, nc, 16)
    ev = lograte(rate)
    order = np.argsort(row, kind="stable")
    start = np.r_[0, np.cumsum(qlen[:-1].astype(int))]

    def red(x, op=np.add):
        return op.reduceat(x[order], start, axis=0)

    average = red(ev) / qlen[:, None]
    add("term_mean", average, 1.5)
    add("term_max", red(ev, np.maximum), 1.5)
    add("term_min", red(ev, np.minimum), 1.5)
    add("uncentered_product", average * np.sqrt(qlen[:, None]), 2.0)
    support("min_other", red(nc, np.minimum))
    support("max_other", red(nc, np.maximum))
    add("exact_distinct_share", num[:, None] / (nraw[:, None] + 1))
    # Remove the same symptom set from the single vs multiple channels as well.
    for prefix, select, selectq in [
        ("alone", xlen == 1, qlen == 1),
        ("together", xlen > 1, qlen > 1),
    ]:
        nn = X.T @ (weights * select)
        val = (X.T @ clean.multiply(select[:, None])).toarray()
        r = adjust(
            np.maximum(0, val[col] - exact[row] * selectq[row, None]),
            np.maximum(0, nn[col] - num[row] * selectq[row]),
            14,
        )
        add(prefix, red(lograte(r)) / qlen[:, None], 1.5)

    # Joint kernel regression: interpolate or extrapolate from the official vocabulary, plus learn signed conditional effects.
    def normalized(X, l):
        return X.multiply(1 / np.sqrt(l[:, None])).tocsr()

    A = normalized(X, xlen)
    B = normalized(Q, qlen)
    gram = (A.T @ A.multiply(weights[:, None])).toarray()
    rhs = (A.T @ clean).toarray() - (A.T @ weights)[:, None] * prior
    K = cov(d.sv).astype(DT)
    K = K @ K.T

    def smooth(semantic, ridge):
        ident = np.eye(390, dtype=DT)
        penalty = la.inv(ident * (1 - semantic) + K * semantic) if semantic else ident
        beta = la.solve(gram + penalty * ridge, rhs, assume_a="pos")
        return B @ beta

    strong = smooth(0.45, 12)
    simple = smooth(0, 3)
    for prefix, val in [("semantic", strong), ("ridge", simple)]:
        add(prefix, np.arcsinh(val / (base + 0.004)), 1.5)
    # Label-context covariance from ingredient co-occurrences, with self-pairs removed.
    Z = Y.multiply(np.sqrt(w / (size + 2))[:, None])
    cov1 = (Z.T @ Z).toarray()
    r0 = np.asarray((w / (size + 2)) @ Y).ravel()
    cov1 -= np.outer(r0, r0) / np.sum(w / (size + 2))
    inv = 1 / np.sqrt(cov1.diagonal().clip(0) + 6)
    R = cov1 * inv[:, None] * inv
    np.fill_diagonal(R, 0)
    sm = strong / root
    add("assoc_kernel", np.arcsinh((sm @ R) * root / (base + 0.004)), 1.5)
    add("assoc_match", np.arcsinh((((classical - prior) / root) @ R) * root / (base + 0.004)), 1.5)
    add(
        "assoc_direct",
        np.arcsinh((((exact - num[:, None] * prior) / root) @ R) / np.sqrt(1 + num[:, None])),
    )
    # Changes in the training estimate under alternative sampling mechanisms. No validation-label input.
    for tag, wt in [
        ("blocks", 1 / mult),
        ("doubled", (dup > 1) * w),
        ("short", (size <= 3) * w),
        ("long", (size >= 9) * w),
        ("unusual", w * (pop < np.median(pop))),
        ("solo_record", w * (mult == 1)),
    ]:
        n = G @ wt
        table = G @ YR.multiply(wt[:, None])
        total = full @ n
        candidate = adjust((full @ table).toarray(), total, 4)
        delta = lograte(candidate) - lograte(classical)
        add("channel_" + tag, delta, 1.25)
        add("channel_mass_" + tag, (total / (raw_n + 2))[:, None])
        population = np.asarray(table.sum(0)).ravel() / max(2, n.sum())
        add("channel_marginal_" + tag, np.log((population + 0.001) / (prior + 0.001)))
    support("jac_n", raw_n)
    z = np.stack(feats, axis=-1)
    assert z.dtype == DT and np.isfinite(z).all()
    return z.clip(-6, 6), base
