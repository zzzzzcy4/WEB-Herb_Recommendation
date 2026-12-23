"""Rank adjustment at the Top-5 boundary. Each accepted set change is protected at later gates."""

from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from records import ranks as rank
from scipy.special import expit
from records import matrix as sparse
from combine import calibrated, unit


def log(x):
    return np.log(x.clip(1.0e-10))


def agree(a, b):
    return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)


def centerfun(s):
    j = np.argsort(-s, axis=1, kind="stable")[:, 2:9]
    return lambda x: x - np.take_along_axis(x, j, axis=1).mean(1, keepdims=True)


def change(s, delta, mask):
    p = s.copy()
    p[mask] = unit(s[mask] * np.exp(delta[mask]))
    return p


def coefficients(h):
    seen = (h.l > 1) & (h.n > 0)
    multi = (
        np.where(h.n >= 5, 0.85, 1.0)
        * np.where(h.mask, 0.7, 1.0)
        * np.where(h.mask & (h.l >= 3), 0.7, 1.0)
        * np.where(seen, 0.7, 1.0)
    )
    single = np.where(h.n < 24, 0.88 * 0.76, np.where(h.n < 90, 0.76 * 0.85, 1.0))
    return (0.90 * np.where(seen | (h.ret > 0), 0.50, 0.40) * np.where(h.l == 1, single, multi))[
        :, None
    ]


def changed(x, y):
    return 5 - (x[:, :, None] == y[:, None, :]).sum((1, 2))


def promote(h, s, top, base, z, rate=0.25):
    advantage = base + np.minimum(rate * z, 0.18)
    j = advantage.reshape(len(s), -1).argmax(1)
    i = np.where((advantage.max((1, 2)) > 0) & ~h.locked)[0]
    a = top[i, j[i] // 5]
    b = top[i, 2 + j[i] % 5]
    out = s.copy()
    out[i, a] = s[i, b] - 1.0e-10
    out[i, b] = s[i, a] + 1.0e-10
    assert np.all(changed(rank(out), rank(s)) <= 1)
    return out


def evidence(d, h, s, dc):
    c = Counter((d.keys[i], d.y[i]) for i in h.tr)
    lists = sorted({x for x, y in c})
    r = sorted({y for x, y in c})
    xy = {x: i for i, x in enumerate(lists)}
    ry = {x: i for i, x in enumerate(r)}
    i, j, n = np.array([(xy[x], ry[y], v) for (x, y), v in c.items()]).T
    W = csr_matrix((n.astype(float), (i, j)), shape=(len(lists), len(r)))
    f = W.sum(0).A1
    R = sparse(r, 805)
    Y = R.multiply(2 / (5 + R.sum(1).A)).tocsr()
    ctx = sparse(lists, 390)
    X = sparse([d.keys[v] for v in h.q], 390)
    ov = (X @ ctx.T).tocoo()
    a, b = ov.row, ov.col
    l = ctx.sum(1).A1
    sim = ov.data / (h.l[a] + l[b] - ov.data)

    def kernel(data):
        K = csr_matrix((data.astype(float), (a, b)), shape=ov.shape)
        K.eliminate_zeros()
        return K

    E = kernel(sim == 1)
    external = kernel((sim < 1) * sim**3)
    # One partial observation per whole formula, discounting repeated appearances across contexts.
    A = E @ W
    off = external @ W.power(0.5)
    off -= off.multiply(A.sign())
    off.eliminate_zeros()
    unq = off.multiply(1 / np.sqrt(f)).tocsr()
    # Estimate the propensity of labels to be explained by repeated contexts, with leave-context-out offsets.
    prior = unit((np.sqrt(f) @ Y)[None, :] + 0.001)
    near = unit((off @ Y).toarray() + 7 * prior)
    diff = unit((unq @ Y).toarray() + 7 * prior)
    rough = unit((A.power(0.5) @ Y).toarray() + 6 * near)
    stable = unit((A.sign().multiply(1 / np.sqrt(f)) @ Y).toarray() + 6 * diff)

    center = centerfun(s)
    inv = center(log(stable) - log(rough))
    cond = center(log(stable) - log(s))
    return agree(cond, inv), agree(agree(center(dc - log(s)), inv), cond)


def restore_scale(raw, early):
    j = rank(raw)[:, :3]
    scale = np.median(np.take_along_axis(raw, j, 1) / np.take_along_axis(early, j, 1), axis=1)
    return early * scale[:, None]


def blend(d, h, z):
    one = h.l == 1
    seen = (~one) & (h.n > 0)
    small = one & (h.n < 90)
    high = one & ~small
    # Keep the original 90% retrieval unless the multi-symptom combination was observed.
    raw = np.where(seen[:, None], z["full_raw"], z["p90_raw"])
    early = np.where(seen[:, None], z["full"], h.early)
    beta = np.where((h.ret > 0) | seen, 0.50, 0.40)
    logits = np.mean([z["fixed_" + str(t)] for t in [2026, 1471, 7307]], axis=0)
    mlp = unit(1 / (1 + np.exp(-logits)))
    multi = unit((restore_scale(raw, early) + beta[:, None] * (mlp - z["mlp"])).clip(0))
    scores = calibrated(d, h, np.where(one[:, None], h.early, multi))
    h.locked = np.zeros(len(one), dtype=bool)

    def commit(tag, a):
        nonlocal scores
        moves = changed(rank(a), rank(scores)) > 0
        if (moves & h.locked).any():
            raise ValueError("Tried to overwrite a protected group")
        h.locked |= moves
        scores = a
        if not np.isfinite(scores).all():
            raise ValueError(f"Nonfinite score at {tag}")

    commit("24C", scores)
    rows = []
    grouped = []
    for model, seeds in [
        ("dcnv2", [141230, 141231]),
        ("statistics", [251218, 251219]),
        ("deepfm", [141230]),
    ]:
        for seed in seeds:
            rows.append(z[f"{model}_row_{seed}"])
            grouped.append(z[f"{model}_rx_{seed}"])
    dc = np.mean(grouped[:2], axis=0)
    u1, u2 = z["utility_241217"], z["utility_2026"]
    gain = z["gain_2026"]
    # Paired, per-prescription vs per-record cross-fitting and utility agreement.
    c = centerfun(scores)
    both = [agree(c(b - a - h.shift), c(b - log(scores))) for a, b in zip(rows[:2], grouped[:2])]
    t = change(scores, 0.24 * agree(*both).clip(-0.55, 0.55), one)
    gainlog = lambda a: np.log(a.clip(1.0e-9))
    delta = agree(
        agree(c(gainlog(gain) - gainlog(scores)), c(gainlog(mlp) - gainlog(scores))),
        c(grouped[0] - gainlog(scores)),
    )
    commit("24D", change(t, 0.25 * delta.clip(-0.5, 0.5), seen))
    repeat, extra = evidence(d, h, scores, dc)
    rx = centerfun(scores)(
        (unit(expit(z["rx_241217"])) - unit(expit(z["path_241217"]))) / scores.clip(1.0e-5)
    ).clip(-0.6, 0.6)
    signal = np.where(small[:, None], extra, np.where(high[:, None], repeat, rx))
    commit("25A", change(scores, 0.24 * signal.clip(-0.55, 0.55), ~h.locked & (one | seen)))
    c = centerfun(scores)
    base = log(scores)
    utility = agree(agree(c(log(expit(u1)) - base), c(log(gain) - base)), c(dc - base))
    contrast = agree(c(grouped[2] - rows[2]) - c(h.shift), c(grouped[2] - base))
    union = np.where(abs(utility) > 0, utility, agree(c(dc - base), contrast))
    commit("25B", change(scores, 0.25 * union.clip(-0.50, 0.50), seen & ~h.locked))

    # Directly compare ranks 4 and 5 with ranks 6..10, requiring independent support.
    top = np.argsort(-scores, axis=1, kind="stable")[:, 3:10]

    def gap(x):
        v = np.take_along_axis(x, top, 1)
        return v[:, None, 2:] - v[:, :2, None]

    old = np.stack([gap(x) for x in rows])
    new = np.stack([gap(x) for x in grouped])
    full = np.minimum.reduce(
        [np.sort(new, axis=0)[1], gap(log(gain)), gap(log(expit(u1))), gap(log(expit(u2)))]
    )
    fresh = np.where(
        (old > 0).sum(0) <= 1, np.minimum(np.median(new, 0), np.median(new - old, 0)), 0.0
    )
    y = promote(h, scores, top, gap(log(scores)), np.where(seen[:, None, None], fresh, full))
    commit("25D", np.where(high[:, None], scores, y))
    c = centerfun(scores)
    base = log(scores)
    votes = np.sort(np.stack([c(x - base) for x in grouped]), axis=0)
    cap = agree(c(h.shift) - c(h.shift.clip(-0.45, 0.45)), agree(votes[1], votes[-2]))
    gap0 = restore_scale(z["p90_raw"].astype(float), z["p90"].astype(float)) - z["p90_raw"]
    prior = z["p90_raw"].astype(float)
    lift = log(prior + np.where(gap0 > 1e-7, gap0, 0)) - log(prior)
    gate = (
        (c(dc - base) > 0)
        & (c((grouped[2] + grouped[3]) * 0.5 - base) > 0)
        & (c(grouped[3] - base) > 0)
    )
    corrections = [
        agree(c(z[f"context_rx_{seed}"] - v), c(log(gain) - base))
        for seed, v in zip((251218, 251219), grouped[2:4])
    ]
    delta = np.zeros_like(scores)
    delta[small] = 0.29 * cap[small].clip(-0.55, 0.55)
    delta[high] = (lift * gate)[high]
    delta[seen] = 0.25 * np.mean(corrections, axis=0)[seen].clip(-0.5, 0.5)
    commit("25E", change(scores, delta, ~h.locked & (delta != 0).any(1)))

    previous = scores
    extra = centerfun(scores)(
        coefficients(h)
        * (unit(expit(0.5 * (z["group_241217"] + z["single_241217"]))) - mlp)
        / scores.clip(1.0e-6)
    )
    commit("26A", change(scores, 0.60 * extra.clip(-0.35, 0.35), small & ~h.locked))
    post = centerfun(scores)(log(z["full_raw"]) - log(z["p90_raw"]))
    commit(
        "26C",
        np.where(
            (small & ~h.locked)[:, None],
            unit(previous * np.exp(0.6 * post.clip(-0.35, 0.35))),
            scores,
        ),
    )
    return scores
