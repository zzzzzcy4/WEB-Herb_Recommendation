"""The complete champion path, from the official records to the final top five."""

import csv, io, json
import numpy as np
from records import ranks, reward, matrix
from combine import unit, priors
from ranking import blend


def foundation(d, h, z):
    # A narrow retrieval pool for single symptoms and unobserved combinations.
    one = h.l == 1
    mid = one & (h.n >= 24) & (h.n < 90)
    small = one & (h.n < 24)
    novel = h.mask & (h.l >= 3)
    dense = (~one) & (h.n >= 5)
    h.early = z["p90"]
    h.graph = z["graph"]
    h.kernel = z["kernel"]
    h.neural = z["neural"].astype(float)
    h.shift = z["shift"]
    initial = 0.90 * h.early + 0.10 * h.neural
    first = initial.copy()
    thin = mid | small
    first[thin] = 0.76 * initial[thin] + 0.24 * h.graph[thin]
    first[h.mask] = 0.70 * initial[h.mask] + 0.30 * h.kernel[h.mask]
    base = first.copy()
    base[mid] = 0.85 * first[mid] + 0.15 * z["hub"][mid]
    base[novel] = 0.70 * first[novel] + 0.30 * z["reverse"][novel]

    # Count each distinct symptom-set / prescription pair once.
    pairs = sorted(set((d.keys[i], d.y[i]) for i in h.tr))
    symptoms = matrix([k for k, _ in pairs], 390)
    utility = reward(matrix([r for _, r in pairs], 805))
    donors = (symptoms.T @ utility.multiply((symptoms.sum(1).A1 > 1)[:, None])).toarray()
    prior = unit(utility.sum(0).A)
    secondary = unit(donors + 8 * prior)
    query = [d.keys[i][0] for i, ok in zip(h.q, small) if ok]
    pooled = unit(np.sqrt((secondary[query] + 1e-9) * (h.graph[small] + 1e-9)))
    base[small] = 0.88 * base[small] + 0.12 * pooled
    base[~one] *= priors(d, h)
    base = unit(base)
    joint = unit(np.sqrt(initial[mid].clip(1e-10) * first[mid].clip(1e-10)))
    base[mid] = 0.75 * base[mid] + 0.25 * joint
    base[dense] = 0.85 * base[dense] + 0.15 * h.kernel[dense]
    h.champ = unit(base)


def conservative(primary, replica, incumbent):
    """Compare the lower estimate for challengers against the higher for incumbents."""
    keep = np.zeros_like(incumbent, dtype=bool)
    np.put_along_axis(keep, ranks(incumbent), True, axis=1)
    return unit(np.where(keep, np.maximum(primary, replica), np.minimum(primary, replica)))


def specialize(d, h, scores, z):
    single = h.l == 1
    freq = d.x(h.tr).sum(0).A1
    support = np.array([freq[d.keys[t][0]] for t in h.q])
    old = scores[single]
    out = old.copy()
    a, b = z["global"]
    first = support[single] <= 5
    out[first] = conservative(a[single], b[single], old)[first]
    # Only the 6..29 stratum can be modified by the two name variants.
    second = (support[single] > 5) & (support[single] < 30)
    joint = [conservative(*z[key], old) for key in ["names", "no_tags"]]
    out[second] = conservative(*joint, old)[second]
    result = scores.copy()
    result[single] = out
    return result


def predict(d, h, z):
    foundation(d, h, z)
    scores = blend(d, h, z)
    predictions = specialize(d, h, scores, z)
    if not (
        np.isfinite(predictions).all()
        and predictions.min() >= 0
        and np.allclose(predictions.sum(1), 1)
    ):
        raise ValueError("Invalid predicted distribution")
    return predictions


def csv_bytes(d, h, predictions):
    if predictions.shape != (len(h.q), 805):
        raise ValueError("Incorrect prediction shape")
    top = ranks(predictions)
    if (
        (top < 0).any()
        or (top >= 805).any()
        or not np.all(np.diff(np.sort(top, axis=1), axis=1) > 0)
    ):
        raise ValueError("Each recommendation must contain five different legal item IDs")
    if len(h.ids) != 6753 or len(set(h.ids)) != 6753 or len(h.q) != 1663:
        raise ValueError("Expected the official 6753 test cases and 1663 symptom sets")
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["user_id", "item_ids"])
    for uid, j in zip(h.ids, h.ix, strict=True):
        if d.keys[uid] != d.keys[h.q[j]]:
            raise ValueError("Symptom set mapping changed")
        writer.writerow([uid, json.dumps(top[j].tolist(), separators=(",", ":"))])
    return buf.getvalue().encode("utf-8-sig")
