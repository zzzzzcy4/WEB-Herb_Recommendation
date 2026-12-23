"""Retrieval, semantic ridge regression and a neural/statistical boundary vote."""

import numpy as np
import torch
from torch.nn.functional import normalize
from collections import defaultdict
import lightgbm as lgb
from voters import retrieval_split
from records import dense

TREE_ITEMS = 96
PAIR_COUNT = 128
SPECTRAL_DIM = 96
THREADS = 4


def encode_symptoms(features, ids, num_symptoms, device):
    return torch.as_tensor(dense([features[t] for t in ids], num_symptoms), device=device)


def make_labels(ids, labels, n, device):
    return torch.as_tensor(dense([labels[t] for t in ids], n), device=device)


class CaseRetriever:
    def __init__(self, features, labels, train_ids, num_symptoms=390, num_herbs=805, power=8):
        self.features = features
        self.labels = {u: labels[u] for u in sorted(train_ids)}
        self.train_ids = sorted(train_ids)
        self.power = power
        groups = defaultdict(list)
        for uid in self.train_ids:
            groups[tuple(sorted(features[uid]))].append(uid)
        self.keys = sorted(groups)
        self.members = [groups[key] for key in self.keys]
        self.x = np.zeros((len(groups), num_symptoms), dtype=np.float32)
        self.counts = np.zeros((len(groups), num_herbs), dtype=np.float32)
        self.sizes = np.array([len(key) for key in self.keys], dtype=np.float32)
        for row, key in enumerate(self.keys):
            self.x[row, list(key)] = 1
            for uid in self.members[row]:
                weight = 2 / (5 + len(self.labels[uid]))
                self.counts[row, sorted(self.labels[uid])] += weight
        self.popularity = self.counts.sum(axis=0)


def normalize_rows(scores):
    return scores / scores.sum(axis=1, keepdims=True)


def retrieval_scores(retriever, features, ids):
    # 与 CaseRetriever 使用相同的 Jaccard 权重，保留全部药品的分数用于融合。
    symptom_sets = [tuple(sorted(features[uid])) for uid in ids]
    unique_sets = dict(enumerate(sorted(set(symptom_sets))))
    rows = {symptoms: row for row, symptoms in unique_sets.items()}
    queries = encode_symptoms(unique_sets, unique_sets.keys(), retriever.x.shape[1], "cuda")
    library = torch.as_tensor(retriever.x, device="cuda")
    library_sizes = torch.as_tensor(retriever.sizes, device="cuda")
    intersections = queries @ library.T
    unions = queries.sum(dim=1, keepdim=True) + library_sizes - intersections
    exponent = retriever.power
    scores = (intersections / unions).clamp(max=1).pow(exponent) @ torch.as_tensor(
        retriever.counts, device="cuda"
    )
    has_match = intersections.bool().any(dim=1, keepdim=True)
    popularity = torch.as_tensor(retriever.popularity, device="cuda")
    scores = torch.where(has_match, scores, popularity)
    normalized = normalize_rows(scores.cpu().numpy().astype(np.float64))
    return normalized[[rows[symptoms] for symptoms in symptom_sets]]


def query_groups(features, ids, num_symptoms):
    keys = [tuple(sorted(features[uid])) for uid in ids]
    groups = sorted(set(keys))
    row_by_group = {key: row for row, key in enumerate(groups)}
    rows = torch.tensor([row_by_group[key] for key in keys], device="cuda")
    binary = encode_symptoms(dict(enumerate(groups)), range(len(groups)), num_symptoms, "cuda")
    return groups, binary, rows


def normalize_positive(scores, fallback):
    scores = scores.clamp_min(0)
    scores = torch.where(scores.sum(dim=1, keepdim=True) > 0, scores, fallback)
    return scores / scores.sum(dim=1, keepdim=True)


def kernel_matrix(left, right, vectors, kind):
    intersection = left @ right.T
    left_size = left.sum(dim=1, keepdim=True)
    right_size = right.sum(dim=1)
    jaccard = (intersection / (left_size + right_size - intersection)).square()
    left_semantics = normalize(left @ vectors)
    right_semantics = normalize(right @ vectors)
    cosine = (left_semantics @ right_semantics.T).clamp(-1, 1)
    semantic_kernel = (-2 * (1 - cosine)).exp()
    return 0.65 * jaccard + 0.35 * semantic_kernel


def ridge_scores(retriever, queries, rows, vectors, settings):
    """按病例出现次数加权拟合每味药对 F1@5 的期望贡献。"""
    history = torch.as_tensor(retriever.x, device="cuda")
    counts = torch.as_tensor(retriever.counts, device="cuda")
    group_sizes = torch.tensor([len(group) for group in retriever.members], device="cuda")
    prior = counts.sum(dim=0) / group_sizes.sum()
    residuals = counts / group_sizes[:, None] - prior

    for kind in sorted({kind for kind, _ in settings}):
        train_kernel = kernel_matrix(history, history, vectors, kind)
        query_kernel = kernel_matrix(queries, history, vectors, kind)
        for name, penalty in settings:
            if name != kind:
                continue
            system = train_kernel.clone()
            # 相同症状组合折叠后，该组合出现得越多，其经验平均值越可靠。
            system.diagonal().add_(penalty / group_sizes)
            factor = torch.linalg.cholesky(system)
            coefficients = torch.cholesky_solve(residuals, factor)
            predicted = prior + query_kernel @ coefficients
            yield (kind, penalty), normalize_positive(predicted, prior)[rows]


def symptom_design(binary, vectors, pairs):
    size = binary.sum(dim=1, keepdim=True)
    semantics = binary @ vectors[:, :24] / size
    interactions = binary[:, pairs[0]] * binary[:, pairs[1]]
    return torch.cat((torch.ones_like(size), binary, size.log1p(), semantics, interactions), dim=1)


def design_matrices(retriever, queries, vectors):
    train = torch.as_tensor(retriever.x, device="cuda")
    counts = torch.tensor(
        [len(group) for group in retriever.members], dtype=train.dtype, device="cuda"
    )
    cooccurrence = torch.triu(train.T @ (train * counts[:, None]), diagonal=1)
    order = torch.argsort(cooccurrence.flatten(), descending=True, stable=True)[:PAIR_COUNT]
    order = order[cooccurrence.flatten()[order] >= 8]
    pairs = (order // train.shape[1], order % train.shape[1])
    return symptom_design(train, vectors, pairs), symptom_design(queries, vectors, pairs), counts


def pair_ridge(design, queries, counts, label_gain, num_symptoms, fallback):
    weighted = design.double() * counts.double().sqrt()[:, None]
    system = weighted.T @ weighted
    penalty = torch.full_like(system.diagonal(), 12)
    penalty[0] = 0.2
    penalty[1 : num_symptoms + 1] = 6
    system.diagonal().add_(penalty)
    targets = label_gain.double() / counts.double().sqrt()[:, None]
    coefficients = torch.cholesky_solve(weighted.T @ targets, torch.linalg.cholesky(system))
    return normalize_positive(queries.double() @ coefficients, fallback)


def tree_probabilities(design, queries, counts, label_gain):
    herbs = np.argsort(-label_gain.sum(axis=0), kind="stable")[:TREE_ITEMS]
    weights = counts.cpu().numpy()
    x = design.cpu().numpy()
    q = queries.cpu().numpy()
    targets = label_gain[:, herbs] / weights[:, None]
    data = lgb.Dataset(
        x, label=targets[:, 0], weight=weights, params={"max_bin": 31, "feature_pre_filter": False}
    ).construct()
    params = {
        "objective": "regression",
        "metric": "None",
        "max_depth": 3,
        "num_leaves": 7,
        "learning_rate": 0.08,
        "min_data_in_leaf": 9,
        "lambda_l2": 2.0,
        "max_bin": 31,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "deterministic": True,
        "seed": 2026,
        "verbosity": -1,
        "num_threads": THREADS,
    }
    values = np.empty((len(q), len(herbs)), dtype=np.float32)
    for index in range(len(herbs)):
        data.set_label(targets[:, index])
        model = lgb.train(params, data, num_boost_round=44)
        values[:, index] = model.predict(q, num_threads=THREADS)
    return herbs, values


def statistical_members(
    features, labels, train, query_features, ids, vectors, num_herbs, incumbent
):
    retriever = CaseRetriever(features, labels, train, len(vectors), num_herbs)
    _, queries, rows = query_groups(query_features, ids, len(vectors))
    train_design, query_design, counts = design_matrices(retriever, queries, vectors)
    label_gain = torch.as_tensor(retriever.counts, device="cuda")
    prior = label_gain.sum(dim=0)
    pair = pair_ridge(train_design, query_design, counts, label_gain, len(vectors), prior)[rows]

    herbs, values = tree_probabilities(train_design, query_design, counts, retriever.counts)
    values = torch.as_tensor(values, device="cuda", dtype=torch.float64)[rows]
    indices = torch.as_tensor(herbs, device="cuda")
    incumbent_share = incumbent[:, indices]
    tree = incumbent.clone()
    tree[:, indices] = normalize_positive(values, incumbent_share) * incumbent_share.sum(
        dim=1, keepdim=True
    )

    # 药品联合分布的主方向用于平滑当前模型的概率偏差。
    y = make_labels(train, labels, num_herbs, "cpu").to("cuda")
    y /= y.sum(dim=1, keepdim=True)
    average = y.mean(dim=0)
    residual = y - average
    covariance = residual.T @ residual / len(y)
    _, basis = torch.linalg.eigh(covariance.double())
    basis = basis[:, -SPECTRAL_DIM:]
    recovered = average + ((incumbent - average) @ basis) @ basis.T
    spectral = normalize_positive(recovered, incumbent)
    return {"pair_ridge": pair, "per_herb_tree": tree, "spectral": spectral}


def score_bank(d, h, tr, nets, vectors):
    base, seeded, length, gain = nets
    hist = CaseRetriever(d.keys, d.y, tr, power=8)
    unique = sorted({(d.keys[t], d.y[t]): t for t in tr}.values())
    distinct = CaseRetriever(d.keys, d.y, unique, power=8)

    def retrieve(bank):
        return torch.as_tensor(retrieval_scores(bank, d.keys, h.q), device="cuda")

    _, queries, rows = query_groups(d.keys, h.q, 390)
    _, ridge = next(ridge_scores(hist, queries, rows, vectors, [("semantic", 2)]))
    seen = set(hist.keys)
    known = torch.tensor([d.keys[t] in seen for t in h.q], device="cuda")[:, None]
    raw = torch.where(
        known,
        0.5 * retrieve(distinct) + 0.5 * base,
        0.4 * ridge.double() + 0.4 * base + 0.2 * retrieve(hist),
    )
    weight = torch.where(known, base.new_tensor(0.5), base.new_tensor(0.4))
    neural = torch.stack([raw + weight * (v - base) for v in [seeded, length, gain]])
    statistical = torch.stack(
        list(statistical_members(d.keys, d.y, tr, d.keys, h.q, vectors, 805, raw).values())
    )
    # At most one new item, supported by two independent votes from each family.
    leading = torch.argsort(raw, dim=1, descending=True, stable=True)[:, :5]
    boundary = raw.gather(1, leading[:, -1:])
    allowed = raw >= 0.80 * boundary
    allowed.scatter_(1, leading, False)
    for group in [neural, statistical]:
        cutoff = group.gather(2, leading[:, -1:].expand(len(group), -1, -1))
        allowed &= (group > cutoff).sum(0) >= 2
    priority = 0.5 * neural.mean(0) + 0.5 * statistical.mean(0)
    select = priority.masked_fill(~allowed, -1).argmax(1, keepdim=True)
    promoted = torch.where(
        allowed.any(1, keepdim=True),
        torch.nextafter(boundary, torch.full_like(boundary, torch.inf)),
        raw.gather(1, select),
    )
    result = raw.clone().scatter_(1, select, promoted).cpu().numpy()
    return raw.cpu().numpy(), result / result.sum(1, keepdims=True)


def retrieve(d, h, nets):
    dev, _ = retrieval_split(d, h)
    unit = normalize(torch.as_tensor(d.sv, dtype=torch.float32, device="cuda"))
    centered = unit - unit.mean(0)
    _, _, basis = torch.linalg.svd(centered, full_matrices=False)
    vectors = normalize(centered @ basis[:64].T)
    out = dict(mlp=nets[0].cpu().numpy())
    for name, tr in [("full", d.train), ("p90", dev)]:
        out[name + "_raw"], out[name] = score_bank(d, h, tr, nets, vectors)
    return out
