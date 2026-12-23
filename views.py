"""Contrastive symptom graph and language kernel models."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from records import dense

DEVICE = "cuda"
NUM_MODES = 14


def normalize(scores):
    scores = scores.clamp_min(0)
    return scores / scores.sum(dim=1, keepdim=True).clamp_min(1e-12)


class Network(nn.Module):
    def __init__(self, symptoms, herbs):
        super().__init__()
        self.register_buffer("prior", torch.zeros(len(herbs), device=DEVICE))
        self.encoder = nn.Linear(len(symptoms), 96)
        self.residual = nn.Sequential(
            nn.LayerNorm(96), nn.Linear(96, 96), nn.GELU(), nn.Dropout(0.18)
        )
        self.bias = nn.Parameter(torch.zeros(len(herbs)))
        self.output = nn.Linear(96, len(herbs))

    def forward(self, x):
        h = F.gelu(self.encoder(x))
        h = h + self.residual(h)
        return self.output(h) + self.prior + self.bias, F.normalize(h, dim=1)


def neighborhood(similarity, neighbors):
    similarities = similarity.clone()
    similarities.fill_diagonal_(-1e4)
    values, indices = similarities.topk(neighbors, dim=1)
    weights = (values / 0.10).softmax(dim=1)
    return torch.zeros_like(similarity).scatter(1, indices, weights)


def graphs(x, y, symptom_vectors):
    support = x.sum(dim=0)
    utility = 2 * y / (5 + y.sum(dim=1, keepdim=True))
    prior = utility.mean(dim=0)
    difference = (x.T @ (utility - prior)) / (support[:, None] + 24)
    standardized = F.normalize(difference / prior.clamp_min(0.006).sqrt(), dim=1)
    reliability = (support / (support + 26)).sqrt()
    comparison = reliability[:, None] * reliability[None, :]
    semantic = symptom_vectors @ symptom_vectors.T
    collaborative = (standardized @ standardized.T) * comparison
    fused = (1 - 0.45 * comparison) * semantic + 0.45 * collaborative
    return neighborhood(semantic, 5), neighborhood(fused, 5), 0.30 + 0.65 * 30 / (30 + support)


class CrossViewNetwork(Network):
    def __init__(self, sx, hx, semantic, fused, gates, separate):
        super().__init__(sx, hx)
        self.register_buffer("semantic_graph", semantic)
        self.register_buffer("fused_graph", fused)
        self.register_buffer("borrow_strength", gates)
        self.semantic_encoder = (
            nn.Linear(len(sx), self.encoder.out_features, bias=False) if separate else None
        )

    def forward(self, x):
        borrowed = x * self.borrow_strength @ self.fused_graph
        if self.semantic_encoder is None:
            hidden = F.gelu(self.encoder(x + borrowed))
        else:
            semantic = F.dropout(x @ self.semantic_graph, p=0.18, training=self.training)
            hidden = F.gelu(
                self.encoder(x + 0.35 * borrowed) + 0.65 * self.semantic_encoder(semantic)
            )
        hidden = hidden + self.residual(hidden)
        auxiliary = F.normalize(hidden, dim=1)
        return self.output(hidden) + self.prior + self.bias, auxiliary


def assign_modes(y):
    prior = y.mean(dim=0)
    generator = torch.Generator(device=DEVICE).manual_seed(7331)
    projection = torch.randn(y.shape[1], 72, generator=generator, device=DEVICE)
    recipe = F.normalize((y / (prior + 0.008).pow(0.20)) @ projection, dim=1)
    seeds = torch.randperm(len(recipe), device=DEVICE, generator=generator)[:NUM_MODES]
    centers = recipe[seeds]
    for _ in range(34):
        membership = (recipe @ centers.T).argmax(dim=1)
        totals = F.one_hot(membership, NUM_MODES).float()
        selected = F.normalize(totals.T @ recipe, dim=1)
        centers = torch.where((totals.sum(dim=0) > 0)[:, None], selected, centers)
    return (recipe @ centers.T).argmax(dim=1)


def conditioned_profile(x, y, sx):
    family = assign_modes(y)
    gain = 2 * y / (5 + y.sum(dim=1, keepdim=True))
    prior = gain.mean(dim=0)
    mass = torch.bincount(family, minlength=NUM_MODES).float()
    range_x = x.new_zeros(NUM_MODES, x.shape[1]).index_add_(0, family, x)
    range_y = gain.new_zeros(NUM_MODES, gain.shape[1]).index_add_(0, family, gain)
    center_x = (range_x + 24 * x.mean(dim=0)) / (mass[:, None] + 24)
    center_y = (range_y + 24 * prior) / (mass[:, None] + 24)
    features = x - center_x[family]
    labels = gain - center_y[family]
    size = x.sum(dim=1, keepdim=True)
    design = torch.cat((features, features * size.log()), dim=1)
    system = design.T @ design
    penalty = x.new_full((design.shape[1],), 34)
    penalty[x.shape[1] :] = 55
    system.diagonal().add_(penalty)
    effective = torch.linalg.solve(system, design.T @ labels)[: x.shape[1]]
    observed_distance = F.normalize(effective / (prior + 0.007).sqrt(), dim=1)
    semantics = F.normalize(sx - 0.66 * sx.mean(dim=0), dim=1)
    name_similarity = semantics @ semantics.T
    consistency = observed_distance @ observed_distance.T
    counts = x.sum(dim=0)
    reliability = (counts / (counts + 27)).sqrt()
    influence = reliability[:, None] * reliability
    combination = (1 - 0.52 * influence) * name_similarity + 0.52 * influence * consistency
    graph = (
        neighborhood(name_similarity, 5),
        neighborhood(combination, 6),
        0.31 + 0.62 * 33 / (33 + counts),
    )
    return gain, center_y[family], prior, graph


def adjusted_relations(tx, ty, sx):
    _, _, _, (original, learned, strength) = conditioned_profile(tx, ty, sx)
    vectors = F.normalize(sx - 0.75 * sx.mean(dim=0), dim=1)
    cosine = vectors @ vectors.T
    cosine.fill_diagonal_(-2)
    locality = cosine.topk(8, dim=1).values.mean(dim=1)
    corrected = cosine - 0.44 * locality[:, None] - 0.65 * locality[None, :]
    language = neighborhood(corrected, 7)
    correction = (learned.sum(dim=0) + 0.45).pow(-0.47)
    regular = normalize(learned * correction)
    joint = (learned * learned.T).sqrt()
    balanced = normalize(0.72 * regular + 0.34 * joint + 0.23 * language)
    return {
        "local_degree_graph": (language, normalize(0.71 * regular + 0.29 * language), strength),
        "reciprocal_degree_graph": (
            normalize(0.36 * original + 0.64 * language),
            balanced,
            strength,
        ),
    }


def fit(x, y, factory, auxiliary_weight=0.006, top5_weight=0):
    torch.manual_seed(1817)
    model = factory().to(DEVICE)
    gain = 2 * y / (5 + y.sum(1, keepdim=True))
    with torch.no_grad():
        model.prior.copy_(gain.mean(0).clamp(1e-5, 1 - 1e-5).logit())
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 22, eta_min=0.0002)
    for _ in range(22):
        for rows in torch.randperm(len(x), device=DEVICE).split(640):
            score, embedding = model(x[rows])
            loss = F.binary_cross_entropy_with_logits(score, gain[rows])
            labels = y[rows]
            if top5_weight:
                rivals = score.detach().masked_fill(labels.bool(), -1e4)
                cutoff = rivals.topk(5, dim=1).values
                margin = cutoff[:, None, :] - score[:, :, None] + 0.2
                extra = (F.softplus(margin).mean(dim=2) * gain[rows]).sum(1)
                loss = loss + top5_weight * extra.mean()
            overlap = labels @ labels.T
            overlap.fill_diagonal_(0)
            totals = labels.sum(1)
            agreement = overlap / (totals[:, None] + totals - overlap)
            similarity = (embedding @ embedding.T) / 0.20
            similarity.fill_diagonal_(-1e4)
            contrastive = -(normalize(agreement.square()) * similarity.log_softmax(1)).sum(1)
            loss = loss + auxiliary_weight * contrastive.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return model.eval()


def descriptors(x, symptom_vectors, idf):
    length = x.sum(dim=1, keepdim=True)
    direct = F.normalize(x * idf, dim=1)
    vectors = F.normalize(symptom_vectors - symptom_vectors.mean(dim=0), dim=1)
    language = F.normalize(direct @ vectors, dim=1)
    rng = torch.Generator(device=DEVICE).manual_seed(6701)
    projection = torch.randn(vectors.shape[1], 96, generator=rng, device=DEVICE)
    left, right = (vectors @ projection).chunk(2, dim=1)
    pairs = (direct @ left) * (direct @ right) - direct.square() @ (left * right)
    pairs = F.normalize(pairs * (length > 1), dim=1)
    return direct, language, pairs, length.clamp_min(1).log()


def kernel(a, b, pair_weight):
    exact_cosine = (a[0] @ b[0].T).clamp(0, 1)
    name_cosine = (a[1] @ b[1].T).clamp(-1, 1)
    pair_cosine = a[2] @ b[2].T
    same_length = torch.exp(-0.70 * (a[3] - b[3].T).square())
    return (
        same_length
        * (
            0.34 * exact_cosine.square()
            + 0.25 * exact_cosine
            + (0.41 - pair_weight) * torch.exp(3.5 * (name_cosine - 1))
            + pair_weight * pair_cosine
        )
        + 0.01
    )


def language_kernel(train_x, train_y, query_inputs, sx):
    group_x, membership = torch.unique(train_x, dim=0, return_inverse=True)
    _, recipe = torch.unique(train_y, dim=0, return_inverse=True)
    signature = membership * len(train_x) + recipe
    _, repetition, duplicates = torch.unique(signature, return_inverse=True, return_counts=True)
    weights = duplicates[repetition].float().pow(-0.40)
    labels = 2 * train_y / (5 + train_y.sum(dim=1, keepdim=True))
    totals = torch.zeros((len(group_x), labels.shape[1]), device=DEVICE)
    totals.index_add_(0, membership, labels * weights[:, None])
    counts = torch.zeros(len(group_x), device=DEVICE)
    counts.index_add_(0, membership, weights)
    prior = totals.sum(dim=0) / counts.sum()
    group_prior, query_prior = prior, prior.expand(len(query_inputs), -1)

    target = totals / counts[:, None] - group_prior
    idf = (1 + (len(train_x) / (5 + train_x.sum(0))).log1p()).sqrt()
    keys = descriptors(group_x, sx, idf)
    queries = descriptors(query_inputs, sx, idf)
    system = kernel(keys, keys, 0.0)
    system.diagonal().add_(7.0 / counts.pow(0.65))
    coef = torch.cholesky_solve(target, torch.linalg.cholesky(system))
    result = []
    for rows in np.array_split(np.arange(len(query_inputs)), 8):
        raw = query_prior[rows] + kernel(tuple(v[rows] for v in queries), keys, 0.0) @ coef
        result.append(normalize(raw.clamp_min(0) + 0.025 * prior))
    return torch.cat(result).cpu().numpy()


def heads(d, h):
    from reverse import retrieve

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=DEVICE)

    tx, ty = map(tensor, d.arrays(d.train))
    x = tensor(dense([d.keys[t] for t in d.test], 390))
    sx = F.normalize(tensor(d.sv))
    hx = F.normalize(tensor(d.hv))
    reps = {t: j for j, t in enumerate(d.test)}
    take = [reps[t] for t in h.q]

    def score(factory, aux=0.006, top=0):
        model = fit(tx, ty, factory, aux, top)
        with torch.inference_mode():
            n = 8 if aux == 0.0043 else 10
            pred = torch.cat(
                [
                    normalize(model(x[idx])[0].sigmoid())
                    for idx in np.array_split(np.arange(len(x)), n)
                ]
            )
        return pred.cpu().numpy()[take]

    yield "neural", score(lambda: Network(sx, hx))
    semantic, fused, gates = graphs(tx, ty, sx)
    members = [
        score(lambda: CrossViewNetwork(sx, hx, semantic, fused, gates, sep), top=t)
        for sep, t in [(False, 0), (True, 0), (True, 0.002)]
    ]
    yield "graph", np.mean(members, axis=0)
    yield "kernel", language_kernel(tx, ty, x, sx)[take]
    # Use the original batch sizes for the two targeted models, including tied templates.
    scope = ((h.l == 1) & (h.n >= 24) & (h.n < 90)) | ((h.l >= 3) & (h.n == 0))
    indices = np.flatnonzero(scope[h.ix])
    x = x[indices]
    mapping = {h.ix[i]: j for j, i in enumerate(indices)}
    take = [mapping.get(i, 0) for i in range(len(h.q))]
    corrected = [
        score(lambda: CrossViewNetwork(sx, hx, *rel, True), 0.0043, 0.0017)
        for rel in adjusted_relations(tx, ty, sx).values()
    ]
    yield "hub", np.mean(corrected, axis=0)
    yield "reverse", retrieve(tx, ty, x, sx, hx)[take]
