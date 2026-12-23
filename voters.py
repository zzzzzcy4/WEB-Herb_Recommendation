"""Five-fold voting networks for the 90% retrieval bank. Epochs were fixed on development folds."""

from collections import Counter
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from dense import MultilabelMLP
from records import dense

LENGTH_BINS = (4, 8)
# Best validation epochs of the five training folds, in the order from seed 2026.
EPOCHS = (67, 48, 72, 190, 179)


class LengthExperts(nn.Module):
    def __init__(self, num_symptoms, num_herbs):
        super().__init__()
        hidden = 256
        self.encoder = nn.Sequential(nn.Linear(num_symptoms, hidden), nn.ReLU(), nn.Dropout(0.15))
        self.direct = nn.Linear(num_symptoms, num_herbs, bias=False)
        nn.init.zeros_(self.direct.weight)
        self.common = nn.Linear(hidden, num_herbs)
        self.category = nn.Linear(hidden, len(LENGTH_BINS) + 1)
        self.adjustment = nn.Linear(hidden, (len(LENGTH_BINS) + 1) * num_herbs)
        nn.init.zeros_(self.adjustment.weight)
        self.num_herbs = num_herbs

    def forward(self, symptoms):
        hidden = self.encoder(symptoms)
        common = self.common(hidden) + self.direct(symptoms)
        category = self.category(hidden)
        adjustments = self.adjustment(hidden).reshape(len(symptoms), -1, self.num_herbs)
        conditional = common[:, None] + 0.5 * adjustments
        gain = (category.softmax(dim=1)[..., None] * conditional.sigmoid()).sum(dim=1)
        return common, category, conditional, gain


def retrieval_split(d, h):
    order = np.random.default_rng(4217).permutation(d.train)
    m = round(len(order) / 10)
    dev = sorted(order[m:].tolist())
    hold = sorted(order[:m].tolist())
    freq = Counter(d.keys[i] for i in dev)
    h.ret = np.array([freq[d.keys[t]] for t in h.q])
    return dev, hold


def model_for(kind):
    cls = LengthExperts if kind == "length" else MultilabelMLP
    return cls(390, 805).cuda()


def fit_fold(d, ids, fold, kind):
    seed = int(kind) if kind.isdigit() else 2026
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model_for(kind)
    x, y = [torch.as_tensor(a, device="cuda") for a in d.arrays(ids)]
    islen = kind == "length"
    if islen or kind == "softmax":
        sizes = y.sum(1)
        y = 2 * y / (5 + sizes[:, None])
    if islen:
        cat = torch.bucketize(sizes, sizes.new_tensor(LENGTH_BINS))
        with torch.no_grad():
            prior = (y.sum(0) + 0.5) / (len(y) + 1)
            model.common.bias.copy_(prior.logit())
            ps = []
            offset = []
            for j in range(3):
                z = y[cat == j]
                ps.append((len(z) + 1) / (len(y) + 3))
                local = (z.sum(0) + 32 * prior) / (len(z) + 32)
                offset.append(2 * (local.logit() - prior.logit()))
            model.category.bias.copy_(torch.tensor(ps, device="cuda").log())
            model.adjustment.bias.copy_(torch.cat(offset))

    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    model.train()
    for _ in range(EPOCHS[fold] if kind == "baseline" else 80):
        for idx in torch.as_tensor(rng.permutation(len(ids)), device="cuda").split(256):
            opt.zero_grad(set_to_none=True)
            logits = model(x[idx])
            target = y[idx]
            if islen:
                common, category, conditional, gain = logits
                subtype = cat[idx]
                active = conditional[torch.arange(len(idx), device="cuda"), subtype]
                loss = (
                    0.35 * F.binary_cross_entropy_with_logits(common, target)
                    + 0.45 * F.binary_cross_entropy_with_logits(active, target)
                    + 0.20 * F.binary_cross_entropy(gain, target)
                    + 0.02 * F.cross_entropy(category, subtype)
                )
            elif kind == "softmax":
                loss = -(target * logits.log_softmax(1)).sum(1).mean()
            else:
                loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            opt.step()
    return model


def networks(d, h):
    dev, hold = retrieval_split(d, h)
    allids = hold + d.test
    query = torch.as_tensor(dense([d.keys[t] for t in allids], 390), device="cuda")
    splits = np.array_split(np.random.default_rng(2026).permutation(dev), 5)
    columns = []
    for j, part in enumerate(splits):
        tr = sorted(set(dev) - set(part))
        out = {}
        for kind in ("baseline", "1471", "7307", "length", "softmax"):
            model = fit_fold(d, tr, j, kind).eval()
            with torch.no_grad():
                preds = [model(u) for u in query.split(256)]
                if kind == "length":
                    preds = [p[3] for p in preds]
                logits = torch.cat(preds).double()
                if kind == "softmax":
                    v = logits.softmax(1)
                elif kind == "baseline":
                    v = logits
                else:
                    v = logits if kind == "length" else logits.sigmoid()
                    v = v / v.sum(1, keepdim=True)
                out[kind] = v
            del model
        columns.append(
            [out["baseline"], (out["1471"] + out["7307"]) / 2, out["length"], out["softmax"]]
        )
        print("Retrieval networks", j + 1, "/ 5", flush=True)
    base, seeded, length, soft = [sum(col) / 5 for col in zip(*columns)]
    base = base.sigmoid()
    base = base / base.sum(1, keepdim=True)
    # Select representatives only to avoid recomputing the same score for identical symptoms.
    pos = {v: i for i, v in enumerate(allids)}
    indices = [pos[i] for i in h.q]
    return tuple(x[indices] for x in (base, seeded, length, soft))
