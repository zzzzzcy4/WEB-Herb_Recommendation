"""Dense symptom networks with matched mini-batches, dropout and trajectory averaging."""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from collections import Counter
from records import dense as matrix


class MultilabelMLP(nn.Module):
    def __init__(self, num_symptoms, num_herbs, hidden_size=256, dropout=0.15):
        super().__init__()
        # 直接路径累加每个出现的症状对各味药的贡献。
        self.direct = nn.Linear(num_symptoms, num_herbs, bias=False)
        nn.init.zeros_(self.direct.weight)

        # 隐藏层先编码症状组合，再把隐藏向量映射到药品分数。
        self.network = nn.Sequential(
            nn.Linear(num_symptoms, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_herbs),
        )

    def forward(self, symptoms):
        return self.direct(symptoms) + self.network(symptoms)


class Context(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.base = MultilabelMLP(390, 805).cuda()
        self.kind = kind
        self.context = nn.Linear(390, 805, bias=False)
        nn.init.zeros_(self.context.weight)
        self.bias = nn.Parameter(torch.zeros(1, 805))

    def forward(self, x):
        count = x.sum(1, keepdim=True).clamp(min=1)
        many = (count > 1).float()
        if self.kind == "group":
            return self.base(x) + many * (self.bias + 0.5 * self.context(x))
        if self.kind == "single":
            return self.base(x) + (1 - many) * (0.5 * self.context(x) + self.bias)
        raise ValueError(self.kind)


def train(d, tr, query, seed, mode):
    x, y = [torch.as_tensor(a, device="cuda") for a in d.arrays(tr)]
    if mode == "utility":
        # use sample weights, keeping binary targets legal
        wt = 11.5 / (5 + y.sum(1, keepdims=True))
    elif mode == "rx":
        keys = [d.y[i] for i in tr]
        ids = [d.keys[i] for i in tr]
        n = Counter(keys)
        a = Counter(ids)
        den = Counter()
        for group, key in zip(ids, keys):
            den[group] += 1 / np.sqrt(n[key])
        wt = torch.tensor(
            [a[g] / den[g] / np.sqrt(n[key]) for g, key in zip(ids, keys)],
            device="cuda",
            dtype=x.dtype,
        )[:, None]
    else:
        wt = None
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Context(mode).cuda() if mode in ("single", "group") else MultilabelMLP(390, 805).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=0.001, capturable=True, fused=True)

    def step(idx):
        opt.zero_grad(set_to_none=True)
        out = model(x[idx])
        if mode == "gain":
            target = 2 * y[idx] / (5 + y[idx].sum(1, keepdims=True))
            loss = -(target * out.log_softmax(1)).sum(1).mean()
        else:
            loss = F.binary_cross_entropy_with_logits(
                out, y[idx], weight=wt[idx] if wt is not None else None
            )
        loss.backward()
        opt.step()

    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    history = {}
    with torch.cuda.stream(stream):
        for epoch in range(1, 81):
            model.train()
            order = torch.as_tensor(rng.permutation(len(y)), device="cuda")
            for i, idx in enumerate(order.split(256)):
                if epoch == 1 and i < 4:
                    step(idx)
                    continue
                n = len(idx)
                if n not in graphs:
                    static = idx.clone()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        step(static)
                    graphs[n] = static, graph
                static, graph = graphs[n]
                static.copy_(idx)
                graph.replay()
            if epoch in ([80] if mode in ("fixed", "gain") else [60, 70, 80]):
                model.eval()
                with torch.no_grad():
                    pred = torch.cat([model(u) for u in query.split(256)]).double()
                    history[epoch] = pred if mode in ("fixed", "gain") else pred.float()
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))["step"]) == 80 * ((len(y) + 255) // 256)
    if mode == "fixed":
        return history[80].cpu().numpy()
    if mode == "gain":
        return history[80].softmax(1).cpu().numpy()
    return torch.stack([history[i] for i in [60, 70, 80]]).mean(0).cpu().numpy().astype(float)


def heads(d, h):
    query = torch.as_tensor(matrix([d.keys[i] for i in h.q], 390), device="cuda")
    for kind, seeds in [
        ("fixed", (2026, 1471, 7307)),
        ("gain", (2026,)),
        ("path", (241217,)),
        ("rx", (241217,)),
        ("utility", (241217, 2026)),
        ("group", (241217,)),
        ("single", (241217,)),
    ]:
        for seed in seeds:
            yield f"{kind}_{seed}", train(d, h.tr, query, seed, kind)
