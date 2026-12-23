"""Two independently trained experts for rare individual symptom names."""

import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as Fnn
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from records import groups, reward, cov
from evidence import evidence

DEVICE = "cuda"
STEPS = (10, 16, 22)


def episodes(d, tr, seed, mode="rx", n=5):
    assert mode in ["rx", "shift"]
    r = np.random.default_rng(seed)
    group, labels = groups([d.y[t] for t in tr])
    if mode == "rx":
        fold = (r.permutation(len(labels)) % n)[group]
    else:
        # Emergent shifts. Sample source-specific symptom frequencies on the TRAIN pool.
        X = d.x(tr)
        freq = X.sum(0).A1
        z = r.standard_normal((390, n))
        vals = z + 0.45 * cov(d.sv) @ r.standard_normal((512, n))
        vals = vals * (48 / (48 + freq))[:, None] ** 0.25
        logits = X @ vals
        incidence = csr_matrix(
            (np.ones(len(tr)), (group, np.arange(len(tr)))), shape=(len(labels), len(tr))
        )
        folded = (incidence @ logits) / incidence.sum(1).A
        out = (1.85 * folded + r.gumbel(size=folded.shape)).argmax(1)
        fold = out[group]
    for f in range(n):
        a = [t for i, t in enumerate(tr) if fold[i] != f]
        b = [t for i, t in enumerate(tr) if fold[i] == f]
        assert len(a) + len(b) == len(tr) and not set(a).intersection(b)
        assert not {d.y[t] for t in a}.intersection(d.y[t] for t in b)
        yield a, b


class Scorer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.l1 = nn.Linear(width, 40)
        self.l2 = nn.Linear(40, 24)
        self.l3 = nn.Linear(24, 1, bias=False)
        self.lin = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.lin.weight)

    def forward(self, z, prior):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            u = Fnn.silu(self.l1(z))
            r = self.l3(Fnn.silu(self.l2(u))) + self.lin(z)
        return prior + r.squeeze(-1).float()


def fit(data, query, seed):
    x, p, y = data
    z, prior = query
    torch.manual_seed(seed)
    model = Scorer(x.shape[-1]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.018, fused=True)
    outputs = []
    scale = y.sum() / len(x)
    rng = np.random.default_rng(seed)
    for epoch in range(1, STEPS[-1] + 1):
        model.train()
        optimizer.param_groups[0]["lr"] = 0.0035 * (
            0.15 + 0.85 * np.cos((epoch - 1) / STEPS[-1] * np.pi / 2) ** 2
        )
        for pi in torch.as_tensor(rng.permutation(len(x)), device=DEVICE).split(144):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[pi], p[pi])
            per = -(Fnn.log_softmax(logits, 1) * y[pi]).sum(1)
            loss = per.mean() / scale
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch in STEPS:
            model.eval()
            with torch.inference_mode():
                lp = torch.cat([model(v, prior) for v in z.split(128)])
                outputs.append(lp.softmax(1).cpu().numpy())
    return np.mean(outputs, axis=0)


KIN = """目|睛|眼|瞳|盲|翳|近视|远视|视瞻|睑|胞下垂|白内障|赤膜|蟹睛|抱轮|云雾|流泪
白内障|目昏|盲|翳|近视|远视|视瞻|瞳|云雾|目干涩
耳|脑鸣
鼻|喷嚏
齿|牙
喉|咽|嘶哑
咳|痰|喘|哮|气短|短气|少气|憋气|鼻翼
唇|口|舌|唾|涎
舌苔|舌青|舌光|舌红|舌紫|舌淡|舌裂|舌干|舌生芒刺|舌胖
口疮|口中生疮|舌疮|舌肿|舌痛|木舌|鹅口|重舌|唇肿
头痛|头重|头胀|面痛|头目胀痛|偏头痛
眩晕|头晕|头昏|目昏|脑鸣
发早白|白秃|脱发|毛发
恶风|寒|热|鼻流涕|鼻塞|身痛|无汗
手足厥冷|冷|畏寒|恶寒|肢寒
战汗|盗汗|汗
头皮|皮肤|瘙痒|疹|疮|疱|癍|紫斑|痱子|丹毒|粉刺|水痘|紫癜|肿毒|瘰疬|红斑|斑|体臭
瘰疬|痰核|肿块|肿毒|结节
发黄|黄疸
手|足|腿|肢|腰|肩|臂|膝|骨|身痛|关节|背痛|转筋|身重
腰|膝|脊|背痛
麻木|瘫|半身|失语|舌强|不遂|言语
颤|拘急|惊|反张|抽|痫|项强|痉|强直|口噤|动|手舞|头摇
心烦|烦躁|不寐|悸|多梦|健忘|善.|嗜睡|脏躁|妄想|恐
神昏|狂|谵语|独语|言语|发癫|痴呆|晕厥|痫|妄想
心|胸|胁|太息|气从少腹
腹|胃|呕|嗳气|噎膈|积滞|食|吞酸|肠鸣|心下痞|嘈杂|恶心|呃逆|口淡|干呕|痞块
胃|呕|恶心|噎膈|吞酸|嗳气|呃逆|口酸|嘈杂
腹泻|大便|肛|里急后重|便血|下泻|肠鸣
大便溏|腹泻|大便脓血|下泻|里急后重|大便失禁
肛|便血|大便下血
尿|小便|浮肿|水肿
遗尿|频数|失禁|夜间多尿|余沥|清长
精|不孕|阴冷
小儿|疳|慢惊|急惊|囟门|脐|痄腮
囟门|脐
妊娠|胎|产|胞衣|恶露|乳|经|崩|漏下|带$|阴|妇人|不孕|交接
妊娠|胎|不产|难产|胞衣
产后|恶露|胞衣|乳汁
崩|经|漏下|交接出血
乳|乳房
阴|带$
血|衄|崩|漏下
热|烦|口渴|干$|口苦
腰膝无力|疲乏|少气|消瘦|自汗|盗汗|嗜睡|无力|面色白|口唇淡白"""


def kernels(d):
    A = np.array([[bool(re.search(rx, s)) for rx in KIN.splitlines()] for s in d.sym], dtype=float)
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1.0)
    V = cov(d.sv)
    K = A @ A.T
    S = V @ V.T
    return K, S


def extras(d, tr, pick, ablate=False):
    x = d.x(tr)
    sizes = x.sum(1).A1
    y = reward(d.labels(tr)) * 5
    g, _ = groups([(d.keys[t], d.y[t]) for t in tr])
    w = 1 / np.bincount(g)[g]
    total = np.asarray(w @ y).ravel() / w.sum()
    scale = total + 0.001
    K, S = kernels(d)
    if ablate:
        K = np.eye(len(S))
    feats = []

    def add(z):
        feats.append(np.broadcast_to(z, (len(pick), 805)).astype(np.float32))

    I = np.eye(390)
    # Set the diagonal donor weight to zero. Multi-symptom training cases can also contribute via other terms.
    for both in [False, True]:
        ww = w * (sizes == 1) if not both else w / sizes
        M = x.T @ ww
        Y = (x.T @ y.multiply(ww[:, None])).toarray()
        coef = M / (M + 8)
        u = (Y - M[:, None] * total) / (M + 3)[:, None]
        for A in [K, S.clip(0) ** 3]:
            b = A[pick].copy()
            b[np.arange(len(pick)), pick] = 0
            b *= coef
            add(np.log1p(b.sum(1)[:, None]) / 2)
            add(np.arcsinh((b @ u) / ((b.sum(1)[:, None] + 0.12) * scale)))
        R = 0.4 * I + 0.35 * K + 0.25 * S
        P = solve(R, I, assume_a="pos")
        X = x.multiply((1 / np.sqrt(sizes))[:, None]).tocsr()
        C = (X.T @ X.multiply(ww[:, None])).toarray()
        B = (X.T @ y.multiply(ww[:, None])).toarray() - (X.T @ ww)[:, None] * total
        for tau in [6, 36]:
            z = solve(C + tau * P, B, assume_a="pos")
            add(np.arcsinh(z[pick] / scale))
        # Estimate each target drug from observed OTHER prescriptions of the same symptom.
        whiten = u / np.sqrt(total + 0.018)
        T = whiten @ whiten.T
        norm = np.sqrt(np.diag(T) + 0.22)
        affinity = T[pick] / (norm[pick, None] * norm[None, :])
        affinity[np.arange(len(pick)), pick] = 0
        b = affinity.clip(0) ** 2 * coef * (1 + K[pick] + S[pick])
        add(np.log1p(b.sum(1)[:, None]))
        add(np.arcsinh((b @ u) / ((b.sum(1)[:, None] + 0.20) * scale)))
    return np.stack(feats, axis=-1)


def batch(d, a, b, head, training):
    single = head != "global"
    ids = [t for t in b if not single or len(d.keys[t]) == 1]
    ix, tab = groups([d.keys[t] for t in ids])
    z, prior = evidence(d, a, tab)
    if single:
        extra = extras(d, a, np.array([t[0] for t in tab]), head == "no_tags")
        z = np.concatenate([z, extra.clip(-6, 6)], axis=2)
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite evidence")
    x = torch.as_tensor(z, device=DEVICE, dtype=torch.float16)
    p = torch.as_tensor(np.log(prior), device=DEVICE, dtype=torch.float32)
    if not training:
        return x, p
    G = csr_matrix((np.ones(len(ids)), (ix, np.arange(len(ids)))), shape=(len(tab), len(ids)))
    total = (G @ reward(d.labels(ids))).toarray()
    y = total / (G.sum(1).A ** 0.8 if single else np.sqrt(G.sum(1).A))
    return x, p[None, :].expand(len(x), -1), torch.as_tensor(y, dtype=torch.float32, device=DEVICE)


def train_pair(d, head):
    tr = sorted(d.train, key=lambda i: (d.keys[i], d.y[i]))
    query = batch(d, tr, d.test, head, False)
    seeds = (281229, 281376) if head == "global" else (280520, 281220)
    out = []
    for seed in seeds:
        print("Training", head, seed, flush=True)
        blocks = [
            batch(d, a, b, head, True)
            for mode in ["rx", "shift"]
            for a, b in episodes(d, tr, seed, mode)
        ]
        bank = [torch.cat(rows) for rows in zip(*blocks)]
        del blocks
        out.append(fit(bank, query, seed))
        del bank
        torch.cuda.empty_cache()
    return np.stack(out).astype(float)
