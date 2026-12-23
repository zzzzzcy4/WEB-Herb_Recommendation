"""Official training and test tables. IDs are used for joins, splits and output only."""

import csv, json, hashlib
from pathlib import Path
from collections import defaultdict, Counter
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix

INPUT_SHA256 = {
    "data/items.csv": "33dfa5ac8db3ee3de672a4a602d00d7d24e0c378265004dd30fbd60513ff77db",
    "data/symptoms.csv": "35bfa881cce8409b5922afc1804015269928c3cf84673b6620b1b4f0fe6f1141",
    "data/test.csv": "5af1c1621e7c8547a0e2a513fc3d57a21ffdf9f6dc9423158540028e087439dc",
    "data/train_interactions.csv": "bd5f46e52877b32c3ea540bb666f3c51bec4490f9c3b5314a610a7418838d40c",
    "data/user_features.csv": "71d69954b96f8b3463e7fbc58b12d3b8ed460301be7d27677c846f22c5a52b7c",
    "features/herb_bge.npz": "d2f535db59b855908cb545b2a3c260715b61101bcb7ed085bae06a849bbb5343",
    "features/symptom_bge.npz": "48a060c89bb0724b373f28eb75e80c5392d20f474c3d11aa6ab01f8c42501053",
}


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def matrix(keys, width):
    sizes = np.array(list(map(len, keys)))
    return csr_matrix(
        (
            np.ones(sizes.sum()),
            np.concatenate([np.asarray(k, dtype=int) for k in keys]),
            np.r_[0, sizes.cumsum()],
        ),
        shape=(len(keys), width),
    )


def ranks(z):
    return np.argsort(-z, axis=1, kind="stable")[:, :5]


def groups(keys):
    tab = {k: i for i, k in enumerate(sorted(set(keys)))}
    return np.array([tab[k] for k in keys]), list(tab)


def reward(y):
    return y.multiply((2 / (5 + y.sum(1).A1))[:, None]).tocsr()


def cov(z):
    z = z - z.mean(0)
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def dense(keys, width):
    x = np.zeros((len(keys), width), np.float32)
    for j, k in enumerate(keys):
        x[j, list(k)] = 1
    return x


class Records:
    def __init__(self, root):
        OFF = Path(root)

        def rows(name):
            with (OFF / "data" / name).open(encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))

        for name, expected in INPUT_SHA256.items():
            if sha(OFF / name) != expected:
                raise ValueError(f"File differs from the published course data: {name}")
        self.sym = [
            r["symptom_name"]
            for r in sorted(rows("symptoms.csv"), key=lambda r: int(r["symptom_id"]))
        ]
        self.herb = [
            r["herb_name"] for r in sorted(rows("items.csv"), key=lambda r: int(r["item_id"]))
        ]
        with np.load(OFF / "features/symptom_bge.npz") as r:
            assert r["symptom_names"].tolist() == self.sym
            self.sv = r["vectors"].astype(float)
        with np.load(OFF / "features/herb_bge.npz") as r:
            assert r["herb_names"].tolist() == self.herb
            self.hv = r["vectors"].astype(float)
        keys = lambda r: tuple(sorted(json.loads(r["symptom_ids"])))
        self.keys = {int(r["user_id"]): keys(r) for r in rows("user_features.csv")}
        assert len(self.keys) == 33765 and all(
            len(k) == len(set(k)) and 0 <= min(k) <= max(k) < 390 for k in self.keys.values()
        )
        test = {int(r["user_id"]): keys(r) for r in rows("test.csv")}
        assert all(self.keys[i] == v for i, v in test.items())
        ys = defaultdict(list)
        for r in rows("train_interactions.csv"):
            ys[int(r["user_id"])].append(int(r["item_id"]))
        self.y = {t: tuple(sorted(v)) for t, v in ys.items()}
        assert (
            len(self.y) == 27012 and sum(map(len, self.y.values())) == 175943 and len(test) == 6753
        )
        assert all(len(r) == len(set(r)) and 0 <= min(r) <= max(r) < 805 for r in self.y.values())
        assert not set(test) & set(self.y) and set(self.keys) == set(test) | set(self.y)
        self.train = sorted(self.y)
        self.test = list(test)

    def x(self, ids):
        return matrix([self.keys[i] for i in ids], 390)

    def labels(self, ids):
        return matrix([self.y[i] for i in ids], 805)

    def arrays(self, ids):
        return dense([self.keys[i] for i in ids], 390), dense([self.y[i] for i in ids], 805)

    def panel(self):
        ix, tab = groups([self.keys[t] for t in self.test])
        first = {self.keys[t]: t for t in self.test}
        q = [first[t] for t in tab]
        freq = Counter(self.keys[t] for t in self.train)
        n = np.array([freq[t] for t in tab], dtype=np.int32)
        size = np.array(list(map(len, tab)), dtype=np.int32)
        return SimpleNamespace(
            tr=self.train,
            ids=self.test,
            q=q,
            ix=ix,
            n=n,
            l=size,
            mask=(size > 1) & (n == 0),
            keys=[t for t, m in zip(tab, (size > 1) & (n == 0)) if m],
        )

    @property
    def vectors(self):
        return cov(self.sv)
