"""复算课程设计报告中表 1 和表 2。仅使用有标签的训练记录，不读取测试标签或改写提交文件。

需要 Python 3.11 和 NumPy。默认读取项目内的 data/，可在任意目录启动。
在项目根目录运行 python experiments/ablation.py，可用 --data-dir 指定官方数据包根目录。
"""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import json
import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parents[1]


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def index(keys):
    labels = sorted(set(keys))
    ids = {value: j for j, value in enumerate(labels)}
    return labels, np.array([ids[key] for key in keys])


def table1(data, symptoms, prescriptions, details=False):
    symptom = next(int(row["symptom_id"]) for row in read_rows(data/"symptoms.csv")
                   if row["symptom_name"] == "咳嗽")
    herbs = {int(row["item_id"]): row["herb_name"] for row in read_rows(data/"items.csv")}
    cases = [y for x, y in zip(symptoms, prescriptions) if x == (symptom,)]
    counts = Counter(i for row in cases for i in row)
    score = Counter()
    for row in cases:
        for i in row:
            score[i] += 2/(5 + len(row))
    by_count = sorted(herbs, key=lambda i: (-counts[i], i))
    by_gain = sorted(herbs, key=lambda i: (-score[i], i))
    assert len(cases) == 1495 and len(set(cases)) == 1246
    print(f"表 1  单独咳嗽 {len(cases)} 条，{len(set(cases))} 种完整处方")
    print("药物  频次  频次排名  平均收益  收益排名")
    for i in by_count[:6]:
        print(herbs[i], counts[i], by_count.index(i)+1, f"{score[i]/len(cases):.6f}", by_gain.index(i)+1)
    assert {herbs[i] for i in set(by_count[:5]) ^ set(by_gain[:5])} == {"茯苓", "人参"}
    if details:
        for i in by_count[:6]:
            if herbs[i] in {"茯苓", "人参"}:
                length = np.mean([len(row) for row in cases if i in row])
                print(f"{herbs[i]}  平均处方长度 {length:.2f}  单次命中平均收益 {score[i]/counts[i]:.4f}")


def evaluate(symptoms, prescriptions, grouped, details=False):
    # 对完全相同的症状进行分组仅用于矩阵计算。等权和加权两组均保留重复训练记录。
    groups, sidx = index(symptoms)
    formulas, fidx = index(prescriptions)
    matrix = np.zeros((len(groups), 390))
    for j, key in enumerate(groups):
        matrix[j, list(key)] = 1.
    rng = np.random.default_rng(2026)
    if grouped:
        folds = (rng.permutation(len(formulas)) % 5)[fidx]
    else:
        folds = rng.permutation(len(symptoms)) % 5
    gain = 2/(5 + np.array(list(map(len, prescriptions))))
    out = np.full((len(symptoms), 2), np.nan)
    if details:
        multi = np.array([len(key) > 1 for key in symptoms])
        seen = np.zeros(len(symptoms), dtype=bool)
        changed = np.zeros(len(symptoms), dtype=bool)
        unseen_rates = []
    print("\n表 2  " + ("按整方分组" if grouped else "按记录随机"))
    print("验证折  样本数  等权投票  收益加权  差值")
    for f in range(5):
        tr = np.flatnonzero(folds != f)
        te = np.flatnonzero(folds == f)
        assert not set(tr) & set(te)
        if grouped:
            assert not set(fidx[tr]) & set(fidx[te])
        library, row = np.unique(sidx[tr], return_inverse=True)
        query, qidx = np.unique(sidx[te], return_inverse=True)
        if details:
            # 仅与本折训练库比较，按验证记录而非去重后的组合统计。
            seen[te] = np.isin(sidx[te], library)
            unseen_rates.append((~seen[te[multi[te]]]).mean())
        # 0..804 为等权投票，805..1609 为收益加权投票。
        votes = np.zeros((len(library), 1610))
        for r, t in zip(row, tr):
            a = np.array(prescriptions[t])
            votes[r, a] += 1
            votes[r, a+805] += gain[t]
        shared = matrix[query] @ matrix[library].T
        union = matrix[query].sum(1)[:, None] + matrix[library].sum(1)[None, :] - shared
        scores = ((shared/union)**8) @ votes
        scores[shared.sum(1) == 0] = votes.sum(0)
        for c in range(2):
            # 稳定排序使得同分时编号小的候选优先。
            predicted = np.argsort(-scores[:, 805*c:805*(c+1)], kind="stable")[:, :5]
            if details:
                ranked_set = np.sort(predicted, axis=1)
                if c == 0:
                    unweighted = ranked_set
                else:
                    changed[te] = np.any(ranked_set != unweighted, axis=1)[qidx]
            for i, t in enumerate(te):
                out[t, c] = gain[t] * len(set(predicted[qidx[i]]) & set(prescriptions[t]))
        a, b = out[te].mean(0)
        print(f"{f+1}  {len(te)}  {a:.8f}  {b:.8f}  {b-a:+.8f}")
    assert np.isfinite(out).all()
    a, b = out.mean(0)
    print(f"全体  {len(out)}  {a:.8f}  {b:.8f}  {b-a:+.8f}")
    if details:
        delta = out[:, 1] - out[:, 0]
        print(f"升分 {(delta > 0).sum()}  降分 {(delta < 0).sum()}  "
              f"推荐集合变化 {changed.sum()}  其中得分不变 {(changed & (delta == 0)).sum()}")
        print(f"各折多症状记录中未见组合占比的中位数 {np.median(unseen_rates):.2%}")
        for label, mask in [("已见", multi & seen), ("未见", multi & ~seen)]:
            print(f"多症状{label}组合  {mask.sum()} 条  加权检索 F1@5 {out[mask, 1].mean():.5f}")
    return a, b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="包含 data/ 的目录（默认 %(default)s）")
    parser.add_argument("--details", action="store_true", help="同时输出报告中的处方长度和分组统计")
    args = parser.parse_args()
    data = args.data_dir / "data"
    for name in ("train_interactions.csv", "user_features.csv", "symptoms.csv", "items.csv"):
        if not (data / name).is_file():
            parser.error(f"未找到 {data / name}，请用 --data-dir 指定包含 data/ 的数据包根目录。")
    labels = defaultdict(set)
    for row in read_rows(data/"train_interactions.csv"):
        labels[int(row["user_id"])].add(int(row["item_id"]))
    x = {int(r["user_id"]): tuple(sorted(json.loads(r["symptom_ids"])))
         for r in read_rows(data/"user_features.csv") if int(r["user_id"]) in labels}
    ids = sorted(labels)
    symptoms = [x[t] for t in ids]
    prescriptions = [tuple(sorted(labels[t])) for t in ids]
    assert len(ids) == 27012 and len(set(prescriptions)) == 21151
    table1(data, symptoms, prescriptions, args.details)
    for grouped in [False, True]:
        evaluate(symptoms, prescriptions, grouped, args.details)


if __name__ == "__main__":
    main()

