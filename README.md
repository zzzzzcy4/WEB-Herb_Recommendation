# 中药处方推荐

根据患者的症状集合，从 805 味中药中推荐 5 味。模型结合相似处方检索、多模型排序和低频单症状分层重排，在课程平台官方测试集上的宏平均 F1@5 为 **0.193314**。该成绩来自平台回执，官方测试标签未公开。

## 单目录复现

本项目已包含训练和预测所需的全部 7 份输入。复制或解压整个 `Herb_Recommendation/` 文件夹后，进入该目录即可运行。文件夹可重命名，两个脚本都按自身位置定位数据，无需另行下载特征或配置同级目录。

```text
Herb_Recommendation/
├── main.py
├── requirements.txt
├── data/
│   ├── items.csv
│   ├── symptoms.csv
│   ├── user_features.csv
│   ├── train_interactions.csv
│   └── test.csv
├── features/
│   ├── symptom_bge.npz
│   └── herb_bge.npz
├── experiments/
│   └── ablation.py
└── ...                          # 其他模型模块及说明文件
```

以下命令均在项目根目录运行。仅当数据另行存放时，才需要向脚本传入 `--data-dir`，指向包含 `data/` 和 `features/` 的目录。显式传入的相对路径以当前工作目录为准。

## 训练与推理

完整训练需要 Python 3.11 和支持 CUDA、BF16 的 NVIDIA 显卡。原实验环境为 Windows、Python 3.11.14、PyTorch 2.1.1+cu121、RTX 4060 Laptop GPU。

```bash
python -m pip install -r requirements.txt
python main.py --check-data
python main.py
```

`--check-data` 在 CPU 上核验 7 份文件的 SHA-256 及数据结构。正常情况下会显示 27,012 条训练记录、6,753 条测试记录和 805 味药。请保留原始文件的编码和换行符。

`python main.py` 会再次核验数据，从头训练并推理，无需历史预测或已训练的权重。默认输出到项目下的 `output/`，重复运行会覆盖同名文件。若希望保留上一次的输出，可指定新目录。

```bash
python main.py --output-dir "output/run_01"
```

| 默认输出 | 内容 |
| --- | --- |
| `output/submission.csv` | 6,753 条测试记录，每行含 `user_id` 和由 5 个不同药物编号组成的 `item_ids` |
| `output/scores.npz` | 病例编号 `ids` 和形状为 6,753 × 805 的得分矩阵 `scores`，顺序与 CSV 一致 |

## 校验提交文件

训练结束时自动校验，也可以直接检查已有 CSV，无需启动 GPU 训练。将下方路径替换为待检查的文件即可。

```bash
python main.py --verify output/submission.csv
```

校验包括病例覆盖、编号唯一性、药物合法性与互异性，以及 1,663 种症状集合各自的预测顺序是否一致。最后比对课程平台原始提交文件的 SHA-256。

```text
faa129bc3ef2b4a9e6a435b427757099d62b954f67ca9677d8b65fed49e6d59c
```

校验通过表示文件与原始提交逐字节一致。本地无法直接计算官方测试集得分。不同 GPU、CUDA 或数学库版本可能影响排序，另存 CSV 也可能改变编码或换行符。校验失败时程序保留已生成的文件供排查。

## 复现报告中的检索消融实验

[消融脚本](experiments/ablation.py) 仅需 Python 3.11 和 NumPy，使用官方训练记录，可在 CPU 上独立运行。脚本将结果打印到终端，不写入模型输出目录。

```bash
python experiments/ablation.py
python experiments/ablation.py --details
```

默认输出表 1 的单症状用药排序和表 2 的检索消融结果。`--details` 额外输出平均处方长度、每次命中的平均收益、升降分与换药例数、各折未见组合占比的中位数，以及已见和未见多症状组合的折外 F1@5。

表 2 固定 Jaccard 相似度指数为 8，分别按记录随机分折和按完整处方分组，使用随机种子 2026 做五折验证。每折只用其余四折构建检索库，再汇总所有验证记录的得分。

| 分折方式 | 等权投票 | 收益加权 | 加权后变化 |
| --- | ---: | ---: | ---: |
| 按记录随机 | 0.24614 | 0.24599 | −0.00015 |
| 按整方分组 | 0.22638 | 0.22402 | −0.00236 |

上述结果仅反映检索模块在训练集上的折外表现。脚本不运行完整模型，也不涵盖报告表 4 的两阶段重排实验。

## 模型与代码

| 模块 | 功能 |
| --- | --- |
| [main.py](main.py)、[records.py](records.py)、[pipeline.py](pipeline.py) | 数据校验、训练调度、分层预测和生成提交文件 |
| [voters.py](voters.py)、[retrieval.py](retrieval.py) | 以种子 4217 构建 90% 训练记录检索库，另建全量库，融合检索、语义核岭回归和神经网络得分 |
| [views.py](views.py)、[reverse.py](reverse.py) | 症状关系建模、语义表示和反向处方检索 |
| [dense.py](dense.py)、[cross.py](cross.py)、[conditional.py](conditional.py) | MLP、DCN-V2、DeepFM 和条件收益模型 |
| [shift.py](shift.py)、[combine.py](combine.py)、[ranking.py](ranking.py) | 处方分布校正、模型融合和前五名边界重排 |
| [evidence.py](evidence.py)、[rare.py](rare.py) | 统计特征、症状名称分组和低频单症状模型 |

低频重排的支持度统计包含该症状的所有训练记录。支持度不超过 5 时，合并两次独立训练的全局模型预测。支持度为 6 至 29 时，联合使用启用和禁用名称分组的单症状模型。其余记录保持原推荐集合。

本项目包含课程数据和预计算向量，仅供课程复现。请按课程要求控制访问范围。原始预测文件和历史提交记录未随项目分发，训练后可在本地生成预测文件。
