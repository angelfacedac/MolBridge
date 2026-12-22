# MolBridge · INV-004/OPT-004/2

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## 当前实验如何切分分子

预测器沿用 INV-001/OPT-000/4。两种药共用一次选边，只改变桥边两个方向的权重，保留全部原子、连通分量、环内边和自环。没有桥边的药对始终使用完整图，策略没有动作。

1. **选边。** 两层 MGRM 将第 0～2 轮表示相加。打分网络读取桥边两端原子表示之和、逐维绝对差和对侧分子的原子均值。两侧所有桥边一起做 Softmax，得到每条边的删除概率 `p`，没有 STOP。
2. **更新图。** 软删边把每条桥边两个方向的权重都设为 `1 − p`。硬删边从原图出发，只将选中的一条边双向置零。
3. **预测。** 预测器使用独立的三层 MGRM，每层计算 `Z = LayerNorm(H + A @ H)` 和 `LayerNorm(Z + FFN(Z))`。两侧分别对所有原子的第 0～3 轮表示求和，按 CSV 顺序拼接两个 256 维向量后分类。

[config.yml](config.yml) 默认使用 `policy.mode: soft_then_hard`。设 `policy: null` 可单独训练完整图基线。复跑 OPT-004/1 可直接使用该实验存档的配置。省略 `policy.mode` 或设为 `sequential` 时沿用原有的 STOP、逐步删边和交替训练。

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图 | [molecule.py](method/data/molecule.py) |
| 按药对拼接原子与键坐标、记录药对边界 | [pair.py](method/data/pair.py) |
| 读取药对 CSV、从缓存取图并组批 | [dataset.py](method/data/dataset.py) |
| 加载分子缓存、构图并写回新分子 | [cache.py](method/data/cache.py) |
| MGRM 和预测器 | [model.py](method/model.py) |
| 桥边打分、软删边与硬删边 | [policy.py](method/policy.py) |
| 五组推理对照与切分统计 | [cut_analysis.py](method/cut_analysis.py) |
| 训练、选模与重评 | [train.py](method/train.py) |
| 计算评价指标、保存逐药对预测 | [metrics.py](method/metrics.py) |

## 安装与运行

需要 Python 3.10 或更新版本。在项目自己的环境中安装适合机器驱动和 GPU 的 PyTorch，再安装其余依赖。使用 RTX 5090 时选用支持 Blackwell 的构建。安装渠道可查阅 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py --dataset Deng --fold 0
```

默认参数在 [config.yml](config.yml)。直接执行 `python main.py` 会训练配置指定的数据集和全部折。可用 `--config path/to/config.yml` 指定配置，配置中的数据及输出目录相对于该文件。按药对在批内动态补齐，显存主要受最长药对影响，可调整 `training.batch_size`。

训练和重评在组建数据集前准备单分子缓存，默认保存在 `data/molecule_cache.pt`，自定义 `data_root` 时随数据目录移动。已有分子直接读取，新分子构图后合并写回。缓存只含分子输入，药对及标签仍从各划分的 CSV 读取。原子编码版本或 RDKit 版本改变时，会重建本次用到的分子。

```bash
python main.py --dataset inductive --fold 0 --device cuda:0
python main.py --evaluate runs/<运行目录>/fold-0/best.pt --device cpu
```

在原运行目录旁重评时，默认读取 `run.json` 记录的数据目录。移动数据后可以用 `--config` 指定新位置。权重旁有 `split_hashes.json` 时，程序会先核验全部测试文件。单独复制的权重也可通过配置指定数据，实际读取的 SHA-256 会写入 `metrics.json`。

## 两阶段训练与选模

快速验证用 `python main.py --dataset Deng --fold 0`。默认 FP32、seed 42、batch size 512、AdamW、权重衰减 0.01、每个网络的梯度裁剪上限 1.0。策略使用 64 维原子表示、256 维 FFN、零 Dropout。每阶段独立预热 5 轮再余弦衰减，默认关闭早停。

- **第 1～100 轮**用软删边的 DDI 交叉熵同时更新预测器和策略，峰值学习率分别为 0.005 和 0.002。验证也用软删边，只记录曲线。
- **第 101～200 轮**继承第 100 轮的两套权重，冻结预测器并关闭其 Dropout。重建策略优化器，峰值学习率 0.002。逐药对采样一条桥边，计算 `R = CE(完整图) − CE(硬删边图)`。策略损失为 `−R × log p` 的批均值，奖励不回传梯度。
- **选模**只看强化学习阶段的验证集 Macro-F1，固定切断最高分桥边，同分保留首次。每折 `best.pt` 保存冻结预测器、预训练结束时的策略和验证集选中的策略。

## 如何读结果

`history.csv` 分阶段记录训练。强化学习期间预测器学习率与训练损失留空，`sample_reward` 和 `sample_cuts` 是每个药对的平均采样收益和删边数。选模完成后才进行测试。

| 文件 | 内容 |
|---|---|
| `val_pretrain.jsonl`、`test_pretrain.jsonl` | 按原始行序记录预训练策略的候选数、最大删除概率和熵（自然对数）。无桥时后两项为空 |
| `metrics.json`、`test_predictions.csv` | 强化学习后硬删边的测试指标、逐药对预测和概率 |
| `test_controls.json` | 完整图、预训练软删边与硬删边、强化学习硬删边、随机硬删边，以及相对完整图的错转对和对转错数量 |
| `test_cuts.jsonl` | 强化学习后切断的键和分量大小，端点为各分子内部从 0 开始的规范化原子编号 |

五组复用同一个预训练预测器。重点对比 `pretrain_hard` 和 `policy` 的 Macro-F1。随机组从药对全部桥边均匀抽一条，独立重复 100 次。每次先在整个测试集计算指标，再汇总均值和样本标准差。旧版 OPT-004/1 仍按左右两侧各自的删边数抽样，重复 10 次。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。运行目录的 `config.yml` 保存命令行覆盖后实际生效的配置。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

历史实现可在 Git 中查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
