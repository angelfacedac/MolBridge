# MolBridge

本分支实现 OPT-005/1 和 OPT-005/2，根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## 模型如何计算

1. RDKit 将分子转成原子特征和带自环的化学键图。75 维特征依次表示元素、度、隐式价、形式电荷、自由基电子、杂化、芳香性及氢数。每个分子保留全部原子，缓存原子特征与非零化学键坐标。数据加载器按药对紧凑拼接，返回 `pairs, labels`。
2. `model(batch)` 分别组装并编码两侧药物。单个药对也可用 `DrugPairBatch.from_pairs([(drug1, drug2)])` 打包。两方向和各轮共用一套单头 Q/K 投影，每轮用接收侧状态和对侧发送状态打分，对真实发送原子做 Softmax，再用得到的边权加权求和。
3. 每层使用 OPT-000/3 的 MGRM。把带自环的化学键消息和跨药消息相加，每层先做 `Z = LayerNorm(H + 消息)`，再做 `H = LayerNorm(Z + FFN(Z))`。将初始表示和各层输出相加，对两侧的真实原子求和，再分类。

在 [config.yml](config.yml) 中用 `model.cross_propagation` 选择传播方式。

| 配置值 | 实验 | 跨药消息 |
|---|---|---|
| `independent` | OPT-005/1（默认） | A、B 分支分别跑完各轮。发送侧使用复用同轮 MGRM 得到的纯化学键表示。 |
| `joint` | OPT-005/2 | 每轮读取两侧轮初的联合状态，先算双向消息，再同步更新两侧。 |

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图 | [molecule.py](method/data/molecule.py) |
| 按药对拼接原子与键坐标、记录药对边界 | [pair.py](method/data/pair.py) |
| 读取药对 CSV、从缓存取图并组批 | [dataset.py](method/data/dataset.py) |
| 加载分子缓存、构图并写回新分子 | [cache.py](method/data/cache.py) |
| 组装两侧药物、跨药传播与分类 | [model.py](method/model.py) |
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

指定 `--dataset Deng_metabolism` 可运行代谢四分类。从 Deng 原有划分筛出 `[0, 8, 12, 38]`，依次映射为 `0–3`。权重记录数据来源和标签映射供重评使用。

训练和重评在组建数据集前准备单分子缓存，默认保存在 `data/molecule_cache.pt`，自定义 `data_root` 时随数据目录移动。已有分子直接读取，新分子构图后合并写回。缓存只含分子输入，药对及标签仍从各划分的 CSV 读取。原子编码版本或 RDKit 版本改变时，会重建本次用到的分子。

```bash
python main.py --dataset inductive --fold 0 --device cuda:0
python main.py --evaluate runs/<运行目录>/fold-0/best.pt --device cpu
```

在原运行目录旁重评时，默认读取 `run.json` 记录的数据目录。移动数据后可以用 `--config` 指定新位置。权重旁有 `split_hashes.json` 时，程序会先核验全部测试文件。单独复制的权重也可通过配置指定数据，实际读取的 SHA-256 会写入 `metrics.json`。

## OPT-005/2/AN-001 跨药边密度消融

在实验配置中设置 `model.cross_propagation: joint`，并将 `model.cross_edge_density` 设为
`0`、`0.01`、`0.05`、`0.2` 或 `0.5`。每个药对按 `model.cross_edge_seed` 固定随机边序，
按密度向上取整保留双向边。在每轮传播中，仅对保留的跨药邻居做 Softmax。
`0` 只传化学键消息，`1.0` 为 OPT-005/2 全连。手动打包稀疏档时，向
`DrugPairBatch.from_pairs` 传入与模型相同的 `cross_edge_density` 和 `cross_edge_seed`。

```bash
python -m method.topology --config config.yml --output topology.json
```

结构分析使用同一选边函数，默认在 Deng 的五个测试划分上统计五档和全连参照。JSON 中的
比例以 `0–1` 表示，按药对计算后取折内平均，同时记录空分母的药对数及折间样本标准差。
逐轮覆盖率反映相应传播轮数内能从对侧收到消息的原子比例。

## OPT-005/2/AN-002 逐轮 Top-K 选边

在实验配置中使用 `model.cross_propagation: joint` 和 `model.cross_edge_selection: topk`，
将 `model.cross_edge_density` 分别设为 `0.01`、`0.05`、`0.2`、`0.5`、`0.8`。
每轮先对全部真实候选邻居做 Softmax，再按双向权重的平均值选边。保留边使用各自方向的
原权重，同步更新两侧后再重新选边。

提供各折的 `best.pt` 可复算实际边集上的逐轮最短路、显式消息覆盖率和保留注意力权重和。

```bash
python -m method.topology --config config.yml --checkpoint runs/<运行目录>/fold-*/best.pt --device cuda:0 --output topology-topk.json
```

## 默认训练配置（C24）

默认在 Deng 的五次预设划分上训练 OPT-005/1，使用 C24 的 FP32、seed 42、AdamW、batch size 512、学习率峰值 0.005、weight decay 0.01 和梯度裁剪最大范数 1.0。每折训练 200 轮，早停关闭（`patience: 0`）。

学习率在每轮训练前设置。沿用 C24 搜索脚本的实际时序：第 1–5 轮从 0.001 线性升至 0.005，第 6 轮仍为 0.005，之后余弦下降，第 200 轮为 0。`warmup_epochs` 控制预热轮数，`clip_norm` 控制每批更新前的梯度裁剪。开启早停时，学习率仍按 `epochs` 的完整预算调度。

## 结果与历史版本

每次训练创建单独的 `runs/` 子目录。每折只用验证集 Macro-F1 选模，同分保留较早轮次。测试读取保存的 `best.pt`。Deng 和 Ryu 评估 test，inductive 分别评估 s1 和 s2。每次独立重评在权重旁新建 eval 目录。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

运行目录下的 `config.yml` 保存实际生效的传播方式、数据集、折号、设备和数据路径，可用 `python main.py --config runs/<运行目录>/config.yml` 复跑。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

OPT-000/3 的纯化学键基线使用 [91419b9](https://github.com/angelfacedac/MolBridge/commit/91419b94fa4a370c2b193e3574734a6d63a6b4d1) 和对应运行配置。
