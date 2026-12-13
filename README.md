# MolBridge

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## 模型如何计算

1. RDKit 将分子转成原子特征和带自环的化学键图。75 维特征依次表示元素、度、隐式价、形式电荷、自由基电子、杂化、芳香性及氢数。每个分子保留全部原子，缓存原子特征与非零化学键坐标。数据加载器按药对紧凑拼接，返回 `pairs, labels`。
2. `model(batch)` 分别组装两侧分子的化学键图。沿用 OPT-000/3 的原子编码和三轮 MGRM，两侧共用参数。初始编码和每轮输出都保留为单独的原子表示。
3. 将每侧的尺度和原子展平为一条序列。两个方向共用多头交叉注意力，以本侧序列作为 Query，以对侧序列作为 Key 和 Value。
4. 默认给交叉注意力加一条残差连接，将每个位置进入注意力层前的表示 `h` 与对应的注意力输出 `z` 相加。分别对两侧的真实原子和尺度求和，按输入顺序拼接两个分子向量后分类。

在 [config.yml](config.yml) 中，默认使用 `model.cross_attention_scales: all`，允许任意尺度配对。`same` 只允许同尺度配对。读出方式由 `model.cross_attention_readout` 控制。

| 实验 | 读出配置 | 每侧分子向量 |
|---|---|---|
| INV-002/OPT-001/1 | `sum` | `sum(z)` |
| INV-002/OPT-001/2 | `product` | `sum(h * z)` |
| INV-002/OPT-001/3 和 OPT-002/1 | `residual` | `sum(h + z)` |

### INV-002/OPT-002/1 · 逐层局部结构监督

训练时，第 1～3 轮在交叉注意力之前的原子表示分别预测最短距离恰好为 1、2、3 跳的元素计数。每个原子只计一次，空邻域的目标全为零。两个分子共用辅助头，三轮共用线性投影，每轮有独立偏置。第 0 轮仅参与原有 DDI 计算。

每个原子先累加 44 个元素的 Smooth L1 损失（β = 1），再对两侧全部真实原子和三轮取平均。总损失为 `DDI 分类损失 + training.structure_weight × 结构损失`。默认权重为 0.1，设为 0 或省略该字段可关闭辅助监督，复用上表中的 OPT-001 配置。验证、测试和普通的 `model(batch)` 调用仅计算 DDI 预测。

旧配置和旧权重未指定读出方式时沿用 `sum`。单药对可用 `DrugPairBatch.from_pairs([(drug1, drug2)])` 打包。

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图和逐跳元素计数 | [molecule.py](method/data/molecule.py) |
| 按药对拼接原子与键坐标、记录药对边界 | [pair.py](method/data/pair.py) |
| 读取药对 CSV、从缓存取图并组批 | [dataset.py](method/data/dataset.py) |
| 加载分子缓存、构图并写回新分子 | [cache.py](method/data/cache.py) |
| 分子内编码、多尺度交叉注意力、分类和结构预测头 | [model.py](method/model.py) |
| 训练、选模与重评 | [train.py](method/train.py) |
| 计算评价指标、保存逐药对预测 | [metrics.py](method/metrics.py) |

## 安装与运行

需要 Python 3.10 或更新版本。在项目自己的环境中安装适合机器驱动和 GPU 的 PyTorch，再安装其余依赖。使用 RTX 5090 时选用支持 Blackwell 的构建。安装渠道可查阅 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py --dataset Deng --fold 0
```

默认参数在 [config.yml](config.yml)。直接执行 `python main.py` 会训练配置指定的数据集和全部折。可用 `--config path/to/config.yml` 指定配置，配置中的数据及输出目录相对于该文件。按药对在批内动态补齐，显存受两侧最长分子和尺度数量影响，可调整 `training.batch_size`。

训练和重评在组建数据集前准备单分子缓存，默认保存在 `data/molecule_cache.pt`，自定义 `data_root` 时随数据目录移动。第 2 版缓存包含分子图和逐跳元素计数，药对及 DDI 标签仍从各划分的 CSV 读取。首次遇到旧缓存或 RDKit 版本变化时，自动重建本次用到的分子。后续只补充新增分子。

```bash
python main.py --dataset inductive --fold 0 --device cuda:0
python main.py --evaluate runs/<运行目录>/fold-0/best.pt --device cpu
```

在原运行目录旁重评时，默认读取 `run.json` 记录的数据目录。移动数据后可以用 `--config` 指定新位置。权重旁有 `split_hashes.json` 时，程序会先核验全部测试文件。单独复制的权重也可通过配置指定数据，实际读取的 SHA-256 会写入 `metrics.json`。

## 默认训练配置（C24）

默认在 Deng 的五次预设划分上训练 INV-002/OPT-002/1，使用 FP32、seed 42、AdamW，batch size 512、学习率峰值 0.005、weight decay 0.01、梯度裁剪最大范数 1.0，总计 200 轮，早停关闭（`patience: 0`）。直接运行 `python main.py` 即可使用该配置。

学习率在每轮训练前设置。沿用 C24 搜索脚本的实际时序：第 1–5 轮从 0.001 线性升至 0.005，第 6 轮仍为 0.005，之后余弦下降，第 200 轮为 0。`warmup_epochs` 控制预热轮数，`clip_norm` 控制每批更新前的梯度裁剪。开启早停时，学习率仍按 `epochs` 的完整预算调度。

## 结果与历史版本

`history.csv` 记录训练总损失、DDI 损失和未加权的结构损失，`val_loss` 只统计 DDI 损失。

每次训练创建单独的 `runs/` 子目录。每折只用验证集 Macro-F1 选模，同分保留较早轮次。测试读取保存的 `best.pt`。Deng 和 Ryu 评估 test，inductive 分别评估 s1 和 s2。每次独立重评在权重旁新建 eval 目录。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。运行目录的 `config.yml` 保存实际生效的配置。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

本分支以 [INV-002/OPT-001/3 残差读出](https://github.com/angelfacedac/MolBridge/commit/b4e42132ba10d543307d17a084e06291bcbce4b1) 为代码起点。旧模型的结果可通过历史提交和运行配置查看。
