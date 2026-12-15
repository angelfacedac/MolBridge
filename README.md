# MolBridge

## INV-003/OPT-003/1 · 单药事件频率

在本地 CPU 上评估 Deng 原有五次划分，也可加 `--fold 0` 只运行第 0 折。

```bash
python main.py --config frequency.yml
```

[频率法](method/frequency.py)仅用每折的 `train.csv` 统计每种药的 65 类事件频率，按类别相乘并归一化后预测 `test.csv`。两药没有共同事件时用两侧频率的均值，仅一侧已见时用该侧频率，两侧均未见时用训练集整体频率。最高分并列时先看训练集事件总数，再选较小的标签编号。

每次运行在 `runs/` 下新建目录，保存实际配置、五折均值和样本标准差（`summary.json`）、逐折指标和各规则使用次数（`fold-*/metrics.json`）、预测概率及输入文件哈希。无需验证集、训练或权重。未指定配置时仍运行原药物 ID 基线。

## INV-003/OPT-003/2 · 学习单药事件得分并相加

```bash
python main.py --config additive.yml
```

[AdditiveDrugScores](method/model.py) 为每种训练药物学习 65 个事件得分。两侧共享一张从零初始化的表，未见药物的得分始终为零。两行得分直接相加后送入交叉熵，评估时对 65 类做 Softmax。

默认用本地 CPU 跑 Deng 五次划分，可加 `--fold 0` 指定单折。峰值学习率为 0.02，每折训练 200 轮，使用验证 Macro-F1 首次最高的权重评估测试集。输出位于 `runs/INV-003-OPT-003-2/`。

## INV-003/OPT-001/1 · 仅用药物 ID 预测

1. [数据加载](method/data/dataset.py)只用本折训练集两列 SMILES 去重、排序，从 1 开始编号。SMILES 只作为药物标识，不解析结构或读写分子图缓存。验证和测试时未见的药物映射为 0，保留全部样本。
2. [DrugIDModel](method/model.py) 接收形状为 `[批大小, 2]` 的整数 ID。两侧共享一张可学习的 256 维嵌入表，第 0 行固定全零。两向量相加后送入与纯化学键图基线相同的分类头，交换输入顺序不改变评估结果。
3. [训练和重评](method/train.py)用分类交叉熵联合更新嵌入和分类头。每折的 `best.pt` 同时保存权重和训练集的 `drug_ids` 映射，重评直接恢复原编号。

需要复跑 [INV-001/OPT-000/3](https://github.com/angelfacedac/MolBridge/commit/91419b94fa4a370c2b193e3574734a6d63a6b4d1) 时，在配置副本中设置 `model.name: molbridge` 和 `model.use_learned_graph: false`，保留其余默认设置。此路径使用 RDKit 和单分子缓存，在带自环的化学键图上传播三轮，将两种药第 0～3 轮的全部原子向量求和后分类。

## 安装与运行

需要 Python 3.10 或更新版本。在项目自己的环境中安装适合机器驱动和 GPU 的 PyTorch，再安装其余依赖。使用 RTX 5090 时选用支持 Blackwell 的构建。安装渠道可查阅 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python main.py --dataset Deng --fold 0
```

默认参数在 [config.yml](config.yml)。直接执行 `python main.py` 会训练配置指定的数据集和全部折。可用 `--config path/to/config.yml` 指定配置，配置中的数据及输出目录相对于该文件。

```bash
python main.py --evaluate runs/<运行目录>/fold-0/best.pt --device cpu
```

在原运行目录旁重评时，默认读取 `run.json` 记录的数据目录。移动数据后可以用 `--config` 指定新位置。权重旁有 `split_hashes.json` 时，程序会先核验全部测试文件。单独复制的权重也可通过配置指定数据，实际读取的 SHA-256 会写入 `metrics.json`。

## 默认训练配置（C24）

默认训练 Deng 的五次预设划分，使用药物 ID 模型、FP32、seed 42、AdamW，batch size 512、学习率峰值 0.005、weight decay 0.01、梯度裁剪最大范数 1.0，总计 200 轮，早停关闭（`patience: 0`）。直接运行 `python main.py` 即可使用该配置。

学习率在每轮训练前设置。沿用 C24 搜索脚本的实际时序：第 1–5 轮从 0.001 线性升至 0.005，第 6 轮仍为 0.005，之后余弦下降，第 200 轮为 0。`warmup_epochs` 控制预热轮数，`clip_norm` 控制每批更新前的梯度裁剪。开启早停时，学习率仍按 `epochs` 的完整预算调度。

## 结果与历史版本

每次训练创建单独的 `runs/` 子目录。每折只用验证集 Macro-F1 选模，同分保留较早轮次。测试读取保存的 `best.pt`。Deng 和 Ryu 评估 test，inductive 分别评估 s1 和 s2。每次独立重评在权重旁新建 eval 目录。

`config.yml` 保存命令行覆盖后生效的数据集、折号、设备、路径和超参数，可用于复跑。`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

历史配置和实验分支可通过 Git 查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
