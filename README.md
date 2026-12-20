# MolBridge

本分支默认运行 **INV-003/OPT-001/1**，检查仅凭药物身份能否预测 Deng 的 65 类 DDI 事件。输入沿用 `data/Deng/{fold}/{train,val,test}.csv`，列名为 `smile_1,smile_2,label`，标签从 0 开始。

## 仅用药物 ID 预测

1. [数据加载](method/data/dataset.py)只用本折训练集两列 SMILES 去重、排序，从 1 开始编号。SMILES 只作为药物标识，不解析结构或读写分子图缓存。验证和测试时未见的药物映射为 0，保留全部样本。
2. [DrugIDModel](method/model.py) 接收形状为 `[批大小, 2]` 的整数 ID。两侧共享一张可学习的 256 维嵌入表，第 0 行固定全零。用 `model.pair_readout` 选择如何合并两个向量。
3. [训练和重评](method/train.py)用分类交叉熵联合更新嵌入和分类头。每折的 `best.pt` 同时保存权重和训练集的 `drug_ids` 映射，重评直接恢复原编号。

| 实验 | `model.pair_readout` | 分类器输入 | 交换两种药物 |
|---|---|---|---|
| INV-003/OPT-001/1 | `sum`（默认） | 两向量相加，256 维 | 推理结果不变 |
| INV-003/OPT-001/2 | `concat` | 按输入顺序拼接，512 维 | 推理结果可能改变 |

运行拼接版时，将 [config.yml](config.yml) 中的 `pair_readout` 改为 `concat`。分类器隐藏层仍为 256 维。重评从权重中恢复读出方式，旧权重默认使用求和。

需要复跑 [INV-001/OPT-000/3](https://github.com/angelfacedac/MolBridge/commit/91419b94fa4a370c2b193e3574734a6d63a6b4d1) 时，在配置副本中移除 ID 模型专用的 `model.pair_readout`，设置 `model.name: molbridge` 和 `model.use_learned_graph: false`，保留其余默认设置。此路径使用 RDKit 和单分子缓存，在带自环的化学键图上传播三轮，将两种药第 0～3 轮的全部原子向量求和后分类。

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
