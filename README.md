# MolBridge

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## INV-003/OPT-002/1 · 固定打乱药物与分子图的对应关系

本分支默认使用 INV-001/OPT-000/3 的纯化学键图和求和读出。为 Deng 中实际参与药对的 570 种药物各分配一张其他药物的完整分子图，每张图使用一次，排除两药互换。只改变从缓存查到的图，保留原始药对、标签和预测 CSV 顺序。

映射由 `drug_listxiao.csv` 和 `newddixiao-1.csv` 的药物 ID 确定范围，按原始 SMILES 排序后独立打乱。用 `--graph-shuffle-seed 1`、`2`、`3` 分别运行，每次使用一套映射。相同种子下，单独启动各折也会使用相同映射。训练种子始终为 42。

```bash
python main.py --dataset Deng --graph-shuffle-seed 1 --fold 0
```

默认 `datasets.Deng.graph_shuffle_seed` 为 1，设为 `null` 可恢复真实分子图。训练目录的 `graph_mapping.json` 保存原始 SMILES 到替代图 SMILES 的对应关系。独立重评直接读取 `best.pt` 内的映射，无需指定种子。

## 模型如何计算

1. RDKit 将分子转成原子特征和带自环的化学键图。75 维特征依次表示元素、度、隐式价、形式电荷、自由基电子、杂化、芳香性及氢数。每个分子保留全部原子，缓存原子特征与非零化学键坐标。数据加载器按药对紧凑拼接，返回 `pairs, labels`。
2. `model(batch)` 根据药对边界在计算设备上生成稠密输入。默认关闭学习图，两种药物各自在带自环的化学键图上传播。
3. 三层 MGRM 共用这张图。每层先做 `LayerNorm(H + A @ H)`，再做 `LayerNorm(Z + FFN(Z))`。将初始表示和各层输出相加，然后对真实原子求和。分类头用 LayerNorm 对每个药对的特征做归一化，尾批只有一个药对也可以训练。

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图 | [molecule.py](method/data/molecule.py) |
| 固定打乱药物与分子图的对应关系 | [graph_shuffle.py](method/data/graph_shuffle.py) |
| 按药对拼接原子与键坐标、记录药对边界 | [pair.py](method/data/pair.py) |
| 读取药对 CSV、从缓存取图并组批 | [dataset.py](method/data/dataset.py) |
| 加载分子缓存、构图并写回新分子 | [cache.py](method/data/cache.py) |
| 将两种药组成联合图、传播消息并分类 | [model.py](method/model.py) |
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

## 默认训练配置（C24）

默认训练 Deng 的五次预设划分，使用 FP32、seed 42、AdamW，batch size 512、学习率峰值 0.005、weight decay 0.01、梯度裁剪最大范数 1.0，总计 200 轮，早停关闭（`patience: 0`）。直接运行 `python main.py` 即可使用该配置。

学习率在每轮训练前设置。沿用 C24 搜索脚本的实际时序：第 1–5 轮从 0.001 线性升至 0.005，第 6 轮仍为 0.005，之后余弦下降，第 200 轮为 0。`warmup_epochs` 控制预热轮数，`clip_norm` 控制每批更新前的梯度裁剪。开启早停时，学习率仍按 `epochs` 的完整预算调度。

## 结果与历史版本

每次训练创建单独的 `runs/` 子目录，`config.yml` 保存命令行覆盖后实际生效的配置。每折只用验证集 Macro-F1 选模，同分保留较早轮次。测试读取保存的 `best.pt`。Deng 和 Ryu 评估 test，inductive 分别评估 s1 和 s2。每次独立重评在权重旁新建 eval 目录。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

本版保留原论文的联合建图和 MGRM。实验使用完整分子、LayerNorm 分类头和上述验证集选模规则，从头训练并用本版生成的 `best.pt` 重评。历史配置和实验分支可通过 Git 查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
