# MolBridge

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## INV-004/OPT-001/1 · 多尺度子结构配对

使用 [local.yml](local.yml)。两个分子独立沿化学键传播，分别保留第 0～3 轮的所有真实原子表示。对含 n 和 m 个原子的药对，分类器按 CSV 左右顺序处理全部 16nm 个局部配对。训练时每个配对都用药对标签计算交叉熵，先在药对内平均，再对药对平均。

[局部分类器](method/local_pairs.py) 将第一层拆为左右投影，广播相加后经过 ReLU、LayerNorm、Dropout 和输出层。每个原子保留四个尺度，只有同一药对的真实原子参与配对。训练和推理都按 CSV 行序分块，局部分类头无补位。

- 每块最多处理 `model.block_size` 个真实局部配对，若单个药对超过该值，就独占一块。每块立即反传至左右投影，最后整批反传至共享编码器，统一裁剪并更新一次。
- 验证与测试按每个药对的真实配对数分别聚合。选定规则后只计算该规则需要的得分。
- 分类头移除补位后，Dropout 的采样顺序和浮点累加顺序都会改变。同一随机种子下，模型初始权重相同，训练轨迹可能不同。比较训练配置时应统一使用同一版实现。

**第 0 折搜索**只读取训练和验证集。每个峰值学习率训练一次，每轮同时评估四种推理方式。A 取原始 logits 的均值。B、C、D 先用局部对数概率减去本折训练集的类别对数频率，再按类别分别取均值、最大值或最高 10 项的均值。

```bash
# 顺序完成四个学习率。只跑其中一个时加 --lr，例如 --lr 0.001。
python main.py --search --device cuda:0
```

每次训练输出一个目录，包含 `validation.json` 和 `fold-0/best-A.pt` 至 `best-D.pt`。[选模程序](method/local_experiment.py) 在 16 种组合中按验证 Macro-F1 选优，分数相同时依次优先较早的轮次、较小的学习率、A～D 顺序靠前的规则。

**固定配置后评估**时传入上述四个运行目录。第 0 折直接复用入选权重，其他折用相同学习率与聚合方式各自训练、按本折验证集选权重。可用 `--fold` 指定要完成的折。新目录中的 `selection.json` 保存选择依据，`summary.json` 汇总逐折指标、均值和样本标准差。

```bash
python main.py --finish "$RUN1" "$RUN2" "$RUN3" "$RUN4" --device cuda:0
python main.py --evaluate "$RESULT/fold-0/best.pt" --device cpu
```

## INV-004/OPT-001/2 · 固定打乱分子图

沿用 [local.yml](local.yml) 的模型和训练设置。每套映射从头训练一次，固定 Deng 第 0 折、训练种子 42、峰值学习率 0.01 和方式 B。每次只运行指定的映射，按验证 Macro-F1 选择测试权重。

```bash
# 映射种子可取 1、2、3，与 INV-003/OPT-002/1 一致。
python main.py --graph-shuffle-seed 1 --device cuda:0
python main.py --evaluate "$RUN/fold-0/best.pt" --device cuda:0
```

[映射](method/data/graph_shuffle.py) 对所有参与 Deng 药对的药物做一一替换，排除原地不动和两药互换。两侧、各划分都按同一映射取完整分子图。预测 CSV 保留原药对和标签。运行目录在 `runs/INV-004-OPT-001-2/` 下，`graph_mapping.json` 记录原 SMILES 到替代 SMILES 的对应关系。单独重评直接读取权重内保存的映射。

**对照分析。** 对 /1 和三套映射各自的入选权重分别运行下列命令，可分机器执行。使用相同的 Deng 数据，核对报告中的划分哈希和共同测试行号一致后再比较。

```bash
python -m method.local_analysis "$RUN/fold-0/best.pt" --device cuda:0
```

权重旁的 `analysis-*/summary.json` 保存完整测试集的全尺度及 16 种尺度组合结果。另按各组实际训练图统计第 3 阶独有（U）和共享（S）子结构，只在四组共同满足抽样条件的药对上比较 UU、US、SU、SS。每侧各抽一个 U 和一个 S，重复 20 次。报告包含逐次指标、均值和样本标准差，`UU-SS` 为每次得分之差，乘 100 得到百分点。

## INV-001/OPT-000 基线

1. RDKit 将分子转成原子特征和带自环的化学键图。75 维特征依次表示元素、度、隐式价、形式电荷、自由基电子、杂化、芳香性及氢数。每个分子保留全部原子，缓存原子特征与非零化学键坐标。数据加载器按药对紧凑拼接，返回 `pairs, labels`。
2. `model(batch)` 将两个分子的化学键图放在同一张块对角矩阵中。默认关闭学习图，两个分子共享参数，各自沿化学键传播。单个药对也可用 `DrugPairBatch.from_pairs([(drug1, drug2)])` 打包。
3. 三层 MGRM 每层先做 `Z = LayerNorm(H + A @ H)`，再做 `LayerNorm(Z + FFN(Z))`。每个原子的初始表示和三层输出相加，得到四个尺度的汇总表示。
4. 分别对两个分子的真实原子求和，得到 `r1` 和 `r2`。默认按 CSV 的 `smile_1`、`smile_2` 顺序拼接后分类。交换输入顺序会交换向量的前后两半，预测可能改变。

在 [config.yml](config.yml) 中保持 `model.use_learned_graph: false`，用 `model.pair_readout` 切换读出方式。

| 实验 | pair_readout | 分类器输入 | 默认维度 |
|---|---|---|---:|
| INV-001/OPT-000/3 | `sum` | `r1 + r2` | 256 |
| INV-001/OPT-000/4（默认） | `concat` | `torch.cat((r1, r2), dim=-1)` | 512 |

按默认维度，拼接使分类器第一层增加 65,536 个权重。旧配置或权重缺少 `pair_readout` 时沿用 `sum`。复跑完整 C24 时使用 `use_learned_graph: true` 和 `pair_readout: sum`。

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图 | [molecule.py](method/data/molecule.py) |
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

## 基线训练配置（C24）

默认用 OPT-000/4 训练 Deng 的五次预设划分，使用 FP32、seed 42、AdamW，batch size 512、学习率峰值 0.005、weight decay 0.01、梯度裁剪最大范数 1.0，总计 200 轮，早停关闭（`patience: 0`）。直接运行 `python main.py` 即可使用该配置。

学习率在每轮训练前设置。沿用 C24 搜索脚本的实际时序：第 1–5 轮从 0.001 线性升至 0.005，第 6 轮仍为 0.005，之后余弦下降，第 200 轮为 0。`warmup_epochs` 控制预热轮数，`clip_norm` 控制每批更新前的梯度裁剪。开启早停时，学习率仍按 `epochs` 的完整预算调度。

## 结果与历史版本

每次训练创建单独的 `runs/` 子目录。每折只用验证集 Macro-F1 选模，同分保留较早轮次。测试读取保存的 `best.pt`。Deng 和 Ryu 评估 test，inductive 分别评估 s1 和 s2。每次独立重评在权重旁新建 eval 目录。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。运行目录的 `config.yml` 保存命令行覆盖后实际生效的配置。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

本版保留原论文的联合建图和 MGRM。实验使用完整分子、LayerNorm 分类头和上述验证集选模规则，从头训练并用本版生成的 `best.pt` 重评。历史配置和实验分支可通过 Git 查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
