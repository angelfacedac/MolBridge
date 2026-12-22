# MolBridge · INV-004/OPT-004/1

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## 当前实验如何切分分子

以 INV-001/OPT-000/4 为预测器。一个药对共用 **4 条** 删边额度，第一步就可以停止。只屏蔽桥边两个方向的消息，保留环内边、自环、原始原子特征和所有连通分量。删桥不会打断环，所以每个分子只需从缓存的化学键图提取一次桥边。

1. **策略选边。** 两层 MGRM 将第 0～2 轮表示相加，按分子对真实原子取均值。停止网络读取两侧均值之和、逐维绝对差、已删数量占上限的比例。边打分网络读取两个端点表示之和、逐维绝对差和对侧分子均值。
2. **更新图。** 先决定是否停止。若继续，从左右两侧剩余桥边中选一条，切断后重新编码。训练策略时按概率采样，训练预测器和评估时若停止概率达到 0.5 就停止，否则选择得分最高的边。无桥可删或达到上限时自动结束。
3. **预测。** 预测器另用三层 MGRM，每层先算 `Z = LayerNorm(H + A @ H)`，再算 `LayerNorm(Z + FFN(Z))`。分别对两侧所有原子的第 0～3 轮表示求和，按 CSV 输入顺序拼接两个 256 维向量后分类。

[config.yml](config.yml) 中的 `policy.model.max_cuts` 控制药对总额度。设 `policy: null` 可单独训练完整图基线。分子缓存格式与基线一致。

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图 | [molecule.py](method/data/molecule.py) |
| 按药对拼接原子与键坐标、记录药对边界 | [pair.py](method/data/pair.py) |
| 读取药对 CSV、从缓存取图并组批 | [dataset.py](method/data/dataset.py) |
| 加载分子缓存、构图并写回新分子 | [cache.py](method/data/cache.py) |
| MGRM 和预测器 | [model.py](method/model.py) |
| 策略网络、停止和逐步删边 | [policy.py](method/policy.py) |
| 完整图、等量随机删边及切分统计 | [cut_analysis.py](method/cut_analysis.py) |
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

## 交替训练与选模

快速验证用 `python main.py --dataset Deng --fold 0`。预测器沿用 C24 的 200 轮设置，FP32、seed 42、batch size 512、峰值学习率 0.005。策略使用 64 维原子表示、256 维 FFN、零 Dropout，峰值学习率 0.001。两套 AdamW 优化器各自预热 5 轮后余弦衰减，权重衰减 0.01，梯度裁剪上限 1.0，默认关闭早停。

- 第 1～20 轮只训练完整图预测器。
- 第 21～200 轮每轮遍历两次训练集。先冻结预测器并关闭 Dropout，逐药对计算收益 `R = CE(完整图) − CE(切分图)`。策略损失为 `−R × 路径对数概率` 的批均值，计入主动停止。再冻结策略，在贪心切分图上训练预测器。
- 从第 21 轮起按验证 Macro-F1 选模，同分保留首次。每折 `best.pt` 同时保存两套网络的参数。独立重评时自动恢复两者。

## 如何读结果

`history.csv` 中的 `sample_reward` 和 `sample_cuts` 为训练时每个药对的平均采样收益和删边数。测试时使用选中的同一个预测器，Deng 每折输出以下文件。

| 文件 | 内容 |
|---|---|
| `metrics.json`、`test_predictions.csv` | 策略删边的测试指标及逐药对预测和概率 |
| `test_controls.json` | 策略、保留完整图、随机删边三组指标，以及停止率、删边数、连通分量大小和换配对后切分位置变化的统计 |
| `test_cuts.jsonl` | 按测试集行序记录两侧切断的键和分量大小，端点为每个分子内部从 0 开始的规范化原子编号 |

随机组按每个药对左右各自的删边数无放回抽取，重复 10 次，每次在完整测试集上计算指标，再汇总均值和样本标准差。直接停止率仅统计起初有桥可删的药对。单原子分量占比以切分后的全部连通分量为分母。完整图对照复用同一预测器，独立训练的 OPT-000/4 需要单独对比。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。运行目录的 `config.yml` 保存命令行覆盖后实际生效的配置。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

历史实现可在 Git 中查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
