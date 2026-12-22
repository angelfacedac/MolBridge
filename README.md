# MolBridge · INV-004/OPT-004/7

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## 按药对选择桥边

预测器沿用 INV-001/OPT-000/4。策略从两个分子的桥边中逐步选择切分位置，最多删 4 条。每次只将选中桥边两个方向的权重置零，保留所有原子、连通分量、环内边和自环。

1. **选边。** 每步用两层 MGRM 重新编码当前图。STOP 得分来自两侧分子表示和已删边数。每条桥边的得分来自两端原子表示之和、逐维绝对差和对侧分子的原子均值。将 STOP 和两侧剩余桥边的原始得分拼在一起做一次 Softmax。若有 3 条桥边且所有动作同分，采样时每个动作的概率都是 25%。
2. **预测。** 独立的三层 MGRM 分别对两侧所有原子的第 0～3 轮表示求和，按 CSV 顺序拼接两个 256 维向量后分类。
3. **每一步评价全部动作。** 固定预测器，关闭 Dropout。从同一个当前图出发，每次只试删一条剩余桥边。即时收益为 `r(a) = CE(当前图) − CE(试删图)`，STOP 的收益为 0。按有效候选分块评分，每块最多包含一个训练批次大小的候选图。
4. **只采样一条路径。** 每步损失为 `−Σ p(a) r(a)`，仅动作概率参与反传。按原策略分布抽取一个动作，复用抽中图的损失作为下一步参照。抽到 STOP 仍保留本步损失。停止、无桥或达到上限时结束。各步损失先在药对内求和，再对批次取均值。

[config.yml](config.yml) 默认启用 /7。复跑 /1～/6 时可直接使用原运行目录中的配置。省略 `policy.objective` 或将其设为 `reinforce` 时，第一遍沿用采样路径的回合收益。复跑 /1～/5 还需省略 `policy.sample_for_predictor` 或设为 `false`。

| 实验 | 配置 |
|---|---|
| /1、/3 逐步删边 | `policy.mode: sequential`，省略 `positive_reward_scale` 或设为 1，预训练轮数由 `pretrain_epochs` 指定 |
| /2 软删边后固定切一条 | `policy.mode: soft_then_hard`，预训练 100 轮，移除 `positive_reward_scale` 和 `policy.model.max_cuts`。先用软边权联合训练，再冻结预测器，仅更新策略 |
| /4 逐步删边，正收益翻倍 | `policy.mode: sequential`，`policy.positive_reward_scale: 2.0` |
| /5 统一动作分布，训练预测器时贪心 | `policy.mode: unified_softmax`，`policy.sample_for_predictor: false` |
| /6 统一动作分布，训练预测器时重新采样 | `policy.mode: unified_softmax`，`policy.sample_for_predictor: true` |
| /7 每步评价全部动作 | 保留 /6 的两项设置，使用 `policy.objective: expected_immediate_reward` |
| 完整图基线 | `policy: null` |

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
| 分块试删与逐步期望收益 | [expected_reward.py](method/expected_reward.py) |
| 推理对照与切分统计 | [cut_analysis.py](method/cut_analysis.py) |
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

用 `python main.py --dataset Deng --fold 0` 在第 0 折运行 /7。默认 FP32、seed 42、batch size 512、AdamW、权重衰减 0.01、梯度裁剪上限 1.0。两套优化器从各自启用时开始预热 5 轮再余弦衰减，关闭早停。

- **第 1～20 轮**仅用完整图训练预测器，峰值学习率 0.005。
- **第 21～200 轮，第一遍更新策略。** 从完整图出发，每步计算所有可选动作的即时收益，按策略采样一个动作继续。策略峰值学习率默认 0.002。
- **第二遍更新预测器。** 固定刚更新的策略，从完整图重新采样。若第一步抽到 STOP，就用完整图训练。否则用切分后的图计算交叉熵，只更新预测器。第二遍采样使用独立的随机数生成器，每折用 `training.seed + 1` 初始化一次，避免额外抽样改变 Dropout 和数据打乱的随机序列。
- **验证与测试**始终贪心选择得分最高的动作，STOP 并列最高时优先停止。
- **选模**只看交替训练阶段的验证 Macro-F1，同分保留首次。`best.pt` 保存入选轮次的预测器和策略权重及决策模式。

搜索策略学习率时，将顶层 `validation_only` 设为 `true`，分别用 `policy.lr` 为 0.0005、0.001、0.002、0.005 的配置训练第 0 折。按各运行目录 `summary.json` 中的验证 Macro-F1 选最高分，同分先取较早轮次，再取较低学习率。仅对胜出的 `best.pt` 执行一次 `--evaluate`。

## 如何读结果

`history.csv` 逐轮记录损失和验证指标。逐步删边策略启用后可查看以下字段。

| 字段 | 含义 |
|---|---|
| `sample_reward` | 实际采样路径的平均回合收益。/4 已放大正收益，/7 仅作观测 |
| `sample_cuts` | 第一遍更新策略时，每个训练药对平均采样删除的桥边数 |
| `expected_reward` | 仅 /7。每个药对沿采样路径累加各步即时期望收益，再对训练集取均值 |
| `trial_cuts` | 仅 /7。该轮第一遍试删的候选桥边总次数，排除 STOP 和补位 |
| `train_cut_rate` | 第二遍更新预测器时，实际切断至少一条桥边的药对占全部训练药对的比例。/5 按贪心结果统计，/6、/7 按重新采样的结果统计 |
| `val_stop_rate` | 有桥可删的验证药对中，第一步就停止的比例。无可选桥边时留空 |

`test_controls.json` 用同一预测器比较完整图、策略切分和随机切分，记录相对完整图的错转对、对转错数量。测试集直接停止率见 `diagnostics.immediate_stop_rate_if_eligible`。逐药对的切分位置及分量大小见 `test_cuts.jsonl`。

逐步删边的随机组按药对匹配左右各自的删边数，重复 10 次。/2 另比较预训练结束时的软删边和硬删边，随机组从两侧均匀抽一条，重复 100 次。每次先在整个测试集计算指标，再汇总均值和样本标准差。

`metrics.json` 和 `test_predictions.csv` 保存入选权重的测试指标和逐药对预测。/2 的 `val_pretrain.jsonl`、`test_pretrain.jsonl` 还记录预训练策略的候选数、最大删除概率和熵。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。运行目录的 `config.yml` 保存命令行覆盖后实际生效的配置。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

历史实现可在 Git 中查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
