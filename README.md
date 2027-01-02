# MolBridge · INV-005/OPT-002

## /4 单模式全量枚举监督学习

沿用 /3 单模式组的结构输入、Q 网络、首步 STOP 和冻结的第 6 轮奖励模型。使用 `cv` 环境和项目根目录下的 `q_full.yml`。默认用 Deng 第 0 折 Train + Meta 的 26,056 个药对，seed 42、Adam、学习率 0.0001、50 轮。

```bash
python select_q.py --config q_full.yml --device cuda:0
python select_q.py --config "$RUN/config.yml" --evaluate "$RUN/best.pt" --split val
python compare_q.py "$SINGLE_RUN" "$RUN"
```

1. **只在训练前计算一次奖励。** 对每个药对独立枚举所有有序 BRICS 配对，包括奖励模型训练库外的候选。用真实标签的对数概率减去 Train 对数先验和 0.05，按药对与候选顺序在设备内存缓存 15,283,488 个标量。重评不生成训练目标。
2. **每轮全量监督。** 每个药对从空集给全部候选打分，先在药对内平均 Huber 损失，再对药对等权平均。没有探索、经验回放或目标网络。`--batch-size 8` 控制每次更新的药对数。`--block-size 8192` 限制每块展开的候选数，显存紧张时可调小，分块累积梯度后每批只更新一次。
3. **选模与解释。** 最高 Q 值不大于 0 时使用 Train 先验，否则只用最高分模式预测。按 Val 整体 ACC 选出首个最佳权重。沿用 /1 的验证输出，`history.csv` 记录训练损失、贪心收益、候选数与更新次数。训练结束后用最佳权重重新评估训练集，写入 `train_metrics.json`。`patterns.jsonl` 的 `candidate_count` 记录各药对的候选数量。

`$RUN` 是 /4 输出目录，`$SINGLE_RUN` 是 /3 单模式组第 34 轮最佳权重所在目录。最后一条命令只读两次运行的 Val 输出，检查来源和药对顺序，按全部、1～8、9～272、超过 272 条候选分组，报告纠错数、改错数和 ACC 差值。272 来自 /3 每轮最多试选 8 条、共 34 轮。单元测试使用 `python -m unittest discover -s tests -p test_full_q.py`。

## /3 每个药对最多选择三条模式

沿用 /2 的 Double DQN 和冻结奖励模型。`--max-patterns 3` 限制每个药对最终选入的模式数。`--samples 8` 仍控制每一步并行试选多少个动作。首步可 STOP，空集按 Train 先验预测。主路径选满三条就结束，回放时任何分支试选到第三条都只用即时奖励更新 Q 值。

在项目根目录使用 `cv` 环境，确认 `q_selection.yml` 中的奖励权重和 Deng 数据可用。以下分别重评 /2、从头训练 /3 和重评 /3。

```bash
# /2 不限条数的第 45 轮权重。一次重评可比较前 1、2、3 条与完整选择。
run=runs/inv-005-opt-002-2-deng0-lr-20270101-023452
python select_q.py --evaluate "$run/gpu1-lr0.0001/pattern-q-20270101-023453-r0bnylz9/best.pt" --split val

# /3 训练与逐轮验证使用相同上限，按 Val ACC 选模
python select_q.py --max-patterns 3 --lr 0.0001 --epochs 50 --device cuda:0
python select_q.py --evaluate "$BEST_PT" --split val
```

配置项 `training.max_patterns` 为正整数或 `null`。默认训练沿用 /2 不限条数。重评默认继承权重的上限，旧版 /2 权重视为不限。指定更小的上限可单独导出截短后的预测和解释。`run.json` 的 `trained_max_patterns` 和 `max_patterns` 分别记录训练和本次执行的上限。

`metrics.json` 报告实际策略的结果。`prefix_metrics.json` 将同一次选择分别截到前 1、2、3 条，提前停止的药对沿用最终预测，分母包含空集。`corrected_by_full` 和 `regressed_by_full` 分别统计从截短到完整选择后由错变对、由对变错的药对数。`patterns.jsonl` 中的 `prefix_predictions` 按顺序记录实际选出前至多三条时的预测，空集为 `[]`。

## /2 单步反事实选择与 Double DQN

复用 /1 的 Deng 第 0 折、冻结奖励模型和先验。Q 网络接收相同的结构特征，输出每个模式的预期累计回报。启动前在项目环境安装 `requirements.txt` 中的依赖，确认 `q_selection.yml` 指向 OPT-001/1 第 6 轮的奖励权重。权重换位置时可用 `--reward-checkpoint` 覆盖路径。

```bash
python select_q.py --lr "$LR" --device cuda:0
python select_q.py --evaluate "$BEST_PT" --split val
python select_q.py --evaluate "$BEST_PT" --split test
```

- **收集经验。** 每轮遍历 26,056 个药对。ε 从 0.20 线性降到 0.05。以 ε 的概率随机选择剩余模式，否则选 Q 值最高的模式，最高值不大于 0 时停止。每步从同一已选集合无放回试选至多 8 条模式，含主路径实际选择的模式。首步即可 STOP，停止时仍收集其他动作的单步经验。每条经验的奖励为真实标签的交叉熵下降量减去 0.05。
- **学习价值。** 从回放池随机抽取单步经验。在线网络从新状态的全部合法动作中选下一步，目标网络只评估这个动作。学习目标为即时奖励加该估值，STOP 或候选耗尽时只用即时奖励。使用 Huber 损失和 Adam，目标网络定期复制在线网络参数。
- **选模和重评。** 按原始 Val 整体 ACC 最高、同分取首次保存在线网络 `best.pt`。验证和测试只做贪心选择，DDI 预测只用展示的结构配对及先验。沿用 /1 的输出格式，`history.csv` 另记 ε、单步经验数、回放池大小、更新次数、平均 Huber 损失和训练耗时。日志每 1,000 个药对报告一次进度。权重用于重评，未保存回放池和优化器。

| 参数 | 初始值 | 单位 |
|---|---:|---|
| `--epochs` | 50 | 训练集遍历轮数 |
| `--samples` | 8 | 每个状态的试选模式数上限 |
| `--replay-capacity` | 100000 | 保留的最近单步经验数 |
| `--batch-size` | 64 | 每次更新抽取的经验数 |
| `--update-every` | 8 | 每收集多少个药对尝试一次更新 |
| `--target-sync` | 500 | 每隔多少次 Adam 更新同步目标网络 |

回放池达到一个 batch 后开始更新。轮末剩余药对不足一个更新间隔时也尝试一次。学习率需显式指定。以上回放和更新参数为测速前的初始值。可用 `python -m unittest discover -s tests -p test_double_dqn.py` 在合成数据上检查训练及重评。

## /1 为每个药对选择结构模式

仅用于 Deng 第 0 折。`selection.yml` 默认指向 4090 上 OPT-001/1 第 6 轮的冻结奖励模型，加载时核对 SHA-256、数据划分和指纹版本。换位置后可用 `--reward-checkpoint` 指向相同文件。训练前指定学习率、药对批量和轮数。

```bash
python select_patterns.py --lr "$LR" --batch-size "$BATCH_SIZE" --epochs "$EPOCHS" --device cuda:0
python select_patterns.py --evaluate "$BEST_PT" --split val
python select_patterns.py --evaluate "$BEST_PT" --split test
```

1. **选择。** 在原训练集的 26,056 个药对上训练。每个药对枚举两侧全部有序 BRICS 子结构配对，包括奖励模型训练库之外的模式。策略根据两侧已覆盖和剩余原子的 ECFP6 计数、已选配对向量之和，为剩余配对打分。从首步起，固定 0 分的 STOP 与所有候选一起做 Softmax。同一条模式只选一次，不设步数上限。
2. **训练。** 采样一条主路径，每步单独计入回报为 0 的 STOP。默认比较至多 8 条继续选择的路径，见下文。累计回报为真实标签的交叉熵下降量减去每条新增模式的 0.05 成本。固定优势后累加各步策略梯度，每个 batch 对药对取平均，执行一次 Adam 更新。
3. **预测。** 贪心选择，剩余最高分不大于 0 时停止。只用选出的模式预测，将各自的对数概率减去对数先验后相加，再加回一次对数先验。空集直接用先验。先验只取自训练奖励模型的 20,844 个 Train 药对。验证集整体 ACC 最高的首个权重保存为 `best.pt`。只有显式重评才读取 Test。
4. **结果。** 每次运行保存实际生效的配置 `config.yml`、来源 `run.json`、`metrics.json`、`predictions.csv` 和同序的 `patterns.jsonl`。每条解释按选择顺序列出两侧 SMARTS 及其所有命中原子（按输入 SMILES 的 RDKit 编号，从 0 开始）。训练另存 `history.csv`。整体 ACC 含空集，`empty_rate` 和 `empty_accuracy` 单独描述空集。`first_accuracy`、`nonempty_accuracy` 分别统计非空药对首条和最终集合的 ACC，`corrected` 和 `regressed` 记录由错变对和由对变错的数量。分母为零的 ACC 记为 null。

### 如何控制计算量

每一步都给全量候选打分，复用单侧投影和候选编码。决定是否停止时，STOP 始终以真实策略概率参与比较，首步直接停止也会计算继续选择的回报。

- **反事实路径数。** `--samples K` 默认为 8。剩余模式不超过 K 时直接枚举，否则从「继续选」的条件分布中有放回抽 K 次，各自续采至终点。主路径若继续，复用它作为其中一条。STOP 的回报已知，单列且无需续采。设继续的概率为 $m$，则基线估计为 $m$ 乘以这 K 条路径的平均回报。计算某条采样路径的优势时，基线只用另外 K−1 条，按采样概率修正梯度。设 `training.samples: null` 可全程枚举。
- **停止倾向。** 默认 STOP 得分为 0，模式用原始得分。候选很多时可能采样出很长的路径。可选 `--normalize-candidates` 在训练和贪心推理时将每个模式得分减去剩余模式数的自然对数。原始得分都为 0 时，校正后 STOP 的概率为 1/2。该选项会改变策略。重评时用 `--config "$RUN/config.yml"` 沿用该次设置。

## INV-005/OPT-001/1 从有序结构配对预测 DDI 事件分布

`reward.py` 单独训练奖励模型。只读 `data/Deng/0/train.csv`，用 /15 的分层划分还原 20,844 个 Train 和 5,212 个 Meta 药对。原始 Val 和 Test 留给后续药对级实验。

```bash
python reward.py --prepare-only                    # 核对模式数和两条基线
python reward.py --lr 0.001 --device cuda:0       # 只训练一组
python reward.py                                   # 按 reward.yml 顺序训练四组
python reward.py --evaluate "$BEST_PT"             # 从最佳权重重评 Meta
```

在不同设备分别训练时，每次用 `--lr` 指定一组。训练完成后，用 `python reward.py --evaluate "$PT1" "$PT2" "$PT3" "$PT4"` 按各自保存的最低 Meta CE 选出一组并重评。可用 `--data-root`、`--output-root` 替换数据和运行目录。

1. **模式与输入。** 按 AN-003 从两侧 BRICS 连通片段组合生成有序配对，每个药对内去重。Train 和 Meta 分别保留支持度 ≥ 2 的模式，允许重复出现同一药物。标准划分得到 971,796 条训练模式、200,399 条 Meta 模式。首次运行在 `data/Deng/0/pattern_reward.npz` 缓存模式计数和 11,007 种子结构的 ECFP6 计数指纹。输入按 drug1、drug2 顺序拼接，每侧 2,048 维，保留内部原子和键，不添加断键标记。
2. **训练。** 以全部 Train 药对的标签分布为先验 $\pi$。模式命中 $n$ 次，各标签计数为 $n_c$，方案 B 使用 $d=\max_c(n_c-n\pi_c)$，目标概率为 $(d n_c/n+\pi_c)/(d+1)$。MLP 对每条模式等权计算软标签交叉熵。默认 AdamW，训练 50 轮，前 5 轮预热，随后余弦衰减。
3. **选模。** 每轮按 Meta 原始命中次数加权计算交叉熵，取最小值，同分保留首次。每组只保留 `best.pt`，同时记录 `config.yml`、`run.json`、`history.csv`。运行目录的 `selection.json` 指向选中权重。`metrics.json` 对比模型、全局先验和方案 B 查表，未入库的模式查表时回退到先验。
4. **读结果。** `ce` 按命中次数加权，`pattern_ce` 对模式等权。ACC 和 Macro-F1 逐次命中计分。分组包括已入库、未入库（Train 单次或未见）、高纯度、纯度 100% 的两档支持度及 `disjoint`。最后一组只保留已入库模式中两侧药物均未参与该模式任何 Train 命中的 Meta 记录。

## 早期实验 · INV-004/OPT-004

MolBridge 根据两种药物的 SMILES 预测相互作用事件类型。输入 CSV 的列名为 `smile_1,smile_2,label`，标签从 0 开始。内置 Deng、Ryu 及 inductive 划分，数据位于根目录的 `data/`。

## /17 从每个药对提取一对连通子图

仅用于 Deng 第 0 折。用 `--subgraphs shared` 运行主方案。第一阶段指定更新次数 `EPISODES` 和学习率 `LR`，第二阶段的 `POLICY_PT` 指向入选的 `fold-0/best_policy.pt`。省略第一条命令中的 `--stages 1` 可以连续运行两阶段。

```bash
python main.py --subgraphs shared --stages 1 --episodes "$EPISODES" --policy-lr "$LR" --paths 4 --sigma 0.05
python main.py --subgraphs shared --stages 2 --policy-checkpoint "$POLICY_PT"
python main.py --evaluate "$BEST_PT"
```

1. **提取。** 枚举两个分子的 BRICS 片段配对，选得分最高的一对。每步比较两侧相邻片段与 STOP，合计最多接回两个片段。只保留两侧选中的原子和内部键，沿用原始 75 维原子特征。固定高斯投影（seed 42）把归一化的 0～3 阶 WL 计数映射到 16 维。起点和 STOP 分别使用 32 维对称配对特征，扩展时再考虑新增片段、连接环境和原键型。只学习三个线性评分向量，共 178 个参数，中心从零初始化。
2. **搜索。** 每套扰动参数同时用于 Train 和 Meta 上全部药对的所有步骤。用 /16 的代理预测器在所选子图上重新拟合，奖励取负 Meta 平均交叉熵。每次更新用 K 个方向的正反扰动估计 PGPE 梯度，Adam 更新一次，再用无扰动中心评分。默认 K=4，每次更新共拟合 9 次。仅保留中心 Meta 交叉熵最低的权重，同分取最早。见 `policy_history.csv` 中的 `meta_ce`，`sample_min_ce` 仅描述探索过程。
3. **训练和重评。** 冻结中心参数，按原始划分提取子图，从头训练拼接版 MGRM，按验证 Macro-F1 选模。`best.pt` 内含提取所需参数，可单独重评。各划分的 `*_subgraphs.jsonl` 逐行保存两侧 SMILES、片段和原子编号（从 0 开始，原子编号沿用规范化后的分子缓存），`*_subgraph_stats.json` 汇总扩展次数和保留原子数。

**对照。** 两阶段都将 `shared` 换为 `independent`，可让每个药对独立采样参数扰动，同一药对内各步共用。各药对扰动向量求和后乘全局回报差。等量随机对照只运行第二阶段，用 `--subgraphs random --stages 2 --policy-checkpoint "$POLICY_PT"` 加载共享探索权重，按每个药对两侧各自的片段数，从同样大小的连通片段组合中均匀抽取。

## /16 从 BRICS 全切出发，学习全局共享的接回规则

仅用于 Deng 第 0 折。第一阶段只读原训练集，复用 /15 的 Train、Meta 划分和 WL 岭回归代理。训练时指定策略学习率 `LR` 和更新次数 `EPISODES`。主路径数 `--paths` 默认为 4。第二阶段的 `POLICY_PT` 指向第一阶段 `fold-0/best_policy.pt`。

```bash
python main.py --global-rules --stages 1 --episodes "$EPISODES" --policy-lr "$LR" --paths 4
python main.py --global-rules --stages 2 --policy-checkpoint "$POLICY_PT"
python main.py --evaluate "$BEST_PT"
```

1. **规则搜索。** 用原始键两端的 BRICS 环境编号和键型分组，按覆盖的 Train 药物数降序决定 39 类键的去留，同数按规则排序。一次决定同时用于 Train 和 Meta 上的所有匹配位置。遇到 Train 未见的规则保持切断。每步只翻转当前动作，保留前缀，从新状态续采到终点。用保持切断与接回的最终 Meta 交叉熵之差更新接回概率。每轮汇总全部主路径后只做一次 Adam 更新。
2. **选规则。** 每次更新后另做一次贪心评价，接回概率至少 0.5 时接回。按贪心 Meta 交叉熵最低、同分取最早选出 `best_policy.pt`。采样最优值只用于观察。`rules.json` 记录规则顺序，`policy_history.csv` 每行的 `restore` 为更新后的贪心决定（1 接回、0 保持切断），`sample_restore` 为本轮更新前最佳主路径。只保留 `best_policy.pt`，其中的 `episode` 对应最佳回合。
3. **训练和重评。** 冻结选中的规则，对原训练、验证和测试药对应用同一套切法，按 /11 的设置从头训练 MGRM。以验证 Macro-F1 选出的 `best.pt` 内含接回规则，可独立重评。各划分保存 `*_cuts.jsonl` 和 `*_cut_stats.json`。第一条命令省略 `--stages 1` 可连续完成两个阶段。

**可选的等预算随机对照。** 将第一条命令的 `--global-rules` 换为 `--random-rules`，去掉 `--policy-lr "$LR"`。每轮独立抽取 $K(1+39)+1$ 套规则，每类以 0.5 的概率接回，按最低 Meta 交叉熵选规则。默认 161 次拟合，对应策略组的 4 条主路径、156 条反事实分支及 1 次贪心评价。单独运行第二阶段时也使用 `--random-rules`。

## /15 用其他药对的预测损失学习 BRICS 切分

仅用于 Deng 第 0 折。第一阶段明确指定策略学习率和回合数。第二阶段指定需要冻结的策略权重。下例的 `LR`、`EPISODES` 和 `POLICY_PT` 分别代表这三个参数。

```bash
python main.py --counterfactual --stages 1 --policy-lr "$LR" --episodes "$EPISODES"
python main.py --counterfactual --stages 2 --policy-checkpoint "$POLICY_PT"
```

第一条命令去掉 `--stages 1` 可连续执行两阶段，默认冻结最后一次更新后的策略。原有的 /10 等入口保持不变。

1. **学习切分。** 只读原始 train，按 seed 42 分层拆为 Train 和 Meta，分别有 20,844 和 5,212 个药对，行号写入 `meta_split.json`。每步根据两侧 WL 计数、试切后的计数差和已切比例，给所有剩余 BRICS 键及 STOP 打分。Train 采样，Meta 贪心。每个实际访问的状态枚举全部动作，逐一改变一条训练记录，比较继续切分和立即停止在同一份 Meta 上的平均交叉熵。用固定随机特征和岭回归评价，按动作概率加权优势，每回合只做一次 Adam 更新。`training.batch_size` 控制分批计算，不抽取部分药对。
2. **验证切分。** 固定策略，按药对贪心切分。恢复原始 train 全部记录，从头训练拼接版 MGRM，按原验证集 Macro-F1 选择 `best.pt`。该文件内含策略，可用 `python main.py --evaluate "$BEST_PT"` 独立重评。各划分的实际切口和统计见 `*_cuts.jsonl`、`*_cut_stats.json`。

`policy_history.csv` 记录每回合的 Meta 交叉熵、首步 STOP 比例（仅计有候选的药对）、平均切口数和梯度范数。第 1 回合的切法由初始策略 `policy-0000.pt` 产生，更新后保存 `policy-0001.pt`。按表中的 `policy_step` 对应产生该行数据的权重。不同回合共用同一份 Meta，最终效果须用独立的下游评估判断。

CUDA 环境有 Triton 时会融合 65 类的交叉熵差值计算，其他环境使用 PyTorch。每个药对用一个 64 位整数记录切口，最多容纳 63 个候选位置。Deng 第 0 折原训练集中最多有 53 个，可一直切到没有候选为止。

## /14 每批交替训练，用 RLOO 比较两侧同时切分的结果

```bash
python main.py --alternating-rloo --dataset Deng --fold 0
```

两个网络从头训练，无预训练、药物分组和阶段权重。每个 batch 按以下顺序更新。

1. 冻结策略。每个药对采样一条切分路径，用最终图的交叉熵更新 DDI 预测器。
2. 冻结刚更新的预测器，关闭 Dropout。从完整图重新并行采样 K 条路径，不设删边上限。每条路径的奖励为完整图损失减去**两侧同时切分后**的损失。用该奖励减去同一药对其余 K−1 条的平均奖励，按 /13 的 RLOO 规则更新策略。

验证和测试使用贪心切分。按验证 Macro-F1 选择同一轮的预测器和策略，保存到 `best.pt`。重评使用 `python main.py --evaluate runs/<运行目录>/fold-0/best.pt`。

`--alternating-rloo` 设置 `policy.objective: alternating_reinforce`、`estimator: rloo`、统一 Softmax、训练预测器时采样、零预训练和 `max_cuts: null`。路径数和两套学习率取自 `policy.rloo_k`、`policy.lr`、`training.lr`。实际配置保存在运行目录，可直接复用。训练中 `history.csv` 的 `sample_*` 字段统计策略的 K 条路径，`train_cut_rate` 只统计预测器收到的单条路径。

## /13 同一药对并行采样，只用最终切分收益训练策略

在项目根目录复制 `config.yml` 为 `opt13.yml`，在原有的 `policy` 下修改以下字段。保留 `objective: isolated_reinforce` 和其余模型参数。

```yaml
policy:
  estimator: rloo
  rloo_k: 16
  lr: 0.0005
  model:
    max_cuts: null
```

第一阶段复用 /10 的 5 个冻结奖励预测器。将下面的奖励目录换成包含 `reward_plan.json` 和各组权重的目录。只训练策略时执行第一条，第三阶段从入选的策略权重开始。

```bash
python main.py --config opt13.yml --fold 0 --stages 2 --reward-dir runs/deng0-rewards
python main.py --config opt13.yml --fold 0 --stages 3 --policy-checkpoint runs/policy-run/fold-0/policy.pt
```

- 每批仍按药对计数。每个药对独立采样 K 条路径（`policy.rloo_k` 默认 16，至少 2）。首步共用动作分布，后续每步只给仍在决策的路径打分。每条路径可随时 STOP，也可删光桥边。
- 每侧只对最终切法打分，同一药对相同的单侧切法只算一次。每条路径的优势等于它的奖励减去其余 K−1 条路径的平均奖励。所有路径均参与更新，动作对数概率沿路径求和，含主动 STOP。无中间奖励和折扣。
- 验证集每个药对只贪心切分一次，按平均最终奖励 `val_reward` 选策略。第三阶段同 /12。使用 /10、/12 的旧配置时，省略 `estimator` 仍使用原来的折扣累计回报。

`policy_history.csv` 中，`sample_reward`、`sample_cuts`、`sample_cut_rate` 先在每个药对的 K 条路径上取均值，再按药对平均。另记录以下指标。

| 字段 | 含义 |
|---|---|
| `sample_unique_graphs` | 每个药对平均得到多少种删边集合，删边顺序不影响计数 |
| `sample_reward_std` | 每个药对 K 个奖励的总体标准差，再按药对平均 |
| `sample_advantage_rate` | 至少一条路径优势非零的训练药对比例 |
| `val_stop_rate_if_eligible` | 初始有桥边的验证药对中，主动 STOP 的比例，含第一步就停止 |

## /12 让策略决定删多少条桥边

复用 /10 第一阶段的 5 个冻结奖励预测器和药物分组。在项目根目录复制一份 `config.yml` 为 `opt12.yml`，将 `policy.model.max_cuts` 设为 `null`，`policy.lr` 设为 `0.0005`。保留预测器学习率 `training.lr: 0.005`。下面的目录应包含 `reward_plan.json`、`drug_groups.json` 和五个 `reward-k/`。

```bash
python main.py --config opt12.yml --dataset Deng --fold 0 --stages 2 3 --reward-dir runs/deng0-rewards
```

沿用 /10 的单侧隔离奖励和选模方式。每个药对两侧初始共有 M 条桥边，已删 t 条时，STOP 网络的进度输入为 `t / M`。策略可以第一步就停止，也可以一直删到没有桥边。初始无桥的药对直接保留完整图。第二阶段训练时采样，验证和第三阶段固定切分时贪心选择。重评从权重恢复删边规则。

`test_controls.json` 的 `diagnostics` 中，`mean_cuts_per_pair` 和 `over_four_cuts_rate` 统计全部药对的平均删边数和删边数超过 4 条的比例。`voluntary_stop_rate_if_eligible` 和 `all_bridges_cut_rate_if_eligible` 只统计初始有桥的药对，分别表示主动 STOP（含首步）和删光桥边的比例。没有符合条件的药对时这两项为 `null`。

## /11 按 BRICS 规则切分

用以下命令在 Deng 第 0 折从头训练一个预测器。省略 `--brics` 时仍按默认配置运行 /10。

```bash
python main.py --dataset Deng --fold 0 --brics
python main.py --evaluate runs/<运行目录>/fold-0/best.pt
```

`--brics` 将本次配置设为 `brics: true`、`policy: null`，跳过 /10 的三个阶段，直接使用 `training` 中的预测器设置。默认峰值学习率为 0.005，seed 42，batch size 512，训练 200 轮，按验证 Macro-F1 选模。重评自动沿用权重中记录的切分方式。

每种分子在完整图上用 RDKit 找齐全部 BRICS 候选键，一次性切断，不设数量上限。保留原子特征、自环和所有连通分量，无候选键时保留完整图。同一药物更换搭档时切法不变。两侧各自做三轮 MGRM，对所有原子的第 0～3 轮表示求和，按输入顺序拼接后分类。

测试时，`test_cuts.jsonl` 按 CSV 行序记录每侧的切口和分量大小。`test_cut_stats.json` 统计每个药对两侧合计的平均删边数与平均连通分量数。持久化分子缓存仍保存完整图。

## /1～/10 按药对选择桥边

预测器沿用 INV-001/OPT-000/4。策略从两个分子的桥边中逐步选择切分位置，最多删 4 条。每次只将选中桥边两个方向的权重置零，保留所有原子、连通分量、环内边和自环。

1. **选边。** 每步用两层 MGRM 重新编码当前图。STOP 得分来自两侧分子表示和已删边数。每条桥边的得分来自两端原子表示之和、逐维绝对差和对侧分子的原子均值。将 STOP 和两侧剩余桥边的原始得分拼在一起做一次 Softmax。若有 3 条桥边且所有动作同分，采样时每个动作的概率都是 25%。
2. **预测。** 独立的三层 MGRM 分别对两侧所有原子的第 0～3 轮表示求和，按 CSV 顺序拼接两个 256 维向量后分类。
3. **每步与完整图比较。** 只评价采样路径上的动作。/10 将两侧单独计算的收益相加，详见下文。/9 执行动作后，奖励为 `r_t = CE(完整图) − CE(动作后的图)`。主动 STOP 沿用当前图的收益，第一步就 STOP 时为 0。无桥可删或删满 4 条时直接结束。
4. **从后往前累计收益。** 回合结束后令 `G_T = 0`，逐步计算 `G_t = r_t + 0.9 G_{t+1}`。每个药对的策略损失为 `−Σ G_t log π(a_t | S_t)`，只对动作的对数概率反传，最后对批内药对取均值。

[config.yml](config.yml) 默认启用 /10。复跑 /1～/9 推荐直接使用原运行目录中的配置。/1～/6 省略 `policy.objective` 或设为 `reinforce`，/1～/5 还需省略 `policy.sample_for_predictor` 或设为 `false`。

| 实验 | 配置 |
|---|---|
| /1、/3 逐步删边 | `policy.mode: sequential`，省略 `positive_reward_scale` 或设为 1，预训练轮数由 `pretrain_epochs` 指定 |
| /2 软删边后固定切一条 | `policy.mode: soft_then_hard`，预训练 100 轮，移除 `positive_reward_scale` 和 `policy.model.max_cuts`。先用软边权联合训练，再冻结预测器，仅更新策略 |
| /4 逐步删边，正收益翻倍 | `policy.mode: sequential`，`policy.positive_reward_scale: 2.0` |
| /5 统一动作分布，训练预测器时贪心 | `policy.mode: unified_softmax`，`policy.sample_for_predictor: false` |
| /6 统一动作分布，训练预测器时重新采样 | `policy.mode: unified_softmax`，`policy.sample_for_predictor: true` |
| /7、/8 每步评价全部动作 | 保留 /6 的两项设置，使用 `policy.objective: expected_immediate_reward`。/7 预训练 20 轮，/8 预训练 0、1、2 轮 |
| /9 每批交替，逐步折扣 | 保留 /6 的两项设置，使用 `policy.objective: discounted_reinforce`、`policy.discount: 0.9`、`policy.pretrain_epochs: 0` |
| /10 单侧药物隔离，分三阶段训练 | `policy.objective: isolated_reinforce`，`policy.reward_groups: 5`，`policy.sample_for_predictor: false`，`policy.pretrain_epochs: 0` |
| 完整图基线 | `policy: null` |

源码集中在 `method/`。根目录的 `data/` 存放实验数据，`method/data/` 提供原子编码、分子图和数据加载代码。

| 要改什么 | 对应文件 |
|---|---|
| 75 维原子特征的字段与编码 | [features.py](method/data/features.py) |
| 从 SMILES 构造单分子图 | [molecule.py](method/data/molecule.py) |
| /11 固定 BRICS 切分 | [brics.py](method/data/brics.py) |
| 按药对拼接原子与键坐标、记录药对边界 | [pair.py](method/data/pair.py) |
| 读取药对 CSV、从缓存取图并组批 | [dataset.py](method/data/dataset.py) |
| 加载分子缓存、构图并写回新分子 | [cache.py](method/data/cache.py) |
| MGRM 和预测器 | [model.py](method/model.py) |
| 桥边打分、软删边与硬删边 | [policy.py](method/policy.py) |
| 分块试删与逐步期望收益 | [expected_reward.py](method/expected_reward.py) |
| 采样路径的逐步评分与折扣累计收益 | [discounted_reward.py](method/discounted_reward.py) |
| /10 阶段配置与权重复用 | [stages.py](method/stages.py) |
| /10 药物分组优化 | [reward_groups.py](method/reward_groups.py) |
| /13、/14 批量采样、最终图评分与 RLOO 更新 | [rloo.py](method/rloo.py) |
| /10 单侧奖励与掩码 | [isolated_reward.py](method/isolated_reward.py) |
| /10 缓存贪心切法与固定输入 | [fixed_cuts.py](method/fixed_cuts.py) |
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

## /10、/12 和 /13 的三阶段训练

### 如何分阶段运行

`stages.train` 控制本次执行哪些阶段。默认 `[1, 2, 3]` 从头训练。跳过某个阶段时，直接读取它已经选好的权重。每个要训练的网络都独立初始化，不续训旧优化器。

| `stages.train` | 本次执行 | 需要的输入 |
|---|---|---|
| `[1]` | 训练全部或指定组的奖励预测器 | 无 |
| `[1, 2]` | 训练全部奖励预测器和策略 | 无 |
| `[1, 2, 3]` | 训练三个阶段 | 无 |
| `[2]` 或 `[2, 3]` | 训练策略，可继续训练最终预测器 | `stages.reward.checkpoint_dir` 指向第一阶段目录 |
| `[3]` | 固定策略，从头训练最终预测器 | `stages.policy.checkpoint` 指向第二阶段的 `policy.pt` |
| `[]` | 只评估测试集 | `stages.predictor.checkpoint` 指向第三阶段的 `best.pt`，关闭 `validation_only` |

**并行训练第一阶段。** 每个进程指定不同组号，使用同一个新目录。下例分别启动前两组，其余组同理。只传 `--stages 1` 时默认单进程依次训练全部组。

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --fold 0 --stages 1 --reward-groups 0 --reward-dir runs/deng0-rewards &
CUDA_VISIBLE_DEVICES=3 python main.py --fold 0 --stages 1 --reward-groups 1 --reward-dir runs/deng0-rewards &
wait
```

共享目录保存 `reward_plan.json`、`drug_groups.json` 和各自的 `reward-k/`。只在生成分组时加锁，已存在的组目录不会被覆盖。各进程的生效配置和运行记录保存在各自的运行目录。未指定共享目录时，第一阶段写入本次运行的 `fold-0/`。

**复用权重。** 等所有组完成后，第二阶段会核对数据划分、分组、缺失类别和权重校验值。第三阶段只需要 `policy.pt` 和当前数据。以下命令按需单独使用，将路径换成实际运行目录。

```bash
python main.py --fold 0 --stages 2 --reward-dir runs/deng0-rewards
python main.py --fold 0 --stages 2 3 --reward-dir runs/deng0-rewards
python main.py --fold 0 --stages 3 --policy-checkpoint runs/policy-run/fold-0/policy.pt
python main.py --evaluate runs/predictor-run/fold-0/best.pt
```

配置中的相对路径以配置文件所在目录为准，命令行路径以当前工作目录为准。单折权重请指定 `--fold 0` 等对应折号。多折路径用 `fold-{fold}` 区分各折。命令行覆盖值和展开后的阶段参数一并保存到本次运行的 `config.yml`。

各阶段可分别设置 `lr`、`epochs`、`batch_size` 和 `warmup_epochs`。留空时继承 `training`，策略的学习率继承 `policy.lr`。例如仅搜索策略学习率时，设置 `stages.train: [2]` 并调整 `stages.policy.lr` 即可。第一、二阶段只读取训练集和验证集，不进行测试评估。

### 每个阶段如何训练

用 `python main.py --dataset Deng --fold 0` 运行第 0 折。按 CSV 中的 SMILES 标识药物，保留输入顺序。每个网络独立初始化，默认各训练 200 轮，使用 C24 的 seed 42、batch size 512、AdamW、5 轮预热和余弦衰减。预测器和策略的峰值学习率分别由 `training.lr` 和 `policy.lr` 控制。

1. **训练奖励预测器。** 先按固定种子打乱训练药物，轮流分到 5 组。再交换不同组的药物，保持组大小不变。仅用训练集依次最小化四项指标，上一项相同时才比较下一项。选择改善最大的一次交换，直到没有单次交换能继续改善。验证集独有药物在分组完成后另行分配。

   | 优先级 | 比较指标 |
   |---|---|
   | 1 | 各预测器缺失的训练类别数之和 |
   | 2 | 两侧预测器都没见过目标类别的训练药对数 |
   | 3 | 没见过目标类别的评分侧数，每个药对分别计左右两侧 |
   | 4 | 各预测器保留的训练样本数的最大值与最小值之差 |

   训练和验证第 k 个预测器时，排除任一侧属于第 k 组的药对。各自按验证 Macro-F1 选权重并冻结。分组见 `drug_groups.json`，各组的训练曲线、权重和缺失类别见 `reward-k/`。

2. **只训练策略。** 策略看到药对两侧当前的切法。评价 A 时，把 A 的切分图和 B 的完整图交给没见过 A 的预测器，计算完整图与单侧切分图的交叉熵之差。评价 B 时同理。若某侧预测器训练时没见过目标类别，只将该侧收益置零。两侧收益直接相加。/10、/12 沿用 /9 的折扣累计收益，/13 只比较最终收益。训练和验证均按各预测器的训练标签生成掩码，屏蔽侧数和双侧屏蔽药对数见 `reward_mask.json`。掩码不参与动作选择。

   训练采样，验证贪心，按验证集平均最终收益 `val_reward` 选出 `policy.pt`，同分保留首次。`policy_history.csv` 同时记录采样与验证时的删边数和删边率。

3. **固定切法，训练最终预测器。** 用入选策略贪心生成各划分的切法，`fixed_cuts.pt` 的布尔掩码按 CSV 原行序、左药后右药的桥边顺序保存。训练时切法随药对一起打乱，预测器从头训练，按验证 Macro-F1 选模。`best.pt` 同时保存预测器和策略权重，单独重评时无需 5 个奖励预测器。

`validation_only: true` 时只缓存训练和验证切法，选定配置后通过 `--evaluate` 生成测试切法并做完整图、策略切分和 10 次等量随机切分对照。

## /9 的交替训练与选模

使用 /9 归档配置运行。两个网络随机初始化，预训练 0 轮，直接交替训练 200 轮。默认 FP32、seed 42、batch size 512、AdamW、权重衰减 0.01、梯度裁剪上限 1.0。预测器和策略的峰值学习率分别为 0.005、0.002，均预热 5 轮再余弦衰减，关闭早停。

- **每批先更新预测器。** 冻结策略，从完整图采样一条路径，用最终图的分类交叉熵更新预测器。此次采样使用每折以 `training.seed + 1` 初始化的独立随机数生成器。
- **同批再更新策略。** 固定刚更新的预测器并关闭 Dropout，从完整图重新采样，用同一份预测器权重逐步评分。按折扣累计收益更新策略后再读取下一批。
- **验证与测试**始终贪心选择得分最高的动作，STOP 并列最高时优先停止。
- **选模**只看交替训练阶段的验证 Macro-F1，同分保留首次。`best.pt` 保存入选轮次的预测器和策略权重及决策模式。

搜索策略学习率时，将顶层 `validation_only` 设为 `true`，分别用 `policy.lr` 为 0.0005、0.001、0.002、0.005 的配置训练第 0 折。按各运行目录 `summary.json` 中的验证 Macro-F1 选最高分，同分先取较早轮次，再取较低学习率。仅对胜出的 `best.pt` 执行一次 `--evaluate`。

## 如何读结果

`history.csv` 逐轮记录损失和验证指标。逐步删边策略启用后可查看以下字段。

| 字段 | 含义 |
|---|---|
| `sample_reward` | 更新策略时，完整图与采样最终图的交叉熵之差的均值。/4 已放大正收益 |
| `sample_return` | 仅 /9。策略采样路径的首步折扣累计收益 G₀ 的均值 |
| `sample_cuts` | 更新策略时，每个训练药对平均采样删除的桥边数 |
| `expected_reward` | /7、/8 沿采样路径累加各步即时期望收益，再对训练集取均值 |
| `trial_cuts` | /7、/8 每轮试删的候选桥边总次数，排除 STOP 和补位 |
| `train_cut_rate` | 更新预测器时，实际切断至少一条桥边的药对占全部训练药对的比例。/5 按贪心结果统计，/6～/9 和 /14 按采样结果统计 |
| `val_stop_rate` | 有桥可删的验证药对中，第一步就停止的比例。无可选桥边时留空 |

`test_controls.json` 用同一预测器比较完整图、策略切分和随机切分，记录相对完整图的错转对、对转错数量。测试集直接停止率见 `diagnostics.immediate_stop_rate_if_eligible`。逐药对的切分位置及分量大小见 `test_cuts.jsonl`。

逐步删边的随机组按药对匹配左右各自的删边数，重复 10 次。/2 另比较预训练结束时的软删边和硬删边，随机组从两侧均匀抽一条，重复 100 次。每次先在整个测试集计算指标，再汇总均值和样本标准差。

`metrics.json` 和 `test_predictions.csv` 保存入选权重的测试指标和逐药对预测。/2 的 `val_pretrain.jsonl`、`test_pretrain.jsonl` 还记录预训练策略的候选数、最大删除概率和熵。

`run.json` 记录配置、实际折号、设备、PyTorch 版本和代码版本。运行目录的 `config.yml` 保存命令行覆盖后实际生效的配置。各折目录包含切分哈希、训练曲线 CSV、最优权重、指标和逐样本预测。汇总报告逐折结果及等权平均。Macro-F1 按出现于真实或预测标签中的每个类别分别计算 F1 后取平均。

测试预测 CSV 中的 `prob_0`、`prob_1` 等列存储对应标签的预测概率。测试指标中的 `macro_auroc` 和 `macro_aupr` 对测试集实际出现的类别做一对其余的等权平均，AUPR 使用 average precision。只有一个真实类别时两项记为 `null`，跨折平均使用有定义的折。

历史实现可在 Git 中查看。[重构前的代码](https://github.com/angelfacedac/MolBridge/tree/16d803098cffe7cd205412aecf859e57923a14ce)
