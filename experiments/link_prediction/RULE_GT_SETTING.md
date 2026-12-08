# NBFNet / A*Net 对齐规则教师 GT 的实验 Setting

状态：RUNNING。10K/100K 数据包与隔离审计已完成；真实图 GPU 冒烟和正式训练按资源门槛串行排队。

## 0. 实验问题与结论边界

在两个 KG 上比较 NBFNet 与 A*Net 对**当前规则教师派生事实**的排序能力和预测成本：

```text
同一原始基图 X
  ├─ GAR 规则教师：X + rules → derived facts Y
  └─ 神经学生：X + train/valid 中的 Y → NBFNet / A*Net

同一批 rule-derived test goals → 目标排名、准确率与端到端时间
```

这里的 Accuracy@1、MRR、Hits@K 都是 **teacher agreement / imitation 指标**，不是独立现实 KG 的预测准确率。规则教师派生结果是本实验的操作性 GT；它不等于现实事实，也不等于逻辑假之外的开放世界真值。

旧实验不能直接进入新主表，原因有三点：

1. 旧 `candidate_test` 的正例来自原始基图，而当前测试目标是规则派生事实。
2. 旧数据没有显式 `observed.txt`，加载器会把训练正例子图作为消息传递图；新实验要求神经学生和规则教师看到同一原始基图。
3. 旧 `test.wall_sec` 不含进程启动、图加载和 checkpoint 加载；新实验补记完整外部 wall。

旧协议只作为辅助复现项，不与新主结果混合。

## 1. 冻结的数据与规则资产

| 项目 | FinReflectKG | DBpedia |
|---|---|---|
| 原始基图 | `/ssd_data/zhuxk/graphs/KG/finreflectkg/immutable_csr` | `/ssd_data/zhuxk/graphs/KG/dbpedia/immutable_csr` |
| 顶点数 | 2,477,375 | 5,702,401 |
| 基边数（不含逆边） | 8,490,524 | 18,741,534 |
| 神经传播边数（含逆边） | 16,981,048 | 37,483,068 |
| 规则 | 455 条，`.../finreflectkg/rules` | 657 条，`.work_hdcv/dbpedia_exp1/rules_all` = 607 原始 + 50 Jaccard |
| 测试 goal | 从完整 closure 重新冻结 50 个 | 沿用 `.work_hdcv/dbpedia_exp1/test_goals.tsv` 的 50 个 |
| 测试深度 | round 1–7，配额 8/8/8/8/8/6/4 | 全部 round 1；另分 similarity-teacher 7 个与其他 43 个 |
| 教师 closure 状态 | 完整：9 rounds、3,122,568 derived，`/tmp/fin_chase` | 全图 Chase 在 1810 秒超时，**没有完整全图 closure** |

FinReflectKG 测试集按旧记录使用 seed `20261124` 和相同 round 配额重新生成；生成后保存文件哈希，不依赖已丢失的旧 `.work_hdcv/overall-performance/finreflectkg-50/` 目录。

DBpedia 的 50 个正例来自已冻结 provenance，因此可以作为教师派生测试目标；但全实体 GAR 排名所需的完整 closure 不存在，相关 GAR 排名项必须标 `N/A`。30 个完成的 DepOnly closure 和 20 个超时只作为辅助信息，不能拼成完整全图 GT。

### 神经输入图

每个数据包显式包含：

```text
observed.txt   原始基图 X，唯一消息传递图
filter.txt     所有可用教师正例，只用于 filtered ranking，不进入消息传递图
train.txt      教师派生的带符号训练标签
valid.txt      教师派生的验证正例；验证负例保存在 sidecar
test.txt       冻结的 50 个 rule-derived 测试目标
test_candidates.txt  同一 50 goal 的 100-query、1 正 9 负分组测试
```

`observed.txt` 不得包含任何教师派生 test 目标。DBpedia 的神经模型只接收拓扑三元组，不接收 `name` 或其他属性；Jaccard 相关目标单独分层，避免把输入信息差异隐藏在总分里。

## 2. 测试查询与准确率口径

### 2.1 主指标：同一 50 个 goal 的全实体目标排名

每个测试三元组 `(h,r,t)` 生成两个查询：

```text
(h,r,?) → target t
(?,r,t) → target h
```

每个数据集共 50 个 goal、100 个查询。NBFNet 与 A*Net 对全部实体打分，使用 filtered ranking：过滤基图和教师标签中除当前 target 外的其他已知正例。

报告：

- **Hits@1（主准确率）**，同时写作 Teacher-Agreement@1；
- Hits@3、Hits@10；
- MRR、MR；
- 每个 goal 的 head/tail rank；
- FinReflectKG 按派生 round 分层；DBpedia 按 similarity-teacher / other-teacher 分层。

该主指标不使用随机负例，直接回答“当前规则 GT 的目标实体排在什么位置”。

### 2.2 辅助指标：与旧记录连续的 1 正 9 负分组排名

每个查询加入 9 个采样候选，seed=42。候选排除原始基图、训练/验证正例和当前可用教师 closure 中的其他正例。

报告 grouped Accuracy@1、MRR、AUC 和候选数。`Hits@10=1` 在固定 10 候选协议中没有区分度，不作为结论。

采样负例只表示“未出现在当前已知正例集合中”，不声称逻辑上为假；DBpedia 部分 closure 下尤其要保留这一说明。

## 3. 训练与验证隔离

1. 训练、验证标签只能来自规则教师在 `observed.txt` 上的派生结果。
2. 先冻结 50 个测试 goal，再从训练/验证标签中排除所有测试查询组。头尾两个方向都排除：`(h,r)` 与 `(t,r)`，不能只按旧生成器的 head/relation 切分。
3. train/valid 之间也按查询组隔离；测试标签不得用于训练、负采样、early stopping 或超参数选择。
4. 训练负例排除原始基图及所有已知教师正例。数据清单记录实际正负例数、查询组数、seed 和文件哈希。
5. FinReflectKG 训练标签可来自完整 closure。DBpedia 若使用 capped closure 生成训练标签，必须标为 `capped_partial_teacher_train`；固定 50 个测试正例仍来自 provenance，二者状态分开报告。

正式训练集目标规模为 **50,000 正例 + 50,000 负例 = 100,000 行**。验证集使用独立的 5,000 正例 + 5,000 负例；若可用标签不足，使用全部可用标签并报告实际数量，不用复制样本凑数。

10,000 行版本只用于显存和端到端管线冒烟，不作为正式准确率。

## 4. 模型配置

两种模型共用：

| 配置 | 值 |
|---|---|
| 实现 | `baselines/path_reasoning/`，原生 PyTorch |
| layers / dim | 2 / 32 |
| message / aggregate | DistMult / PNA |
| shortcut / layer norm / dependent | true / true / true |
| optimizer / lr | Adam / 5e-3 |
| epochs | 1，固定训练，不用 test 选模 |
| signed supervision | 使用已有 train 正负标签的 BCE |
| head/tail direction | 每个训练样本独立随机，避免 batch=1 时全部变成头预测 |
| remove_one_hop | false；observed 与全部教师标签已验证不相交，无需逐步复制全图 |
| batch size | 1 |
| gradient checkpointing | true |
| training seed | 42 |

A*Net 额外固定 `node_ratio=0.1`、`degree_ratio=1.0`。

该配置延续历史记录，**不是论文默认 6 层、20 epoch 的复现**。报告必须写“2-layer, 32-dim, 1-epoch, 100K signed samples”。

## 5. 规则方法参照

区分两种输出，不混表：

1. **完整排名参照**：完整 GAR closure + `first-proof-confidence` + 与神经模型相同的 filtered ranking。FinReflectKG 可运行；DBpedia 在全图 closure 完成前标 `N/A`。
2. **固定 goal 证明参照**：当前 AdaDeduce / Deterministic / DepOnly 的 goal-hit、派生数和 time-to-first-proof。它们不与全实体 MRR 或完整排名 wall 混为一项。

规则教师由构造可知能覆盖其 closure 内正例，不能把这种 teacher agreement 上界当成独立预测优势。

## 6. 时间测量

每个模型分别报告：

- `train_wall_sec`：完整 1 epoch 训练，不含数据准备；
- `teacher_or_data_preparation_wall_sec`：closure、标签生成和候选构建，单列；
- `external_eval_wall_sec`：从进程启动到 100 个查询及结果文件全部完成，包含图加载、checkpoint 加载、模型推理和指标计算；
- `kernel_eval_wall_sec`：模型已加载后的推理与排名，GPU 前后显式同步；
- 每 goal wall 的 median、p95 与总和，batch=1；
- 峰值 GPU 显存和 CPU 内存。

正式推理重复 3 次，报告中位 wall；准确率只需计算一次，除非发现非确定性。训练先只跑 seed=42，不报告跨种子方差。

神经模型沿用历史 GPU 实验，规则主结果多为 CPU。所有时间必须附设备型号和负载状态；跨 CPU/GPU 数字只作为工程延迟记录，不能直接声称同硬件算法加速。完整 GAR 排名 wall 与神经完整排名 wall 可以比较；AdaDeduce 的首次证明时间单独成表。

## 7. 执行顺序与资源门槛

1. **资产审计**：验证图、规则数、goal 数、哈希、头尾查询组隔离和 observed/test 零重叠。
2. **最小证伪实验**：在每个 KG 上对两种模型各做一次 batch=1 前向与反向，再用 10K 数据跑通 train → checkpoint → 100-query eval。冒烟指标不进入主表。
3. **正式 FinReflectKG**：NBFNet、A*Net 串行训练与评估。
4. **正式 DBpedia**：相同顺序；训练标签若 capped，报告醒目标记。
5. **汇总**：生成每 query 明细、总表、round/similarity 分层表和时间分解表。

启动前目标 GPU 至少 20 GiB 空闲，不在同一 GPU 上并行其他实验。若原始基图在固定模型配置下仍 OOM，记为资源未完成，不偷偷缩小图、减少层数或更换测试集。当前机器为 4×RTX 3090 24GB，正式运行前必须重新检查空闲显存。

## 8. 输出与验收

工作目录：

```text
.work_hdcv/neural_rule_gt/<dataset>/<model>/
```

必须落盘：

```text
data/manifest.json
model_config.json
history.jsonl
checkpoint.pt
predictions.tsv
summary.json
resource.json
run.log
```

总报告至少包含：

| Dataset | Model | Goals | Queries | Hits@1 | Hits@10 | MRR | Grouped Acc@1 | Train wall | External eval wall | Kernel eval wall | Peak memory | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|

完成条件：

- 两个数据集、两种模型均完成固定 50 goal / 100 query，无 `--limit-eval` 或 `--limit-groups`；
- 所有输入图、标签和 checkpoint 可追溯到冻结 manifest；
- 时间包含完整外部 wall，训练与推理分开；
- DBpedia 完整 GAR 排名和任何超时/OOM 项明确标 `N/A`，不隐藏；
- 结论使用 teacher agreement，不改写成独立现实准确率。

## 9. 最先验证的未知

最可能推翻当前可行性判断的未知是：**原始 DBpedia 全图上的两层 NBFNet/A*Net 是否能在 24GB 显存内完成一次前向与反向**。最便宜的检查不是再排队训练，而是先跑一次真实图 batch=1 前向/反向，并同时完成 100 个测试查询的隔离审计。若这一步失败，应先报告资源瓶颈，再讨论核优化或公平的子图基准，不能直接用训练正例子图替代原始图。

## 10. 执行入口与当前产物

```text
experiments/link_prediction/prepare_rule_gt.py    数据生成
experiments/link_prediction/audit_rule_gt.py      哈希与隔离审计
experiments/link_prediction/run_rule_gt_smoke.py  真实图预检和 100-query 冒烟
experiments/link_prediction/evaluate_rule_gt.py   逐 goal 全实体排名与延迟
experiments/link_prediction/run_rule_gt_formal.py 正式 100K 串行队列
```

工作目录为 `.work_hdcv/neural_rule_gt/`。FinReflectKG 和 DBpedia 的 `smoke10k`、`formal100k` 均已有 `audit.json`，状态为 PASS。DBpedia 教师训练闭包为 657 规则、第一轮 capped 1,000,000 derived，不能写成完整 closure。

总控日志为 `.work_hdcv/neural_rule_gt/master.log`。首次 FinReflectKG NBFNet 预检在另一进程重新占入显存后 OOM，已记录为资源竞争；后续调度要求至少 20GiB 空闲且低利用率连续稳定。正式模型只有在对应真实图冒烟文件齐全后才放行，各模型独立记录失败，不互相阻塞。
