# OGBL-BioKG HDC Dimension Experiment Setting

状态：RUNNING。48-run 冒烟已通过完整性审计；1008-run 主矩阵正在执行，随后自动运行 25-run 敏感性小组。现有 NBFNet/A\*Net 队列保持独立。

## 1. 要回答的问题

在同一 BioKG 图、规则、24 个固定 goal 和 dense HDC scorer 下，维度变化是否改变：

1. goal-hit 与超时；
2. 到首个证明的端到端 wall；
3. 派生、匹配、候选评分和选择工作；
4. HDC 评分本身的成本；
5. 结论对随机投影 seed 和 wall cap 是否稳健。

不把“维度越高，表示越精确”直接等同于“推理更快”。本实验寻找的是该固定面板上的 **hit / wall / work Pareto 前沿**，不是预设存在的单调最优点，也不据此声称跨数据集通用最优维度。

## 2. 冻结资产

| 项目 | 路径或值 |
|---|---|
| 图 | `/ssd_data/zhuxk/graphs/KG/ogbl-biokg/immutable_csr` |
| 规模 | 93,773 顶点、51 基关系、4,762,677 基边 |
| 规则 | `.work_hdcv/biokg_hdc_pool/rules`，720 条 |
| 完整 GT | `.work_hdcv/biokg_hdc_pool/chase`，7 rounds、8,023,206 derived、fixpoint=true |
| Goals | `.work_hdcv/biokg_hdc_pool/goals.tsv`，24 个 |
| 分层 | round1=16、round2=4、deep=4 |
| 输出 | `.work_hdcv/biokg_hdc_dimensions/` |

Goal 面板是按 DG 难度和稳定哈希冻结的，不按 HDC 是否获胜筛选。历史 `report.json` 中 DG-only 只在 20/24 goal 上有效完成；本实验仍运行全部 24 个，不能删除 f17、f18、f20、f21。

历史 HDC16 仅作为动机：在已有 20 个 HDC 运行中 4 hit、16 timeout。它不被当作新实验结果，也不据此排除更高或更低维度。

启动前冻结图、规则树、goals、GT closure 和 `build/bin/gar_reason` 的 SHA-256。所有运行使用同一份可执行文件。

## 3. 主实验臂

### HDC 维度

```text
D = {1, 2, 4, 8, 16, 32, 64, 128, 256}
HDC seeds = {42, 43, 44}
```

共同配置：

```text
--mode agent --engine cpu --search-direction forward
--policy deterministic --scorer hdc --star-order goal
--alpha 1 --beta 1 --lambda 0
--hdc-dim D --hdc-seed {42,43,44} --policy-seed 7
```

这是 dense `hdc` 后端。`hdc-bit`、`hdc-node` 不混入主曲线；若后续比较二进制后端，必须另开 backend 实验，不能把 backend 差异解释成维度效应。

### 对照

| Arm | Policy / scorer | 关键权重或语义 | Seeds |
|---|---|---|---|
| DG-only | deterministic / exact | alpha=1, beta=0, lambda=0 | 7,13,42 作为计时重复 |
| Exact-full | deterministic / exact | alpha=1, beta=1, lambda=0 | 7,13,42 作为计时重复 |
| Null | deterministic / null | 无 HDC、无 exact evidence | 7,13,42 作为计时重复 |
| Random-Null | random / null | 无 HDC | 7,13,42，产生不同轨迹 |
| **DepOnly** | `--mode dep-only` | goal-cone 完整 closure，无 scoring、无 early stop | 7,13,42 作为计时重复 |

Random-Null 用于区分“改变顺序”与“HDC 表示有帮助”。不使用 `uniform-random`，避免把全扫描选择器的成本当成随机策略成本。

Agent arms 的共同参数：

```text
budget=1,000,000,000
max-candidates-per-rule=1,000,000,000
fair-interval=0
batch-size=1
internal wall=60s
external wall=70s
print=0
```

所有 agent arms 使用 goal-directed early stop。**DepOnly 保留在正式 baseline 矩阵中**，但按当前定义运行完整 goal-cone closure：

```text
--mode dep-only --engine cpu --goal <spec>
--max-rounds 100 --max-derivations 1000000000 --max-matches 1000000000
internal wall=900s
external wall=1000s
```

DepOnly 的有效行必须 `fixpoint=true`、`stopped_early=false`、`goal_hit=true`，并满足 soundness。其 scorer、ready-heap 和 suspension 字段记 N/A，不填 0。DepOnly 的 full-closure wall 与 agent 的 time-to-first-proof 分表展示，但派生、命中、超时和总成本必须在同一份报告中呈现，不能再省略。

## 4. 运行数量与顺序

主矩阵：

```text
HDC：9 dims × 24 goals × 3 HDC seeds = 648
DG-only / Exact-full / Null：3 arms × 24 goals × 3 repeats = 216
Random-Null：24 goals × 3 seeds = 72
DepOnly：24 goals × 3 timing repeats = 72
合计：1008 runs
```

按 goal 分块，在块内轮换 dimension、seed 和对照，避免所有高维运行集中在同一时段。逐条 JSONL flush/fsync，resource、summary 和命令哈希齐全才跳过；部分文件不当作完成。

CPU 串行。启动前 system-used memory 低于 210GiB，process-tree 上限 256GiB。计时期间不得与 NBFNet/A\*Net 的数据加载、训练或其他 CPU-heavy 实验并行；本 setting 本身不要求停止当前仅等待 GPU 的神经队列。

## 5. 先做的最小冒烟

只用 seed=42，在固定 `{f00,f04,f15,f16,f19,f23}` 上运行 `{DG-only,Exact-full,Null,H1,H8,H16,H32,H256}`。

该面板同时包含浅层、深层、历史 HDC 成功和失败例，只用于检查命令、指标和报告器。冒烟结果不单独用于选“最佳维度”。若出现 soundness failure、错误 goal、无 summary 或 cap 解析错误，先修管线；若只是 HDC 未命中，主实验仍可继续。

## 6. 指标与有效性

每次运行保存：

- goal_derived、termination、soundness、proof_cost；
- external wall、execution_cost_ms；
- derived、match_embeddings、select_events；
- scored_candidates、score_calls、score_wall_ms；
- selection_wall_ms、suspend/revive、ready peak；
- candidate/match/budget caps、timeout、peak RSS。

有效 goal hit 必须同时满足：

```text
returncode=0
termination=goal
goal_derived=true
soundness=true
无 candidate/match/budget cap
```

超时运行仍可统计其部分工作和评分成本，但不能算作命中。所有派生事实必须属于同一 720-rule 完整 Chase closure。

主要时间口径是 external wall；execution、score、selection 用于解释瓶颈。不能只比较 score_wall 并宣称端到端加速。

## 7. 聚合与配对分析

对每个 goal、维度：

- HDC seed 的逐次 hit 和 3-seed hit count 全部保留；
- wall、derived、matches、scored candidates、score/selection wall 取中位数；
- 汇总时 24 个 goal 等权，另按 round1/round2/deep 分层；
- 总 wall 包含 timeout，不能只平均成功运行，否则会产生幸存者偏差。

主比较为同 goal 的 HDC-DG 与 DG-only、Exact-full、Null、Random-Null 配对。分别报告：

1. hit-count / timeout-count；
2. all-goal wall sum 与 macro median；
3. derived / scored-candidate 缩减；
4. score wall 和 selection wall；
5. 仅在双方都命中的子集上的 wall 差值，并明确标为条件成功子集。

“清晰优于 DG-only”至少需要同时满足：hit 不减少、all-goal wall 更低、derived 更低。若只减少派生但 wall 或 hit 变差，结论写 tradeoff，不写整体加速。

维度选择不另设 test 调参集，因此结果是固定面板的描述性 Pareto 分析。若要把某维度作为后续默认配置，需要独立 goal 面板验证。

## 8. 超时敏感性

主 wall=60 秒与历史 pool 一致，但大量 timeout 可能掩盖维度差异。增加独立敏感性小组：

```text
Goals: f00, f04, f15, f16, f19, f23
Dims: 1, 8, 16, 32, 256
HDC seed: 42
internal wall: 300s
external wall: 320s
```

这 25 次运行只回答“60 秒结论是否由 cap 导致”，不与主 60 秒表直接合并。300 秒仍未命中记为未解决，不外推为逻辑不可派生。

## 9. 结果图与验收

至少生成：

1. dimension → hit-count / timeout-count，按 seed 分层；
2. dimension → all-goal wall、execution wall、score wall；
3. dimension → derived、scored candidates、selection wall；
4. HDC-DG vs DG-only 的逐 goal paired delta；
5. round1/round2/deep 分层表；
6. 60 秒与 300 秒敏感性表；
7. hit-wall-derived Pareto 前沿。

完成条件：1008 个主运行和 25 个敏感性运行均有明确状态；所有失败、cap、缺失和 soundness 异常写入 `summary.md`。报告另设 DepOnly full-closure 表，包含逐 goal fixpoint、goal_hit、derived、wall 和 timeout。若某维度全部超时，也可形成有效负结果，但不能据此挑选一个只含成功 goal 的时间表。

## 10. 最关键的未知

历史 HDC16 结果包含旧 raw-dot 上界精算与 60 秒 cap 的混合影响；该上界路径已随 cosine HDC 修复被删除，不能作为新实现的诊断入口。后续运行应比较 `scored_candidates`、`score_wall_ms`、`selection_wall_ms` 和 evidence 饱和分布，并用 3 个 HDC seed 与 300 秒敏感性小组区分离散化/随机投影与 cap 的影响。旧结果中的 `upper_bound_candidates` 仅作历史记录，新 summary 不再输出该字段。
