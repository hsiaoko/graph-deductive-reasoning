# GPU CUDA-core panel

## Compared systems

- **Agentized-GPU HybridStar**: `gar_reason --mode agent-batch --engine gpu`,
  forward goal-directed execution with the frozen scale-0.2 HybridStar model and
  threshold (`baseline_quality_max=0.0572006`).
- **MiniClean / DepOnly-GPU**: the repository's `deduce_gpu` full-chase baseline.
  It has no goal-directed policy and evaluates every rule round by round. Here
  “MiniClean” names this baseline implementation; it is not a separate download.
  Topology matching runs on MatrixGraph's `GARDeduce`; Jaccard predicates use the
  same host `EvalAntecedent` as CPU chase.

Both systems use the scale-1.0 `synth_100m_1b_hdc` CSR, the same frozen 68 rules,
and the 20 test goals from `experiments/exp-2/scalability-star`. The Agent uses
the learned-quality copy of those rules; rule topology and predicates are
unchanged. Its learned assets are frozen under `model/` here.

## Resource axis

Runs use one RTX 3090 (82 SMs, 128 CUDA cores per SM) through MPS active-thread
percentages 25/50/75/100. The observed allocations are 20/40/60/82 SMs, hence
2560/5120/7680/10496 nominal CUDA cores. These are SM allocations, not claims
that individual physical cores are disabled. Every cell runs `sm_probe` and
records the observed SM count before the measured process.

The pilot is 100% SM, one process per method. The full matrix has four resource
levels and three fresh-process repetitions per method. End-to-end wall time
includes executable startup, graph/model loading, reasoning, and output writing.
Agent reasoning and per-goal times are reported separately. `/usr/bin/time`
records host memory; a one-second `nvidia-smi` monitor records GPU utilization
and memory. Processes are fresh, but the operating-system page cache is not
cleared.

## Correctness and eligibility

The Agent must hit 20/20 goals with no execution or soundness errors. DepOnly
must produce all 20 goals, reach fixpoint, and have no skipped or match-capped
rules. Only eligible cells enter efficiency comparisons. Because full chase and
goal-directed proving perform different amounts of work, the main comparison is
**time to a panel containing all goals**, accompanied by Derived, evaluations or
embeddings, candidate counts, rounds, and memory. It is not a claim that the two
systems execute identical work. Complete-closure ground truth is unavailable, so
whole-run soundness is not inferred from goal hits.

The Agent retains the scalability panel's 120-second per-goal limit and 10M
candidate cap. DepOnly requests the GPU frontier maximum of 16,777,216 matches
per rule, up to 100 rounds and 1B derivations; any triggered cap makes the cell
ineligible. The driver timeout is 7200 seconds per process. A failed pilot stops
the full matrix rather than removing rules or goals.

## Reproduction

```bash
python3 experiments/exp-2/gpu-cores/run.py --phase pilot --timeout 7200
python3 experiments/exp-2/gpu-cores/run.py --phase all --timeout 7200
```

The MPS daemon must use `.work_hdcv/mps_validation/pipe` and `log`. Raw resumable
records, commands, logs, summaries, closure files, and monitor samples are under
`.work_hdcv/exp2_gpu_cores/scale10/`. Existing `record.json` files are reused;
inspect or move failed cells explicitly before rerunning them.

## Core32 complete-closure panel

The full68 pilot reached all goals, but MiniClean triggered the match cap on 12
similarity variants and was therefore ineligible. The core32 panel retains the
same graph and 20 test goals, while removing the variants that repeatedly derive
the same `sim_p_*` and `sim_q_*` relations. It contains 16 forward rules, four
core similarity rules, four mixed rules, and eight hard-cc distractors. Rule IDs,
topology, predicates, learned quality, and the frozen proof-star model are
unchanged for the retained rules. `prepare_light.py` checks that the original
proof records for all 20 goals use only retained rules.

Core32 has a separate output root, so its records are never mixed with full68:

```bash
python3 experiments/exp-2/gpu-cores/run_core32.py --phase pilot --timeout 7200
python3 experiments/exp-2/gpu-cores/run_core32.py --phase scaling --timeout 7200
python3 experiments/exp-2/gpu-cores/run_core32.py --phase all --timeout 7200
python3 experiments/exp-2/gpu-cores/summarize.py --panel core32
```

The `scaling` phase runs every SM allocation once. The `all` phase resumes those
records and adds repetitions two and three. Core32 raw records are under
`.work_hdcv/exp2_gpu_cores_core32/scale10/`. A cell remains ineligible if any
rule is capped or skipped, even when all 20 goal facts appear in the output.

## Scale-0.5 strong scaling and launch sensitivity

The memory-bounded panel uses `scale05/immutable_csr_v2` and the dense4 CSR view,
which preserves the graph topology and all 499,992,018 input edges while loading
only predicates used by core32. Both methods retain all 20 goals and the 150-GiB
RSS guard. MPS quotas 5/13/25/50/75/100 allocate observed 4/10/20/40/60/82 SMs.

```bash
python3 experiments/exp-2/gpu-cores/run_scale05.py --phase scaling --timeout 1800
python3 experiments/exp-2/gpu-cores/run_scale05_low.py --phase scaling --timeout 1800
python3 experiments/exp-2/gpu-cores/summarize.py --panel scale05
```

The launch panel holds the allocation at 20 SMs and changes only kernel launch
geometry. MiniClean defaults to grid 512 and block 1024; Agent defaults to grid
cap 256 and block 128. Total threads, or maximum total threads for the Agent,
remain constant in each comparison.

```bash
python3 experiments/exp-2/gpu-cores/run_launch.py
python3 experiments/exp-2/gpu-cores/summarize_launch.py
```

Strong-scaling records are under
`.work_hdcv/exp2_gpu_cores_scale05_formal/scale05/`; launch records are under
`.work_hdcv/exp2_gpu_launch_scale05/`. These are single-repetition sensitivity
panels, so small timing differences are not established as statistically
significant improvements.

## Shared GPU base graph

Agent batch mode uploads immutable base relation pairs once through
`GpuMatchContext`. Goal-local derived facts, delta buffers, slot views, and CUDA
streams remain private. The frozen 20-SM core32 regression is:

```bash
python3 experiments/exp-2/gpu-cores/run_shared_agent.py
```

Records and the before/after report are under
`.work_hdcv/exp2_gpu_shared_base_scale05/`. The summary separates input loading,
shared GPU initialization, per-goal preparation, and goal reasoning. The shared
run retains 20/20 hits, 466 derived facts, and zero execution or soundness
errors; end-to-end time is 782.813 seconds versus 901.095 seconds for the
original single repetition.

`GAR_DEBUG_GPU_COMPARE=1` exposes a pre-existing small-graph GPU/CPU oracle
mismatch on `synth_depth32_small/rules/all`; the old `gar_reason_debug` binary
available before this change reproduced it. Do not attribute that mismatch to
the shared-base optimization. The core32 panel is the regression oracle here.
