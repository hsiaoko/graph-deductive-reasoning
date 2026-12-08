# Synthetic 100M/1B sigma experiment

Status: FULL MATRIX RUNNING. The 64-bit attribute rebuild eliminated the deep-similarity crash. All four smoke methods wrote both goal summaries without soundness failures. Deterministic and HDC-DG64 hit only the similarity goal; AdaDeduce and Backward-DG hit both goals. Smoke artifacts are under `.work_hdcv/synth_sigma/smoke_runs`, separate from formal results under `.work_hdcv/synth_sigma/runs`.

## Question

Measure how rule count changes goal completion, derivation work, and execution time on the synthetic 100M-vertex and 1B-edge graph.

`sigma` is the number of rules in a nested subset: 10, 50, 100, 150, or 200. Sigma 10 contains eight forward base rules, `sim_jaccard_0`, and `mixed_0`. Larger subsets start with `core24` and add deterministically ordered variants. Every subset preserves the order of the next one.

## Frozen inputs

- Graph and attributes: `/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr`.
- Expanded rules: `/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/rules/all`.
- Test goals: all 64 rows in `goals/test.tsv`.
- Test strata: 32 forward, 24 similarity, and 8 mixed goals.
- CPU only, one agent worker, forward star order `goal`, HDC seed 42, policy seed 7, and 64 HDC dimensions.
- Agent wall limit: 30 seconds per goal. Candidate cap: 10,000,000 per rule.
- Batch external timeout: 120 seconds per goal, with an 1,800-second minimum. This covers graph loading, per-goal engine overhead, and shutdown. Runs without a batch summary are retried; completed summaries are reused.

## Methods

| Name | Configuration |
|---|---|
| Deterministic | Forward, deterministic, exact, alpha=1, beta=1 |
| Random | Forward, random, exact, seeds 7, 13, and 42 |
| Learned | Forward, learned, exact, relevance model trained on sigma 200 |
| AdaDeduce | Hybrid, deterministic, exact, alpha=1, beta=1 |
| DG-only | Forward, deterministic, exact, alpha=1, beta=0 |
| HDC-DG64 | Forward, deterministic, dense HDC, alpha=1, beta=1 |
| Null-Agent | Forward, deterministic, null scorer |
| Backward-DG | Backward, deterministic, exact, alpha=1, beta=0 |

Learned uses one model trained on sigma 200. Its sigma 10 through 150 results measure transfer to nested rule subsets. Policy traces come from eight stratified training goals. The model is not trained on the test or validation goals.

Random is aggregated by the per-goal median across three seeds. A random-goal hit requires all three seeds to hit.

## DepOnly

DepOnly uses the same five sigma values and four test goals: one shallow forward, one deep forward, one deep similarity, and one mixed goal. Each run uses a separate process with a 3,600-second external timeout. It is a full goal-cone closure baseline and is reported separately from goal-directed agents. External timeouts count as misses.

## Outputs

The runner and nested subsets are under this directory. Raw records and logs are under `.work_hdcv/synth_sigma`. The final report is `summary.md` and `summary.json` in this directory and in the work directory.
