# Exp-2: HDC varying depth

## Question

Measure Exact, HDC, and No-evidence ranking on goals first derived at chase rounds 4, 8, 16, and 24. All methods use the same forward executor and exact rule evaluation. Ranking changes execution order only.

## Frozen inputs

- Graph: `.work_hdcv/dbpedia_exp1/csr`.
- Rules: `experiments/exp-2/hdc-varying-depth/rules`.
- Similarity predicate: `jaccard(name(x0), name(x2)) >= 0.2` in each of the six colour-related rules.
- Goal source: `experiments/overall-performance/evidence_ranking/colour_selective02_chase/closure_edges.tsv`.
- Frozen goals: `goals.tsv` in this directory, four goals per round.
- Input closure: 90,782 facts, 25 productive rounds, fixpoint at round 26.

Rounds 8, 16, and 24 use seed 20261206 and four sampled goals per round. Round 4 is a separately selected medium-cost panel. It was chosen to place HDC between the original round-4 and round-16 cost ranges. It must be reported as selected, not as a uniform random sample.

## Methods

| Arm | Policy | Scorer | Beta | Diversity weight | Branch weight |
|---|---|---|---:|---:|---:|
| Exact | deterministic | exact | 1 | 0.1 | 0.2 |
| HDC | deterministic | hdc | 1 | 0.1 | 0.2 |
| No-evidence | deterministic | null | 0 | 0 | 0 |

All arms use forward search, goal star order, alpha 1, lambda 0, HDC dimension 128, HDC seed 42, policy seed 7, fair interval 0, candidate cap 10,000,000 per rule, derivation budget 1,000,000,000, and agent wall limit 300 seconds. Report only runs with 4/4 hits at each depth.

The score for Exact and HDC is DG relevance plus evidence, premise-reuse diversity, and static base-graph branch cost. No-evidence retains DG relevance and deterministic candidate order but has no evidence term. Derived facts are always produced by exact rule evaluation.

## Execution template

Run from the repository root. Substitute a row from `goals.tsv` and one method configuration.

```bash
build/bin/gar_reason \
  --mode agent --engine cpu --search-direction forward \
  --policy deterministic --star-order goal \
  --csr .work_hdcv/dbpedia_exp1/csr \
  --rules experiments/exp-2/hdc-varying-depth/rules \
  --goal 'SPEC_FROM_GOALS_TSV' \
  --scorer hdc --alpha 1 --beta 1 --lambda 0 \
  --diversity-weight 0.1 --branch-weight 0.2 \
  --hdc-dim 128 --hdc-seed 42 --policy-seed 7 --fair-interval 0 \
  --budget 1000000000 --wall-limit 300 \
  --max-candidates-per-rule 10000000 \
  --out OUTPUT_DIRECTORY --print 0
```

The original driver is `experiments/overall-performance/evidence_ranking/run_evd.py`. For rounds 8, 16, and 24 it can regenerate the sample with `--seed 20261206 --rounds ROUND --per-round 4`. Round 4 must use `goals.tsv`, not that random sampler.

## Source result directories

- Round 4: `work_dbpedia_selective02_branch02_r04_between_r16`.
- Round 8: `work_dbpedia_selective02_branch02_r08`.
- Round 16: `work_dbpedia_selective02_branch02_r16`.
- Round 24: `work_dbpedia_selective02_branch02_r24`.

These paths are relative to `experiments/overall-performance/evidence_ranking`. Reported times are uninstrumented `execution_cost_ms`. Probe runs are separate and their instrumentation time is excluded.
