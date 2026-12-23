# Exp-2: forward scalability on synthetic graphs

## Question

Measure forward reasoning as the input edge count grows from 0.2 to 1.0 of the synthetic 100M-vertex, 1B-edge graph. The experiment tests whether similarity-heavy competition makes learned and hybrid action ranking useful without backward search.

## Scale semantics

Scales are 0.2, 0.4, 0.6, 0.8, and 1.0. Scale 1.0 is the original graph. Other scales retain all 100,000,000 vertices, the same entity and relation dictionaries, and the same vertex attributes. Input edges are nested samples of the original graph.

Every premise in `proofs/proof_steps.tsv` is retained at every scale. Each remaining edge has one deterministic 64-bit hash and is retained when `hash / 2^64 < scale`. Thus smaller edge sets are subsets of larger ones. Positive goal heads remain absent from the input. Scale changes input density, not the proof answers.

This is an **edge-scalability** experiment with a fixed vertex and attribute namespace. It is not a vertex-scalability claim. Sharing dictionaries and attributes by hard links avoids four copies of 43 GB of vertex attributes.

## Rules

`rules60/` contains the 60 self-contained frozen rule directories used by both
`prepare.py` and `run.py`. Forty-four rules contain a Jaccard predicate. Every
rule directory includes both `rule.yaml` and the three `csr_*.bin`
pattern-topology files; `rules60.json` records the rule IDs and SHA-256 hash of
all four files. Reproduction therefore does not depend on rule copies under
`.work_hdcv`.

- The 24 core proof rules remain unchanged: 16 forward, four independent-star similarity, and four mixed rules.
- Twenty additional similarity variants add alternative star shapes and thresholds.
- Sixteen forward-similarity variants add a Jaccard filter to the base and recursive forward joins.

The original core proof rules are never removed or strengthened. Added rules create sound competing branches and cannot change the logical answer. Jaccard thresholds are 0.35, 0.50, 0.65, and 0.80 by family, using `dense_0` through `dense_3`.

## Goals and learning

Each scale uses the same goal IDs and constants.

| Split | Forward | Similarity | Mixed | Total |
|---|---:|---:|---:|---:|
| Training traces | 8 | 4 | 4 | 16 |
| Validation | 8 | 12 | 4 | 24 |
| Test | 8 | 12 | 4 | 24 |

Training uses binary relevance labels with pairwise ranking loss. An offline deterministic core24 teacher generates traces for the 16 training goals and 24 validation goals. The trainer reads these self-contained fact-level traces but builds the test-time predicate table from rules60. No rule-index remapping is involved. Formal Learned and Hybrid execution still uses rules60 and forward search. A separate model is trained at each scale because the graph fingerprint includes the edge count. Training and validation costs are reported separately from test execution.

Hybrid weights 0.25, 0.5, 1.0, and 2.0 are evaluated only on validation. Selection maximizes hits, then minimizes total per-goal wall time, then derived facts. The selected weight is frozen before test execution.

## Methods

| Method | Direction | Policy | Scorer | Learned/handcrafted weights |
|---|---|---|---|---|
| Deterministic | forward | deterministic | exact | 0 / 1 |
| Random | forward | softmax random | exact | 0 / 1 |
| Learned | forward | learned | exact | 1 / 0 |
| Hybrid (AdaDeduce) | forward | learned | exact | 1 / validation-selected weight |
| DepOnly | forward goal cone | full closure | exact | N/A |

Learned and Hybrid use 64-dimensional HDC fact and goal encodings inside the relevance model. Their rule evaluation remains exact. Deterministic and Random do not invoke the relevance model. Random uses seeds 7, 13, and 42 and per-goal medians; a random hit requires all three seeds to hit.

All agent runs use CPU, one worker, goal star order, alpha 1, beta 1, lambda 0, diversity weight 0.1, branch weight 0.2, HDC seed 42, policy seed 7 unless Random, fair interval 0, derivation budget 1,000,000,000, and candidate cap 10,000,000 per rule. The test agent wall limit is 120 seconds per goal.

Only methods hitting 24/24 test goals participate in efficiency ranking. Misses and timeouts remain visible. DepOnly uses four representative goals and is reported separately because full goal-cone closure is much more expensive than goal-directed execution.

## Reproduction

```bash
python3 experiments/exp-2/scalability/prepare.py --phase rules
python3 experiments/exp-2/scalability/prepare.py --phase sample --scales 0.2
python3 experiments/exp-2/scalability/prepare.py --phase convert --scales 0.2
python3 experiments/exp-2/scalability/run.py --phase smoke --scales 0.2
python3 experiments/exp-2/scalability/run.py --phase train --scales 0.2
python3 experiments/exp-2/scalability/run.py --phase validate --scales 0.2
python3 experiments/exp-2/scalability/run.py --phase main --scales 0.2
```

Use `--scales 0.2,0.4,0.6,0.8,1.0` for the full matrix. Raw graph scale assets live under `/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/scalability`. Resumable models and run records live under `.work_hdcv/exp2_scalability`.
