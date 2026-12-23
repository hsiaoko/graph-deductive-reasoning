# DBLP expanded structural-rule policy experiment

## Purpose

Test whether a more diverse DBLP rule set exposes complementary Deterministic, candidate-Learned, and candidate-level Hybrid behavior. The original six-rule experiment has only one proof-positive rule and gives HybridStar no goal-level gate variation. This variant expands structural competition without changing the graph or test answers.

## Rules

The graph is the original DBLP CSR with 317,080 vertices and 1,049,866 collab edges. No synthetic attributes are added. The source data has no vertex attributes, so this experiment does not claim Jaccard or string-similarity evaluation.

Rules are mined once with:

```bash
build/bin/mine_graph_rules \
  --csr /ssd_data/zhuxk/graphs/KG/dblp/immutable_csr \
  --out .work_hdcv/dblp_structural_policy/rules3 \
  --min-supp 100 --min-conf 0.001 \
  --max-edges 3 --min-body-edges 2 --print 30
```

This produces 15 rules: the original two-edge and star forms plus additional three-edge chain and inverse variants. Mining hyperparameters are fixed before policy comparison, not selected by test winners.

## Goals and methods

The frozen depth-matched split from `dblp-deep-policy` is regenerated with the same salt: 24 test, 24 train, and 12 validation goals, equally stratified over rounds 2–5. Existing DBLP splits are excluded and goal IDs are globally unique.

The core test methods are:

- Deterministic
- candidate-Learned
- candidate-level `selective-hybrid`

Random and DepOnly are also included as reduced references. Every method uses seed 7 only. All use the original DBLP graph and a 900-second per-goal limit; the policy methods use CPU forward search, exact scoring, and goal star order. A method enters the efficiency ranking only if all 24 goals hit. Misses remain visible.

Models and star assets are retrained with the 15-rule set. Candidate Hybrid thresholds are selected on Deterministic-solved validation goals only, using the same 12-point evidence/prediction grid as the depth-matched experiment. Test goals are never used for training, tuning, or filtering.

## Run

```bash
python3 experiments/exp-2/dblp-deep-policy/run.py \
  --phase all --core-only \
  --rules .work_hdcv/dblp_structural_policy/rules3 \
  --work-root .work_hdcv/exp2_dblp_structural_policy \
  --output-root experiments/exp-2/dblp-structural-policy
```

After the core test completes, add the two reduced references and regenerate the five-method report without rerunning core results:

```bash
python3 experiments/exp-2/dblp-deep-policy/run.py \
  --phase test --references-only \
  --rules .work_hdcv/dblp_structural_policy/rules3 \
  --work-root .work_hdcv/exp2_dblp_structural_policy \
  --output-root experiments/exp-2/dblp-structural-policy

python3 experiments/exp-2/dblp-deep-policy/run.py \
  --phase aggregate --with-references \
  --rules .work_hdcv/dblp_structural_policy/rules3 \
  --work-root .work_hdcv/exp2_dblp_structural_policy \
  --output-root experiments/exp-2/dblp-structural-policy
```

The final report is `summary.md`. A Deterministic win remains a valid result; no outcome-based rule or goal filtering is permitted.
