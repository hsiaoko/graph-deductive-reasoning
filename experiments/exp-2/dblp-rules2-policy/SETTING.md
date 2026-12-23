# DBLP two-rule policy experiment

## Purpose

Reduce the DBLP runtime by retaining only the two two-edge chain rules. The four star rules are removed. This is a separate rule-budget experiment, not a continuation of the six-rule or fifteen-rule efficiency rankings.

## Rules and goals

Rules `gar_000000` and `gar_000001` are symlinked from the original DBLP rule set. Their CPU Chase run produces `closure_edges.tsv` with SHA-256 `17e5e19bbb035cd6658eadb92935ffb84aa1a2c3f1a57c69be1190130eae2193`, identical to the original six-rule closure. The Chase output is capped and is not treated as complete ground truth.

The same frozen depth-matched split is therefore reused: 24 test, 24 train, and 12 validation goals, stratified over rounds 2–5. No goal is selected by policy outcome.

All methods use seed 7 and a 60-second per-goal limit. Policy methods use CPU forward search and exact scoring. The core methods are Deterministic, candidate-Learned, LearnedStar, and candidate-level selective-Hybrid. Random and DepOnly are then run as references. Only methods hitting all 24 test goals enter the efficiency ranking.

## Run

```bash
python3 experiments/exp-2/dblp-deep-policy/run.py \
  --phase all --core-only --seeds 7 --wall-limit 60 \
  --rules .work_hdcv/dblp_rules2_policy/rules \
  --work-root .work_hdcv/exp2_dblp_rules2_policy \
  --output-root experiments/exp-2/dblp-rules2-policy

python3 experiments/exp-2/dblp-deep-policy/run.py \
  --phase test --references-only --seeds 7 --wall-limit 60 \
  --rules .work_hdcv/dblp_rules2_policy/rules \
  --work-root .work_hdcv/exp2_dblp_rules2_policy \
  --output-root experiments/exp-2/dblp-rules2-policy

python3 experiments/exp-2/dblp-deep-policy/run.py \
  --phase aggregate --with-references --seeds 7 --wall-limit 60 \
  --rules .work_hdcv/dblp_rules2_policy/rules \
  --work-root .work_hdcv/exp2_dblp_rules2_policy \
  --output-root experiments/exp-2/dblp-rules2-policy
```

The final six-method report is `summary.md`.
