# DBLP depth-matched policy experiment

## Motivation

The earlier DBLP split trained and validated only on round-1 goals while testing on rounds 3–7. Its reference-solved validation goals derived only the goal fact, so the Hybrid gate was tuned on trivial searches. Candidate-Learned also had successful teacher traces for only 10 of 24 training goals.

This experiment tests whether depth-matched training changes policy quality. It does not change the Deterministic algorithm or select goals by a desired winner.

## Frozen split

- Source: the existing DBLP capped closure. It is used to define goals, not as complete soundness ground truth.
- Rounds 2, 3, 4, and 5 are represented equally.
- Test: 6 goals per round, 24 total.
- Train: 6 goals per round, 24 total.
- Validation: 3 goals per round, 12 total.
- Stable-hash selection uses salt `dblp-deep-policy-v1` before any policy run.
- Existing DBLP test, train, and validation facts are excluded.
- Goal IDs have split-specific prefixes, so train and validation traces cannot share directories.
- The split manifest freezes file hashes. Restarts reuse the split without rewriting it.
- No goal is removed because of a miss, timeout, cap, or unfavorable result.

## Methods and execution

The methods are DepOnly, Deterministic, Random, candidate-Learned, candidate-level `selective-hybrid`, LearnedStar, and HybridStar. All agent methods use CPU forward search, exact scoring, goal star order, batch size 1, and the same 900-second per-goal limit. Candidate-level Hybrid preserves dependency-graph relevance as the first ordering layer and uses learned predictions only inside that tier. It is distinct from HybridStar, which gates rule ordering.

Deterministic, candidate-Learned, candidate-level Hybrid, LearnedStar, and HybridStar use seeds 7, 13, and 42. Random and DepOnly use only seed 7 as reduced references. Per-goal numeric values are medians over each method's configured seeds. A method enters the efficiency ranking only if every frozen test goal hits on every configured seed. Other methods report coverage only.

Teacher tracing retains the existing DBLP hybrid-deduction setting. Candidate training rejects test goals and uses validation only for evaluation. LearnedStar uses zero confidence for rules without training observations.

Full validation gives Deterministic and LearnedStar 8/12 hits, with identical derivation counts on their successful goals. There is no all-hit HybridStar configuration, so its fallback threshold maximizes validation coverage. Candidate-level Hybrid tunes `evidence_max` over 0.25, 0.50, 0.75, and 1.00 and `prediction_min` over 0.55, 0.65, and 0.75 on the eight Deterministic-solved validation goals. This outcome-based filtering is restricted to validation and is recorded in `validation_efficiency_manifest.json`. No test goal is removed or used for tuning.

## Reproduce

```bash
python3 experiments/exp-2/dblp-deep-policy/run.py --phase all
```

Raw runs and assets live under `.work_hdcv/exp2_dblp_deep_policy`. The final report is `experiments/exp-2/dblp-deep-policy/summary.md`. DBLP soundness remains N/A because complete ground truth is unavailable.

## Interpretation

The experiment can show whether depth-matched training lets candidate-Learned, candidate-level Hybrid, LearnedStar, or HybridStar outperform Deterministic. A Deterministic win remains a valid outcome. No post-hoc test-goal filtering or baseline weakening is permitted.
