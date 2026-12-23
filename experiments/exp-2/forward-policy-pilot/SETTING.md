# Exp-2 pilot: complementary forward policies

## Hypotheses

1. Deterministic and Learned win on different goal states.
2. A selective Hybrid can exploit both regimes and reduce total derivation work and execution time.
3. Mixed-state goals provide within-goal complementarity, rather than only a per-goal choice between policies.

## Frozen inputs

- Graph: `.work_hdcv/synth_100m_1b_hdc/pilot_v10/friendly/dataset/immutable_csr`.
- Size: 1,000,000 vertices and 10,000,000 input edges, HDC-friendly topology.
- Test rules: `experiments/exp-2/scalability/rules60`, with 60 rules and 44 Jaccard predicates.
- Teacher rules: the dataset's `rules/all`, which is its original 24-rule core panel.
- CPU only, forward only, exact predicate evaluation, goal star order, HDC dimension 64, HDC seed 42.

## Structural goal panel

Goal selection uses generator metadata only. No execution result is used for selection.

| Regime | Train | Validation | Test | Structural motivation |
|---|---:|---:|---:|---|
| Symbolic | 16 | 8 | 8 | Short forward proofs with informative DG and evidence |
| Learning | 16 | 8 | 8 | Recursive similarity stars with tied symbolic distances |
| Mixed | 8 | 8 | 8 | Similarity step followed by a forward step |
| Total | 40 | 24 | 24 | |

The test split is frozen in `goals/test.tsv`. Validation is used for model diagnostics and Hybrid threshold selection. Test goals are excluded by the trainer.

## Learning

Four core24 teachers generate traces: deterministic, softmax-random seed 7, and uniform-random seeds 13 and 42. Multiple teachers expose alternative proof candidates and negatives. Labels come from the traced proof DAG, not from the teacher's action choice. A proof fact at distance d from the goal has target `0.5^d`; off-proof candidates are negative. This is unit proof-cost learning with pairwise ranking loss for 200 epochs. Action features include goal binding, branch cost, and premise reuse in addition to the original score and witness features.

The trainer builds the rules60 predicate table and excludes all test goals. Learned and Hybrid share one frozen model.

## Policies

- **Deterministic**: lexicographic DG relevance, goal binding, and exact symbolic total.
- **Learned**: pure learned relevance prediction.
- **Hybrid**: `selective-hybrid`. DG relevance remains the first ordering layer. Within that tier, decisive exact evidence uses the deterministic goal-binding and symbolic order without model inference. Otherwise a model prediction at least `prediction_min` can override both goal binding and the symbolic total.

Hybrid validation searches `evidence_max` in 0.25, 0.50, 0.75, 1.00 and `prediction_min` in 0.55, 0.65, 0.75. Selection maximizes validation hits, then minimizes wall sum and derived facts. The chosen configuration is frozen before test.

All arms use exact scoring, alpha 1, beta 1, lambda 0, diversity weight 0.1, branch weight 0.2, derivation budget 1,000,000,000, candidate cap 10,000,000, and a 60-second agent wall limit per goal.

## Evaluation

Only a 24/24-hit method enters efficiency ranking. Report paired per-goal wall and derived results, regime aggregates, Learned/Deterministic win counts, and an Oracle(D,L) diagnostic. Oracle is hindsight only and is not a formal method. Hybrid must improve both total derived and wall sum to support the main hypothesis.

## Commands

```bash
python3 experiments/exp-2/forward-policy-pilot/run.py --phase train
python3 experiments/exp-2/forward-policy-pilot/run.py --phase smoke
python3 experiments/exp-2/forward-policy-pilot/run.py --phase validate
python3 experiments/exp-2/forward-policy-pilot/run.py --phase test
```

Raw runs and the model are under `.work_hdcv/exp2_forward_policy_pilot`. Final aggregates are `summary.json` and `summary.md` in this directory.

## Learned-star follow-up

The candidate-only pilot found no derived-fact complementarity. Decision traces showed that the first star could enumerate and evaluate a large decoy candidate set before the correct rule star was generated. Candidate learning cannot reorder stars that do not yet have ready actions.

`star_probe.py` therefore learns rule-level proof efficiency from the 40 train goals using the same rules60 set as evaluation. For each rule, proof-DAG extraction produces `proof_facts` and `derived_facts`. The learned quality is `(proof_facts + 0.5) / (derived_facts + 1)`. This is a train-only rule statistic stored in a generated rules copy. It is not computed from validation or test outcomes.

The final arms all use exact predicate evaluation and deterministic candidate ordering. They differ only in star control:

- **Deterministic** uses the original rules and baseline goal-distance star order.
- **LearnedStar** always uses learned proof-efficiency ordering.
- **HybridStar** uses learned ordering only when the first baseline star's quality is below `baseline_quality_max`. Otherwise it preserves the baseline order.

Validation scans `baseline_quality_max` in 0.005, 0.01, 0.05, and 0.10. Only a 24/24-hit configuration is eligible. Selection minimizes derived facts and then wall time. The frozen threshold is 0.01. It activates learned ordering on all 8 similarity validation goals and preserves deterministic ordering on the other 16 goals. Test was run once after freezing this threshold.

| Test method | Hits | Derived | Wall sum s |
|---|---:|---:|---:|
| Deterministic | 24/24 | 2,430 | 131.1248 |
| LearnedStar | 24/24 | 683 | 10.6698 |
| HybridStar | 24/24 | **648** | **8.0097** |
| Oracle(D,L), diagnostic only | 24/24 | 648 | 8.1656 |

LearnedStar has fewer derived facts on 8 test goals, while Deterministic has fewer on 3. HybridStar activates learned ordering on 8 test goals and improves both aggregate metrics over both parents. Per-regime and per-goal results are in `star_summary.json`.

```bash
python3 experiments/exp-2/forward-policy-pilot/star_probe.py --phase trace
python3 experiments/exp-2/forward-policy-pilot/star_probe.py --phase learn
python3 experiments/exp-2/forward-policy-pilot/star_probe.py --phase probe
python3 experiments/exp-2/forward-policy-pilot/star_probe.py --phase gate
python3 experiments/exp-2/forward-policy-pilot/star_probe.py --phase test
```

Raw star runs are under `.work_hdcv/exp2_forward_policy_star_probe`. Final aggregates are `star_summary.json` and `star_summary.md` in this directory. These are single-run wall measurements on the shared CPU; small wall differences should not be interpreted as repeated-trial effects.
