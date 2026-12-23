# Exp-2: varying rule complexity

## Question

Measure how candidate policies behave as one recursive rule becomes more expensive to evaluate. Each cell contains exactly one rule. The eleven nested cells C0 through C10 contain one through eleven Jaccard predicates. The pilot runs first on Synth Scale 0.2 and advances to Scale 1.0 only after every small-scale cell completes with all goals hit and no candidate caps. This is a candidate-selection experiment, not a star-ordering experiment.

## Pilot scope

The pilot uses two test goals, `sim_0_7` and `sim_0_11`, whose independently generated proofs contain two and four applications of `sim_jaccard_0`. The source graph already contains initial `sim_p_00` facts, so no base rule is needed.

C0 is the unmodified `sim_jaccard_0` rule. Each subsequent cell appends exactly one predicate and preserves all earlier predicates. C1–C5 compare pattern variables 1 and 2 on `dense_1`, `dense_2`, `dense_3`, `random_0`, and `random_1`. C6–C10 compare variables 0 and 1 on `dense_0`, `dense_1`, `dense_2`, `dense_3`, and `random_0`. Every added threshold is 0.05. The graph pattern remains the two-edge recursive `P/Q` motif; only predicate-evaluation complexity changes.

`prepare.py` reads the actual CSR string attributes for every proof binding and rejects a panel if any added predicate invalidates a target proof. The minimum proof Jaccard for every added predicate is recorded in `frozen.json`. The ten additions use distinct attribute/variable-pair combinations rather than repeated no-op predicates.

The self-contained frozen assets are stored under `rules/C0` through `rules/C10`; no candidate match cap is used. The same rules and goals are used at both scales, and Scale 0.2 retains every proof premise.

## Methods

- Deterministic: exact evidence scoring and deterministic candidate order.
- NoEvidence: deterministic policy with `NullScorer`; all guidance scores are zero, so selection falls back to candidate-enumeration order. It is not the Random baseline.
- Random: uniform candidate order, seed 7.
- Learned: candidate relevance only, with handcrafted weight zero.
- LearnedStar: deterministic candidates plus the proof-star model. With one rule this is an expected degenerate control.
- Hybrid: selective candidate hybrid plus proof-star support. Its pilot gate is fixed at evidence 0.75 and prediction 0.65; this is not validation-tuned.
- DepOnly: dependency reachability without graph matching. Its C0/C4 observations are retained as diagnostics; it does not evaluate the added predicates and is not a real-execution efficiency baseline.

The pilot reuses the scale-0.2 scalability-star candidate and star models only to falsify or support the experimental mechanism. These zero-shot results are not final model-quality claims. Formal experiments must retrain on disjoint train goals, tune Hybrid only on validation goals, and freeze a larger test panel before execution.

## Execution

```bash
python3 experiments/exp-2/varying-rule-complexity/run.py --scale 0.2 --phase all
python3 experiments/exp-2/varying-rule-complexity/run.py --scale 0.2 --phase aggregate
# Inspect scale02/pilot_summary.md before advancing.
python3 experiments/exp-2/varying-rule-complexity/run.py --scale 1.0 --phase all
```

The default scale is 0.2 and the default levels are C0 through C10. Existing matching outputs are reused. A Scale 1.0 execution refuses to start until the Scale 0.2 summary has all eleven cells for the six real-execution methods, 2/2 hits, and zero candidate caps. This gate checks correctness and completion; the experimenter must still inspect whether each rule provides meaningful candidate-ordering headroom.

Results are scale-separated under `.work_hdcv/exp2_varying_rule_complexity/scale02` and `scale10`. The interrupted direct Scale 1.0 C0 observations are archived under `scale10` and are not formal results.

All agent runs use forward CPU execution, exact scoring, goal star order, one worker, batch size one, HDC dimension 64, HDC seed 42, policy seed 7, a 150-second per-goal limit, and unlimited candidate matching. Only cells with 2/2 hits are eligible for pilot efficiency comparisons. Derived facts, evaluations, execution time, and batch panel time must be reported separately. The Scale 1.0 pilot must not run concurrently with another large graph job.
