# Varying-sigma setting

Status: RUNNING. The experiment tests how rule count affects proof work and
execution time without selecting rules or goals from test outcomes.

## Inputs

The graph is the fixed Scale 0.2 sample of `synth_100m_1b_hdc`, with 100M
vertices, approximately 200M input edges, and all attributes. All cells use the
same 64 train, 32 validation, and 20 test goals as `scalability-star`.

Sigma values are 24, 36, 48, 60, 68, 80, 92, 104, 116, and 128. The 24-rule backbone comes only from
the generator-recorded proof DAGs for the original 50-goal panel. It covers the
20-goal test subset and contains no method-specific proof selection. Remaining
rules through sigma 68 are added by a fixed SHA-256 order with seed 20261215,
independent of rule cost and prior method performance. Sigmas 80 through 128
retain all 68 original rules and append unused rules from the same generator's
200-rule pool, again in fixed SHA-256 order with the same seed. Subsets are nested
and preserve the original rules68 order, rule IDs, and content hashes.
`frozen_rules.json` records IDs, extension provenance, and content hashes.

## Training and execution

Each sigma independently trains proof-star and candidate relevance on the same
64 training goals and selects the HybridStar threshold on the same 32 validation
goals. Models and thresholds are frozen before the 20 test goals run. Training
cost is separate from inference cost. No model is trained or tuned on test goals.

The methods are Deterministic, candidate-Learned, LearnedStar, and HybridStar.
Candidate-Learned is diagnostic rather than an expected winner. All use CPU,
forward search, exact predicates, HDC64, HDC seed 42, policy seed 7,
one worker, batch size one, a 120-second per-goal wall limit, and a 10M candidate
cap. DepOnly and Random are not formal methods. Random teacher traces are used
only for relevance training.

Only a method hitting 20/20 goals enters the efficiency ranking. No goal, rule,
or sigma is removed because of a miss or an unfavorable result. Reports include
Derived, per-goal execution wall, whole-panel wall, candidate caps, and family or
depth breakdowns in the JSON. Complete Chase ground truth is unavailable, so
whole-run soundness is N/A.

## Hypothesis and outputs

Low sigma may favor Deterministic, high sigma may favor LearnedStar, and
intermediate sigma may benefit HybridStar when the two orderings complement
each other. These are hypotheses, not selection criteria. No test-set Oracle or
outcome-based rule selection is used.

Run `run_all.py` for the serial Scale 0.2 matrix. Raw resumable assets live under
`.work_hdcv/exp2_varying_sigma`. Per-cell reports are `sigmaXX/summary.md` and
`summary.json`; combined reports are `summary.md` and `summary.json` here.

## Scale 1.0

`run_scale10.py` runs the same ten nested rule subsets, goal splits, methods, and
training protocol on `/ssd_data/zhuxk/graphs/KG/synth_100m_1b_hdc/immutable_csr`.
It does not reuse or overwrite Scale 0.2 measurements. Models and HybridStar
thresholds are trained separately for each sigma on Scale 1.0. Cells run serially
to bound memory, and completed cells are reused. Raw assets are under
`.work_hdcv/exp2_varying_sigma_scale10`; reports are under `scale10/sigmaXX`, with
combined reports at `scale10/summary.md` and `scale10/summary.json`. The full-hit
requirement and 120-second per-goal limit are unchanged.

Status: the Scale 1.0 matrix was stopped because the per-sigma training cost was
too high. Sigma 24 is complete with 20/20 hits for all four methods. Sigma 36 has
partial training and validation assets but no formal test report. Sigmas 48
through 128 were not started. Partial outputs are retained for diagnosis and are
not included in the varying-sigma summary.
