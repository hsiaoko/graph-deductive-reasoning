# Similarity varying-sigma on Synth Scale 1.0

Status: STOPPED. The sigma 56 validation pilot produced 8/8 hits for every
method, but every LearnedStar proof derived only the target fact in one step.
The generator reuses the same pair-mask seed across recursive steps, so the
recorded proof depth is not the minimal proof depth under this rule set. The
panel therefore measures one-step rule selection, not deep deduction. End-to-end
wall times were 797.467 seconds for Deterministic, 722.801 for LearnedStar, and
693.489 for HybridStar; the 178x execution-only ratio excludes graph loading and
is not a meaningful end-to-end claim. The formal matrix was stopped before a
test report was produced. Outputs are retained for diagnosis only.

## Rationale

The stopped panel spent most time on forward goals and regenerated 160 teacher
traces per sigma on the full graph. Its 24-rule cell also lacked alternative
similarity proofs, so every method derived the same facts. This panel isolates a
structural regime where proof ordering can matter: many valid similarity rules
compete for the same four relation families, while generator-recorded proofs
provide learnable low-cost choices.

## Rules

Sigma values are 56, 80, 104, and 128. Every subset contains the same 24 core
rules. Fillers first add the 56 non-core similarity rules from the original
60-rule similarity panel, then 48 strict similarity variants. The variants use
the recorded `p,q -> p` star shape, four dense attribute columns, and Jaccard
thresholds 0.85, 0.90, and 0.95 for each of the four families. They are valid
rules, not syntactically disabled rules or guaranteed-false predicates.

SHA-256 seed 20261217 fixes both the nested filler order and the global rule IDs
before execution. Subsets preserve those IDs and their order. `frozen_rules.json`
records source IDs, variant definitions, selected IDs, and content hashes. No
rule is selected using test performance.

## Goals and training

Goals come only from the generator's similarity family. For each relation,
SHA-256 seed 20261217 selects one goal at each required depth without looking at
performance. Training uses depths 1, 2, 4, and 8, producing 16 goals. Validation
uses depths 2 and 4, producing 8 goals. Test uses all four depths, producing 16
goals. The original train, validation, and test splits remain disjoint.

Teacher generation and model training use Scale 0.2 only. Each sigma generates
24 Deterministic teacher runs (train plus validation) and 16 Random teacher runs,
down from 160 full-graph teacher runs in the stopped design. Proof-star and
candidate models are trained separately for each sigma. Validation and test run
on Scale 1.0 with mixed-graph fingerprint checks explicitly enabled. The test
panel is not used for the pilot or threshold selection.

## Pilot and formal comparison

The pilot runs only sigma 56 validation. It passes only if all four methods hit
8/8 validation goals and LearnedStar or HybridStar has both fewer derived facts
and lower execution wall time than Deterministic. A failed pilot stops the
matrix before test. The pilot does not alter the frozen test goals.

The formal methods are Deterministic, candidate-Learned, LearnedStar, and
HybridStar. All use CPU, forward search, exact predicates, HDC64, HDC seed 42,
policy seed 7, one worker, batch size one, a 120-second per-goal wall limit, and
a 10M candidate cap. Only a method hitting 16/16 test goals enters the
efficiency ranking. Derived and execution wall are sums over test goals; panel
wall is end-to-end batch time. Training cost is reported separately from test.

The intended result is that fixed-order Deterministic evaluates low-yield
similarity branches, while proof-star confidence favors rules supported by
training proofs. This is a hypothesis to verify on validation, not a license to
remove unfavorable goals, rules, or methods.

## Outputs

Run `python3 experiments/exp-2/varying-sigma-sim/prepare.py`, then use `run.py`.
`--sigma 56 --phase pilot` runs the validation-only pilot. `--phase all` runs the
formal matrix and reuses completed training and validation assets. Raw assets
live under `.work_hdcv/exp2_varying_sigma_sim`. Per-cell reports are
`sigmaXX/summary.md` and `summary.json`; combined reports are `summary.md` and
`summary.json` in this directory.
