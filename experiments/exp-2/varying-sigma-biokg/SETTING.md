# BioKG varying-sigma setting

Status: RUNNING. This experiment measures rule-count scaling on the real
OGBL-BioKG graph without selecting rules or goals from policy performance.

## Inputs and nested rules

The graph is `/ssd_data/zhuxk/graphs/KG/ogbl-biokg/immutable_csr`, with 93,773
entities, 51 base relations, and 4,762,677 base edges. The source pool is the
frozen 720-rule set in `.work_hdcv/biokg_hdc_pool/rules`.

Sigma values are 24, 48, 72, 96, 120, and 144. Rules are ordered by SHA-256 with
seed 20261216, independently of support, confidence, execution cost, and policy
results. Each subset is a strict prefix of this order. `frozen_rules.json` stores
rule IDs and content hashes.

The sigma24 full Chase closure is the common reachability backbone. All training,
validation, and test goals are sampled from this closure before any policy run.
Consequently, every goal remains logically reachable in every larger nested rule
set. This avoids selecting a proof from any compared policy and avoids random
subsets that make goals unreachable.

## Goals and training

Each difficulty stratum (round1, round2, and deep) supplies 32 stable-hash selected
goals: 16 train, 8 validation, and 8 test. The resulting split is 48 train, 24
validation, and 24 test goals, with no shared fact specs. If any stratum lacks 32
goals, preparation fails rather than silently changing the quota.

Each sigma independently trains proof-star and candidate relevance on the 48
training goals. HybridStar selects its quality gate on the 24 validation goals.
Models and thresholds are frozen before the 24 test goals run. No test trace or
test result is used for training or rule selection.

## Methods and execution

The methods are Deterministic, Random, candidate-Learned, LearnedStar, and
HybridStar. Random uses exact-score softmax action selection with policy seed 7.
Candidate-Learned is diagnostic. All use CPU, forward search, exact predicates,
HDC64, HDC seed 42, one worker, batch size one, a 300-second per-goal wall limit,
and a 10M candidate cap. DepOnly is not part of this matrix. Random teacher traces
are also used for relevance training, but formal Random results come only from
the separate test-panel runs.

Only a method hitting 24/24 goals enters the efficiency ranking. Reports include
Derived, execution wall, whole-panel wall, candidate caps, and soundness against
the complete 720-rule Chase closure. No goal or sigma is removed for a miss or an
unfavorable result.

Run `run_all.py` for the serial matrix. Raw resumable assets live under
`.work_hdcv/exp2_varying_sigma_biokg`. Combined reports are `summary.md` and
`summary.json` in this directory.

## Full Chase monotonicity control

`run_full_chase.py` runs the same six rule subsets on the same graph with no goal,
no dependency-cone pruning, and no goal-directed early stop. Every cell must reach
fixpoint with one CPU thread, at most 100 rounds, and no observed derivation or
match cap. The script records final derived facts, match embeddings, derivation
candidates, summed per-round Chase wall, and whole-process wall. It checks that
final derived counts are nondecreasing across nested sigmas. Policy methods are
not applied to this control because they share the same full-closure semantics.
