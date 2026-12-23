# Sparse forward varying-sigma on Synth Scale 1.0

Status: sigma 6/12/24/48/96/192/384 are complete with all 35 test panels.
The first append-only sigma 192 run is archived as a diagnostic. Corrected
interleaved sigma 192 and 384 use the same frozen goals and models. All panels
have strict rule-set nesting. Sigma 6 has 9/12 covered goals for every method
and is excluded from efficiency ranking; every other method panel has 12/12
hits, 12/12 core-recursive multi-step proofs, and zero candidate caps. These are
goal-reaching runs with early termination, not fixed-work full-chase runs, so
wall time need not increase monotonically when a policy skips all new fillers.

The self-contained rule assets are stored under `rules/sigma{6,12,24,48,96,192,384}`.
Every rule directory contains `rule.yaml` and the three `csr_*.bin` topology
files. `frozen_rules.json` records membership, source mapping, nesting quotas,
and SHA-256 content hashes. `orders/sigma192.txt` and `orders/sigma384.txt` freeze
the corrected interleaved execution order; these files must be passed through
`--rule-order` when reproducing those cells outside `run.py`.

The sigma 96 validation results below are not test results. Every method had
8/8 hits, 8/8 core-recursive multi-step targets, and zero candidate caps.

| Method | Derived | Exec wall s | Panel wall s |
|---|---:|---:|---:|
| Deterministic | 216 | 320.833100 | 1181.319481 |
| candidate-Learned | 216 | 324.772200 | 1187.112065 |
| LearnedStar | 216 | 237.517100 | 1115.597365 |
| HybridStar | 216 | 256.072800 | 1128.138072 |

## Scope and hard constraints

The sigma values are 6, 12, 24, 48, 96, 192, and 384. The panels are nested and
frozen with SHA-256 seed 20261218. The 12 test goals are unchanged for every
sigma. Sigma 6 contains the base/recursive rules for only three families, so it
can cover at most 9/12 goals and is not eligible for efficiency comparison; its
raw observations are retained rather than dropping the fourth family.
`extend_sigma192.py` adds 48 L2 and 48 L4 rules to sigma 96.
`extend_sigma384.py` adds 96 L2 and 96 L4 rules to sigma 192. Both preserve
every pre-existing rule ID and byte and use stable SHA-256 extension order.
The initial extension appended new numeric IDs after all old rules; because the
loader sorted directory names and goal search stopped early, those new rules
never affected evaluations. Corrected 192/384 runs pass `--rule-order` with the
full panel sorted by stable source order, interleaving old and new rules. The
append-only outputs are under `.work_hdcv/.../append_order_archive` and are not
formal scalability results.

All methods use unlimited pattern matching: `--max-candidates-per-rule 0`.
Intermediate matches must be controlled by rule topology and predicates, never
by truncating a match table. Test aggregation requires zero candidate-cap
events, 12/12 hits, and 12/12 targets derived after round one by a core
recursive rule. A winning candidate-Learned or LearnedStar configuration must
also reduce derived facts, execution wall, and panel wall relative to
Deterministic, with execution wall above 10 seconds and panel wall below 7200
seconds. Missing these criteria is reported rather than repaired by deleting
rules, goals, or methods.

## Why the panel uses connected motifs

`DeduceSession::GoalPins()` deliberately suppresses final-goal pins for every
rule whose head belongs to a recursive predicate family. This is needed for
completeness because intermediate facts of that predicate may be necessary.
The first disconnected fillers therefore lost their goal pins when the core
recursive rules were present, although their isolated microbenchmarks were
pinned and small.

At Scale 0.2, each of `fw_a_00` and `fw_b_00` has about 2.17 million edges.
Their disconnected L2 cross-product is therefore infeasible without goal pins.
The first combined teacher run was killed by SIGKILL after completing only one
of 24 goals. This was a resource failure, not a goal miss. The active panel
uses connected motifs so recursive-family pin suppression cannot create a
disconnected cross-product.

## Rules

Each family retains its original two-hop base rule and recursive `fw_c/fw_b`
rule. Fillers have the same `fw_c` head and remain in the goal dependency cone.
All their pattern edges are connected:

- L2 is `fw_a(x0,x1), fw_b(x1,x2)` with head `fw_c(x0,x2)`. It is a
  predicate-constrained duplicate of the base topology.
- L4 is `fw_a(x0,x1), fw_b(x1,x2), fw_a(x2,x3), fw_b(x3,x4)` with head
  `fw_c(x0,x4)`. Jaccard compares the two internal `fw_a` destinations.

Jaccard thresholds in the original cells are 0.55, 0.75, 0.90, 0.95, and 0.99
over four dense attributes. Sigma 192 adds 0.65 to the candidate pool. Sigma
384 also considers 0.50, 0.60, 0.70, 0.80, 0.85, and 0.98. Thresholds control
predicate-passing candidates, not raw connected-path matches before predicate
evaluation. Sigma 12 contains two L2 and two L4 representatives so the frozen
policy sees both cost classes. The 12/24/48/96/192/384 cells contain respectively
2/8/20/44/92/188 L2 rules and 2/8/20/44/92/188 L4 rules, plus the eight core
rules. Rule order and nested filler selection are fixed before validation and
test. There are no L5 rules.

The closure audit excludes targets proved directly by a filler from efficiency
claims. It does not assume that a same-head filler is necessarily a near miss.

## Training and execution

Training runs once on sigma 12 at Scale 0.2: 24 Deterministic teacher runs and
16 Random teacher runs. The candidate model and proof-star quality are frozen
and reused at every sigma. Rules absent from sigma 12 receive zero proof
confidence. Validation and test use Scale 1.0 with mixed graph fingerprints.

The methods are Deterministic, Random, candidate-Learned, LearnedStar, and
HybridStar. Random uses one seed (7), not a multi-seed sweep. All use CPU,
forward search, exact predicates, HDC64, HDC seed 42, policy seed 7, one worker,
batch size one, a 150-second per-goal wall limit, and unlimited pattern matches.
HybridStar selects its threshold on each sigma's validation goals. Execution
wall is the sum of per-goal times; panel wall includes graph loading and the
complete batch. Training is reported separately. Summary tables show raw metrics
for incomplete cells as well as an explicit efficiency-eligibility flag.

## Diagnostics and archived drafts

The combined diagnostic used sigma 12, including the recursive core, on goals
`fw_0_2_4` and `fw_1_2_6`, with unlimited matching. Both goals hit and both
targets were derived by their core recursive rule. Execution took 6.58379 and
6.15863 seconds respectively; each derived 17 facts and reported zero candidate
caps. The two-goal batch wall was 213.257 seconds and peak RSS was 84,713,600
KB. This diagnostic is not part of the formal validation or test matrix.

The earlier L5 and disconnected L2/L4 drafts are retained under
`.work_hdcv/exp2_varying_sigma_forward_sparse/l5_panel_draft` and
`.work_hdcv/exp2_varying_sigma_forward_sparse/disconnected_l24_draft`.
Their isolated microbenchmarks do not represent the connected panel and must
not be used as formal results.

## Outputs

Run `prepare.py`, then `run.py --sigma 96 --phase pilot`. `--phase all` runs
validation, test, and aggregation for a selected sigma. Raw files live under
`.work_hdcv/exp2_varying_sigma_forward_sparse`. Per-cell reports are
`sigmaXX/summary.md` and `summary.json`; combined reports are `summary.md` and
`summary.json` here.
