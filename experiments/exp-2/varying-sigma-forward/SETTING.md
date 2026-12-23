# Forward varying-sigma on Synth Scale 1.0

Status: PREPARED. No formal test has run.

## Hard acceptance criteria

Every sigma must report all four methods with 12/12 test hits and 12/12 verified
multi-step targets. A target is multi-step only if its closure record derives
that exact target after the first round using a rule with a recursive `fw_c`
premise; a direct `base`, `base2`, or other input-only proof does not count.
Only such methods enter the efficiency ranking.

At least candidate-Learned or LearnedStar must beat Deterministic in all three
metrics: fewer derived facts, lower execution wall, and lower whole-panel wall.
That learned method's execution wall must exceed 10 seconds. Every method's
whole-panel wall must be below 7200 seconds. HybridStar may also win, but it
does not replace the candidate-Learned/LearnedStar requirement. Failed criteria
are reported, never repaired by deleting goals, rules, or methods.

## Rules

Sigma values are 12, 24, 48, 96, 192, and 394. All subsets contain eight core
rules: `fw_base` and `fw_recursive` for forward families 0 through 3. These core
rules preserve the recorded proof for every selected goal.

The panel adds all 52 other original forward rules for those families and 334
Jaccard variants of the base and recursive stars. Variants cover four dense
attributes and thresholds from 0.25 through 0.99. Four family-balanced base
similarity rules enter first so sigma 12 also contains alternative proof
candidates. SHA-256 seed 20261217 freezes extension selection, nested filler
order, global rule IDs, and content hashes before execution. No test result is
used to select rules.

## Goals and training

Only forward families 0 through 3 are used. The previous similarity panel was
rejected because its recorded recursive goals had one-step alternative proofs.
For each relation, SHA-256 seed 20261217 selects goals without performance
feedback. Training has 16 goals at depths 1, 2, 4, and 8. Validation has 8 goals
at depths 2 and 4. Test has 12 goals at depths 2, 4, and 8. Original split
boundaries are preserved.

Training runs once on sigma 12 at Scale 0.2: 24 Deterministic teacher runs and
16 Random teacher runs. The resulting candidate model, proof-star confidence,
and rule IDs are frozen and reused for every sigma. Rules absent from sigma 12
receive zero proof confidence rather than being retrained on later test
conditions. Validation and test run on Scale 1.0 with mixed-graph fingerprints
enabled. HybridStar selects its threshold on each sigma's validation goals.

## Execution and pilot

The methods are Deterministic, candidate-Learned, LearnedStar, and HybridStar.
All use CPU, forward search, exact predicates, HDC64, HDC seed 42, policy seed 7,
one worker, batch size one, a 150-second per-goal wall limit, and a 10M candidate
cap. Twelve goals bound the nominal execution allowance to 1800 seconds per
method, leaving room for graph loading under the 7200-second panel limit. The
outer batch watchdog adds 3600 seconds to the nominal per-goal allowance; it
does not change any method's 150-second per-goal limit.

The pilot uses validation goals only at sigma 12. The formal matrix is limited
to sigma 12, 24, 48, and 96. Validation and test check full coverage, genuine
multi-step targets, learned-family advantage, and the time window. Execution
wall is the sum of per-goal times. Panel wall includes graph loading and the
complete batch. Training is performed once and reported separately.

## Outputs

Run `prepare.py`, then `run.py --sigma 12 --phase pilot`. Run `--phase all` for
each of sigma 12, 24, 48, and 96; completed assets are reused. Raw files live
under `.work_hdcv/exp2_varying_sigma_forward`. Per-cell reports are
`sigmaXX/summary.md` and `summary.json`; combined reports are `summary.md` and
`summary.json` here.
