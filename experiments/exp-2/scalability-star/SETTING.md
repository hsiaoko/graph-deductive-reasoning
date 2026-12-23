# Scalability-star setting

## Panel

The experiment uses nested edge samples of `synth_100m_1b_hdc` at scales 0.2,
0.4, 0.6, 0.8, and 1.0. These contain approximately 200M through 1B input edges.
Every scale retains all 100M vertices, all attributes, and every recorded proof
premise. The same rules and goals are used at every scale.

The 68 rules comprise the existing 60 rules and eight three-edge `cc` rules.
Fifty-two rules contain a Jaccard predicate. Original proof rules and their
difficulty are unchanged. One fixed random permutation of all rule IDs defines
the initial order at every scale; the mapping and content hashes are in
`rules68.json`. The complete frozen inputs are stored in `rules68/`, with
`rule.yaml` and all three `csr_*.bin` topology files for every rule. Both
`prepare.py` and `run.py` use this directory directly, so reproduction does not
depend on rule files under `.work_hdcv`.

The disjoint splits contain 64 train, 32 validation, and 20 test goals. The test
panel is a performance-blind, fixed-hash stratified subset of the original 50
goals. It contains ten forward, eight similarity, and two mixed goals. Forward
goals retain the depth distribution 2/2/3/3 at rounds 1/2/4/8. Similarity goals
retain two goals at each of those depths. The original 50-goal panel and its
scale 0.2 report are preserved as `goals/test_full50.tsv` and
`scale02/summary_full50.*`.

## Learning and execution

Training is performed only at scale 0.2. Candidate relevance and proof-star
models, plus the HybridStar validation threshold, are frozen before test. Scales
0.4 through 1.0 reuse those assets without retraining or reselecting the
threshold. Cross-scale inference explicitly enables
`--allow-mixed-graph-fingerprints`; HDC dimension and seed checks remain active.

All agent methods use CPU, forward search, exact predicates, 64-dimensional HDC
for candidate learning, one worker, batch size one, and a 120-second per-goal
wall limit. The pilot runs seed 7. Scale 0.2 also has an additional Random seed
8 sanity check reported separately.

The methods are Deterministic, Random, candidate-Learned, LearnedStar, and
HybridStar. DepOnly is excluded from the scalability panel. Its earlier raw
records are retained but omitted from the formal summaries. Only a method
hitting 20/20 goals enters the efficiency ranking. No goal or rule is removed
because of a miss or an unfavorable result.

The pilot does not assume a complete Chase closure. Goal reachability is
supported by the retained proofs, but whole-run soundness against complete
ground truth is reported as N/A until an uncapped closure is available.

## Outputs

`run_all.py` executes scales 0.4 through 1.0 sequentially. Only one scale runs at
a time to bound peak memory. Existing per-goal outputs are reused when their
commands match. Intermediate CSRs created and marked as owned by this driver
are removed only after complete aggregation; their verification reports are
retained. Scale 0.6 and 0.8 CSRs are under
`/ssd_data/zhuxk/workspace/policy_workspace`; scale 1.0 uses the existing full
CSR.

Raw resumable assets live under `.work_hdcv/exp2_scalability_star`. Per-scale
reports are `scaleXX/summary.md` and `summary.json` beneath this experiment
directory. The combined reports are `summary.md` and `summary.json` here. Scale
0.2 reuses per-goal execution measurements from the full 50-goal batches, so its
whole-panel wall time is reported as unavailable rather than attributing the
50-goal batch time to the 20-goal subset.
