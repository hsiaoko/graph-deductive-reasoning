# DBLP all-hit efficiency with zero unobserved confidence

## Why this variant exists

The legacy DBLP proof-star assets assigned confidence `(proof_facts + 0.5) / (derived_facts + 1)`. Rules with no training observations therefore received confidence 0.5. The only rule with positive proof evidence, `gar_000000`, had confidence about 0.004, so LearnedStar prioritized four unobserved three-edge rules over the observed useful rule.

This is a cold-start asset bug, not evidence that Deterministic is intrinsically superior. The corrected asset uses `proof_facts / derived_facts` when observations exist and 0.0 otherwise. Unobserved rules no longer receive the highest priority.

The goal set, methods, and 900-second limit are identical to `experiments/exp-2/all-hit-efficiency/SETTING.md`. Deterministic, candidate-Learned, LearnedStar, HybridStar, and DepOnly use seeds 7, 13, and 42. Random is a reduced reference and uses only seed 7, so its numbers are not three-seed medians. The legacy results are preserved. This variant uses separate work and report directories.

## Smoke verification

On `collab(0,291164)` (`g005`, seed 7), the correction changed LearnedStar from 28,929 derived facts, 190,012 selections, one candidate cap, and 57.394 seconds to 2,049 derived facts, 2,305 selections, zero caps, and 26.015 seconds. The corrected path matches the Deterministic derivation count and restores the expected rule order.

## Reproduce

```bash
python3 experiments/exp-2/all-hit-efficiency/run.py \
  --dataset dblp --phase all --rebuild-star --random-seeds 7 \
  --work-root .work_hdcv/exp2_all_hit_efficiency_zero_prior \
  --output-root experiments/exp-2/all-hit-efficiency-zero-prior
```

`--rebuild-star` learns new proof-star assets from the frozen DBLP teacher traces. It does not overwrite the legacy assets. Existing corrected assets are reused on restart. The candidate relevance model and all other settings are unchanged.

Only all-hit methods receive derived and wall entries in `summary.md`. DBLP soundness remains N/A because complete ground truth is unavailable.
