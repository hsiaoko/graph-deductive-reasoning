# FinReflectKG and DBLP all-hit efficiency

## Purpose

This benchmark applies one eligibility rule to every method: derived facts and execution time are comparable only when the method hits every goal in the same frozen goal set under the same per-goal wall limit.

The original 50-goal FinReflectKG and 12-goal DBLP experiments remain separate coverage and robustness experiments. This benchmark does not replace them and does not claim full coverage of those goal sets.

## Goal selection

The benchmark constructs reference-solved subsets from the existing held-out test and validation goals. A goal enters a subset only if Deterministic hit it in the reference outputs:

| Dataset | Test goals | Test reference seeds | Validation goals | Validation reference seed |
|---|---:|---|---:|---:|
| FinReflectKG | 11 | 7 | 13 | 7 |
| DBLP | 4 | 7, 13, 42 | 10 | 7 |

No training goal is included. Learned models and proof-star assets are frozen and reused from `experiments/exp-2/learned-star-overall`. Deterministic is rerun for all formal seeds after goal selection, so selection-run timings are not reused as formal measurements.

This is a reference-solved efficiency benchmark. Selection favors operational solvability by the reference method and is not an unbiased coverage sample. That limitation must accompany the results.

## Frozen execution protocol

- CPU, forward search, exact predicate evaluation.
- `--star-order goal`, batch size 1, fair interval 0.
- Common 900-second per-goal wall limit for every method.
- Formal seeds 7, 13, and 42; per-goal numeric values are medians across seeds.
- Methods: DepOnly, Deterministic, Random, candidate-Learned, LearnedStar, HybridStar.
- Hybrid validation considers only configurations that hit every validation goal. Among those, it minimizes derived facts and then execution wall time.
- Test runs preserve every miss and timeout.

## Reporting rule

A method enters the efficiency table only if it hits every goal for every formal seed. Its derived facts, execution wall, and panel wall are then reported. Otherwise those three fields are `—`; only coverage and soundness remain visible.

Partial derivations and timeout wall times stay in the JSON audit output but are not completion-cost measurements. The original coverage experiment remains the place to report `Hits@900` on the full hard goal sets.

FinReflectKG has complete ground-truth closure for soundness checks. DBLP is marked `complete_ground_truth=false`, so derived-fact soundness remains N/A rather than being inferred from goal hits.

## Outputs and commands

Work outputs are under `.work_hdcv/exp2_all_hit_efficiency/<dataset>`. The frozen goal membership is recorded in each dataset's `selection_manifest.json`.

```bash
python3 experiments/exp-2/all-hit-efficiency/run.py \
  --dataset finreflectkg --phase all
python3 experiments/exp-2/all-hit-efficiency/run.py \
  --dataset dblp --phase all
```

The combined report is written to `experiments/exp-2/all-hit-efficiency/summary.md` and `summary.json`.
