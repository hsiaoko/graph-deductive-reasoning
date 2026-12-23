# Four-dataset learned-star experiment

## Scope

Datasets are FinReflectKG, DBpedia, OGBL-BioKG, and DBLP. The compared agent methods are DepOnly, Deterministic, Random, candidate-Learned, LearnedStar, and HybridStar. All agent methods use forward search and exact predicate evaluation. Chase is a shared closure reference, not a per-goal method. No LLM or JEV is used.

LearnedStar always applies train-derived proof-efficiency ordering with deterministic candidate selection. HybridStar applies it only when the first baseline star's quality is below a validation-frozen threshold. Candidate-Learned is the existing action-goal relevance policy and is distinct from both star arms.

## Isolation

- Test goals are fixed before star training. Existing frozen test panels are retained where available.
- Rule quality uses successful Deterministic teacher traces from train goals only.
- Candidate relevance uses train traces for fitting and validation traces only for evaluation. Test goals are rejected by the trainer.
- Candidate pairwise training uses 50 epochs and at most 8 evenly spaced negatives per positive. This avoids the unbounded positive-by-negative Cartesian product on BioKG.
- DBLP teachers use hybrid deduction. Their runtime graph fingerprints differ because backward phases commit different facts; the shared CSR entity and relation dictionaries are unchanged. Only DBLP enables mixed-fingerprint trace training, while test-goal rejection remains enforced.
- Hybrid thresholds are selected on validation only. Test is run after freezing the threshold.
- No goal is removed because of timeout, miss, cap, or an unfavorable method result.

FinReflectKG uses 40 train and 10 validation goals from each of rounds 1, 2, and 3. Its 50 test goals remain unchanged.

For each rule, the learned quality is `(proof_facts + 0.5) / (derived_facts + 1)`. The proof facts come from the traced proof DAG; derived facts include all successful derivations in the same teacher run. The generated rules copy is used only by star arms.

## Execution

- CPU, forward, exact scorer, goal star order, batch size 1, fair interval 0.
- Budget 1,000,000,000; candidate cap 10,000,000; HDC dimension 128 for candidate learning.
- Internal wall limit 900 seconds per goal and an external timeout with a 60-second margin.
- Seeds 7, 13, and 42. Numeric per-goal metrics use the median across seeds; a goal is a hit only if all seeds hit.
- Agent batches use one worker for serial timing. DepOnly runs one goal per process.
- Reports separate per-goal execution wall from full-panel end-to-end wall, including graph and rule loading.
- When complete ground truth is available, every run's derived closure is independently checked against it. Otherwise soundness is N/A.
- A method enters efficiency ranking only when every test goal hits on every seed. Otherwise its coverage is reported without a full-hit efficiency claim.

Validation first evaluates Deterministic and LearnedStar. Candidate Hybrid thresholds are the midpoints between observed baseline qualities. Because an inactive gate preserves the Deterministic path, validation outcomes are composed from the paired runs. Only the selected threshold is executed as a real Hybrid validation run, whose per-goal derived counts must match the composition exactly.

## Correctness limits

DBpedia's previous shared baseline timed out and is not complete ground truth. DBLP's previous closure is capped, and its old forward Deterministic runs had zero hits within 600 seconds. These conditions remain visible in the report. A capped or incomplete closure is never called complete ground truth, and missing soundness verification is not reported as a pass.

## Outputs

`run.py` is the resumable driver. Raw assets and runs live under `.work_hdcv/exp2_learned_star_overall/<dataset>`. Each dataset produces `summary.json`; the experiment directory receives a combined `summary.json` and `summary.md` after aggregation.
