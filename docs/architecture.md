# Architecture

This document describes the current implementation, its state ownership, and the interfaces intended for future optimization. It is not a migration plan.

## Design invariants

1. **One symbolic deduction semantics.** Every agent variant uses exact predicate checks and the same fact semantics. Search directions may use different executors.
2. **Policies only order work.** A policy, value model, or LLM cannot create a rule, bypass a precondition, or write a fact directly.
3. **Chase and agent are siblings.** The agent library does not depend on Chase. Closure validation is composed by the application layer.
4. **Immutable inputs are shared.** A goal owns its derived delta, tombstones, working sets, and policy state.
5. **MatrixGraph remains generic.** GARAgent-specific scheduling, delta handling, and learning stay outside MatrixGraph.
6. **Costs stay explicit.** Logical work, measured executor time, proof-DAG cost, and external wall time are different metrics.

## Dependency structure

```text
                         tools/cli and examples
                                  |
                    +-------------+--------------+
                    |                            |
             gar_engine_chase             gar_engine_agent
                    |                            |
                    +-------------+--------------+
                                  |
             +--------------------+--------------------+
             |                    |                    |
        gar_graph           gar_analysis            gar_hdc
             |                    |                    |
             +---------+----------+                    |
                       |                               |
                   gar_rule                            |
                       |                               |
                matrixgraph_core                       |
```

The public CMake targets are:

| Target | Responsibility |
|---|---|
| `gar::core::rule` | GAR representation, predicates, YAML loading, rule storage |
| `gar::core::graph` | Graph arrays, dictionaries, per-goal delta, matching, exact predicates |
| `gar::core::analysis` | Predicate table, dependency graph, goal distances |
| `gar::core::hdc` | Dense and bit-packed HDC representations and kernels |
| `gar::core::engine::chase` | Full-closure CPU and GPU Chase |
| `gar::core::engine::agent` | AdaDeduce, policies, scoring, value models, and guides |
| `gar::core` | Umbrella interface target, including the rule miners |

The agent target links only graph, analysis, HDC, and rule modules. Its MatrixGraph, CUDA, and libcurl dependencies are private implementation details.

## Core data shapes

### Rules and graphs

`GARule` combines a MatrixGraph-compatible pattern with semantic fields that MatrixGraph does not own: predicates, consequent, pivot, quality, descriptions, and dictionaries.

`Graph` separates:

- immutable base arrays and entity/relation dictionaries;
- per-goal derived facts;
- per-goal tombstones;
- dynamic indexes needed by matching and predicate evaluation.

Inverse relation slots are normalized by GARAgent. An inverse edge swaps its endpoints and uses the corresponding inverse slot.

### Actions and matches

A `Motif` is a rule index plus a complete grounding of its pattern vertices. `ActionRecord` adds executor-owned state:

- stable session-local ID and insertion sequence;
- grounded rule head;
- score and admissibility;
- learned selection priority and optional guide priority;
- premise subscriptions used for exact witness updates.

A `MatchRequest` contains a pattern, a candidate cap, optional vertex pins, and an optional delta seed. A `MatchResult` contains complete embeddings and a truncation flag.

These types keep scheduling state out of MatrixGraph and make CPU/GPU matching interchangeable at the executor boundary.

## ReasoningAgent composition

`ReasoningAgent` owns or references the components for one agent configuration:

```text
ReasoningAgent::Components
├── Scorer
├── Policy
├── Executor
├── CostModel
├── RelevanceModel         optional action-goal relevance model
├── ValueModel             optional proof-star model
├── LlmStarGuide           optional initial star preferences
└── PaperGuide             optional restricted action guide
```

For each run it:

1. returns immediately if the grounded goal is already present;
2. verifies that every ML predicate has a registered model;
3. computes or injects dependency distances to the goal;
4. creates per-run witness state;
5. invokes the configured executor.

The implementation is in `core/engine/agent/include/gar/core/agent/reasoning_agent.h`.

## Configuration axes

An experiment configuration has several axes. A short method name must not hide the selected axis values.

| Axis | Values | Responsibility |
|---|---|---|
| Mode | `chase`, `dep-only`, `agent`, `agent-batch` | Select the reasoning task |
| Search direction | `forward`, `backward`, `hybrid`, `bidirectional`, `learned-strategy` | Select the executor and proof-search strategy |
| Policy | `deterministic`, `random`, `uniform-random`, `hybrid`, `selective-hybrid`, `jev`, `learned`, `adaptive`, `replay` | Select ready actions |
| Scorer | `exact`, `hdc`, `hdc-bit`, `null` | Compute candidate scores and symbolic admissibility |
| Match engine | `cpu`, `gpu` | Select the pattern-matching backend |
| Star order | `input`, `goal`, `learned` | Order rule-star expansion |
| Guide or model | relevance model, proof-star model, initial LLM guide, PaperGuide | Supply optional learned or model-based guidance |

The axes have compatibility constraints. Learned, selective-hybrid, and adaptive policies require the exact scorer. Adaptive also requires an initial LLM guide. The current learned policy supports forward and backward directions, while selective-hybrid and adaptive support forward only.

A scorer is a replaceable component inside the agent decision path. It is not an independent reasoning algorithm.

```text
rule + grounded motif + graph state + goal
                  |
                  v
                Scorer
                  |
        ScoredMotif and admissibility
                  |
                  v
                 Policy
                  |
          selected ActionRecord
                  |
                  v
                Executor
```

The scorer computes the ranking fields. The policy decides how to use them. The executor performs matching, exact predicate evaluation, and derivation. Neither the scorer nor the policy can create a fact directly.

`DeterministicPolicy` uses the exact scorer by default. Its numeric score is:

```text
total = alpha * relevance + beta * evidence - cost_weight * residual_cost
        - diversity_weight * premise_reuse - branch_weight * branch_cost
```

`branch_cost` is the maximum `log1p(BaseOutDegree(node))` over the candidate embedding. It is a static estimate of downstream fanout and is disabled by `--branch-weight 0`.

`premise_reuse` is the maximum `log1p(use_count)` over the candidate's premises. `--diversity-weight 0` disables this penalty and its accounting. The penalty discourages exhausting one repeatedly reused premise family while retaining evidence as a positive reuse signal. Repeated premise uses mark affected candidates `diversity_stale` instead of rescore them immediately. Their old priorities remain upper bounds because the penalty is monotone, and heap heads are refined before selection. Batch selection refreshes every dirty candidate first.

Witness events within one `Derive` are accumulated, deduplicated by candidate ID, and flushed once on the final witness state. The dense HDC witness norm is cached by witness count and shared by all candidates scored in that state.

Selection is lexicographic: symbolic relevance is the primary key, concrete goal-argument binding is second, and total is the secondary score within those levels. Evidence, residual cost, and the optional repeated-premise penalty therefore refine candidates without promoting them past a strictly more relevant or better goal-bound candidate. Random and learned policies retain their own score semantics.

With the null scorer, every total is zero. Deterministic selection then breaks ties by candidate order. This configuration is an agent ablation, not a separate fixed-order Chase engine.

## Reasoning modes and termination

### Chase and GoalChase

`chase` without a goal runs all input rules to a fixpoint or an explicit resource cap. Each round matches the current graph, evaluates predicates, merges new facts, and starts the next round only if the graph changed.

`chase --goal G` restricts the input to the goal dependency cone before running the same Chase loop. This is GoalChase cone-restricted closure. On CPU, a fully bound goal can also use `--goal-early-stop`, which stops after the round that derives the goal.

The default Chase limits are 100 rounds, 10,000,000 derived facts, and 1,000,000 matches per rule. A capped result is not a full closure. Check `fixpoint`, `stopped_early`, and the cap counters in `summary.yaml`.

### DepOnly

DepOnly is a separate Chase baseline, not an agent policy. It uses fixed rule order, one CPU thread, and no policy scorer, learned model, ready heap, or suspended-set scheduler.

Its rule selection depends on the target:

- A fully free target `r(_,_)` without a target attribute uses every input rule.
- A target with a constant or an attribute constraint uses the goal dependency cone.
- A nonrecursive target can prune target-head derivations that violate its constants or attributes.
- A recursive target disables target-side pruning because intermediate facts in the same predicate family may be required by a proof.

DepOnly does not stop when it derives a goal. It runs to a fixpoint by default. Explicit `--max-rounds`, `--max-derivations`, and `--max-matches` options still impose caps. Results from the former goal-stopped or capped DepOnly implementation must not be reported as results for this definition.

### Agent

`agent` runs one goal with the configured executor, policy, scorer, and match backend. Forward AdaDeduce can terminate at the goal, the logical budget, a wall limit, candidate exhaustion, a candidate cap, or a fixpoint. `--enumerate-open` continues after a goal-conforming derivation so that an open relation can produce more than one fact.

The backward executor searches from a fully bound goal and uses its depth, call, and wall limits. It does not use the forward agent's logical `--budget`. Hybrid and bidirectional directions contain backward phases, so their resource configuration must include those backward limits.

Use forward execution for open link-prediction rules whose two head endpoints are free. The current backward executor is intended for fully bound proof goals.

### Agent batch

`agent-batch` runs independent goals with shared immutable inputs and a shared dependency graph. Each worker owns its derived delta, working sets, policy state, and executor state. It is a multi-goal runner, not another reasoning policy. `--batch-size` instead controls how many ready actions one goal selects at a decision point.

## AdaDeduce execution

`AdaDeduceExecutor` is the paper's Algorithm 6 implementation and the forward executor. `DeduceSession` owns the mutable state for one goal. AdaDeduce is not a policy name.

### Main loop

1. Build execution plans for goal-reachable rules.
2. Generate complete matches and supported partial matches.
3. Score complete actions and insert them into the ready set `R`.
4. Select one action or an ordered top-k batch using the configured policy.
5. Evaluate all exact preconditions.
6. Derive a new head fact if every precondition holds.
7. Suspend actions with missing dynamic preconditions or deferrable pattern edges.
8. Propagate derived deltas to matching and waiting actions.
9. Stop at the goal unless open enumeration is enabled, or stop at an explicit limit or exhaustion.

### Ready and suspended sets

`WorkingSet` owns two different collections:

- `R` contains complete actions eligible for policy scheduling.
- `W` contains actions waiting for a dynamic predicate, a ground pattern fact, or completion of an open-side partial match.

W is not a second policy queue. Revival is driven by arrived facts and producer liveness. Once all requirements of a suspended action hold, completion can derive its head without sending it through policy selection again.

The ready heap uses guide priority as an optional first key. Deterministic and learned policies then compare relevance and concrete goal binding before their policy-specific selection priority. Position or admissibility updates must preserve the existing guide value.

### Ordered action batches

`Policy::SelectBatch` returns ordered candidate indices from a batch-start view. Deterministic, Random, Learned, and Guided policies share this interface. The executor evaluates selected actions in order and reuses static precondition results where possible.

Batch size one retains a heap-based fast path. Action batching must not be confused with multi-goal `agent-batch` execution.

## Policy variants

| Policy | Selection rule | Requirements |
|---|---|---|
| `deterministic` | Select maximum relevance, goal binding, and total in that order, with deterministic tie-breaking | None |
| `random` | Sample with seeded softmax over `total / tau` | Policy seed |
| `uniform-random` | Sample uniformly and ignore every score | Policy seed |
| `hybrid` | Hard-filter to admissible actions, then select the maximum total | None; no LLM call |
| `learned` | Preserve relevance and goal-binding tiers, then combine exact score and learned action-goal relevance within each tier | Exact scorer, relevance model, forward or backward |
| `selective-hybrid` | Preserve relevance and goal-binding tiers; use a symbolic fallback or confident model prediction for the final priority within each tier | Exact scorer, relevance model, forward |
| `jev` | Filter admissible actions, retain the handcrafted top-k, and rank them with JEV | JEV client, goal, graph, rules, and dependency graph |
| `adaptive` | Use deterministic fallback until an initial LLM guide activates learned selection | Exact scorer, relevance model, initial LLM guide, forward |
| `replay` | Reproduce recorded action IDs | Replay trace; intended for debugging |

`--search-direction hybrid` and `--policy hybrid` are unrelated settings. The first combines proof-search directions. The second filters and ranks ready actions.

`JevPolicy`, `LlmStarGuide`, and `PaperGuide` are different model entry points. JevPolicy ranks actions during execution. LlmStarGuide issues at most one initial star-ranking request per goal. PaperGuide compiles one restricted action-priority guide per goal.

## Scorer variants

| Scorer | Score behavior |
|---|---|
| `exact` | Computes exact witnessed-premise evidence, symbolic relevance, residual cost, and admissibility |
| `hdc` | Replaces action-level evidence with the dense HDC estimate while retaining symbolic relevance and exact predicate checks |
| `hdc-node` | Restricts dense evidence to witness facts that share a node with the candidate |
| `hdc-bit` | Uses binary fact vectors, deterministic majority-vote bundling, and packed Hamming similarity while retaining the same symbolic terms |
| `null` | Emits zero guidance while retaining symbolic admissibility |

HDC scoring exists to supply scores to a policy. It is a separate experimental axis because a fixed policy can run with exact, HDC, binary HDC, or null scores. This separation measures the scoring contribution without changing the selection rule. `hdc-node` and `hdc-bit` do not replace or alter dense `hdc`. Each backend has different evidence semantics.

Dense HDC uses cosine between the candidate premise bundle and the global witness bundle. `hdc-node` uses cosine between the candidate bundle and witness facts sharing a candidate node. Both are bounded without raw-dot saturation. They share the exact-premise subscription index and refresh on candidate creation and exact-premise events. Interference-only changes, including unrelated witness-norm changes, are not propagated. The resulting event-driven ranking is an online approximation, not a full rescoring after every witness update. The raw-dot scoring and upper-bound implementations have been removed. Exact precondition evaluation and goal completeness are unchanged.

With `--scorer exact --beta 0 --lambda 0`, only symbolic relevance is computed. The scorer skips exact premise overlap and residual-cost work, and the executor does not build a premise subscription index for this DG-only configuration.

`--lazy-head-known` skips score updates for candidates whose grounded conclusions already exist. `ProcessAction` only skips these candidates without changing the graph or witness. The flag is off by default. It can change ready-removal timing, tie order, and the derivation chain. Validate this mode by goal completion and proof validity rather than byte-identical chains.

`WitnessLog` maintains a node-presence bitmap and per-fact node history for observational probes and node-local scoring. `node_gate_checks`, `node_gate_rejections`, and `node_overlap_candidates` measure overlap with all witness facts. `hdc_full_dot_calls` counts full dense candidate evaluations.

Use names such as `Deterministic-Exact`, `Deterministic-HDC`, and `Deterministic-Null` when reporting scorer ablations. `NullScore-Agent` retains the goal cone, ready and suspended sets, exact preconditions, and incremental derivation. It is not DepOnly.

Star ordering is another axis. `input` preserves rule-path order, `goal` uses dependency distance, and `learned` selects between orders with a goal-level model. Proof-star value models and LLM guides do not change the action policy's identity.

## Baseline names

Use the following names for the main experiment matrix.

| Name | Configuration | Termination group |
|---|---|---|
| `Chase-Full` | `chase`, all rules, explicit engine and caps | Full closure or explicit cap |
| `DepOnly-Chase` | `dep-only`, fixed order, one CPU thread, selected full or cone program | Full closure by default |
| `Deterministic-Exact` | `agent`, forward, deterministic, exact | Goal, budget, cap, or fixpoint |
| `Random-Softmax-Exact` | `agent`, forward, random, exact, recorded seed | Goal, budget, cap, or fixpoint |
| `Learned-Relevance` | `agent`, learned, exact, recorded direction and relevance model | Direction-specific limits |
| `JEV-Policy` | `agent`, forward, jev, exact, recorded top-k and endpoint | Goal, budget, cap, or fixpoint |

Optional ablations include `UniformRandom`, `HybridPolicy`, `NullScore-Agent`, `Adaptive-Learned`, `Backward`, and `Bidirectional`. Record the full configuration tuple even when a short name is used.

Report full-closure methods separately from budgeted goal-directed methods. A full-closure wall time measures shared closure computation. A capped agent wall time measures one goal under its configured limits. Neither number alone establishes a fair speed comparison between those groups.

## Matching backends

`MatchBackend` exposes two operations:

```cpp
std::vector<MatchResult> RunBatch(
    const std::vector<MatchRequest>& requests);

void CommitDerived(
    const gar::core::graph::DerivedEdge& derived);
```

| Execution path | CPU | GPU |
|---|---|---|
| Full Chase | GARAgent host matching and predicate evaluation | MatrixGraph `GARDeduce` matching, predicate evaluation, and head emission |
| DepOnly | Fixed-order, single-threaded CPU Chase | Not supported |
| Forward agent | GARAgent host matching with base and delta inputs | GARAgent CUDA matching with base and delta inputs |
| Backward, hybrid, and bidirectional proof search | Host executor | The same host executor; only forward matching can use GPU |
| Policy, scoring, learning, and R/W scheduling | Host | Host |

The CPU `PatternMatcher` supports disconnected patterns by decomposing connected components and combining their embeddings. GPU Chase skips disconnected patterns. The GPU agent backend does not provide complete disconnected-pattern matching. The new `rule_gen` disconnected-body rules therefore require the validated CPU path.

To add another backend, implement `MatchBackend` in `core/engine/agent/src` and extend the factory without changing policy or scorer code.

## MatrixGraph boundary

MatrixGraph provides:

- immutable graph and pattern arrays;
- attribute storage and I/O;
- generic matching primitives;
- CUDA buffers, streams, and kernels;
- yaml-cpp and oneTBB build dependencies.

GARAgent owns:

- rule semantics and dependency analysis;
- base-plus-delta graph state;
- partial and delta matching strategy;
- predicate evaluation and ML model registration;
- ready/suspended scheduling and revival;
- scoring, learning, value models, and LLM guidance;
- experiment definitions and correctness checks.

There is no requirement for MatrixGraph to implement `GARAgentMatch`, and agent changes must not alter full-Chase behavior.

## Model boundaries

### Relevance models

`RelevanceModel` predicts action-goal relevance in `[0,1]`. Its input contains the HDC vector of the grounded consequent, the HDC goal vector, and the current handcrafted score. `LearnedPolicy` uses the prediction only for Top-k ordering.

`PolicyTrace` records candidates and grounded derivation premises for training. `ProofDatasetBuilder` extracts proof-DAG distances and observed negative samples. `RelevanceTrainer` optimizes mean squared error or within-goal pairwise ranking, with optional bounded negative sampling per positive. These types live under `core/engine/agent/learning` and use the same C++ encoding and inference code.

The model loader checks the feature schema, HDC dimension, HDC seed, and graph fingerprint. A prediction is never logical evidence. The executor still checks every grounded precondition.

### Proof-star value models

`ValueModel` predicts proof-star efficiency for star ordering. Its feature schema and training manifest are independent of the action-level relevance model. `--proof-star-baseline-quality-max Q` enables a selective gate: learned ordering is used only when the first baseline star's predicted efficiency is below `Q`. The default `-1` disables this gate, and `--proof-star-min-cost` remains a separate static-cost gate.

### ML predicates

`MlModelRegistry` maps a model name to an exact batched evaluator. The current CLI includes a constant adapter for controlled tests. Other evaluators can be registered by a downstream application without modifying rule semantics.

### Similarity predicates

`kSimilarity` compares two named string attributes with an explicit method, comparison operator, and threshold. It is a deterministic precondition, not an ML model or an HDC estimate. The initial implementation supports `jaccard` over case-folded character sets. Duplicate characters are ignored. Two empty sets have similarity 1, and a missing or non-string attribute makes the predicate false.

```yaml
- kind: similarity
  method: jaccard
  lhs: {var: 1, attr: name}
  rhs: {var: 3, attr: name}
  op: ">="
  threshold: 0.8
```

The predicate identity includes the method, both attributes, operator, and threshold. CPU Chase, backward search, and the agent share `EvalAntecedent`. GPU Chase rejects similarity predicates explicitly.

MatrixGraph string attributes use 64-bit byte offsets in `elem_offsets.bin` with `string_offset_width: 8` in `vertex_attr/meta.yaml`. The reader also accepts legacy 32-bit offsets. This prevents blobs larger than 4 GiB from truncating their `StringView` addresses.

### LLM clients and guides

`LlmClient` isolates OpenAI-compatible, local System One, cached, and mock clients.

`PaperGuide` compiles model output into a restricted, typed priority language. `GuideFeatureCatalog` defines every feature the model may reference. Unknown features, invalid options, and malformed responses are rejected.

See [jev_guide.md](jev_guide.md) for the three model entry points and their protocols.

## State ownership

| State | Owner | Sharing rule |
|---|---|---|
| Base graph and dictionaries | Immutable application inputs | Shared across goals |
| Derived delta and tombstones | Per-goal `AgentState` | Never shared between workers |
| Dependency graph | Immutable rule-set analysis | Shared across goals |
| R, W, producer state | Per-goal `DeduceSession` | Never shared |
| Policy RNG and action priorities | Per-goal policy instance | Never shared |
| Witness and provenance | Per-goal execution history | Never shared |
| CPU/GPU scratch state | Match backend | Backend-specific |
| Loaded relevance or proof-star model | Agent components | Read-only sharing is allowed |
| LLM response cache | Explicit external cache path | Keyed by goal, not by proof state |

## Cost accounting

`AgentResult` distinguishes:

- `logical_cost`: symbolic work charged to the configured budget;
- `execution_cost_ms`: measured non-overlapping executor phases;
- `proof_cost`: distinct ancestors in the goal proof DAG;
- `AgentResult::derived`: all facts derived during the search, including facts outside the goal proof.

CLI wall time includes additional work such as graph loading, initialization, online model calls, and output. An online guide consumes wall time but does not consume the logical action budget.

## Application layer

`gar_reason` provides Chase, DepOnly, single-goal agent, and multi-goal agent modes. `gar_analyze` provides dependency statistics, workload generation, chain comparison, and closure verification. `gar_train_policy` builds a relevance model from policy traces.

The CLI currently performs argument parsing and most component construction in `tools/cli/agent_mode.h`. The umbrella `gar::core` target also includes `gar_miner` from `tools/miner`. These are current code-organization facts, not additional semantic layers.

## Extension guidelines

- Add a policy by implementing `Policy` and preserving symbolic admissibility.
- Add a scorer by implementing `Scorer` without mutating execution history.
- Add a relevance or proof-star model only with an explicit feature schema and training manifest.
- Add a match backend through `MatchBackend`, not by adding policy logic to MatrixGraph.
- Add an LLM protocol through `LlmClient`; do not introduce Python or model-weight dependencies into the C++ core.
- Keep CPU as the default agent backend. GPU experiments must select it explicitly.
- Record caps, timeouts, fallbacks, and resource failures in experiment output.
- Follow the surrounding Google C++ style: PascalCase types, snake_case functions and variables, `k`prefixed constants, and self-contained headers.

## Validation expectations

A change is not validated by compilation alone. Depending on the touched layer, run:

- a full Release build;
- the synthetic Chase and agent workflow from the README;
- `gar_analyze verify` against the exact closure;
- CPU/GPU closure comparison for matching changes;
- single-goal and multi-worker comparison for graph-state changes;
- model true/false/unregistered cases for ML-predicate changes;
- mock and real-service runs for guide changes;
- repeated end-to-end measurements with caps and failures included for performance changes.
