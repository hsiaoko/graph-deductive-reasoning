#pragma once

// Motif: mu = (phi, h) — a candidate rule application: rule index plus one
// embedding of its pattern, matched by labels and edges alone (PatternMatcher
// homomorphism + vertex-label post-filter, the exact miner/chase convention;
// preconditions X are NOT tested at selection time, paper §3.1).

#include <cstdint>
#include <vector>

#include "gar/core/agent/fact.h"
#include "gar/core/graph/graph.h"
#include "gar/core/rule.h"

namespace gar::core::analysis {
class PredicateTable;
}  // namespace analysis

namespace gar::core::engine {
namespace agent {

struct Motif {
  std::uint32_t rule = 0;
  std::vector<std::uint32_t> embedding;  // one vertex id per pattern vertex
};

// ScoredMotif: a motif with its score breakdown (paper §4.1).
struct ScoredMotif {
  Motif motif;
  double rel_fam = 0.0;   // goal relevance: gamma^d(p0)
  double rel_evd = 0.0;   // exact witnessed share or HDC cosine estimate
  double rel = 0.0;       // relevance plus optional experimental confidence
  double goal_binding = 0.0;  // bound goal arguments matched by the new head
  double dcost = 0.0;     // estimated application cost, unwitnessed premises
  double premise_reuse = 0.0;  // max log-scaled prior use of a premise
  double branch_cost = 0.0;    // max static log-scaled binding out-degree
  double price = 0.0;     // completion-price lower bound w0 + d(p0) (§3.4)
  double total = 0.0;     // symbolic/evidence/cost score within the DG level
  bool admissible = false;  // d(p0) < inf and the grounded conclusion is new
  // Premise accounting behind rel_evd (filled by the scorers): the exact
  // counts, rendered "x/y" into the Jev state text.
  std::uint32_t premises_total = 0;
  std::uint32_t premises_witnessed = 0;
};

// Rule-level static score (embedding-independent), the policy-first half
// of the incremental greedy: the policy picks a RULE before any matching
// happens, so the rule score may only use terms that do not need an
// embedding — rel_fam, confidence, and the completion price. rel_evd and
// dcost stay motif-level (computed after matching, inside the rule).
struct ScoredRule {
  std::uint32_t rule = 0;
  double rel_fam = 0.0;   // consequent-only goal relevance: gamma^d(p0)
  double confidence = 0.0;
  double price = 0.0;     // w0 + d(p0) (§3.4)
  double priority = 0.0;  // alpha*(rel_fam + nu2*conf) — the ordering key
};

// Rule head resolution, identical to the chase (cpu_chase_engine.cpp): the
// slot comes from the consequent's edge label; the grounded endpoints are
// the consequent's (src, dst), overridden by `pivot` when it has size 2.
struct RuleHead {
  bool valid = false;
  std::uint32_t slot = 0;
  std::uint32_t pu = 0, pv = 0;  // pattern vertices whose grounding is the head
};
RuleHead ResolveRuleHead(const gar::GARule& rule);

// Stable key of a motif for the failure registry: rule + embedding.
std::uint64_t MotifHash(std::uint32_t rule, const std::uint32_t* emb,
                        std::uint32_t n);

// Grounds every premise of the motif to a Fact: each pattern edge (inverse
// slots normalized to base slot with swapped endpoints) plus each grounded
// antecedent predicate. The conclusion is NOT a premise. Used by the
// scorers (rel_evd / dcost) and by the executor (witness on application).
void GroundPremises(const gar::GARule& rule, const Motif& mu,
                    const gar::core::graph::Graph& g,
                    const gar::core::analysis::PredicateTable& table,
                    std::vector<Fact>* out);

}  // namespace agent
}  // namespace gar::core::engine
