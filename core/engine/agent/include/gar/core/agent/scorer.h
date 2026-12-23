#pragma once

// Scorer: candidate-motif scoring (paper §4). The within-level score is
//   f = alpha*relevance + beta*evidence - cost_weight*dcost
//       - diversity_weight*premise_reuse.
// Relevance is gamma^d(p0). Evidence is the distinct witnessed-premise share
// or an HDC estimate. Deterministic selection compares relevance, concrete
// goal binding, and this score in that order. Confidence is optional and
// disabled by default. Similarity never establishes predicate truth.

#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "gar/core/analysis/predicate_table.h"
#include "gar/core/agent/cost_model.h"
#include "gar/core/agent/motif.h"
#include "gar/core/hdc/encoder.h"
#include "gar/core/hdc/evidence.h"
#include "gar/core/rule.h"

namespace gar::core::engine {
namespace agent {

class AgentState;
class WitnessLog;
struct Goal;

struct HandcraftedConfig {
  double alpha = 1.0;
  double beta = 1.0;         // evidence weight
  double gamma = 0.5;        // goal-distance decay
  double cost_weight = 1.0;  // residual evaluation-cost weight
  double diversity_weight = 0.0;  // repeated-premise family penalty
  double branch_weight = 0.0;     // static candidate fanout penalty
  double nu2 = 0.5;          // experimental confidence weight
  bool use_confidence = false;
  // Level-preserving predicate prior rho_q (paper LLM guide): multiplies the
  // symbolic relevance gamma^d(q) by rho_q to reorder predicates WITHIN one
  // distance level. With rho_max/rho_min < 1/gamma a nearer predicate still
  // outranks any farther one, so goal-level completeness is unchanged. Empty
  // map = uniform prior (plain gamma^d). Keyed by PredicateTable id.
  std::unordered_map<std::uint32_t, double> predicate_prior;
};

// Rebuilt once per goal: the goal's d(.) table plus the predicate table it
// indexes (the two travel together — distances are meaningless without the
// id mapping), the chain witness and the current state.
struct ScoringContext {
  const std::vector<std::uint32_t>* distances;
  const gar::core::analysis::PredicateTable* predicates;
  const WitnessLog* witness;
  const AgentState* state;
  const Goal* goal;
};

using ActionFeatures = std::array<double, 14>;

inline ActionFeatures ComputeActionFeatures(const GARule& rule,
                                            const ScoredMotif& score,
                                            const CostModel& cost_model) {
  return {score.price,
          static_cast<double>(rule.num_edges()),
          std::log1p(rule.quality.support),
          score.rel_fam,
          score.rel_evd,
          rule.quality.confidence,
          score.dcost,
          score.total,
          score.price - cost_model.RuleLowerBound(rule),
          static_cast<double>(score.premises_witnessed),
          static_cast<double>(score.premises_total),
          score.goal_binding,
          score.branch_cost,
          score.premise_reuse};
}

class Scorer {
 public:
  virtual ~Scorer() = default;
  virtual void BeginGoal() const {}
  virtual void Score(const GARule& rule, const Motif& mu,
                     const ScoringContext& ctx, ScoredMotif* out) const = 0;
  // Default: serial loop (deterministic by construction).
  virtual void ScoreBatch(const std::vector<GARule>& rules,
                          const std::vector<const Motif*>& mus,
                          const ScoringContext& ctx,
                          std::vector<ScoredMotif>* out) const {
    out->clear();
    out->reserve(mus.size());
    for (const Motif* mu : mus) {
      out->emplace_back();
      Score(rules[mu->rule], *mu, ctx, &out->back());
    }
  }
  virtual void ScoreValuesBatch(const std::vector<GARule>& rules,
                                const std::vector<const Motif*>& mus,
                                const ScoringContext& ctx,
                                std::vector<ScoredMotif>* out) const {
    out->clear();
    out->reserve(mus.size());
    for (const Motif* mu : mus) {
      out->emplace_back();
      Score(rules[mu->rule], *mu, ctx, &out->back());
      out->back().motif = Motif{};
    }
  }
  // Rule-level static score (see ScoredRule): the incremental greedy's
  // policy-first selection ranks rules before any matching. Exact and HDC
  // share the same symbolic static terms (the HDC readout is
  // embedding-level evidence only); the null scorer emits zero guidance.
  // out->rule is NOT set (the caller knows the index).
  virtual void ScoreRule(const GARule& rule, const ScoringContext& ctx,
                         ScoredRule* out) const = 0;
  // Whether the scorer reads a witness HDC evidence vector. Exact/null skip
  // bundle maintenance; each HDC backend requests only its own representation.
  virtual bool NeedsHdcWitness() const { return false; }
  virtual bool NeedsHdcBitWitness() const { return false; }
  virtual bool NeedsHdcNodeIndex() const { return false; }
  // Incremental scorers subscribe ready candidates to their grounded premises.
  // Dense and node-local HDC refresh on candidate creation and exact-premise
  // events, without propagating interference-only witness changes.
  virtual bool SupportsIncrementalScoring() const { return false; }
  virtual bool NeedsPremiseIndex() const { return false; }
  virtual bool UsesPremiseUsePenalty() const { return false; }
  virtual const HandcraftedConfig* handcrafted_config() const { return nullptr; }
};

class ExactScorer final : public Scorer {
 public:
  ExactScorer(HandcraftedConfig cfg, const CostModel* cost_model)
      : cfg_(cfg), cost_(cost_model) {}

  void Score(const GARule& rule, const Motif& mu, const ScoringContext& ctx,
             ScoredMotif* out) const override;

  void ScoreRule(const GARule& rule, const ScoringContext& ctx,
                 ScoredRule* out) const override;

  bool SupportsIncrementalScoring() const override { return true; }
  bool NeedsPremiseIndex() const override {
    return cfg_.beta != 0.0 || cfg_.cost_weight != 0.0 ||
           cfg_.diversity_weight != 0.0;
  }
  bool UsesPremiseUsePenalty() const override {
    return cfg_.diversity_weight != 0.0;
  }
  const HandcraftedConfig* handcrafted_config() const override { return &cfg_; }

 private:
  HandcraftedConfig cfg_;
  const CostModel* cost_;
};

// NullScorer: scoring ablation ("--scorer null"). Keeps the symbolic
// admissibility check (d(p0) < inf and conclusion not yet in Gamma — the
// agent's termination/correctness guard) but emits no guidance: rel_fam /
// rel_evd / rel / dcost / total / price are all zero. Greedy policies then
// degenerate to candidate-enumeration order (score ties break to lower
// index), and branch-and-bound degenerates to uniform-cost search.
class NullScorer final : public Scorer {
 public:
  NullScorer() = default;

  void Score(const GARule& rule, const Motif& mu, const ScoringContext& ctx,
             ScoredMotif* out) const override;

  void ScoreRule(const GARule& rule, const ScoringContext& ctx,
                 ScoredRule* out) const override {
    (void)rule;
    (void)ctx;
    (void)out;  // all zeros: rule order falls back to rule index
  }

  bool SupportsIncrementalScoring() const override { return true; }
};

class HdcScorer final : public Scorer {
 public:
  enum class Backend {
    kDense,
    kNodeLocal,
    kBinary,
  };

  HdcScorer(HandcraftedConfig cfg, const CostModel* cost_model,
            gar::core::hdc::HdcEncoder encoder,
            Backend backend = Backend::kDense)
      : cfg_(cfg), cost_(cost_model), enc_(encoder), backend_(backend) {}

  void BeginGoal() const override { static_rule_cache_.clear(); }

  void Score(const GARule& rule, const Motif& mu, const ScoringContext& ctx,
             ScoredMotif* out) const override;

  void ScoreValuesBatch(const std::vector<GARule>& rules,
                        const std::vector<const Motif*>& mus,
                        const ScoringContext& ctx,
                        std::vector<ScoredMotif>* out) const override;

  void ScoreRule(const GARule& rule, const ScoringContext& ctx,
                 ScoredRule* out) const override;

  bool SupportsIncrementalScoring() const override {
    return backend_ != Backend::kBinary;
  }
  bool NeedsPremiseIndex() const override {
    return backend_ != Backend::kBinary;
  }
  bool UsesPremiseUsePenalty() const override {
    return cfg_.diversity_weight != 0.0;
  }
  bool NeedsHdcWitness() const override {
    return backend_ != Backend::kBinary;
  }
  bool NeedsHdcBitWitness() const override {
    return backend_ == Backend::kBinary;
  }
  bool NeedsHdcNodeIndex() const override {
    return backend_ == Backend::kNodeLocal;
  }

 private:
  using FactVector =
      std::variant<gar::core::hdc::DenseVector, gar::core::hdc::Hypervector>;
  using CandidateEvidence =
      std::variant<gar::core::hdc::EvidenceVector,
                   gar::core::hdc::Hypervector>;

  // Fact-vector memo key: both fact encodings are pure functions of (pred
  // symbol, args, arity) under a fixed encoder; candidates repeat premise facts
  // heavily (same predicates, overlapping constants). Equality-compared, so
  // hash collisions never alias two facts. Capped — clearing only forces
  // recomputation, never changes a score.
  struct FactVecKey {
    std::uint64_t pred, a0, a1;
    std::uint32_t arity;
    bool operator==(const FactVecKey& o) const = default;
  };
  struct FactVecKeyHash {
    std::size_t operator()(const FactVecKey& k) const {
      std::uint64_t h = k.pred;
      h = (h ^ k.a0) * 0xBF58476D1CE4E5B9ull;
      h = (h ^ k.a1) * 0x94D049BB133111EBull;
      h = (h ^ k.arity) * 0xD6E8FEB86659FD93ull;
      return static_cast<std::size_t>(h ^ (h >> 31));
    }
  };

  struct PreparedCandidateKey {
    const GARule* rule;
    std::vector<std::uint32_t> embedding;
  };
  struct PreparedCandidateView {
    const GARule* rule;
    const std::vector<std::uint32_t>& embedding;
  };
  struct PreparedCandidateKeyHash {
    using is_transparent = void;
    template <typename T>
    std::size_t operator()(const T& k) const {
      std::uint64_t h = MotifHash(
          0, k.embedding.data(),
          static_cast<std::uint32_t>(k.embedding.size()));
      h ^= reinterpret_cast<std::uintptr_t>(k.rule) +
           0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
      return static_cast<std::size_t>(h ^ (h >> 31));
    }
  };
  struct PreparedCandidateKeyEqual {
    using is_transparent = void;
    template <typename T, typename U>
    bool operator()(const T& a, const U& b) const {
      return a.rule == b.rule && a.embedding == b.embedding;
    }
  };
  struct StaticRuleTerms {
    double rel_fam;
    double price;
    RuleHead head;
    bool admissible;
  };
  struct PreparedCandidate {
    PreparedCandidate(std::vector<Fact> premises, std::uint32_t dim,
                      Backend backend)
        : premises(std::move(premises)),
          evidence(
              backend != Backend::kBinary
                  ? CandidateEvidence(
                        std::in_place_type<gar::core::hdc::EvidenceVector>, dim)
                  : CandidateEvidence(
                        std::in_place_type<gar::core::hdc::Hypervector>, dim)) {}
    std::vector<Fact> premises;
    CandidateEvidence evidence;
    double norm = 0.0;
  };

  const StaticRuleTerms& GetStaticRuleTerms(const GARule& rule,
                                            const ScoringContext& ctx) const;
  const PreparedCandidate& PrepareCandidate(const GARule& rule, const Motif& mu,
                                            const ScoringContext& ctx) const;
  void ScoreImpl(const GARule& rule, const Motif& mu, const ScoringContext& ctx,
                 bool copy_motif, ScoredMotif* out) const;

  HandcraftedConfig cfg_;
  const CostModel* cost_;
  gar::core::hdc::HdcEncoder enc_;
  Backend backend_;
  mutable std::unordered_map<const GARule*, StaticRuleTerms> static_rule_cache_;
  mutable std::unordered_map<FactVecKey, FactVector, FactVecKeyHash>
      fact_cache_;
  // Grounded premises and their bundle depend only on rule identity and the
  // full embedding. Equality checks both fields, so hash collisions cannot
  // alias candidates. Clearing the capped cache only forces recomputation.
  mutable std::unordered_map<PreparedCandidateKey, PreparedCandidate,
                             PreparedCandidateKeyHash,
                             PreparedCandidateKeyEqual> prepared_cache_;
};

}  // namespace agent
}  // namespace gar::core::engine
