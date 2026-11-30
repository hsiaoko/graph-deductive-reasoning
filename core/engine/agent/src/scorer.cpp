#include "gar/core/agent/scorer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

#include "gar/core/analysis/dependency_graph.h"
#include "gar/core/agent/state.h"
#include "gar/core/agent/fact_encoder.h"
#include "gar/core/agent/witness.h"
#include "gar/core/hdc/evidence.h"

namespace gar::core::engine {
namespace agent {

namespace {

double RelFam(const GARule& rule, const ScoringContext& ctx,
              const HandcraftedConfig& cfg) {
  if (!rule.consequent) return 0.0;
  const std::uint32_t id = ctx.predicates->Find(
      gar::core::analysis::PredicateIdOf(*rule.consequent, rule));
  if (id == gar::core::analysis::kInvalidPredicate ||
      (*ctx.distances)[id] == gar::core::analysis::kUnreachable) {
    return 0.0;
  }
  double weight = std::pow(cfg.gamma, (*ctx.distances)[id]);
  const auto prior = cfg.predicate_prior.find(id);
  if (prior != cfg.predicate_prior.end()) weight *= prior->second;
  return weight;
}

// d(p0): distance of the consequent's predicate to the goal.
std::uint32_t HeadDistance(const GARule& rule, const ScoringContext& ctx) {
  if (!rule.consequent) return gar::core::analysis::kUnreachable;
  const std::uint32_t id =
      ctx.predicates->Find(gar::core::analysis::PredicateIdOf(*rule.consequent, rule));
  if (id == gar::core::analysis::kInvalidPredicate) return gar::core::analysis::kUnreachable;
  return (*ctx.distances)[id];
}

// price + admissible for the exact scorer.
void FillPriceAdmissible(const GARule& rule, const Motif& mu,
                         const ScoringContext& ctx, const CostModel& cost,
                         ScoredMotif* out) {
  const std::uint32_t dp0 = HeadDistance(rule, ctx);
  const double w0 = cost.RuleLowerBound(rule);
  out->price = dp0 == gar::core::analysis::kUnreachable
                   ? std::numeric_limits<double>::infinity()
                   : w0 + dp0;
  const RuleHead head = ResolveRuleHead(rule);
  out->admissible =
      head.valid && dp0 != gar::core::analysis::kUnreachable &&
      !ctx.state->ContainsEdge(head.slot, mu.embedding[head.pu],
                               mu.embedding[head.pv]);
}

// Residual cost: sum over premises (1 - s_p) * T(p). Pattern-edge premises
// are edge lookups (CostModel::EdgeTestCost); attr/ml premises go by kind
// (unit model: 1; a logged model would refine per predicate — anchor).
double ResidualCost(const std::vector<Fact>& premises,
                    const std::vector<char>& hits, const CostModel& cost) {
  double dcost = 0.0;
  for (std::size_t i = 0; i < premises.size(); ++i) {
    if (hits[i]) continue;
    dcost += premises[i].kind == FactKind::kEdge ? cost.EdgeTestCost() : 1.0;
  }
  return dcost;
}

std::vector<Fact> DistinctPremises(const GARule& rule, const Motif& mu,
                                   const ScoringContext& ctx) {
  std::vector<Fact> input;
  GroundPremises(rule, mu, ctx.state->graph(), *ctx.predicates, &input);
  std::unordered_set<FactKey, FactKeyHash> seen;
  std::vector<Fact> output;
  for (const Fact& fact : input) {
    if (seen.insert(KeyOf(fact)).second) output.push_back(fact);
  }
  return output;
}

double Total(const HandcraftedConfig& cfg, double confidence,
             ScoredMotif* sm) {
  sm->rel = sm->rel_fam +
            cfg.nu2 * (cfg.use_confidence ? confidence : 0.0);
  return cfg.alpha * sm->rel + cfg.beta * sm->rel_evd -
         cfg.cost_weight * sm->dcost;
}

// Rule-level static score contains only embedding-independent terms. HDC
// evidence remains action-level.
void FillScoredRule(const HandcraftedConfig& cfg, const CostModel& cost,
                    const GARule& rule, const ScoringContext& ctx,
                    ScoredRule* out) {
  out->rel_fam = RelFam(rule, ctx, cfg);
  out->confidence = cfg.use_confidence ? rule.quality.confidence : 0.0;
  const std::uint32_t dp0 = HeadDistance(rule, ctx);
  out->price = dp0 == gar::core::analysis::kUnreachable
                   ? std::numeric_limits<double>::infinity()
                   : cost.RuleLowerBound(rule) + dp0;
  out->priority = cfg.alpha * (out->rel_fam + cfg.nu2 * out->confidence);
}

}  // namespace

double Scorer::ScoreUpperBound(const ScoredMotif&, double, bool, double) const {
  return std::numeric_limits<double>::infinity();
}

void NullScorer::Score(const GARule& rule, const Motif& mu,
                       const ScoringContext& ctx, ScoredMotif* out) const {
  out->motif = mu;
  const std::uint32_t dp0 = HeadDistance(rule, ctx);
  const RuleHead head = ResolveRuleHead(rule);
  out->admissible =
      head.valid && dp0 != gar::core::analysis::kUnreachable &&
      !ctx.state->ContainsEdge(head.slot, mu.embedding[head.pu],
                               mu.embedding[head.pv]);
}

void ExactScorer::ScoreRule(const GARule& rule, const ScoringContext& ctx,
                            ScoredRule* out) const {
  FillScoredRule(cfg_, *cost_, rule, ctx, out);
}

const HdcScorer::StaticRuleTerms& HdcScorer::GetStaticRuleTerms(
    const GARule& rule, const ScoringContext& ctx) const {
  auto cached = static_rule_cache_.find(&rule);
  if (cached != static_rule_cache_.end()) return cached->second;

  StaticRuleTerms terms;
  terms.rel_fam = RelFam(rule, ctx, cfg_);
  const std::uint32_t dp0 = HeadDistance(rule, ctx);
  const double w0 = cost_->RuleLowerBound(rule);
  terms.price = dp0 == gar::core::analysis::kUnreachable
                    ? std::numeric_limits<double>::infinity()
                    : w0 + dp0;
  terms.head = ResolveRuleHead(rule);
  terms.admissible =
      terms.head.valid && dp0 != gar::core::analysis::kUnreachable;
  return static_rule_cache_.emplace(&rule, terms).first->second;
}

void HdcScorer::ScoreRule(const GARule& rule, const ScoringContext& ctx,
                          ScoredRule* out) const {
  const StaticRuleTerms& terms = GetStaticRuleTerms(rule, ctx);
  out->rel_fam = terms.rel_fam;
  out->confidence = cfg_.use_confidence ? rule.quality.confidence : 0.0;
  out->price = terms.price;
  out->priority = cfg_.alpha * (out->rel_fam + cfg_.nu2 * out->confidence);
}

void ExactScorer::Score(const GARule& rule, const Motif& mu,
                        const ScoringContext& ctx, ScoredMotif* out) const {
  out->motif = mu;
  out->rel_fam = RelFam(rule, ctx, cfg_);
  FillPriceAdmissible(rule, mu, ctx, *cost_, out);

  const std::vector<Fact> premises = DistinctPremises(rule, mu, ctx);
  std::vector<char> hits(premises.size());
  std::uint64_t n_hits = 0;
  for (std::size_t i = 0; i < premises.size(); ++i) {
    hits[i] = ctx.witness->Contains(premises[i]);
    n_hits += hits[i];
  }
  out->premises_total = static_cast<std::uint32_t>(premises.size());
  out->premises_witnessed = static_cast<std::uint32_t>(n_hits);
  out->rel_evd =
      premises.empty() ? 1.0
                       : static_cast<double>(n_hits) / premises.size();
  out->dcost = ResidualCost(premises, hits, *cost_);
  out->total = Total(cfg_, rule.quality.confidence, out);
}

const HdcScorer::PreparedCandidate& HdcScorer::PrepareCandidate(
    const GARule& rule, const Motif& mu, const ScoringContext& ctx) const {
  auto prepared = prepared_cache_.find(
      PreparedCandidateView{&rule, mu.embedding});
  if (prepared != prepared_cache_.end()) return prepared->second;
  if (prepared_cache_.size() >= (1u << 20)) prepared_cache_.clear();

  PreparedCandidate candidate(DistinctPremises(rule, mu, ctx), enc_.dim(),
                              backend_);
  std::vector<const gar::core::hdc::Hypervector*> binary_facts;
  if (backend_ == Backend::kBinary) {
    binary_facts.reserve(candidate.premises.size());
  }
  for (const Fact& p : candidate.premises) {
    const FactVecKey fact_key{
        FactPredicateSymbol(p, ctx.state->graph(), *ctx.predicates),
        p.args[0], p.args[1], p.arity};
    auto fact = fact_cache_.find(fact_key);
    if (fact == fact_cache_.end()) {
      if (fact_cache_.size() >= (1u << 20)) fact_cache_.clear();
      const std::uint64_t args[2] = {p.args[0], p.args[1]};
      if (backend_ != Backend::kBinary) {
        fact =
            fact_cache_
                .emplace(
                    fact_key,
                    FactVector(
                        std::in_place_type<gar::core::hdc::DenseVector>,
                        enc_.EncodeFactDense(fact_key.pred, args,
                                             fact_key.arity)))
                .first;
      } else {
        fact =
            fact_cache_
                .emplace(
                    fact_key,
                    FactVector(
                        std::in_place_type<gar::core::hdc::Hypervector>,
                        enc_.EncodeFact(fact_key.pred, args, fact_key.arity)))
                .first;
      }
    }
    if (backend_ != Backend::kBinary) {
      std::get<gar::core::hdc::EvidenceVector>(candidate.evidence)
          .Witness(std::get<gar::core::hdc::DenseVector>(fact->second));
    } else {
      binary_facts.push_back(
          &std::get<gar::core::hdc::Hypervector>(fact->second));
    }
  }
  if (backend_ == Backend::kBinary) {
    std::get<gar::core::hdc::Hypervector>(candidate.evidence) =
        gar::core::hdc::BinaryEvidenceVector::Majority(binary_facts, enc_.dim());
  } else {
    const auto& evidence =
        std::get<gar::core::hdc::EvidenceVector>(candidate.evidence);
    candidate.norm = std::sqrt(evidence.Dot(evidence));
  }
  return prepared_cache_
      .emplace(PreparedCandidateKey{&rule, mu.embedding}, std::move(candidate))
      .first->second;
}

void HdcScorer::ScoreImpl(const GARule& rule, const Motif& mu,
                          const ScoringContext& ctx, bool copy_motif,
                          ScoredMotif* out) const {
  if (copy_motif) out->motif = mu;
  const StaticRuleTerms& terms = GetStaticRuleTerms(rule, ctx);
  out->rel_fam = terms.rel_fam;
  out->price = terms.price;
  out->admissible =
      terms.admissible &&
      !ctx.state->ContainsEdge(terms.head.slot, mu.embedding[terms.head.pu],
                               mu.embedding[terms.head.pv]);

  const PreparedCandidate& candidate = PrepareCandidate(rule, mu, ctx);
  const std::vector<Fact>& premises = candidate.premises;
  if (premises.empty()) {
    out->rel_evd = 1.0;
  } else if (ctx.witness->Count() == 0) {
    out->rel_evd = 0.0;
  } else if (backend_ == Backend::kDense) {
    out->rel_evd =
        std::clamp(std::get<gar::core::hdc::EvidenceVector>(candidate.evidence)
                           .Dot(ctx.witness->hdc()) /
                       static_cast<double>(premises.size()),
                   0.0, 1.0);
  } else if (backend_ == Backend::kNodeLocal) {
    out->rel_evd =
        std::clamp(ctx.witness->NodeLocalDot(
                       std::get<gar::core::hdc::EvidenceVector>(
                           candidate.evidence),
                       mu.embedding) /
                       static_cast<double>(premises.size()),
                   0.0, 1.0);
  } else {
    out->rel_evd = std::clamp(
        gar::core::hdc::Hypervector::Cosine(
            std::get<gar::core::hdc::Hypervector>(candidate.evidence),
            ctx.witness->hdc_bit().packed()),
        0.0, 1.0);
  }

  // Approximate HDC evidence guides ranking only. Residual work and witness
  // counts use exact set membership.
  std::uint32_t n_hits = 0;
  out->dcost = 0.0;
  for (const Fact& premise : premises) {
    if (ctx.witness->Contains(premise)) {
      ++n_hits;
    } else {
      out->dcost += premise.kind == FactKind::kEdge ? cost_->EdgeTestCost() : 1.0;
    }
  }
  out->premises_total = static_cast<std::uint32_t>(premises.size());
  out->premises_witnessed = n_hits;
  out->evidence_norm = candidate.norm;
  out->total = Total(cfg_, rule.quality.confidence, out);
}

void HdcScorer::Score(const GARule& rule, const Motif& mu,
                      const ScoringContext& ctx, ScoredMotif* out) const {
  ScoreImpl(rule, mu, ctx, true, out);
}

void HdcScorer::ScoreValuesBatch(const std::vector<GARule>& rules,
                                 const std::vector<const Motif*>& mus,
                                 const ScoringContext& ctx,
                                 std::vector<ScoredMotif>* out) const {
  out->clear();
  out->reserve(mus.size());
  for (const Motif* mu : mus) {
    out->emplace_back();
    ScoreImpl(rules[mu->rule], *mu, ctx, false, &out->back());
  }
}

double HdcScorer::ScoreUpperBound(
    const ScoredMotif& previous, double previous_selection_priority,
    bool previous_is_upper, double witness_delta_norm) const {
  const double static_total = cfg_.alpha * previous.rel;
  if (previous.premises_total == 0) return static_total + cfg_.beta;

  // Cauchy-Schwarz bounds the witness increment. Residual cost can only
  // decrease, so the upper bound omits it. Later deltas extend an existing
  // upper bound without recovering an intermediate exact score.
  const double premise_count = previous.premises_total;
  const double evidence_delta =
      previous.evidence_norm * witness_delta_norm / premise_count;
  double upper = 0.0;
  if (previous_is_upper) {
    upper = previous_selection_priority + cfg_.beta * evidence_delta;
  } else {
    upper = static_total +
            cfg_.beta * std::clamp(previous.rel_evd + evidence_delta, 0.0, 1.0);
  }
  return std::min(upper, static_total + cfg_.beta);
}

}  // namespace agent
}  // namespace gar::core::engine
