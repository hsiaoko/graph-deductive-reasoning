#include "gar/core/agent/witness.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "gar/core/analysis/predicate_table.h"

namespace gar::core::engine {
namespace agent {

WitnessLog::WitnessLog(std::uint32_t hdc_dim, const gar::core::graph::Graph* g,
                       const gar::core::analysis::PredicateTable* table,
                       bool use_hdc, bool use_hdc_bit, bool use_hdc_node)
    : hdc_dim_(hdc_dim), use_hdc_node_(use_hdc_node), g_(g), table_(table) {
  node_presence_.resize((static_cast<std::size_t>(g->num_entities()) + 63) /
                        64);
  if (use_hdc || use_hdc_node) hdc_ev_.emplace(hdc_dim);
  if (use_hdc_bit) hdc_bit_ev_.emplace(hdc_dim);
  if (use_hdc_node) node_local_scratch_.emplace(hdc_dim);
}

bool WitnessLog::WitnessFact(const Fact& f, const gar::core::hdc::HdcEncoder& enc) {
  const bool inserted = exact_.insert(KeyOf(f)).second;
  if (!inserted) return false;
  if (hdc_ev_ || hdc_bit_ev_) {
    const std::uint64_t args[2] = {f.args[0], f.args[1]};
    const std::uint64_t pred = FactPredicateSymbol(f, *g_, *table_);
    if (hdc_ev_) {
      gar::core::hdc::DenseVector fact =
          enc.EncodeFactDense(pred, args, f.arity);
      hdc_ev_->Witness(fact);
      if (use_hdc_node_) {
        node_fact_vectors_.push_back(std::move(fact));
        node_local_marks_.push_back(0);
      }
    }
    if (hdc_bit_ev_) {
      hdc_bit_ev_->Witness(enc.EncodeFact(pred, args, f.arity));
    }
  }
  WitnessNodes history;
  history.count = f.arity;
  for (std::uint32_t i = 0; i < f.arity; ++i) {
    const std::uint32_t node = f.args[i];
    history.nodes[i] = node;
    node_presence_[node >> 6] |= std::uint64_t{1} << (node & 63);
    if (use_hdc_node_) {
      node_facts_[node].push_back(static_cast<std::uint32_t>(count_));
    }
  }
  node_history_.push_back(history);
  ++count_;
  return true;
}

void WitnessLog::MarkNodesSince(std::uint64_t previous_witness_count,
                                std::vector<std::uint64_t>* delta_nodes) const {
  for (std::uint64_t i = previous_witness_count; i < node_history_.size();
       ++i) {
    const WitnessNodes& history = node_history_[i];
    for (std::uint32_t j = 0; j < history.count; ++j) {
      const std::uint32_t node = history.nodes[j];
      (*delta_nodes)[node >> 6] |= std::uint64_t{1} << (node & 63);
    }
  }
}

const gar::core::hdc::EvidenceVector& WitnessLog::NodeLocalEvidence(
    const std::vector<std::uint32_t>& nodes,
    std::uint64_t previous_witness_count) const {
  gar::core::hdc::EvidenceVector& evidence = node_local_scratch_.value();
  evidence.Clear();
  ++node_local_generation_;
  if (node_local_generation_ == 0) {
    std::fill(node_local_marks_.begin(), node_local_marks_.end(), 0);
    node_local_generation_ = 1;
  }
  for (const std::uint32_t node : nodes) {
    const auto index = node_facts_.find(node);
    if (index == node_facts_.end()) continue;
    const std::vector<std::uint32_t>& fact_ids = index->second;
    auto fact = std::lower_bound(fact_ids.begin(), fact_ids.end(),
                                 previous_witness_count);
    for (; fact != fact_ids.end(); ++fact) {
      const std::uint32_t id = *fact;
      if (node_local_marks_[id] == node_local_generation_) continue;
      node_local_marks_[id] = node_local_generation_;
      evidence.Witness(node_fact_vectors_[id]);
    }
  }
  return evidence;
}

double WitnessLog::NodeLocalDot(
    const gar::core::hdc::EvidenceVector& candidate,
    const std::vector<std::uint32_t>& nodes) const {
  return candidate.Dot(NodeLocalEvidence(nodes, 0));
}

double WitnessLog::NodeLocalDeltaNorm(
    const std::vector<std::uint32_t>& nodes,
    std::uint64_t previous_witness_count) const {
  const gar::core::hdc::EvidenceVector& delta =
      NodeLocalEvidence(nodes, previous_witness_count);
  return std::sqrt(delta.Dot(delta));
}

}  // namespace agent
}  // namespace gar::core::engine
