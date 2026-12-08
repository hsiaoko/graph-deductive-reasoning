#pragma once

// WitnessLog: chain-level witness record (paper §4.1.1). The exact hash set is
// always maintained; the scorer selects at most one HDC evidence backend:
//   * hdc_ev:      dense additive evidence (Backend::kDense/kNodeLocal)
//   * hdc_bit_ev:  packed majority-vote evidence (Backend::kBinary)
// Node-local mode additionally indexes dense fact vectors by their entities.
// Witnessed = the pattern facts a chain's applications matched, successful
// or failed ("a match computed is information gained"), plus the evaluated
// antecedent premises and the facts successful applications derived.

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gar/core/agent/fact.h"
#include "gar/core/agent/fact_encoder.h"
#include "gar/core/graph/graph.h"
#include "gar/core/hdc/encoder.h"
#include "gar/core/hdc/evidence.h"

namespace gar::core::analysis {
class PredicateTable;
}  // namespace analysis

namespace gar::core::engine {
namespace agent {

class WitnessLog {
 public:
  // ExactScorer/NullScorer disable both HDC backends. Each HDC scorer enables
  // only the representation it reads; the exact set is always maintained for
  // witnessed-premise share and failure accounting.
  WitnessLog(std::uint32_t hdc_dim, const gar::core::graph::Graph* g,
             const gar::core::analysis::PredicateTable* table,
             bool use_hdc = true, bool use_hdc_bit = false,
             bool use_hdc_node = false);

  // Adds only a new set member to HDC evidence and returns whether it was new.
  bool WitnessFact(const Fact& f, const gar::core::hdc::HdcEncoder& enc);
  void NotePremiseUse(const Fact& f) { ++premise_use_counts_[KeyOf(f)]; }
  [[nodiscard]] std::uint64_t PremiseUseCount(const Fact& f) const {
    const auto it = premise_use_counts_.find(KeyOf(f));
    return it == premise_use_counts_.end() ? 0 : it->second;
  }

  [[nodiscard]] bool Contains(const Fact& f) const {
    return exact_.count(KeyOf(f)) != 0;
  }
  [[nodiscard]] std::uint64_t Count() const { return count_; }
  [[nodiscard]] bool IntersectsNodes(
      const std::vector<std::uint32_t>& nodes) const {
    return IntersectsNodes(nodes, node_presence_);
  }
  [[nodiscard]] static bool IntersectsNodes(
      const std::vector<std::uint32_t>& nodes,
      const std::vector<std::uint64_t>& node_presence) {
    for (const std::uint32_t node : nodes) {
      const std::size_t word = node >> 6;
      if (word < node_presence.size() &&
          (node_presence[word] & (std::uint64_t{1} << (node & 63))) != 0) {
        return true;
      }
    }
    return false;
  }
  void MarkNodesSince(std::uint64_t previous_witness_count,
                      std::vector<std::uint64_t>* delta_nodes) const;
  [[nodiscard]] double NodeLocalCosine(
      const gar::core::hdc::EvidenceVector& candidate, double candidate_norm,
      const std::vector<std::uint32_t>& nodes) const;
  [[nodiscard]] double HdcNorm() const;
  [[nodiscard]] const gar::core::hdc::EvidenceVector& hdc() const {
    return hdc_ev_.value();
  }
  [[nodiscard]] const gar::core::hdc::BinaryEvidenceVector& hdc_bit() const {
    return hdc_bit_ev_.value();
  }

 private:
  struct WitnessNodes {
    std::array<std::uint32_t, 2> nodes = {0, 0};
    std::uint32_t count = 0;
  };

  const gar::core::hdc::EvidenceVector& NodeLocalEvidence(
      const std::vector<std::uint32_t>& nodes) const;

  std::unordered_set<FactKey, FactKeyHash> exact_;
  std::unordered_map<FactKey, std::uint64_t, FactKeyHash> premise_use_counts_;
  std::vector<std::uint64_t> node_presence_;
  std::vector<WitnessNodes> node_history_;
  std::optional<gar::core::hdc::EvidenceVector> hdc_ev_;
  std::optional<gar::core::hdc::BinaryEvidenceVector> hdc_bit_ev_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> node_facts_;
  std::vector<gar::core::hdc::DenseVector> node_fact_vectors_;
  mutable std::vector<std::uint32_t> node_local_marks_;
  mutable std::uint32_t node_local_generation_ = 0;
  mutable std::optional<gar::core::hdc::EvidenceVector> node_local_scratch_;
  std::uint32_t hdc_dim_;
  std::uint64_t count_ = 0;
  mutable std::uint64_t hdc_norm_count_ = 0;
  mutable double hdc_norm_ = 0.0;
  bool use_hdc_node_ = false;
  const gar::core::graph::Graph* g_;
  const gar::core::analysis::PredicateTable* table_;
};

}  // namespace agent
}  // namespace gar::core::engine
