#include "gar/synth/rmat_generator.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace gar::tools::synth {
namespace {

std::uint64_t PairKey(std::uint32_t src, std::uint32_t dst,
                      std::uint32_t vertex_count) {
  return static_cast<std::uint64_t>(src) * vertex_count + dst;
}

std::uint64_t ReachablePairCount(const GeneratorConfig& config) {
  std::uint32_t quadrants = 0;
  for (double probability :
       {config.rmat.a, config.rmat.b, config.rmat.c, config.rmat.d}) {
    if (probability > 0.0) ++quadrants;
  }

  std::uint64_t count = 1;
  for (std::uint32_t n = config.vertex_count; n > 1; n >>= 1) {
    count *= quadrants;
  }
  return count;
}

std::size_t SelectQuadrant(double sample,
                           const RMatProbabilities& probabilities) {
  const std::array<double, 4> weights = {probabilities.a, probabilities.b,
                                         probabilities.c, probabilities.d};
  std::size_t selected = 0;
  double cumulative = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (weights[i] == 0.0) continue;
    selected = i;
    cumulative += weights[i];
    if (sample < cumulative) break;
  }
  return selected;
}

GARule MakeMainRule(bool with_signal, const std::string& attribute_name) {
  GARule rule;
  rule.name = "p(x0,x1) AND q(x2,x3)";
  if (with_signal) rule.name += " AND " + attribute_name + "(x3)>=1";
  rule.name += " -> r(x0,x3)";
  rule.n_vertices = 4;
  rule.edge_src = {0, 2};
  rule.edge_dst = {1, 3};
  rule.edge_labels = {0, 1};
  rule.node_labels.assign(4, kWildcardLabel);
  rule.node_label_names.assign(4, "");
  rule.pivot = {0, 3};
  rule.labels.emplace("p", 0);
  rule.labels.emplace("q", 1);
  rule.labels.emplace("r", 2);

  if (with_signal) {
    Predicate signal;
    signal.kind = PredKind::kConst;
    signal.node = 3;
    signal.attr = attribute_name;
    signal.op = CmpOp::kGe;
    signal.value = std::int64_t{1};
    rule.antecedent.push_back(std::move(signal));
  }

  Predicate head;
  head.kind = PredKind::kEdge;
  head.src = 0;
  head.dst = 3;
  head.label = 2;
  head.label_name = "r";
  rule.consequent = std::move(head);
  return rule;
}

GARule MakeDummySelfRule() {
  GARule rule;
  rule.name = "r(x0,x1) -> r(x0,x1)";
  rule.n_vertices = 2;
  rule.edge_src.push_back(0);
  rule.edge_dst.push_back(1);
  rule.edge_labels.push_back(2);
  rule.node_labels.assign(2, kWildcardLabel);
  rule.node_label_names.assign(2, "");
  rule.pivot = {0, 1};
  rule.labels.emplace("r", 2);

  Predicate head;
  head.kind = PredKind::kEdge;
  head.src = 0;
  head.dst = 1;
  head.label = 2;
  head.label_name = "r";
  rule.consequent = std::move(head);
  return rule;
}

}  // namespace

void GeneratorConfig::ValidateAndNormalize() {
  if (vertex_count == 0 || (vertex_count & (vertex_count - 1)) != 0) {
    throw std::invalid_argument("vertex_count must be a positive power of two");
  }
  if (attribute_name.empty()) {
    throw std::invalid_argument("attribute_name must not be empty");
  }
  if (edge_count < 2) {
    throw std::invalid_argument(
        "edge_count must be at least 2 for warmup and target selection");
  }

  for (double probability : {rmat.a, rmat.b, rmat.c, rmat.d}) {
    if (!std::isfinite(probability) || probability < 0.0) {
      throw std::invalid_argument(
          "R-MAT probabilities must be finite and nonnegative");
    }
  }
  const double sum = rmat.a + rmat.b + rmat.c + rmat.d;
  if (!std::isfinite(sum) || sum <= 0.0) {
    throw std::invalid_argument(
        "R-MAT probability sum must be positive and finite");
  }
  rmat.a /= sum;
  rmat.b /= sum;
  rmat.c /= sum;
  rmat.d /= sum;

  const std::uint64_t capacity = ReachablePairCount(*this);
  if (edge_count > capacity) {
    throw std::invalid_argument(
        "edge_count exceeds the reachable directed pair count; maximum is " +
        std::to_string(capacity));
  }
}

RMatGraph GenerateRMatGraph(const GeneratorConfig& config) {
  std::mt19937_64 rng(config.seed);
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(static_cast<std::size_t>(config.edge_count));

  RMatGraph graph;
  graph.p_edges.reserve(static_cast<std::size_t>(config.edge_count));
  while (graph.p_edges.size() < config.edge_count) {
    std::uint32_t src = 0;
    std::uint32_t dst = 0;
    for (std::uint32_t width = config.vertex_count; width > 1; width >>= 1) {
      const std::uint32_t half = width >> 1;
      switch (SelectQuadrant(unit(rng), config.rmat)) {
        case 1:
          dst += half;
          break;
        case 2:
          src += half;
          break;
        case 3:
          src += half;
          dst += half;
          break;
        default:
          break;
      }
    }
    const std::uint64_t key = PairKey(src, dst, config.vertex_count);
    if (seen.insert(key).second) graph.p_edges.push_back({src, dst});
  }

  graph.q_edges = graph.p_edges;
  graph.warmup = {0, 0};
  for (std::size_t i = graph.p_edges.size(); i-- > 1;) {
    if (graph.p_edges[i].src != graph.p_edges.front().src) {
      graph.target = {i, 0};
      return graph;
    }
  }
  throw std::runtime_error(
      "no late p edge has a source different from the first p edge");
}

std::vector<GARule> BuildRules(const GeneratorConfig& config) {
  std::vector<GARule> rules;
  rules.reserve(2);
  rules.push_back(MakeMainRule(config.hdc_friendly, config.attribute_name));
  rules.push_back(MakeDummySelfRule());
  for (const GARule& rule : rules) rule.Validate();
  return rules;
}

}  // namespace gar::tools::synth
