#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gar/core/rule.h"

namespace gar::tools::synth {

struct RMatProbabilities {
  double a = 0.45;
  double b = 0.15;
  double c = 0.15;
  double d = 0.25;
};

struct GeneratorConfig {
  std::uint32_t vertex_count = 128;
  std::uint64_t edge_count = 512;
  RMatProbabilities rmat;
  std::uint64_t seed = 42;
  bool hdc_friendly = false;
  std::string attribute_name = "signal";

  void ValidateAndNormalize();
};

struct DirectedEdge {
  std::uint32_t src = 0;
  std::uint32_t dst = 0;
};

struct RuleApplication {
  std::size_t p_edge_index = 0;
  std::size_t q_edge_index = 0;
};

struct RMatGraph {
  std::vector<DirectedEdge> p_edges;
  std::vector<DirectedEdge> q_edges;
  RuleApplication warmup;
  RuleApplication target;
};

RMatGraph GenerateRMatGraph(const GeneratorConfig& config);
std::vector<GARule> BuildRules(const GeneratorConfig& config);

}  // namespace gar::tools::synth
