#include "gar/synth/dataset_generator.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gar/core/rule_store.h"

namespace gar::tools::synth {
namespace {

constexpr std::uint32_t kRelationCount = 100;
constexpr std::uint32_t kBackgroundRelations = 64;
constexpr std::uint32_t kForwardFamilies = 8;
constexpr std::uint32_t kSimilarityFamilies = 4;
constexpr std::uint32_t kStringAttributes = 8;
constexpr std::uint64_t kSimilarityBodyEdges = 128;
constexpr std::size_t kEdgeBytes = sizeof(std::uint32_t) * 3;
constexpr std::string_view kAlphabet =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_-";

struct Edge {
  std::uint32_t src = 0;
  std::uint32_t relation = 0;
  std::uint32_t dst = 0;

  bool operator==(const Edge&) const = default;
};

struct ProofStep {
  std::string rule_id;
  Edge head;
  std::vector<Edge> premises;
};

struct Goal {
  std::string id;
  std::string family;
  std::string split;
  std::uint32_t depth = 1;
  Edge head;
  std::vector<ProofStep> proof;
};

struct Region {
  std::uint32_t base = 0;
  std::uint32_t width = 0;
  std::uint32_t next = 0;
  std::uint32_t structural_capacity = 0;
};

struct Plan {
  std::array<std::vector<Edge>, kRelationCount> structural_edges;
  std::array<Region, kForwardFamilies + kSimilarityFamilies> regions;
  std::vector<Goal> goals;
  std::vector<Goal> negative_goals;
  std::unordered_map<std::uint64_t, std::uint64_t> attribute_masks;
  std::vector<std::uint8_t> similarity_classes;
};

struct AttributeSpec {
  std::string name;
  std::string type;
  std::uint32_t length = 0;
  bool sparse = false;
};

std::uint64_t Mix64(std::uint64_t value) {
  value += 0x9E3779B97F4A7C15ull;
  value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
  value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
  return value ^ (value >> 31);
}

std::uint64_t EdgeKey(Edge edge) {
  return (static_cast<std::uint64_t>(edge.src) << 32) | edge.dst;
}

std::uint64_t AttributeKey(std::uint32_t vid, std::uint32_t attribute) {
  return (static_cast<std::uint64_t>(vid) << 3) | attribute;
}

std::string RelationName(std::uint32_t relation) {
  char buffer[32];
  if (relation < kBackgroundRelations) {
    std::snprintf(buffer, sizeof(buffer), "bg_%03u", relation);
  } else if (relation < 88) {
    const std::uint32_t offset = relation - kBackgroundRelations;
    const std::uint32_t family = offset / 3;
    const std::string_view role = offset % 3 == 0   ? "a"
                                  : offset % 3 == 1 ? "b"
                                                    : "c";
    std::snprintf(buffer, sizeof(buffer), "fw_%.*s_%02u",
                  static_cast<int>(role.size()), role.data(), family);
  } else {
    const std::uint32_t offset = relation - 88;
    const std::uint32_t family = offset / 3;
    const std::string_view role = offset % 3 == 0   ? "p"
                                  : offset % 3 == 1 ? "q"
                                                    : "r";
    std::snprintf(buffer, sizeof(buffer), "sim_%.*s_%02u",
                  static_cast<int>(role.size()), role.data(), family);
  }
  return buffer;
}

std::uint32_t ForwardRelation(std::uint32_t family, std::uint32_t role) {
  return kBackgroundRelations + family * 3 + role;
}

std::uint32_t SimilarityRelation(std::uint32_t family, std::uint32_t role) {
  return 88 + family * 3 + role;
}

std::string GoalSpec(Edge edge) {
  return RelationName(edge.relation) + "(entity:" + std::to_string(edge.src) +
         ",entity:" + std::to_string(edge.dst) + ")";
}

std::vector<AttributeSpec> AttributeSpecs() {
  return {
      {"dense_0", "String", 48, false},  {"dense_1", "String", 40, false},
      {"dense_2", "String", 56, false},  {"dense_3", "String", 32, false},
      {"sparse_0", "String", 24, true},  {"sparse_1", "String", 32, true},
      {"random_0", "String", 48, false}, {"random_1", "String", 56, false},
      {"community_id", "Int", 0, false}, {"semantic_domain", "Int", 0, false},
      {"fanout_tier", "Int", 0, false},
  };
}

std::string ConfigKey(const DatasetConfig& config) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10)
      << "format=10\nvertices=" << config.vertex_count
      << "\nedges=" << config.edge_count << "\nrelations=" << kRelationCount
      << "\nseed=" << config.seed << "\nrmat=" << config.rmat.a << ','
      << config.rmat.b << ',' << config.rmat.c << ',' << config.rmat.d
      << "\nhdc_friendly=" << config.hdc_friendly
      << "\ndeep_forward=" << config.deep_forward << '\n';
  return out.str();
}

void WriteText(const std::filesystem::path& path, std::string_view content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  out.close();
  if (!out) throw std::runtime_error("failed to write " + path.string());
}

std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

void ReplaceFile(const std::filesystem::path& temporary,
                 const std::filesystem::path& final_path) {
  std::error_code error;
  std::filesystem::rename(temporary, final_path, error);
  if (error) {
    throw std::runtime_error("cannot rename " + temporary.string() + " to " +
                             final_path.string() + ": " + error.message());
  }
}

void AtomicWriteText(const std::filesystem::path& path,
                     std::string_view content) {
  const std::filesystem::path temporary = path.string() + ".tmp";
  WriteText(temporary, content);
  ReplaceFile(temporary, path);
}

void CheckStream(const std::ofstream& out, const std::filesystem::path& path) {
  if (!out) throw std::runtime_error("failed while writing " + path.string());
}

std::size_t SelectQuadrant(double sample,
                           const RMatProbabilities& probabilities) {
  const std::array<double, 4> weights = {probabilities.a, probabilities.b,
                                         probabilities.c, probabilities.d};
  double cumulative = 0.0;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (weights[i] == 0.0) continue;
    cumulative += weights[i];
    if (sample < cumulative) return i;
  }
  return weights.size() - 1;
}

DirectedEdge GenerateRMatPair(std::uint32_t vertex_count,
                              const RMatProbabilities& probabilities,
                              std::mt19937_64* rng) {
  std::uint32_t src_begin = 0;
  std::uint32_t src_end = vertex_count;
  std::uint32_t dst_begin = 0;
  std::uint32_t dst_end = vertex_count;
  std::uniform_real_distribution<double> unit(0.0, 1.0);
  while (src_end - src_begin > 1 || dst_end - dst_begin > 1) {
    const std::uint32_t src_mid = src_begin + (src_end - src_begin) / 2;
    const std::uint32_t dst_mid = dst_begin + (dst_end - dst_begin) / 2;
    const bool split_src = src_end - src_begin > 1;
    const bool split_dst = dst_end - dst_begin > 1;
    switch (SelectQuadrant(unit(*rng), probabilities)) {
      case 0:
        if (split_src) src_end = src_mid;
        if (split_dst) dst_end = dst_mid;
        break;
      case 1:
        if (split_src) src_end = src_mid;
        if (split_dst) dst_begin = dst_mid;
        break;
      case 2:
        if (split_src) src_begin = src_mid;
        if (split_dst) dst_end = dst_mid;
        break;
      case 3:
        if (split_src) src_begin = src_mid;
        if (split_dst) dst_begin = dst_mid;
        break;
    }
  }
  return {src_begin, dst_begin};
}

std::uint32_t NewVertex(Region* region) {
  if (region->next >= region->structural_capacity / 2) {
    throw std::runtime_error("structural vertex capacity exhausted");
  }
  return region->base + region->next++;
}

std::string SplitForIndex(std::size_t index) {
  switch (index % 4) {
    case 0:
    case 1:
      return "train";
    case 2:
      return "validation";
    default:
      return "test";
  }
}

void SetPairMasks(Plan* plan, std::uint32_t lhs, std::uint32_t rhs,
                  std::uint32_t attribute, std::uint32_t domain, bool similar) {
  std::uint64_t state = Mix64(domain);
  std::uint64_t lhs_mask = 0;
  while (std::popcount(lhs_mask) < 8) {
    state = Mix64(state);
    lhs_mask |= 1ull << (state & 63);
  }
  const std::uint64_t rhs_mask = similar ? lhs_mask : 0x00000000FFFF0000ull;
  plan->attribute_masks[AttributeKey(lhs, attribute)] = lhs_mask;
  plan->attribute_masks[AttributeKey(rhs, attribute)] = rhs_mask;
}

void AddStructuralEdge(Plan* plan, Edge edge) {
  plan->structural_edges[edge.relation].push_back(edge);
}

Goal MakeForwardGoal(const DatasetConfig& config, Plan* plan,
                     std::uint32_t family, std::uint32_t depth,
                     std::size_t index) {
  Region& region = plan->regions[family];
  Goal goal;
  goal.family = "forward";
  goal.split = SplitForIndex(index);
  goal.depth = depth;
  goal.id = "fw_" + std::to_string(family) + "_" + std::to_string(depth) + "_" +
            std::to_string(index);

  std::vector<std::uint32_t> vertices(depth + 2);
  vertices[0] = NewVertex(&region);
  vertices.back() = NewVertex(&region);
  for (std::size_t i = 1; i + 1 < vertices.size(); ++i) {
    if (config.hdc_friendly && index % 4 != 0) {
      const std::uint32_t split_group = index % 4 == 2   ? 1
                                        : index % 4 == 3 ? 2
                                                         : 0;
      const std::uint32_t hub_index =
          region.structural_capacity / 2 + split_group * 256 +
          (depth * 16 + static_cast<std::uint32_t>(i)) % 256;
      vertices[i] = region.base + hub_index;
    } else {
      vertices[i] = NewVertex(&region);
    }
  }

  const Edge a{vertices[0], ForwardRelation(family, 0), vertices[1]};
  AddStructuralEdge(plan, a);
  std::vector<Edge> path{a};
  for (std::uint32_t i = 0; i < depth; ++i) {
    const Edge b{vertices[i + 1], ForwardRelation(family, 1), vertices[i + 2]};
    AddStructuralEdge(plan, b);
    path.push_back(b);
  }

  Edge previous = a;
  for (std::uint32_t i = 0; i < depth; ++i) {
    ProofStep step;
    step.rule_id = i == 0 ? "fw_base_" + std::to_string(family)
                          : "fw_recursive_" + std::to_string(family);
    step.head = {vertices[0], ForwardRelation(family, 2), vertices[i + 2]};
    step.premises = i == 0 ? std::vector<Edge>{a, path[1]}
                           : std::vector<Edge>{previous, path[i + 1]};
    previous = step.head;
    goal.proof.push_back(std::move(step));
  }
  goal.head = previous;
  return goal;
}

Goal MakeSimilarityGoal(Plan* plan, std::uint32_t family, std::size_t index) {
  constexpr std::array<std::uint32_t, 6> depths = {1, 2, 4, 8, 2, 4};
  Region& region = plan->regions[kForwardFamilies + family];
  Goal goal;
  goal.family = "similarity";
  goal.split = SplitForIndex(index);
  goal.depth = depths[index / 4];
  goal.id = "sim_" + std::to_string(family) + "_" + std::to_string(index);

  const std::uint32_t x = NewVertex(&region);
  const std::uint32_t y = NewVertex(&region);
  const Edge initial{x, SimilarityRelation(family, 0), y};
  AddStructuralEdge(plan, initial);
  std::uint32_t previous_dst = y;
  for (std::uint32_t step = 0; step < goal.depth; ++step) {
    const std::uint32_t z = NewVertex(&region);
    const std::uint32_t w = NewVertex(&region);
    const Edge q{z, SimilarityRelation(family, 1), w};
    AddStructuralEdge(plan, q);
    SetPairMasks(plan, previous_dst, z, family % 4, x, true);
    ProofStep proof;
    proof.rule_id = "sim_jaccard_" + std::to_string(family);
    proof.head = {x, SimilarityRelation(family, 0), w};
    proof.premises = {step == 0 ? initial : goal.proof.back().head, q};
    previous_dst = w;
    goal.proof.push_back(std::move(proof));
  }
  goal.head = goal.proof.back().head;
  return goal;
}

Goal MakeMixedGoal(Plan* plan, std::uint32_t family, std::size_t index) {
  Region& region = plan->regions[family];
  Goal goal;
  goal.family = "mixed";
  goal.split = SplitForIndex(index);
  goal.depth = 2;
  goal.id = "mixed_" + std::to_string(family) + "_" + std::to_string(index);

  const std::uint32_t x = NewVertex(&region);
  const std::uint32_t y = NewVertex(&region);
  const std::uint32_t z = NewVertex(&region);
  const std::uint32_t v = NewVertex(&region);
  const Edge p{x, SimilarityRelation(family, 0), y};
  const Edge q{y, SimilarityRelation(family, 1), z};
  const Edge a{x, ForwardRelation(family, 0), z};
  const Edge b{z, ForwardRelation(family, 1), v};
  for (Edge edge : {p, q, b}) AddStructuralEdge(plan, edge);
  SetPairMasks(plan, x, z, family % 4, x, true);
  goal.head = {x, ForwardRelation(family, 2), v};
  goal.proof.push_back({"mixed_" + std::to_string(family), a, {p, q}});
  goal.proof.push_back(
      {"fw_base_" + std::to_string(family), goal.head, {a, b}});
  return goal;
}

Goal MakeNegativeMixedGoal(Plan* plan, std::uint32_t family,
                           std::size_t index) {
  Region& region = plan->regions[family];
  Goal goal;
  goal.family = "mixed";
  goal.split = "negative";
  goal.id =
      "negative_mixed_" + std::to_string(family) + "_" + std::to_string(index);
  const std::uint32_t x = NewVertex(&region);
  const std::uint32_t y = NewVertex(&region);
  const std::uint32_t z = NewVertex(&region);
  const std::uint32_t v = NewVertex(&region);
  AddStructuralEdge(plan, Edge{x, SimilarityRelation(family, 0), y});
  AddStructuralEdge(plan, Edge{y, SimilarityRelation(family, 1), z});
  SetPairMasks(plan, x, z, family % 4, x, true);
  goal.head = {x, ForwardRelation(family, 2), v};
  return goal;
}

Goal MakeNegativeGoal(Plan* plan, std::uint32_t family,
                      std::string_view family_name, std::size_t index) {
  Region& region =
      plan->regions[family_name == "forward" ? family
                                             : kForwardFamilies + family];
  Goal goal;
  goal.family = std::string(family_name);
  goal.split = "negative";
  goal.id = "negative_" + std::string(family_name) + "_" +
            std::to_string(family) + "_" + std::to_string(index);
  const std::uint32_t x = NewVertex(&region);
  const std::uint32_t y = NewVertex(&region);
  const std::uint32_t z = NewVertex(&region);
  if (family_name == "forward") {
    AddStructuralEdge(plan, Edge{x, ForwardRelation(family, 0), y});
    goal.head = {x, ForwardRelation(family, 2), z};
  } else {
    const std::uint32_t w = NewVertex(&region);
    AddStructuralEdge(plan, Edge{x, SimilarityRelation(family, 0), y});
    SetPairMasks(plan, y, z, family % 4, x, true);
    goal.head = {x, SimilarityRelation(family, 0), w};
  }
  return goal;
}

Plan BuildPlan(const DatasetConfig& config) {
  Plan plan;
  const std::uint32_t region_width = config.vertex_count / plan.regions.size();
  for (std::size_t i = 0; i < plan.regions.size(); ++i) {
    Region& region = plan.regions[i];
    region.base = static_cast<std::uint32_t>(i * region_width);
    region.width = i + 1 == plan.regions.size()
                       ? config.vertex_count - region.base
                       : region_width;
    region.structural_capacity = region.width / 4;
    if (region.structural_capacity < 1024) {
      throw std::runtime_error("dataset needs at least 49152 vertices");
    }
  }

  plan.similarity_classes.resize(config.vertex_count, 0);
  for (const Region& region : plan.regions) {
    const std::uint32_t filler_base = region.base + region.structural_capacity;
    const std::uint32_t zone_width =
        (region.width - region.structural_capacity) / 4;
    for (std::uint32_t zone = 1; zone < 4; ++zone) {
      const std::uint32_t begin = filler_base + zone * zone_width;
      const std::uint32_t end =
          zone == 3 ? region.base + region.width : begin + zone_width;
      const std::uint8_t similarity_class = zone == 2 ? 2 : 1;
      std::fill(plan.similarity_classes.begin() + begin,
                plan.similarity_classes.begin() + end, similarity_class);
    }
  }

  constexpr std::array<std::uint32_t, 4> standard_depths = {1, 2, 4, 8};
  constexpr std::array<std::uint32_t, 4> deep_depths = {4, 8, 16, 32};
  const auto& depths = config.deep_forward ? deep_depths : standard_depths;
  for (std::uint32_t family = 0; family < kForwardFamilies; ++family) {
    for (std::size_t depth_index = 0; depth_index < depths.size();
         ++depth_index) {
      const std::uint32_t depth = depths[depth_index];
      for (std::size_t copy = 0; copy < 4; ++copy) {
        const std::size_t index = depth_index * 4 + copy;
        plan.goals.push_back(
            MakeForwardGoal(config, &plan, family, depth, index));
      }
    }
  }
  for (std::uint32_t family = 0; family < kSimilarityFamilies; ++family) {
    for (std::size_t index = 0; index < 24; ++index) {
      plan.goals.push_back(MakeSimilarityGoal(&plan, family, index));
    }
    for (std::size_t index = 0; index < 8; ++index) {
      plan.goals.push_back(MakeMixedGoal(&plan, family, index));
    }
  }
  for (std::uint32_t family = 0; family < kForwardFamilies; ++family) {
    for (std::size_t index = 0; index < 4; ++index) {
      plan.negative_goals.push_back(
          MakeNegativeGoal(&plan, family, "forward", index));
    }
  }
  for (std::uint32_t family = 0; family < kSimilarityFamilies; ++family) {
    for (std::size_t index = 0; index < 6; ++index) {
      plan.negative_goals.push_back(
          MakeNegativeGoal(&plan, family, "similarity", index));
    }
    for (std::size_t index = 0; index < 2; ++index) {
      plan.negative_goals.push_back(
          MakeNegativeMixedGoal(&plan, family, index));
    }
  }
  return plan;
}

}  // namespace

namespace {

GARule MakeRule(std::string id, std::uint32_t vertex_count,
                const std::vector<Edge>& pattern_edges, Edge head) {
  GARule rule;
  rule.id = std::move(id);
  rule.name = rule.id;
  rule.n_vertices = vertex_count;
  for (Edge edge : pattern_edges) {
    rule.edge_src.push_back(static_cast<std::int32_t>(edge.src));
    rule.edge_dst.push_back(static_cast<std::int32_t>(edge.dst));
    rule.edge_labels.push_back(static_cast<std::int32_t>(edge.relation));
    rule.labels.emplace(RelationName(edge.relation), edge.relation);
  }
  rule.labels.emplace(RelationName(head.relation), head.relation);
  rule.node_labels.assign(vertex_count, kWildcardLabel);
  rule.node_label_names.assign(vertex_count, "");
  rule.pivot = {head.src, head.dst};
  Predicate consequent;
  consequent.kind = PredKind::kEdge;
  consequent.src = head.src;
  consequent.dst = head.dst;
  consequent.label = head.relation;
  consequent.label_name = RelationName(head.relation);
  rule.consequent = std::move(consequent);
  rule.quality.dataset = "synth_100m_1b_hdc";
  rule.quality.miner = "rmat_gen --dataset";
  return rule;
}

GARule MakeAutoRule(std::string id, const std::vector<Edge>& pattern_edges,
                    Edge head) {
  std::uint32_t vertex_count =
      head.src > head.dst ? head.src + 1 : head.dst + 1;
  for (Edge edge : pattern_edges) {
    vertex_count = std::max(vertex_count, std::max(edge.src, edge.dst) + 1);
  }
  return MakeRule(std::move(id), vertex_count, pattern_edges, head);
}

void AddJaccard(GARule* rule, std::uint32_t lhs, std::uint32_t rhs,
                std::uint32_t attribute, double threshold) {
  Predicate similarity;
  similarity.kind = PredKind::kSimilarity;
  similarity.node = lhs;
  similarity.attr = "dense_" + std::to_string(attribute);
  similarity.rhs_node = rhs;
  similarity.rhs_attr = similarity.attr;
  similarity.op = CmpOp::kGe;
  similarity.threshold = threshold;
  similarity.similarity_method = SimilarityMethod::kJaccard;
  rule->antecedent.push_back(std::move(similarity));
}

std::vector<GARule> BuildForwardRules() {
  std::vector<GARule> rules;
  for (std::uint32_t family = 0; family < kForwardFamilies; ++family) {
    const std::uint32_t a = ForwardRelation(family, 0);
    const std::uint32_t b = ForwardRelation(family, 1);
    const std::uint32_t c = ForwardRelation(family, 2);
    const std::array<std::pair<std::string_view, std::vector<Edge>>, 15>
        templates = {{
            {"base", {{0, a, 1}, {1, b, 2}}},
            {"recursive", {{0, c, 1}, {1, b, 2}}},
            {"base2", {{0, a, 1}, {1, b, 2}, {2, b, 3}}},
            {"recursive2", {{0, c, 1}, {1, b, 2}, {2, b, 3}}},
            {"ac", {{0, a, 1}, {1, c, 2}}},
            {"ca", {{0, c, 1}, {1, a, 2}}},
            {"aa", {{0, a, 1}, {1, a, 2}}},
            {"bb", {{0, b, 1}, {1, b, 2}}},
            {"cc", {{0, c, 1}, {1, c, 2}}},
            {"abc", {{0, a, 1}, {1, b, 2}, {2, c, 3}}},
            {"aba", {{0, a, 1}, {1, b, 2}, {2, a, 3}}},
            {"cba", {{0, c, 1}, {1, b, 2}, {2, a, 3}}},
            {"acb", {{0, a, 1}, {1, c, 2}, {2, b, 3}}},
            {"cab", {{0, c, 1}, {1, a, 2}, {2, b, 3}}},
            {"abcb", {{0, a, 1}, {1, b, 2}, {2, c, 3}, {3, b, 4}}},
        }};
    for (const auto& [name, body] : templates) {
      const std::uint32_t head_dst = body.back().dst;
      rules.push_back(
          MakeAutoRule("fw_" + std::string(name) + "_" + std::to_string(family),
                       body, {0, c, head_dst}));
    }
  }
  return rules;
}

std::vector<GARule> BuildSimilarityRules() {
  std::vector<GARule> rules;
  constexpr std::array<double, kSimilarityFamilies> thresholds = {0.35, 0.50,
                                                                  0.65, 0.80};
  struct SimilarityTemplate {
    std::string_view name;
    std::uint32_t first;
    std::uint32_t second;
    std::uint32_t head;
    std::uint32_t attribute_offset;
    double threshold_delta;
  };
  for (std::uint32_t family = 0; family < kSimilarityFamilies; ++family) {
    const std::uint32_t p = SimilarityRelation(family, 0);
    const std::uint32_t q = SimilarityRelation(family, 1);
    const std::uint32_t r = SimilarityRelation(family, 2);
    const std::array<SimilarityTemplate, 15> templates = {{
        {"jaccard", p, q, p, 0, 0.0},
        {"lower", p, q, p, 0, -0.10},
        {"upper", p, q, p, 0, 0.10},
        {"strict", p, q, p, 0, 0.15},
        {"inverse", q, p, q, 0, 0.0},
        {"inverse_lower", q, p, q, 0, -0.10},
        {"inverse_upper", q, p, q, 0, 0.10},
        {"inverse_strict", q, p, q, 0, 0.15},
        {"pp", p, p, p, 0, 0.0},
        {"qq", q, q, q, 0, 0.0},
        {"pr", p, r, p, 0, 0.0},
        {"qr", q, r, q, 0, 0.0},
        {"rp", r, p, r, 0, 0.0},
        {"rq", r, q, r, 0, 0.0},
        {"alt", p, q, p, 1, 0.0},
    }};
    for (const auto& item : templates) {
      GARule rule = MakeAutoRule(
          "sim_" + std::string(item.name) + "_" + std::to_string(family),
          {{0, item.first, 1}, {2, item.second, 3}}, {0, item.head, 3});
      AddJaccard(&rule, 1, 2, (family + item.attribute_offset) % 4,
                 thresholds[family] + item.threshold_delta);
      rules.push_back(std::move(rule));
    }
  }
  return rules;
}

std::vector<GARule> BuildMixedRules() {
  std::vector<GARule> rules;
  constexpr std::array<double, kSimilarityFamilies> thresholds = {0.35, 0.50,
                                                                  0.65, 0.80};
  struct MixedTemplate {
    std::string_view name;
    std::uint32_t attribute_offset;
    double threshold_delta;
    bool chain;
  };
  const std::array<MixedTemplate, 5> templates = {{
      {"", 0, 0.0, false},
      {"lower_", 0, -0.10, false},
      {"upper_", 0, 0.10, false},
      {"alt_", 1, 0.0, false},
      {"chain_", 0, 0.0, true},
  }};
  for (std::uint32_t family = 0; family < kSimilarityFamilies; ++family) {
    const std::uint32_t p = SimilarityRelation(family, 0);
    const std::uint32_t q = SimilarityRelation(family, 1);
    const std::uint32_t a = ForwardRelation(family, 0);
    for (const auto& item : templates) {
      const std::vector<Edge> body =
          item.chain ? std::vector<Edge>{{0, p, 1}, {1, q, 2}, {2, p, 3}}
                     : std::vector<Edge>{{0, p, 1}, {1, q, 2}};
      const std::uint32_t head_dst = body.back().dst;
      GARule rule = MakeAutoRule(
          "mixed_" + std::string(item.name) + std::to_string(family), body,
          {0, a, head_dst});
      AddJaccard(&rule, 0, head_dst, (family + item.attribute_offset) % 4,
                 thresholds[family] + item.threshold_delta);
      rules.push_back(std::move(rule));
    }
  }
  return rules;
}

void AppendRules(std::vector<GARule> rules, std::vector<GARule>* output) {
  output->insert(output->end(), std::make_move_iterator(rules.begin()),
                 std::make_move_iterator(rules.end()));
}

void ValidateRules(const std::vector<GARule>& rules) {
  for (const GARule& rule : rules) rule.Validate();
}

void WriteRules(const std::filesystem::path& root) {
  std::vector<GARule> forward = BuildForwardRules();
  std::vector<GARule> similarity = BuildSimilarityRules();
  std::vector<GARule> mixed = BuildMixedRules();
  std::vector<GARule> all;
  AppendRules(forward, &all);
  AppendRules(similarity, &all);
  AppendRules(mixed, &all);
  ValidateRules(all);
  if (forward.size() != 120 || similarity.size() != 60 || mixed.size() != 20 ||
      all.size() != 200) {
    throw std::runtime_error("expanded rule count mismatch");
  }

  std::unordered_set<std::string> core_ids;
  for (std::uint32_t family = 0; family < kForwardFamilies; ++family) {
    core_ids.insert("fw_base_" + std::to_string(family));
    core_ids.insert("fw_recursive_" + std::to_string(family));
  }
  for (std::uint32_t family = 0; family < kSimilarityFamilies; ++family) {
    core_ids.insert("sim_jaccard_" + std::to_string(family));
    core_ids.insert("mixed_" + std::to_string(family));
  }
  std::vector<GARule> core;
  for (const GARule& rule : all) {
    if (core_ids.contains(rule.id)) core.push_back(rule);
  }
  if (core.size() != 24) throw std::runtime_error("core rule count mismatch");

  gar::RuleStore::SaveDir(forward, root / "rules" / "forward");
  gar::RuleStore::SaveDir(similarity, root / "rules" / "similarity");
  gar::RuleStore::SaveDir(core, root / "rules" / "core24");
  gar::RuleStore::SaveDir(all, root / "rules" / "all");
}

std::string EscapeProofEdge(Edge edge) {
  return std::to_string(edge.relation) + ":" + std::to_string(edge.src) + ":" +
         std::to_string(edge.dst);
}

void WriteGoalFile(const std::filesystem::path& path,
                   const std::vector<Goal>& goals, std::string_view split) {
  std::ofstream out(path, std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out << "goal_id\tstratum\tround\trelation\tsrc\tdst\tspec\tfamily\tsplit\n";
  for (const Goal& goal : goals) {
    if (goal.split != split) continue;
    out << goal.id << '\t'
        << (goal.depth == 1   ? "round1"
            : goal.depth == 2 ? "round2"
                              : "deep")
        << '\t' << goal.depth << '\t' << RelationName(goal.head.relation)
        << '\t' << goal.head.src << '\t' << goal.head.dst << '\t'
        << GoalSpec(goal.head) << '\t' << goal.family << '\t' << goal.split
        << '\n';
  }
  CheckStream(out, path);
}

void WriteProofFile(const std::filesystem::path& path,
                    const std::vector<Goal>& goals) {
  std::ofstream out(path, std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  out << "goal_id\tstep\trule_id\thead\tpremises\n";
  for (const Goal& goal : goals) {
    for (std::size_t i = 0; i < goal.proof.size(); ++i) {
      const ProofStep& step = goal.proof[i];
      out << goal.id << '\t' << i << '\t' << step.rule_id << '\t'
          << EscapeProofEdge(step.head) << '\t';
      for (std::size_t j = 0; j < step.premises.size(); ++j) {
        if (j) out << ';';
        out << EscapeProofEdge(step.premises[j]);
      }
      out << '\n';
    }
  }
  CheckStream(out, path);
}

void WriteGoals(const std::filesystem::path& root, const Plan& plan) {
  std::filesystem::create_directories(root / "goals");
  std::filesystem::create_directories(root / "proofs");
  for (std::string_view split : {"train", "validation", "test"}) {
    WriteGoalFile(root / "goals" / (std::string(split) + ".tsv"), plan.goals,
                  split);
  }
  WriteGoalFile(root / "goals" / "negative.tsv", plan.negative_goals,
                "negative");
  WriteProofFile(root / "proofs" / "proof_steps.tsv", plan.goals);

  std::ostringstream guide;
  guide << "# Synthetic reasoning goals\n\n"
        << "The positive goals are absent from the input graph. Their proof "
           "steps are in `proofs/proof_steps.tsv`.\n\n"
        << "| File | Goals | Use |\n|---|---:|---|\n"
        << "| `train.tsv` | 128 | Policy training |\n"
        << "| `validation.tsv` | 64 | Parameter selection |\n"
        << "| `test.tsv` | 64 | Final comparison |\n"
        << "| `negative.tsv` | 64 | Missing-premise controls |\n\n"
        << "Forward goals have 1, 2, 4, or 8 rule applications. Similarity "
           "goals recursively apply an independent-star rule with a byte-set "
           "Jaccard predicate at the same depths. Mixed goals apply a "
           "connected similarity rule before a forward rule.\n\n"
        << "Use `rules/core24` for the original 24-rule panel. Use `rules/all` "
           "for the expanded 200-rule panel. The `forward` and `similarity` "
           "directories contain their expanded subsets. Negative goals are "
           "not expected to hit.\n";
  AtomicWriteText(root / "GOALS.md", guide.str());
}

class BufferedFile {
 public:
  explicit BufferedFile(const std::filesystem::path& path) {
    file_ = std::fopen(path.c_str(), "wb");
    if (!file_) throw std::runtime_error("cannot write " + path.string());
    if (std::setvbuf(file_, nullptr, _IOFBF, 8 * 1024 * 1024) != 0) {
      std::fclose(file_);
      throw std::runtime_error("cannot buffer " + path.string());
    }
  }

  ~BufferedFile() {
    if (file_) std::fclose(file_);
  }

  void Write(std::string_view data) {
    if (std::fwrite(data.data(), 1, data.size(), file_) != data.size()) {
      throw std::runtime_error("buffered file write failed");
    }
  }

  void Write(const void* data, std::size_t bytes) {
    if (std::fwrite(data, 1, bytes, file_) != bytes) {
      throw std::runtime_error("buffered binary write failed");
    }
  }

  void Close() {
    if (!file_) return;
    if (std::fclose(file_) != 0) {
      file_ = nullptr;
      throw std::runtime_error("buffered file close failed");
    }
    file_ = nullptr;
  }

 private:
  std::FILE* file_ = nullptr;
};

void AppendUnsigned(std::uint64_t value, std::string* output) {
  char buffer[32];
  const auto [end, error] =
      std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (error != std::errc())
    throw std::runtime_error("integer formatting failed");
  output->append(buffer, end);
}

void WriteAttributeRow(BufferedFile* output, std::uint32_t vid,
                       std::string_view value) {
  std::string line;
  AppendUnsigned(vid, &line);
  line.push_back('\t');
  line.append(value);
  line.push_back('\n');
  output->Write(line);
}

std::array<std::array<std::uint64_t, 256>, kStringAttributes> BuildMaskPool(
    std::uint64_t seed) {
  std::array<std::array<std::uint64_t, 256>, kStringAttributes> pool;
  for (std::uint32_t attribute = 0; attribute < kStringAttributes;
       ++attribute) {
    for (std::uint32_t index = 0; index < 256; ++index) {
      std::uint64_t state =
          Mix64(seed ^ (static_cast<std::uint64_t>(attribute) << 32) ^ index);
      std::uint64_t mask = 0;
      while (std::popcount(mask) < 16) {
        state = Mix64(state);
        mask |= 1ull << (state & 63);
      }
      pool[attribute][index] = mask;
    }
  }
  return pool;
}

std::uint64_t AttributeMask(
    const Plan& plan,
    const std::array<std::array<std::uint64_t, 256>, kStringAttributes>& pool,
    std::uint64_t seed, std::uint32_t vid, std::uint32_t attribute) {
  const auto override_mask =
      plan.attribute_masks.find(AttributeKey(vid, attribute));
  if (override_mask != plan.attribute_masks.end()) return override_mask->second;
  if (attribute < kSimilarityFamilies) {
    const std::uint8_t similarity_class = plan.similarity_classes[vid];
    if (similarity_class == 1) return 0x000000000000FFFFull;
    if (similarity_class == 2) return 0x00000000FFFF0000ull;
  }
  const std::uint64_t hash =
      Mix64(seed ^ (static_cast<std::uint64_t>(vid) << 8) ^ attribute);
  return pool[attribute][hash & 255];
}

std::string StringValue(std::uint64_t mask, std::uint32_t length,
                        std::uint32_t offset) {
  std::array<char, 64> alphabet{};
  std::size_t size = 0;
  for (std::uint32_t bit = 0; bit < 64; ++bit) {
    if ((mask >> bit) & 1ull) alphabet[size++] = kAlphabet[bit];
  }
  std::string value(length, '0');
  for (std::uint32_t i = 0; i < length; ++i) {
    value[i] = alphabet[(i + offset) % size];
  }
  return value;
}

std::filesystem::path AttributePath(const std::filesystem::path& root,
                                    const AttributeSpec& spec) {
  return root / "attrs" / (spec.name + ".tsv");
}

std::uint64_t GenerateAttribute(const DatasetConfig& config, const Plan& plan,
                                const std::filesystem::path& root,
                                const AttributeSpec& spec,
                                std::uint32_t attribute_index) {
  const std::filesystem::path path = AttributePath(root, spec);
  const std::filesystem::path done_path = path.string() + ".done";
  const std::string done_key =
      ConfigKey(config) + "attribute=" + spec.name + "\n";
  if (std::filesystem::exists(path) && std::filesystem::exists(done_path) &&
      ReadText(done_path) == done_key) {
    std::ifstream count_in(path.string() + ".rows");
    std::uint64_t rows = 0;
    if (count_in >> rows) return rows;
  }

  const auto pool = BuildMaskPool(config.seed);
  const std::filesystem::path temporary = path.string() + ".tmp";
  std::uint64_t rows = 0;
  {
    BufferedFile out(temporary);
    for (std::uint32_t vid = 0; vid < config.vertex_count; ++vid) {
      const bool overridden =
          attribute_index < kStringAttributes &&
          plan.attribute_masks.contains(AttributeKey(vid, attribute_index));
      if (spec.sparse && !overridden &&
          Mix64(config.seed ^ vid ^ attribute_index) % 4 == 0) {
        continue;
      }
      if (spec.type == "String") {
        const std::uint64_t mask =
            AttributeMask(plan, pool, config.seed, vid, attribute_index);
        WriteAttributeRow(&out, vid, StringValue(mask, spec.length, vid % 16));
      } else {
        std::uint64_t value = vid % 1024;
        if (spec.name == "semantic_domain") value = vid % 64;
        if (spec.name == "fanout_tier") value = Mix64(config.seed ^ vid) % 4;
        WriteAttributeRow(&out, vid, std::to_string(value));
      }
      ++rows;
    }
    out.Close();
  }
  ReplaceFile(temporary, path);
  AtomicWriteText(path.string() + ".rows", std::to_string(rows) + "\n");
  AtomicWriteText(done_path, done_key);
  return rows;
}

void RunParallel(std::size_t count, std::uint32_t thread_count,
                 const std::function<void(std::size_t)>& function);

void GenerateAttributes(const DatasetConfig& config, const Plan& plan,
                        const std::filesystem::path& root) {
  std::filesystem::create_directories(root / "attrs");
  const std::vector<AttributeSpec> specs = AttributeSpecs();
  std::vector<std::uint64_t> rows(specs.size(), 0);
  std::atomic<std::size_t> completed{0};
  std::mutex log_mutex;
  RunParallel(specs.size(), config.threads, [&](std::size_t index) {
    rows[index] = GenerateAttribute(config, plan, root, specs[index],
                                    static_cast<std::uint32_t>(index));
    std::lock_guard lock(log_mutex);
    std::cout << "[dataset] attribute " << specs[index].name
              << " rows=" << rows[index] << " completed=" << ++completed << '/'
              << specs.size() << std::endl;
  });

  std::ofstream meta(root / "attrs" / "meta.tsv", std::ios::trunc);
  for (std::size_t i = 0; i < specs.size(); ++i) {
    meta << specs[i].name << '\t' << specs[i].type << '\t' << rows[i] << '\n';
  }
  CheckStream(meta, root / "attrs" / "meta.tsv");
}

}  // namespace

namespace {

std::filesystem::path RelationShardPath(const std::filesystem::path& root,
                                        std::uint32_t relation) {
  char name[32];
  std::snprintf(name, sizeof(name), "rel_%03u.bin", relation);
  return root / "graph" / "shards" / name;
}

std::uint64_t RelationEdgeCount(const DatasetConfig& config,
                                std::uint32_t relation) {
  constexpr std::uint32_t special_relations = 2 * kSimilarityFamilies;
  constexpr std::uint32_t regular_relations =
      kRelationCount - special_relations;
  const bool similarity_body = relation >= 88 && (relation - 88) % 3 != 2;
  if (similarity_body) return kSimilarityBodyEdges;
  const std::uint64_t residual =
      config.edge_count - special_relations * kSimilarityBodyEdges;
  std::uint32_t regular_index = relation;
  if (relation >= 88) {
    regular_index -= ((relation - 88) / 3 + 1) * 2;
  }
  return residual / regular_relations +
         (regular_index < residual % regular_relations ? 1 : 0);
}

std::uint64_t HashEdge(std::uint64_t state, Edge edge) {
  state ^= Mix64((static_cast<std::uint64_t>(edge.src) << 32) | edge.dst);
  state *= 1099511628211ull;
  state ^= Mix64((static_cast<std::uint64_t>(edge.relation) << 32) |
                 static_cast<std::uint32_t>(state));
  return state * 1099511628211ull;
}

DirectedEdge GenerateFillerPair(const Region& region, std::uint32_t role,
                                std::mt19937_64* rng) {
  const std::uint32_t filler_base = region.base + region.structural_capacity;
  const std::uint32_t filler_width = region.width - region.structural_capacity;
  const std::uint32_t zone_width = filler_width / 4;
  auto zone_bounds = [&](std::uint32_t zone) {
    const std::uint32_t begin = filler_base + zone * zone_width;
    const std::uint32_t end =
        zone == 3 ? region.base + region.width : begin + zone_width;
    return std::pair<std::uint32_t, std::uint32_t>{begin, end};
  };
  const std::uint32_t src_zone = role == 1 ? 2 : 0;
  const std::uint32_t dst_zone = role == 0 ? 1 : 3;
  const auto [src_begin, src_end] = zone_bounds(src_zone);
  const auto [dst_begin, dst_end] = zone_bounds(dst_zone);
  std::uniform_int_distribution<std::uint32_t> src(src_begin, src_end - 1);
  std::uniform_int_distribution<std::uint32_t> dst(dst_begin, dst_end - 1);
  return {src(*rng), dst(*rng)};
}

std::string RelationDoneKey(const DatasetConfig& config,
                            std::uint32_t relation) {
  return ConfigKey(config) + "relation=" + std::to_string(relation) + "\n";
}

bool RelationShardComplete(const DatasetConfig& config,
                           const std::filesystem::path& root,
                           std::uint32_t relation) {
  const auto path = RelationShardPath(root, relation);
  const auto done_path = path.string() + ".done";
  return std::filesystem::exists(path) && std::filesystem::exists(done_path) &&
         std::filesystem::file_size(path) ==
             RelationEdgeCount(config, relation) * kEdgeBytes &&
         ReadText(done_path) == RelationDoneKey(config, relation);
}

std::uint64_t GenerateRelationShard(const DatasetConfig& config,
                                    const Plan& plan,
                                    const std::filesystem::path& root,
                                    std::uint32_t relation) {
  if (RelationShardComplete(config, root, relation)) return 0;
  const std::uint64_t target = RelationEdgeCount(config, relation);
  if (target > std::numeric_limits<std::size_t>::max()) {
    throw std::runtime_error("relation edge count exceeds size_t");
  }

  std::unordered_set<std::uint64_t> seen;
  seen.reserve(static_cast<std::size_t>(target * 1.25) + 1);
  std::vector<Edge> edges;
  edges.reserve(static_cast<std::size_t>(target));
  auto insert = [&](Edge edge) {
    if (edge.src >= config.vertex_count || edge.dst >= config.vertex_count) {
      throw std::runtime_error("generated edge endpoint out of range");
    }
    edge.relation = relation;
    if (seen.insert(EdgeKey(edge)).second) edges.push_back(edge);
  };
  if (relation < kBackgroundRelations) {
    for (std::uint32_t vid = relation; vid < config.vertex_count;
         vid += kBackgroundRelations) {
      insert({vid, relation, (vid + 1) % config.vertex_count});
    }
  }
  for (Edge edge : plan.structural_edges[relation]) insert(edge);

  std::mt19937_64 rng(Mix64(config.seed ^ relation));
  std::uint64_t attempts = 0;
  while (edges.size() < target) {
    if (++attempts > target * 100 + 1000000) {
      throw std::runtime_error("too many duplicate edges in relation " +
                               std::to_string(relation));
    }
    DirectedEdge pair;
    if (relation < kBackgroundRelations) {
      pair = GenerateRMatPair(config.vertex_count, config.rmat, &rng);
    } else {
      const std::uint32_t family = relation < 88
                                       ? (relation - kBackgroundRelations) / 3
                                       : (relation - 88) / 3;
      const std::uint32_t role = (relation - (relation < 88 ? 64 : 88)) % 3;
      const std::uint32_t region_index =
          relation < 88 ? family : kForwardFamilies + family;
      pair = GenerateFillerPair(plan.regions[region_index], role, &rng);
    }
    insert({pair.src, relation, pair.dst});
  }

  const auto path = RelationShardPath(root, relation);
  const std::filesystem::path temporary = path.string() + ".tmp";
  std::uint64_t hash = 14695981039346656037ull;
  {
    BufferedFile out(temporary);
    for (Edge edge : edges) {
      out.Write(&edge, sizeof(edge));
      hash = HashEdge(hash, edge);
    }
    out.Close();
  }
  ReplaceFile(temporary, path);
  AtomicWriteText(path.string() + ".hash", std::to_string(hash) + "\n");
  AtomicWriteText(path.string() + ".done", RelationDoneKey(config, relation));
  return hash;
}

void RunParallel(std::size_t count, std::uint32_t thread_count,
                 const std::function<void(std::size_t)>& function) {
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::exception_ptr exception;
  std::mutex exception_mutex;
  auto worker = [&]() {
    while (!failed.load()) {
      const std::size_t index = next.fetch_add(1);
      if (index >= count) return;
      try {
        function(index);
      } catch (...) {
        {
          std::lock_guard lock(exception_mutex);
          if (!exception) exception = std::current_exception();
        }
        failed.store(true);
        return;
      }
    }
  };
  std::vector<std::thread> workers;
  for (std::uint32_t i = 0; i < thread_count; ++i) workers.emplace_back(worker);
  for (std::thread& worker : workers) worker.join();
  if (exception) std::rethrow_exception(exception);
}

void GenerateEntities(const DatasetConfig& config,
                      const std::filesystem::path& root) {
  const auto path = root / "graph" / "entities.tsv";
  const std::string done_key = ConfigKey(config) + "file=entities\n";
  if (std::filesystem::exists(path) &&
      std::filesystem::exists(path.string() + ".done") &&
      ReadText(path.string() + ".done") == done_key) {
    return;
  }
  const std::filesystem::path temporary = path.string() + ".tmp";
  {
    BufferedFile out(temporary);
    for (std::uint32_t vid = 0; vid < config.vertex_count; ++vid) {
      std::string line;
      AppendUnsigned(vid, &line);
      line += "\tentity:";
      AppendUnsigned(vid, &line);
      line.push_back('\n');
      out.Write(line);
    }
    out.Close();
  }
  ReplaceFile(temporary, path);
  AtomicWriteText(path.string() + ".done", done_key);
}

void GenerateRelationsFile(const DatasetConfig& config,
                           const std::filesystem::path& root) {
  std::ostringstream out;
  for (std::uint32_t relation = 0; relation < kRelationCount; ++relation) {
    out << relation << '\t' << RelationName(relation) << '\n';
  }
  AtomicWriteText(root / "graph" / "relations.tsv", out.str());
  std::ostringstream meta;
  meta << "num_entities: " << config.vertex_count << '\n'
       << "num_relations: " << kRelationCount << '\n'
       << "num_edges: " << config.edge_count << '\n';
  AtomicWriteText(root / "graph" / "meta.yaml", meta.str());
}

void GenerateGraph(const DatasetConfig& config, const Plan& plan,
                   const std::filesystem::path& root) {
  std::filesystem::create_directories(root / "graph" / "shards");
  GenerateEntities(config, root);
  GenerateRelationsFile(config, root);
  std::atomic<std::size_t> completed{0};
  std::mutex log_mutex;
  RunParallel(kRelationCount, config.threads, [&](std::size_t relation) {
    GenerateRelationShard(config, plan, root,
                          static_cast<std::uint32_t>(relation));
    std::lock_guard lock(log_mutex);
    std::cout << "[dataset] relation " << relation << " edges="
              << RelationEdgeCount(config, static_cast<std::uint32_t>(relation))
              << " completed=" << ++completed << '/' << kRelationCount
              << std::endl;
  });

  const auto final_path = root / "graph" / "edges.bin";
  const std::string done_key = ConfigKey(config) + "file=edges\n";
  if (std::filesystem::exists(final_path) &&
      std::filesystem::exists(final_path.string() + ".done") &&
      std::filesystem::file_size(final_path) ==
          config.edge_count * kEdgeBytes &&
      ReadText(final_path.string() + ".done") == done_key) {
    return;
  }

  const std::filesystem::path temporary = final_path.string() + ".tmp";
  std::uint64_t hash = 14695981039346656037ull;
  {
    BufferedFile out(temporary);
    std::vector<char> buffer(kEdgeBytes * 1024 * 1024);
    for (std::uint32_t relation = 0; relation < kRelationCount; ++relation) {
      const auto shard_path = RelationShardPath(root, relation);
      std::ifstream in(shard_path, std::ios::binary);
      if (!in) throw std::runtime_error("cannot read " + shard_path.string());
      while (in) {
        in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize bytes = in.gcount();
        if (bytes <= 0) break;
        if (bytes % static_cast<std::streamsize>(kEdgeBytes) != 0) {
          throw std::runtime_error("partial edge in " + shard_path.string());
        }
        out.Write(buffer.data(), static_cast<std::size_t>(bytes));
        for (std::streamsize offset = 0; offset < bytes;
             offset += static_cast<std::streamsize>(kEdgeBytes)) {
          Edge edge;
          std::memcpy(&edge, buffer.data() + offset, sizeof(edge));
          hash = HashEdge(hash, edge);
        }
      }
    }
    out.Close();
  }
  ReplaceFile(temporary, final_path);
  AtomicWriteText(final_path.string() + ".hash", std::to_string(hash) + "\n");
  AtomicWriteText(final_path.string() + ".done", done_key);
}

void WriteManifest(const DatasetConfig& config, const Plan& plan,
                   const std::filesystem::path& root, bool complete) {
  std::ostringstream manifest;
  manifest << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "complete: " << (complete ? "true" : "false") << '\n'
           << "vertex_count: " << config.vertex_count << '\n'
           << "input_edge_count: " << config.edge_count << '\n'
           << "relation_count: " << kRelationCount << '\n'
           << "similarity_body_edges_per_relation: " << kSimilarityBodyEdges
           << '\n'
           << "string_attribute_count: " << kStringAttributes << '\n'
           << "positive_goal_count: " << plan.goals.size() << '\n'
           << "negative_goal_count: " << plan.negative_goals.size() << '\n'
           << "seed: " << config.seed << '\n'
           << "hdc_friendly: " << (config.hdc_friendly ? "true" : "false")
           << '\n'
           << "deep_forward: " << (config.deep_forward ? "true" : "false")
           << '\n'
           << "rmat:\n"
           << "  a: " << config.rmat.a << "\n  b: " << config.rmat.b
           << "\n  c: " << config.rmat.c << "\n  d: " << config.rmat.d << '\n'
           << "relations:\n"
           << "  background: [0, 63]\n  forward: [64, 87]\n"
           << "  similarity: [88, 99]\n";
  AtomicWriteText(root / "manifest.yaml", manifest.str());

  std::ostringstream stats;
  stats << "{\n"
        << "  \"complete\": " << (complete ? "true" : "false") << ",\n"
        << "  \"vertices\": " << config.vertex_count << ",\n"
        << "  \"input_edges\": " << config.edge_count << ",\n"
        << "  \"relations\": " << kRelationCount << ",\n"
        << "  \"rules_forward\": " << BuildForwardRules().size() << ",\n"
        << "  \"rules_similarity\": " << BuildSimilarityRules().size() << ",\n"
        << "  \"rules_core24\": 24,\n"
        << "  \"rules_all\": "
        << BuildForwardRules().size() + BuildSimilarityRules().size() +
               BuildMixedRules().size()
        << ",\n"
        << "  \"goals_positive\": " << plan.goals.size() << ",\n"
        << "  \"goals_negative\": " << plan.negative_goals.size() << "\n}\n";
  AtomicWriteText(root / "stats.json", stats.str());
}

std::uint64_t AuditRelation(const DatasetConfig& config, const Plan& plan,
                            const std::filesystem::path& root,
                            std::uint32_t relation, bool check_unique) {
  const auto path = RelationShardPath(root, relation);
  if (!RelationShardComplete(config, root, relation)) {
    throw std::runtime_error("incomplete relation shard " + path.string());
  }
  std::ifstream in(path, std::ios::binary);
  std::unordered_set<std::uint64_t> unique;
  std::unordered_set<std::uint64_t> required;
  if (check_unique) {
    unique.reserve(
        static_cast<std::size_t>(RelationEdgeCount(config, relation) * 1.25) +
        1);
    if (relation < kBackgroundRelations) {
      for (std::uint32_t vid = relation; vid < config.vertex_count;
           vid += kBackgroundRelations) {
        required.insert(
            EdgeKey({vid, relation, (vid + 1) % config.vertex_count}));
      }
    }
    for (Edge edge : plan.structural_edges[relation]) {
      required.insert(EdgeKey(edge));
    }
  }
  std::uint64_t rows = 0;
  std::uint64_t hash = 14695981039346656037ull;
  while (true) {
    Edge edge;
    in.read(reinterpret_cast<char*>(&edge), sizeof(edge));
    if (!in) {
      if (in.eof()) break;
      throw std::runtime_error("failed reading " + path.string());
    }
    if (edge.relation != relation || edge.src >= config.vertex_count ||
        edge.dst >= config.vertex_count) {
      throw std::runtime_error("invalid edge in " + path.string());
    }
    if (check_unique) {
      if (!unique.insert(EdgeKey(edge)).second) {
        throw std::runtime_error("duplicate edge in " + path.string());
      }
      required.erase(EdgeKey(edge));
    }
    hash = HashEdge(hash, edge);
    ++rows;
  }
  if (rows != RelationEdgeCount(config, relation)) {
    throw std::runtime_error("wrong edge count in " + path.string());
  }
  if (!required.empty()) {
    throw std::runtime_error("missing structural edge in " + path.string());
  }
  std::ifstream hash_in(path.string() + ".hash");
  std::uint64_t expected_hash = 0;
  if (!(hash_in >> expected_hash) || hash != expected_hash) {
    throw std::runtime_error("edge hash mismatch in " + path.string());
  }
  return hash;
}

void AuditAttributes(const DatasetConfig& config,
                     const std::filesystem::path& root) {
  for (const AttributeSpec& spec : AttributeSpecs()) {
    const auto path = AttributePath(root, spec);
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::string line;
    std::uint64_t rows = 0;
    std::uint32_t previous = 0;
    while (std::getline(in, line)) {
      const std::size_t tab = line.find('\t');
      if (tab == std::string::npos ||
          line.find('\t', tab + 1) != std::string::npos) {
        throw std::runtime_error("invalid attribute row in " + path.string());
      }
      const std::uint32_t vid =
          static_cast<std::uint32_t>(std::stoul(line.substr(0, tab)));
      if (vid >= config.vertex_count || (rows && vid <= previous)) {
        throw std::runtime_error("invalid attribute vertex order in " +
                                 path.string());
      }
      if (spec.type == "String" &&
          (line.size() - tab - 1 > 64 || line.size() == tab + 1)) {
        throw std::runtime_error("invalid string length in " + path.string());
      }
      if (spec.type == "Int") {
        std::size_t consumed = 0;
        std::stoll(line.substr(tab + 1), &consumed);
        if (consumed != line.size() - tab - 1) {
          throw std::runtime_error("invalid integer in " + path.string());
        }
      }
      previous = vid;
      ++rows;
    }
    std::ifstream expected_in(path.string() + ".rows");
    std::uint64_t expected = 0;
    if (!(expected_in >> expected) || rows != expected) {
      throw std::runtime_error("attribute row count mismatch in " +
                               path.string());
    }
  }
}

std::uint64_t CountDataRows(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  std::string line;
  std::getline(in, line);
  std::uint64_t rows = 0;
  while (std::getline(in, line)) {
    if (!line.empty()) ++rows;
  }
  return rows;
}

}  // namespace

void DatasetConfig::ValidateAndNormalize() {
  if (vertex_count < 49152) {
    throw std::invalid_argument(
        "dataset mode requires at least 49152 vertices");
  }
  constexpr std::uint32_t special_relations = 2 * kSimilarityFamilies;
  constexpr std::uint32_t regular_relations =
      kRelationCount - special_relations;
  if (edge_count < special_relations * kSimilarityBodyEdges) {
    throw std::invalid_argument(
        "dataset edges are below the similarity minimum");
  }
  const std::uint64_t coverage_per_relation =
      (static_cast<std::uint64_t>(vertex_count) + kBackgroundRelations - 1) /
      kBackgroundRelations;
  const std::uint64_t regular_edges =
      (edge_count - special_relations * kSimilarityBodyEdges) /
      regular_relations;
  if (regular_edges < coverage_per_relation) {
    throw std::invalid_argument(
        "edges per background relation must cover every vertex");
  }
  const std::uint64_t capacity =
      static_cast<std::uint64_t>(vertex_count) * vertex_count;
  if (edge_count / kRelationCount + 1 > capacity) {
    throw std::invalid_argument(
        "edges per relation exceed vertex pair capacity");
  }
  if (threads == 0 || threads > 64) {
    throw std::invalid_argument("--threads must be in [1, 64]");
  }
  for (double probability : {rmat.a, rmat.b, rmat.c, rmat.d}) {
    if (!std::isfinite(probability) || probability < 0.0) {
      throw std::invalid_argument(
          "RMAT probabilities must be finite and nonnegative");
    }
  }
  const double sum = rmat.a + rmat.b + rmat.c + rmat.d;
  if (!std::isfinite(sum) || sum <= 0.0) {
    throw std::invalid_argument("RMAT probability sum must be positive");
  }
  rmat.a /= sum;
  rmat.b /= sum;
  rmat.c /= sum;
  rmat.d /= sum;
}

void GenerateDataset(const DatasetConfig& config,
                     const std::filesystem::path& output_root) {
  std::filesystem::create_directories(output_root);
  const auto config_path = output_root / ".dataset_config";
  if (std::filesystem::exists(config_path)) {
    if (ReadText(config_path) != ConfigKey(config)) {
      throw std::runtime_error(
          "output root belongs to a different dataset configuration");
    }
  } else {
    const auto iterator = std::filesystem::directory_iterator(output_root);
    if (iterator != std::filesystem::directory_iterator()) {
      throw std::runtime_error(
          "nonempty output root has no dataset configuration");
    }
    AtomicWriteText(config_path, ConfigKey(config));
  }

  const Plan plan = BuildPlan(config);
  if (plan.goals.size() != 256 || plan.negative_goals.size() != 64) {
    throw std::runtime_error("internal goal count mismatch");
  }
  WriteManifest(config, plan, output_root, false);
  WriteRules(output_root);
  WriteGoals(output_root, plan);
  GenerateGraph(config, plan, output_root);
  GenerateAttributes(config, plan, output_root);
  WriteManifest(config, plan, output_root, true);
  std::cout << "[dataset] complete vertices=" << config.vertex_count
            << " edges=" << config.edge_count << " relations=" << kRelationCount
            << " goals=" << plan.goals.size() << std::endl;
}

void AuditDataset(const DatasetConfig& config,
                  const std::filesystem::path& output_root, bool check_unique) {
  if (ReadText(output_root / ".dataset_config") != ConfigKey(config)) {
    throw std::runtime_error("audit configuration does not match dataset");
  }
  const Plan plan = BuildPlan(config);
  std::mutex log_mutex;
  RunParallel(kRelationCount, config.threads, [&](std::size_t relation) {
    AuditRelation(config, plan, output_root,
                  static_cast<std::uint32_t>(relation), check_unique);
    std::lock_guard lock(log_mutex);
    std::cout << "[audit] relation " << relation << " valid" << std::endl;
  });
  AuditAttributes(config, output_root);

  const auto edges_path = output_root / "graph" / "edges.bin";
  if (std::filesystem::file_size(edges_path) !=
      config.edge_count * kEdgeBytes) {
    throw std::runtime_error("concatenated edge binary has wrong size");
  }
  std::ifstream in(edges_path, std::ios::binary);
  std::uint64_t rows = 0;
  std::uint64_t hash = 14695981039346656037ull;
  while (true) {
    Edge edge;
    in.read(reinterpret_cast<char*>(&edge), sizeof(edge));
    if (!in) {
      if (in.eof()) break;
      throw std::runtime_error("failed reading concatenated edges");
    }
    if (edge.src >= config.vertex_count || edge.dst >= config.vertex_count ||
        edge.relation >= kRelationCount) {
      throw std::runtime_error("invalid concatenated edge");
    }
    hash = HashEdge(hash, edge);
    ++rows;
  }
  std::ifstream hash_in(edges_path.string() + ".hash");
  std::uint64_t expected_hash = 0;
  if (rows != config.edge_count || !(hash_in >> expected_hash) ||
      hash != expected_hash) {
    throw std::runtime_error("concatenated edge count or hash mismatch");
  }

  const std::array<std::pair<std::string_view, std::uint64_t>, 4> goal_counts =
      {std::pair{"train", 128},
       {"validation", 64},
       {"test", 64},
       {"negative", 64}};
  for (const auto& [split, expected] : goal_counts) {
    const auto path = output_root / "goals" / (std::string(split) + ".tsv");
    if (CountDataRows(path) != expected) {
      throw std::runtime_error("goal count mismatch in " + path.string());
    }
  }
  std::cout << "[audit] PASS vertices=" << config.vertex_count
            << " edges=" << rows
            << " unique_check=" << (check_unique ? "true" : "false")
            << std::endl;
}

}  // namespace gar::tools::synth
