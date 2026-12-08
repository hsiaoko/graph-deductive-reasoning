#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "gar/core/rule_store.h"
#include "gar/synth/dataset_generator.h"
#include "gar/synth/rmat_generator.h"

namespace {

using gar::tools::synth::DatasetConfig;
using gar::tools::synth::DirectedEdge;
using gar::tools::synth::GeneratorConfig;
using gar::tools::synth::RMatGraph;
using gar::tools::synth::RuleApplication;

struct Args {
  std::filesystem::path out;
  GeneratorConfig config;
  DatasetConfig dataset_config;
  bool dataset = false;
  bool audit = false;
  bool check_unique = false;
};

void Usage(std::ostream& out) {
  out << "usage: rmat_gen --out DIR [--vertices N] [--edges N] [--seed S] "
         "[--rmat-a P] [--rmat-b P] [--rmat-c P] [--rmat-d P] "
         "[--hdc-friendly]\n"
         "       rmat_gen --dataset --out DIR [--vertices N] [--edges N] "
         "[--seed S] [--threads N] [--hdc-friendly] [--deep-forward] "
         "[--audit] [--check-unique]\n";
}

std::uint64_t ParseUnsigned(const std::string& value,
                            const std::string& option) {
  std::uint64_t parsed = 0;
  const auto [ptr, error] =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (value.empty() || error != std::errc() ||
      ptr != value.data() + value.size()) {
    throw std::invalid_argument("invalid unsigned integer for " + option +
                                ": " + value);
  }
  return parsed;
}

std::uint32_t ParseVertexCount(const std::string& value) {
  const std::uint64_t parsed = ParseUnsigned(value, "--vertices");
  if (parsed > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument("--vertices exceeds uint32 range: " + value);
  }
  return static_cast<std::uint32_t>(parsed);
}

double ParseProbability(const std::string& value, const std::string& option) {
  double parsed = 0.0;
  const auto [ptr, error] =
      std::from_chars(value.data(), value.data() + value.size(), parsed,
                      std::chars_format::general);
  if (value.empty() || error != std::errc() ||
      ptr != value.data() + value.size()) {
    throw std::invalid_argument("invalid probability for " + option + ": " +
                                value);
  }
  return parsed;
}

Args ParseArgs(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc)
        throw std::invalid_argument("missing value for " + key);
      return argv[++i];
    };
    if (key == "--out") {
      args.out = next();
    } else if (key == "--vertices") {
      const std::uint32_t value = ParseVertexCount(next());
      args.config.vertex_count = value;
      args.dataset_config.vertex_count = value;
    } else if (key == "--edges") {
      const std::uint64_t value = ParseUnsigned(next(), key);
      args.config.edge_count = value;
      args.dataset_config.edge_count = value;
    } else if (key == "--seed") {
      const std::uint64_t value = ParseUnsigned(next(), key);
      args.config.seed = value;
      args.dataset_config.seed = value;
    } else if (key == "--threads") {
      args.dataset_config.threads =
          static_cast<std::uint32_t>(ParseUnsigned(next(), key));
    } else if (key == "--rmat-a") {
      const double value = ParseProbability(next(), key);
      args.config.rmat.a = value;
      args.dataset_config.rmat.a = value;
    } else if (key == "--rmat-b") {
      const double value = ParseProbability(next(), key);
      args.config.rmat.b = value;
      args.dataset_config.rmat.b = value;
    } else if (key == "--rmat-c") {
      const double value = ParseProbability(next(), key);
      args.config.rmat.c = value;
      args.dataset_config.rmat.c = value;
    } else if (key == "--rmat-d") {
      const double value = ParseProbability(next(), key);
      args.config.rmat.d = value;
      args.dataset_config.rmat.d = value;
    } else if (key == "--hdc-friendly") {
      args.config.hdc_friendly = true;
      args.dataset_config.hdc_friendly = true;
    } else if (key == "--deep-forward") {
      args.dataset_config.deep_forward = true;
    } else if (key == "--dataset") {
      args.dataset = true;
    } else if (key == "--audit") {
      args.audit = true;
    } else if (key == "--check-unique") {
      args.check_unique = true;
    } else if (key == "--help") {
      Usage(std::cout);
      std::exit(0);
    } else {
      throw std::invalid_argument("unknown option: " + key);
    }
  }
  if (args.out.empty()) throw std::invalid_argument("--out is required");
  if (args.dataset) {
    args.dataset_config.ValidateAndNormalize();
  } else {
    if (args.audit || args.check_unique || args.dataset_config.deep_forward) {
      throw std::invalid_argument(
          "--audit, --check-unique, and --deep-forward require --dataset");
    }
    args.config.ValidateAndNormalize();
  }
  return args;
}

std::ofstream OpenOutput(const std::filesystem::path& path,
                         std::ios::openmode mode = std::ios::out) {
  std::ofstream out(path, mode | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write " + path.string());
  return out;
}

void CheckOutput(const std::ofstream& out, const std::filesystem::path& path) {
  if (!out) throw std::runtime_error("failed while writing " + path.string());
}

void WriteGraph(const std::filesystem::path& root,
                const GeneratorConfig& config, const RMatGraph& graph) {
  const std::filesystem::path dir = root / "graph";
  std::filesystem::create_directories(dir);

  auto entities = OpenOutput(dir / "entities.tsv");
  for (std::uint32_t v = 0; v < config.vertex_count; ++v) {
    entities << v << '\t' << v << '\n';
  }
  CheckOutput(entities, dir / "entities.tsv");

  auto relations = OpenOutput(dir / "relations.tsv");
  relations << "0\tp\n1\tq\n2\tr\n";
  CheckOutput(relations, dir / "relations.tsv");

  auto edges = OpenOutput(dir / "edges.bin", std::ios::binary);
  auto write_edge = [&](std::uint32_t src, std::uint32_t relation,
                        std::uint32_t dst) {
    const std::array<std::uint32_t, 3> triple = {src, relation, dst};
    edges.write(reinterpret_cast<const char*>(triple.data()),
                static_cast<std::streamsize>(sizeof(triple)));
  };
  for (const auto& edge : graph.p_edges) write_edge(edge.src, 0, edge.dst);
  for (const auto& edge : graph.q_edges) write_edge(edge.src, 1, edge.dst);
  CheckOutput(edges, dir / "edges.bin");

  auto meta = OpenOutput(dir / "meta.yaml");
  meta << "num_entities: " << config.vertex_count << '\n'
       << "num_relations: 3\n"
       << "num_edges: " << graph.p_edges.size() + graph.q_edges.size() << '\n';
  CheckOutput(meta, dir / "meta.yaml");
}

void WriteAttributes(const std::filesystem::path& root,
                     const GeneratorConfig& config) {
  const std::filesystem::path dir = root / "attrs";
  std::filesystem::create_directories(dir);
  auto meta = OpenOutput(dir / "meta.tsv");
  meta << config.attribute_name << "\tInt\t" << config.vertex_count << '\n';
  CheckOutput(meta, dir / "meta.tsv");

  const std::filesystem::path values_path =
      dir / (config.attribute_name + ".tsv");
  auto values = OpenOutput(values_path);
  for (std::uint32_t v = 0; v < config.vertex_count; ++v) {
    values << v << "\t1\n";
  }
  CheckOutput(values, values_path);
}

void WriteGoal(const std::filesystem::path& root, const RMatGraph& graph) {
  const DirectedEdge& p = graph.p_edges[graph.target.p_edge_index];
  const DirectedEdge& q = graph.q_edges[graph.target.q_edge_index];
  const std::filesystem::path path = root / "goals.tsv";
  auto out = OpenOutput(path);
  out << "goal_id\tstratum\trelation\tsrc\tdst\tspec\n"
      << "g0\tround1\tr\t" << p.src << '\t' << q.dst << "\tr(" << p.src << ','
      << q.dst << ")\n";
  CheckOutput(out, path);
}

void WriteManifest(const std::filesystem::path& root,
                   const GeneratorConfig& config, const RMatGraph& graph) {
  const std::filesystem::path path = root / "manifest.yaml";
  auto out = OpenOutput(path);
  out << std::setprecision(std::numeric_limits<double>::max_digits10)
      << "vertex_count: " << config.vertex_count << '\n'
      << "edge_count_per_relation: " << config.edge_count << '\n'
      << "rmat:\n"
      << "  a: " << config.rmat.a << '\n'
      << "  b: " << config.rmat.b << '\n'
      << "  c: " << config.rmat.c << '\n'
      << "  d: " << config.rmat.d << '\n'
      << "seed: " << config.seed << '\n'
      << "attribute_name: " << config.attribute_name << '\n'
      << "mode: " << (config.hdc_friendly ? "hdc-friendly" : "default") << '\n'
      << "rule_count: 2\n"
      << "rules:\n"
      << "  rule_0: p(x0,x1) AND q(x2,x3)"
      << (config.hdc_friendly ? " AND " + config.attribute_name + "(x3)>=1"
                              : "")
      << " -> r(x0,x3)\n"
      << "  rule_1: r(x0,x1) -> r(x0,x1)\n";

  auto write_application = [&](std::string_view name,
                               const RuleApplication& application) {
    const DirectedEdge& p = graph.p_edges[application.p_edge_index];
    const DirectedEdge& q = graph.q_edges[application.q_edge_index];
    out << name << ":\n"
        << "  p_edge_index: " << application.p_edge_index << '\n'
        << "  q_edge_index: " << application.q_edge_index << '\n'
        << "  p_spec: p(" << p.src << ',' << p.dst << ")\n"
        << "  q_spec: q(" << q.src << ',' << q.dst << ")\n"
        << "  r_spec: r(" << p.src << ',' << q.dst << ")\n";
  };
  write_application("warmup", graph.warmup);
  write_application("target", graph.target);
  CheckOutput(out, path);
}

void Generate(const Args& args) {
  if (std::filesystem::exists(args.out)) {
    throw std::runtime_error("output path already exists: " +
                             args.out.string());
  }
  std::filesystem::create_directories(args.out);

  const RMatGraph graph = GenerateRMatGraph(args.config);
  WriteGraph(args.out, args.config, graph);
  WriteAttributes(args.out, args.config);
  gar::RuleStore::SaveDir(gar::tools::synth::BuildRules(args.config),
                          args.out / "rules");
  WriteGoal(args.out, graph);
  WriteManifest(args.out, args.config, graph);

  const DirectedEdge& warmup_p = graph.p_edges[graph.warmup.p_edge_index];
  const DirectedEdge& warmup_q = graph.q_edges[graph.warmup.q_edge_index];
  const DirectedEdge& target_p = graph.p_edges[graph.target.p_edge_index];
  const DirectedEdge& target_q = graph.q_edges[graph.target.q_edge_index];
  std::cout << "[rmat_gen] |V|=" << args.config.vertex_count
            << " |p|=" << graph.p_edges.size()
            << " |q|=" << graph.q_edges.size()
            << " |E|=" << graph.p_edges.size() + graph.q_edges.size()
            << " warmup=r(" << warmup_p.src << ',' << warmup_q.dst
            << ") target=r(" << target_p.src << ',' << target_q.dst << ") mode="
            << (args.config.hdc_friendly ? "hdc-friendly" : "default") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  try {
    args = ParseArgs(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    Usage(std::cerr);
    return 2;
  }

  try {
    if (!args.dataset) {
      Generate(args);
    } else if (args.audit) {
      gar::tools::synth::AuditDataset(args.dataset_config, args.out,
                                      args.check_unique);
    } else {
      gar::tools::synth::GenerateDataset(args.dataset_config, args.out);
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
