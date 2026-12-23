#include "gar/core/graph/graph_loader.h"

#include <algorithm>
#include <charconv>
#include <fstream>
#include <stdexcept>

namespace gar::core::graph {

namespace {

std::vector<std::string> ReadNames(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Graph: cannot open " + path.string());
  }
  std::vector<std::string> names;
  std::string line;
  while (std::getline(in, line)) {
    const auto tab = line.find('\t');
    if (tab == std::string::npos) continue;
    std::uint32_t id = 0;
    const auto result = std::from_chars(line.data(), line.data() + tab, id);
    if (result.ec != std::errc{}) {
      throw std::runtime_error("Graph: invalid id in " + path.string());
    }
    if (id >= names.size()) names.resize(static_cast<std::size_t>(id) + 1);
    names[id].assign(line, tab + 1, std::string::npos);
  }
  return names;
}

}  // namespace

gar::core::graph::Graph LoadGraph(const std::filesystem::path& dir,
                                   bool with_inverses) {
  // meta.yaml: GraphMetadata counts (first occurrence wins; the subgraph
  // block repeats them with identical values for a single-graph store).
  std::uint32_t n = 0;
  std::uint64_t m = 0;
  {
    std::ifstream meta(dir / "meta.yaml");
    if (!meta) {
      throw std::runtime_error("Graph: cannot open " +
                               (dir / "meta.yaml").string());
    }
    std::string key;
    while (meta >> key) {
      if (key == "num_vertices:" && n == 0) {
        std::uint64_t v;
        meta >> v;
        n = static_cast<std::uint32_t>(v);
      } else if (key == "num_outgoing_edges:" && m == 0) {
        meta >> m;
      }
    }
  }
  if (n == 0) {
    throw std::runtime_error("Graph: meta.yaml missing num_vertices");
  }

  // graphs/0.bin packed layout (9 arrays, all uint32).
  std::ifstream in(dir / "graphs/0.bin", std::ios::binary);
  if (!in) {
    throw std::runtime_error("Graph: cannot open " +
                             (dir / "graphs/0.bin").string());
  }
  auto read_vec = [&](std::size_t count) {
    std::vector<std::uint32_t> v(count);
    in.read(reinterpret_cast<char*>(v.data()),
            static_cast<std::streamsize>(count * sizeof(std::uint32_t)));
    if (!in) {
      throw std::runtime_error("Graph: graphs/0.bin truncated");
    }
    return v;
  };
  auto global_ids = read_vec(n);
  in.seekg(sizeof(std::uint32_t) * 2 * n, std::ios::cur);  // skip degrees
  auto in_off = read_vec(n + 1);
  auto out_off = read_vec(n + 1);
  (void)in_off;
  if (m == 0) m = out_off[n];
  in.seekg(sizeof(std::uint32_t) * m, std::ios::cur);  // skip in_edges
  auto out_edges = read_vec(m);

  // edge_attr/relationship.bin: int64 per out-edge slot.
  std::ifstream rin(dir / "edge_attr/relationship.bin", std::ios::binary);
  if (!rin) {
    throw std::runtime_error("Graph: cannot open " +
                             (dir / "edge_attr/relationship.bin").string());
  }
  std::vector<std::int64_t> rel(m);
  rin.read(reinterpret_cast<char*>(rel.data()),
           static_cast<std::streamsize>(m * sizeof(std::int64_t)));
  if (!rin) {
    throw std::runtime_error("Graph: relationship.bin truncated");
  }

  // MatrixGraph compacts visited vertices. CSR arrays use local IDs while edge
  // destinations remain global IDs.
  std::vector<std::uint32_t> buf(3 * m);
  for (std::uint32_t local = 0; local < n; ++local) {
    for (std::uint32_t e = out_off[local]; e < out_off[local + 1]; ++e) {
      buf[3 * e] = global_ids[local];
      buf[3 * e + 1] = static_cast<std::uint32_t>(rel[e]);
      buf[3 * e + 2] = out_edges[e];
    }
  }

  auto g = gar::core::graph::Graph::Build(ReadNames(dir / "dict/entities.tsv"),
                                     ReadNames(dir / "dict/relations.tsv"),
                                     std::move(buf), with_inverses);

  // label/0.bin: optional uint32 per-vertex labels; dict/labels.tsv: optional
  // label names. Uniformly labeled graphs keep has_vertex_labels_ = false.
  {
    std::ifstream lin(dir / "label/0.bin", std::ios::binary | std::ios::ate);
    if (lin && static_cast<std::uint64_t>(lin.tellg()) ==
                   static_cast<std::uint64_t>(n) * sizeof(std::uint32_t)) {
      g.vertex_labels_.resize(n);
      lin.seekg(0);
      lin.read(reinterpret_cast<char*>(g.vertex_labels_.data()),
               static_cast<std::streamsize>(n * sizeof(std::uint32_t)));
      std::uint32_t first = g.vertex_labels_[0];
      bool uniform = true;
      std::uint32_t max_label = first;
      for (std::uint32_t l : g.vertex_labels_) {
        max_label = std::max(max_label, l);
        if (l != first) {
          uniform = false;
          break;
        }
      }
      if (!uniform) {
        for (std::uint32_t l : g.vertex_labels_) {
          max_label = std::max(max_label, l);
        }
        g.num_labels_ = max_label + 1;
        g.has_vertex_labels_ = true;
        const std::filesystem::path names_path = dir / "dict/labels.tsv";
        if (std::filesystem::exists(names_path)) {
          g.label_names_ = ReadNames(names_path);
        }
      } else {
        g.vertex_labels_.clear();
      }
    }
  }
  return g;
}

}  // namespace gar::core::graph
