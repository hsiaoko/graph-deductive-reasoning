#pragma once

#include <cstdint>
#include <filesystem>

#include "gar/synth/rmat_generator.h"

namespace gar::tools::synth {

struct DatasetConfig {
  std::uint32_t vertex_count = 100000000;
  std::uint64_t edge_count = 1000000000;
  std::uint64_t seed = 42;
  std::uint32_t threads = 4;
  RMatProbabilities rmat;
  bool hdc_friendly = false;
  bool deep_forward = false;

  void ValidateAndNormalize();
};

void GenerateDataset(const DatasetConfig& config,
                     const std::filesystem::path& output_root);

void AuditDataset(const DatasetConfig& config,
                  const std::filesystem::path& output_root, bool check_unique);

}  // namespace gar::tools::synth
