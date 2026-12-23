#pragma once

#include <memory>

#include "match_backend.h"

#include "gar/core/agent/gpu_match.h"

namespace gar::core::engine::agent {

std::unique_ptr<MatchBackend> CreateGpuMatchBackend(
    const gar::core::graph::Graph& graph,
    std::shared_ptr<GpuMatchContext> context = nullptr);

}  // namespace gar::core::engine::agent
