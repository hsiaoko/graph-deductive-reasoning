#pragma once

#include <memory>

namespace gar::core::graph {
class Graph;
}  // namespace gar::core::graph

namespace gar::core::engine::agent {

class GpuMatchContext;

std::shared_ptr<GpuMatchContext> CreateGpuMatchContext(
    const gar::core::graph::Graph& graph);

}  // namespace gar::core::engine::agent
