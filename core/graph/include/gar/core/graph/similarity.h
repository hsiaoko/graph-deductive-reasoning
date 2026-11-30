#pragma once

#include <string_view>

namespace gar::core::graph {

// Returns the Jaccard similarity of ASCII-case-folded byte sets. Two empty
// sets have similarity 1; exactly one empty set has similarity 0.
double Jaccard(std::string_view lhs, std::string_view rhs);

}  // namespace gar::core::graph
