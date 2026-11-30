#include "gar/core/graph/similarity.h"

#include <array>
#include <bit>
#include <cstdint>

namespace gar::core::graph {

double Jaccard(std::string_view lhs, std::string_view rhs) {
  using Bitmap = std::array<std::uint64_t, 4>;
  auto byte_set = [](std::string_view text) {
    Bitmap bits{};
    for (unsigned char c : text) {
      if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
      bits[c / 64] |= std::uint64_t{1} << (c % 64);
    }
    return bits;
  };

  const Bitmap lhs_bits = byte_set(lhs);
  const Bitmap rhs_bits = byte_set(rhs);
  int intersection = 0;
  int union_size = 0;
  for (std::size_t i = 0; i < lhs_bits.size(); ++i) {
    intersection += std::popcount(lhs_bits[i] & rhs_bits[i]);
    union_size += std::popcount(lhs_bits[i] | rhs_bits[i]);
  }
  if (union_size == 0) return 1.0;
  return static_cast<double>(intersection) / union_size;
}

}  // namespace gar::core::graph
