#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "gar/core/hdc/dense_vector.h"
#include "gar/core/hdc/hypervector.h"

namespace gar::core::hdc {

// EvidenceVector is the dense bundle E = sum of distinct unit-norm witness
// fact vectors. WitnessLog owns set deduplication before calling Witness.
class EvidenceVector {
 public:
  explicit EvidenceVector(std::uint32_t dim);

  void Clear();
  void Witness(const DenseVector& fact);

  // Raw bundle inner product, without cosine normalization or sign packing.
  [[nodiscard]] double Dot(const EvidenceVector& other) const;
  [[nodiscard]] double DistanceNorm(const EvidenceVector& other) const;

  [[nodiscard]] EvidenceVector Clone() const { return *this; }
  [[nodiscard]] std::uint64_t Count() const { return count_; }
  [[nodiscard]] std::uint32_t Dim() const { return acc_.dim(); }

 private:
  DenseVector acc_;
  std::uint64_t count_ = 0;
};

// BinaryEvidenceVector majority-bundles bipolar fact vectors. The dense sum is
// retained so new facts can be added; the packed majority is invalidated by
// each addition and rebuilt only when read. Exact ties use a pseudorandom
// vector derived from the sum's contents.
class BinaryEvidenceVector {
 public:
  explicit BinaryEvidenceVector(std::uint32_t dim);

  static Hypervector Majority(const std::vector<const Hypervector*>& facts,
                              std::uint32_t dim);

  void Witness(const Hypervector& fact);

  [[nodiscard]] const Hypervector& packed() const;
  [[nodiscard]] double Cosine(const BinaryEvidenceVector& other) const;
  [[nodiscard]] std::uint64_t Hamming(
      const BinaryEvidenceVector& other) const;

  [[nodiscard]] BinaryEvidenceVector Clone() const { return *this; }
  [[nodiscard]] std::uint64_t Count() const { return count_; }
  [[nodiscard]] std::uint32_t Dim() const { return acc_.dim(); }

 private:
  DenseVector acc_;
  std::uint64_t count_ = 0;
  mutable std::optional<Hypervector> packed_;
};

}  // namespace gar::core::hdc
