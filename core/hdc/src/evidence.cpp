#include "gar/core/hdc/evidence.h"

#include <bit>
#include <utility>
#include <vector>

namespace gar::core::hdc {

namespace {

constexpr std::uint64_t kEvidenceTieBreakSalt = 0x45564944454E4345ull;

std::uint64_t ContentHash(const std::vector<float>& values) {
  std::uint64_t hash = 14695981039346656037ull;
  for (const float coordinate : values) {
    const std::uint32_t bits =
        coordinate == 0.0f ? 0u : std::bit_cast<std::uint32_t>(coordinate);
    hash = (hash ^ bits) * 1099511628211ull;
  }
  return hash;
}

}  // namespace

EvidenceVector::EvidenceVector(std::uint32_t dim) : acc_(dim) {}

void EvidenceVector::Clear() {
  acc_.Clear();
  count_ = 0;
}

void EvidenceVector::Witness(const DenseVector& fact) {
  acc_.Add(fact);
  ++count_;
}

double EvidenceVector::Dot(const EvidenceVector& other) const {
  return acc_.Dot(other.acc_);
}

double EvidenceVector::DistanceNorm(const EvidenceVector& other) const {
  return acc_.DistanceNorm(other.acc_);
}

BinaryEvidenceVector::BinaryEvidenceVector(std::uint32_t dim) : acc_(dim) {}

Hypervector BinaryEvidenceVector::Majority(
    const std::vector<const Hypervector*>& facts, std::uint32_t dim) {
  if (facts.empty()) return Hypervector(dim);
  if (facts.size() == 1) return *facts.front();
  if (facts.size() == 3) {
    std::vector<std::uint64_t> words = facts[0]->words();
    for (std::size_t w = 0; w < words.size(); ++w) {
      const std::uint64_t a = facts[0]->words()[w];
      const std::uint64_t b = facts[1]->words()[w];
      const std::uint64_t c = facts[2]->words()[w];
      words[w] = (a & b) | (a & c) | (b & c);
    }
    return Hypervector::FromWords(dim, std::move(words));
  }

  std::vector<float> sums(dim, 0.0f);
  for (const Hypervector* fact : facts) {
    for (std::uint32_t i = 0; i < dim; ++i) {
      const bool negative = (fact->words()[i >> 6] >> (i & 63)) & 1;
      sums[i] += negative ? -1.0f : 1.0f;
    }
  }
  const Hypervector tie = Hypervector::FromHash(
      ContentHash(sums) ^ kEvidenceTieBreakSalt, dim);
  std::vector<std::uint64_t> words((dim + 63) / 64, 0);
  for (std::uint32_t i = 0; i < dim; ++i) {
    const bool tie_bit = (tie.words()[i >> 6] >> (i & 63)) & 1;
    const bool negative =
        sums[i] < 0.0f || (sums[i] == 0.0f && tie_bit);
    words[i >> 6] |= static_cast<std::uint64_t>(negative) << (i & 63);
  }
  return Hypervector::FromWords(dim, std::move(words));
}

void BinaryEvidenceVector::Witness(const Hypervector& fact) {
  acc_.Add(DenseVector::FromHypervector(fact));
  ++count_;
  packed_.reset();
}

const Hypervector& BinaryEvidenceVector::packed() const {
  if (packed_) return *packed_;

  const Hypervector tie = Hypervector::FromHash(
      ContentHash(acc_.values()) ^ kEvidenceTieBreakSalt, acc_.dim());
  std::vector<std::uint64_t> words((acc_.dim() + 63) / 64, 0);
  for (std::uint32_t i = 0; i < acc_.dim(); ++i) {
    const float sum = acc_.values()[i];
    const bool tie_bit = (tie.words()[i >> 6] >> (i & 63)) & 1;
    const bool negative = sum < 0.0f || (sum == 0.0f && tie_bit);
    words[i >> 6] |= static_cast<std::uint64_t>(negative) << (i & 63);
  }
  packed_ = Hypervector::FromWords(acc_.dim(), std::move(words));
  return *packed_;
}

double BinaryEvidenceVector::Cosine(const BinaryEvidenceVector& other) const {
  return Hypervector::Cosine(packed(), other.packed());
}

std::uint64_t BinaryEvidenceVector::Hamming(
    const BinaryEvidenceVector& other) const {
  return Hypervector::Hamming(packed(), other.packed());
}

}  // namespace gar::core::hdc
