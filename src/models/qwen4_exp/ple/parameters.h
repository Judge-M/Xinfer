#pragma once

#include "artifact/schema.h"
#include "core/weight_view.h"

#include <array>
#include <span>

namespace ninfer::artifact {
class Reader;
}

namespace ninfer::models::qwen4_exp::ple {

enum class Placement { Disk, Device };

inline constexpr std::uint32_t kHeads             = 16;
inline constexpr std::uint32_t kMaxRowElements    = 160;
inline constexpr std::uint32_t kRowElements       = kMaxRowElements;
inline constexpr std::uint32_t kEmbeddingElements = kHeads * kMaxRowElements;
inline constexpr std::size_t kEmbeddingBytes      = kEmbeddingElements * sizeof(std::uint16_t);

constexpr bool valid_ple_row_elements(std::uint32_t row_elements) noexcept {
    return row_elements > 0 && row_elements <= kMaxRowElements && (row_elements % 16) == 0;
}

constexpr std::uint32_t ple_embedding_elements(std::uint32_t row_elements) noexcept {
    return kHeads * row_elements;
}

constexpr std::size_t ple_embedding_bytes(std::uint32_t row_elements) noexcept {
    return std::size_t(kHeads) * row_elements * sizeof(std::uint16_t);
}

constexpr std::size_t ple_row_bytes(std::uint32_t row_elements) noexcept {
    return row_elements / 2 + row_elements / 16;
}

struct HashGeometry {
    std::uint32_t ngram_size, heads_per_ngram;
};

struct HashControls {
    std::array<std::int64_t, 3> multipliers;
    std::array<std::int64_t, kHeads> vocab_sizes;
    std::array<std::int64_t, kHeads> offsets;
};

struct TableShard {
    artifact::ObjectHandle object;
    WeightGeometry geometry;
    std::uint64_t row_end;
    float divisor;
};

// Immutable lookup parameters in binding order. Representation and logical rows do not
// prescribe residency. Object handles belong to the Reader used to load these parameters.
struct LookupParameters {
    HashControls hash;
    std::vector<TableShard> shards;
    std::uint64_t rows;
    std::uint32_t row_elements = kMaxRowElements;

    [[nodiscard]] constexpr std::size_t row_bytes() const noexcept {
        return ple_row_bytes(row_elements);
    }
    [[nodiscard]] constexpr std::uint32_t embedding_elements() const noexcept {
        return ple_embedding_elements(row_elements);
    }
    [[nodiscard]] constexpr std::size_t embedding_bytes() const noexcept {
        return ple_embedding_bytes(row_elements);
    }
};

// Parses controls and reads divisors, without materializing table rows or opening I/O backing.
// Supported representations are complete NF4_G16_E4M3FN/RowPagedG16_4K shards with valid PLE width.
[[nodiscard]] LookupParameters load_lookup_parameters(const artifact::Reader&,
                                                      const artifact::Binding& table,
                                                      std::span<const std::byte> controls,
                                                      HashGeometry);

} // namespace ninfer::models::qwen4_exp::ple
