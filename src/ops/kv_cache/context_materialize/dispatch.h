#pragma once

#include "ninfer/ops/context_kv_materialize.h"

namespace ninfer::ops::detail {

struct ContextKVMaterializeImplementation {
    void (*launch)(const Tensor& context, const Tensor& positions, const Tensor& counts,
                   const Tensor* token_to_seq,
                   const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>&,
                   const ContextKVMaterializeProfile&, ContextKVMaterializeExecutionEnvelope,
                   const Tensor& key_scratch, cudaStream_t stream);
    bool key_scratch;
};

// Columns count the envelope's live prefix capacity across requests, not physical padding.
ContextKVMaterializeImplementation select_context_kv_materialize(const ContextKVMaterializeProfile&,
                                                                 std::int32_t columns);

ContextKVMaterializeImplementation select_bf16_context_kv_materialize(std::int32_t columns);

inline constexpr std::int32_t kGenericContextKVChunk = 256;

namespace context_kv {
void launch_gather_prefix_columns(const Tensor& src, Tensor& dst, std::int32_t hidden,
                                  std::int32_t width, std::int32_t max_count, std::int32_t columns,
                                  cudaStream_t stream);
void launch_post_projected_layer(const Tensor& k_proj, const Tensor& v_proj,
                                 const ContextKVMaterializeLayerView& layer_view,
                                 const ContextKVMaterializeProfile& profile, const Tensor& positions,
                                 const Tensor& counts, const Tensor* token_to_seq,
                                 std::int32_t col_offset, std::int32_t width,
                                 ContextKVMaterializeExecutionEnvelope envelope,
                                 cudaStream_t stream);
} // namespace context_kv

} // namespace ninfer::ops::detail
