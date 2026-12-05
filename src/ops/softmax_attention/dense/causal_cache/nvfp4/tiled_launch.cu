// Non-RDC compilation is required for the producer/consumer register redistribution.
#include "ops/softmax_attention/dense/causal_cache/ragged_launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/tiled_launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/instances.h"
#include "ops/softmax_attention/kernels/causal/nvfp4/tiled_launch.cuh"

namespace ninfer::ops::detail {
void nvfp4_kv_tiled_attention(const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                              cudaStream_t stream) {
    dispatch_causal_geometry(p.query_heads, cache.kv_heads, [&]<class G>() {
        launch_nvfp4_kv_tiled_mma<G, Nvfp4KvTiledInstance>(p, cache, stream);
    });
}

void launch_nvfp4_ragged_tiled(const CausalAttentionOperands& p, ConstPagedKVBatchLayerView cache,
                               CausalTiledMetadata metadata, CausalKvPartition, CausalPartialView,
                               cudaStream_t stream) {
    const auto invoke = [&]<class G>() {
        const auto view = make_quantized_causal_cache_view<Nvfp4KvReadView>(cache);
        launch_nvfp4_kv_tiled_mma<G, Nvfp4KvTiledInstance>(p, view, stream, metadata);
    };
    dispatch_causal_geometry(p.query_heads, cache.num_kv_heads, invoke);
}
} // namespace ninfer::ops::detail
