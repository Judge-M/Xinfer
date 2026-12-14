#include "models/common/moe/schedule.h"
#include "core/platform.h"
#include <climits>
#include <stdexcept>

#if NINFER_EXPERT_OFFLOAD
#    include "models/common/moe/offload/plan.h"
#endif

namespace ninfer::models::moe {

TokenGeometry decode_geometry(const BatchExecutionPlan& plan, std::uint32_t rows,
                              std::uint32_t width) {
    const auto minimum = plan.minimum_rows(rows);
    const auto tokens  = std::uint64_t(rows) * width;
    if (!width || tokens > INT_MAX) throw std::invalid_argument("MoE token geometry overflow");
    return {static_cast<std::int32_t>(tokens), static_cast<std::int32_t>(minimum)};
}

std::vector<TokenGeometry> decode_geometries(const BatchExecutionPlan& plan, std::uint32_t width) {
    std::vector<TokenGeometry> out;
    const auto add = [&](std::uint32_t rows) {
        out.push_back(decode_geometry(plan, rows, 1));
        if (width > 1) out.push_back(decode_geometry(plan, rows, width));
    };
    if (plan.graph_rows().empty()) {
        for (std::uint32_t rows = 1; rows <= plan.resident_capacity(); ++rows) add(rows);
    } else {
        for (const auto rows : plan.graph_rows()) add(rows);
    }
    return out;
}

ScheduleRuntimeOptions make_schedule_runtime_options(const EngineOptions& options,
                                                     const std::array<std::byte, 16>& artifact_id) {
    return {.elastic_vram           = options.vram_elastic,
            .expert_profile_enabled = options.moe.expert_profile_enabled,
            .fast_calibration       = true,
            .expert_profile_path    = options.moe.expert_profile_path,
            .route_tail_skip        = options.moe.route_tail_skip,
            .route_prior            = options.moe.route_prior,
            .artifact_id            = artifact_id};
}

MoeMemorySummary observe_moe_summary(const Schedule& schedule, std::uint64_t host_weights_bytes,
                                     std::uint64_t registered_host_bytes) {
    const auto& plan = schedule.description();
    const auto usage = schedule.cache_usage();
    MoeMemorySummary summary;
    summary.host_weights_bytes    = host_weights_bytes;
    summary.registered_host_bytes = registered_host_bytes;
    summary.cache_bytes           = plan.cache_bytes;
    summary.fixed_bytes           = plan.fixed_bytes;
    summary.window_bytes          = plan.cache_bytes - plan.fixed_bytes;
    summary.window_count          = plan.window_count;
    summary.used_bytes            = usage.used_bytes;
    summary.target_bytes          = plan.target_bytes;
    summary.ready_bytes           = usage.ready_cache_bytes;
    summary.cpu_workers           = plan.cpu_workers;
    for (const auto& layer : plan.layers) {
        summary.fixed_experts_per_layer.push_back(layer.fixed_experts);
        summary.target_experts_per_layer.push_back(layer.cache_experts);
        summary.ready_experts_per_layer.push_back(
            usage.ready_experts_per_bank.at(layer.bank.index));
    }
    summary.bridge_device_bytes = plan.bridge_device_bytes;
    summary.bridge_pinned_bytes = plan.bridge_pinned_bytes;
    summary.cpu_workspace_bytes = plan.cpu_workspace_bytes;
    summary.uploaded_bytes      = schedule.uploaded_bytes();
    summary.prefetched_bytes    = usage.prefetched_bytes;
    summary.elastic_vram        = usage.elastic;
    summary.mapped_bytes        = usage.elastic ? usage.mapped_bytes : summary.cache_bytes;
    return summary;
}

std::shared_ptr<const Plan> describe_plan(std::span<const ExpertBankCacheSpec> banks,
                                          std::span<const LayerSpec> layers,
                                          std::span<const ExpertBankId> traversal) {
#if NINFER_EXPERT_OFFLOAD
    return offload::describe_schedule(banks, layers, traversal);
#else
    return {};
#endif
}

} // namespace ninfer::models::moe
