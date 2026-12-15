#include "runtime/engine/startup.h"
#include "runtime/engine/startup.inl"
#include "artifact/zstd_weight_cache.h"
#include "core/cpu/system.h"
#include "models/qwen3_5/startup.h"
#include "models/qwen3_5/measurement.h"
#include "models/qwen4_exp/startup.h"
#include "models/glm5next/startup.h"
#include "models/inkling2/startup.h"
#include "runtime/engine/prepared_startup.inl"
#if NINFER_ENABLE_DISTRIBUTED
#    include "runtime/engine/distributed_startup.inl"
#    include "models/qwen4_exp/parallel/startup.h"
#    include "models/glm5next/parallel/startup.h"
#endif

#include <atomic>
#include <cctype>
#include <stdexcept>

namespace ninfer::runtime {
namespace {
using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    auto ext = options.artifact_path.extension().string();
    for (char& ch : ext) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (ext != ".ninfer" && ext != ".xinfer") {
        throw std::invalid_argument("Xinfer accepts only .xinfer or .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("Engine max_concurrency must be positive");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    if (options.enable_vision && options.media_live_bytes == 0) {
        throw std::invalid_argument(
            "Engine media_live_bytes must be nonzero when Vision is enabled");
    }
    if (options.media_preprocess_threads > 64) {
        throw std::invalid_argument("Engine media_preprocess_threads must be in [0,64]");
    }
}

} // namespace

EngineOptions normalize_engine_options(EngineOptions options) {
    switch (options.purpose) {
    case EnginePurpose::Generation:
        break;
    case EnginePurpose::CausalScoring:
        options.max_concurrency      = 1;
        options.max_pending_requests = 1;
        options.speculative          = {};
        options.enable_vision        = false;
        options.use_cuda_graph       = false;
        options.context_cache = ContextCacheOptions{.enabled = false, .host_capacity_bytes = 0};
        break;
    default:
        throw std::invalid_argument("Engine purpose is invalid");
    }
    if (options.max_concurrency == 0) {
        throw std::invalid_argument("Engine max_concurrency must be positive");
    }

    if (!options.context_cache.checkpoint_interval)
        throw std::invalid_argument("checkpoint interval must be positive");
    if (options.min_free_vram_bytes)
        options.memory_headroom_bytes = *options.min_free_vram_bytes;
    if (options.moe.cpu_cores.empty()) {
        const char* env_cores = std::getenv("XINFER_POOL_CORES");
        if (!env_cores || !*env_cores) env_cores = std::getenv("STRATA_POOL_CORES");
        if (env_cores && *env_cores) options.moe.cpu_cores = parse_cpu_cores(env_cores);
    }
    return options;
}

SessionEpoch next_session_epoch() noexcept {
    static std::atomic<std::uint64_t> next{0};
    return {next.fetch_add(1, std::memory_order_relaxed) + 1};
}

ConstructedModel construct_model(EngineOptions& options) {
    (void)exempt_process_from_power_throttling();
    validate_options(options);
    artifact::ZstdWeightCache::set_configured_directory(
        options.weight_zstd_cache_path.empty()
            ? std::nullopt
            : std::optional<std::filesystem::path>(options.weight_zstd_cache_path));
    if (options.deployment) {
        validate_deployment(*options.deployment);
        if (options.deployment->ranks.size() == 1)
            options.device = options.deployment->ranks.front().device;
    }
    const auto start = Clock::now();
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    artifact::Reader reader(options.artifact_path, options.expert_stripe_dirs);
    inspect.complete();
    const auto resolve_speculative = [&](models::Architecture arch) {
        if (options.purpose != EnginePurpose::Generation) return;
        const auto& components = reader.directory().components;
        const auto has = [&](std::string_view name) { return components.find(name) != components.end(); };
        if (options.speculative.backend_auto) {
            options.speculative.backend = SpeculativeBackend::None;
            switch (arch) {
            case models::Architecture::Glm5Next:
                if (has("dflash2")) options.speculative.backend = SpeculativeBackend::DFlash2;
                else if (has("mtp")) {
                    // GLM5Next's FP8 MTP component adds ~6.8 GiB to GPU resident weights;
                    // skip it during --spec auto on 16 GiB GPUs so MoE expert cache fits.
                    const auto vram =
                        device_memory_snapshot(Device::cuda(options.device), options.vram_past_budget)
                            .available_bytes();
                    if (vram >= (18ULL << 30)) options.speculative.backend = SpeculativeBackend::Mtp;
                }
                break;
            case models::Architecture::Qwen3_5:
            case models::Architecture::Qwen3_5Moe:
                if (has("dflash2")) options.speculative.backend = SpeculativeBackend::DFlash2;
                else if (has("mtp")) options.speculative.backend = SpeculativeBackend::Mtp;
                else if (has("dflash")) options.speculative.backend = SpeculativeBackend::DFlash;
                break;
            case models::Architecture::Qwen4Exp:
                if (has("mtp")) options.speculative.backend = SpeculativeBackend::Mtp;
                break;
            case models::Architecture::Inkling2:
                if (has("dspark")) options.speculative.backend = SpeculativeBackend::DSpark;
                break;
            }
            options.speculative.backend_auto = false;
        }
        if (options.speculative.draft_tokens_auto ||
            (options.speculative.backend != SpeculativeBackend::None &&
             options.speculative.draft_tokens == 0)) {
            switch (options.speculative.backend) {
            case SpeculativeBackend::None:
                options.speculative.draft_tokens = 0;
                break;
            case SpeculativeBackend::Mtp:
                options.speculative.draft_tokens = arch == models::Architecture::Qwen4Exp ? 2 : 3;
                break;
            case SpeculativeBackend::DFlash:
                options.speculative.draft_tokens = 4;
                break;
            case SpeculativeBackend::DFlash2:
                options.speculative.draft_tokens = arch == models::Architecture::Glm5Next ? 1 : 7;
                break;
            case SpeculativeBackend::DSpark:
                options.speculative.draft_tokens = 7;
                break;
            }
            options.speculative.draft_tokens_auto = false;
        }
        if (options.speculative.ngram_draft_tokens_auto) {
            options.speculative.ngram_draft_tokens      = 8;
            options.speculative.ngram_draft_tokens_auto = false;
        }
    };
    const auto architecture = models::resolve_architecture(reader.directory());
    resolve_speculative(architecture);
    switch (architecture) {
    case models::Architecture::Glm5Next: {
        // Glm5Next keeps all KV/linear state on device and rejects non-zero Host Context budgets.
        options.context_cache.host_capacity_bytes = 0;
#if NINFER_ENABLE_DISTRIBUTED
        if (options.deployment && options.deployment->ranks.size() > 1) {
            auto built = detail::build_distributed_model<models::glm5next::ParallelStartup>(
                reader, options, start);
            return {std::move(built.instance), std::move(built.load),
                    std::move(built.context_cost)};
        }
#endif
        auto built =
            detail::build_prepared_local_model<models::glm5next::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Inkling2: {
        auto built = detail::build_local_model<models::inkling2::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Qwen4Exp: {
#if NINFER_ENABLE_DISTRIBUTED
        if (options.deployment && options.deployment->ranks.size() > 1) {
            auto built = detail::build_distributed_model<models::qwen4_exp::ParallelStartup>(
                reader, options, start);
            return {std::move(built.instance), std::move(built.load),
                    std::move(built.context_cost)};
        }
#endif
        auto built = detail::build_local_model<models::qwen4_exp::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    case models::Architecture::Qwen3_5:
    case models::Architecture::Qwen3_5Moe: {
        auto built = detail::build_local_model<models::qwen3_5::Startup>(reader, options, start);
        return {std::move(built.instance), std::move(built.load), std::move(built.context_cost)};
    }
    }
    throw std::logic_error("architecture has no Engine construction route");
}

} // namespace ninfer::runtime
