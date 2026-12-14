#include "core/cpu/system.h"

#ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#    define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <bit>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace ninfer {
namespace {

struct CpuGroupSlot {
    WORD group  = 0;
    BYTE number = 0;
};

[[noreturn]] void throw_win32(const char* operation, DWORD code = ::GetLastError()) {
    throw std::system_error(static_cast<int>(code), std::system_category(), operation);
}

std::vector<std::byte> query_topology_info(LOGICAL_PROCESSOR_RELATIONSHIP relationship) {
    DWORD bytes = 0;
    ::GetLogicalProcessorInformationEx(relationship, nullptr, &bytes);
    const DWORD err = ::GetLastError();
    if (err != ERROR_INSUFFICIENT_BUFFER || bytes == 0) {
        if (err == ERROR_SUCCESS && bytes == 0) return {};
        throw_win32("discover CPU topology", err);
    }
    std::vector<std::byte> buffer(bytes);
    if (!::GetLogicalProcessorInformationEx(
            relationship,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &bytes)) {
        throw_win32("discover CPU topology");
    }
    buffer.resize(bytes);
    return buffer;
}

template <typename Callback>
void for_each_relationship(const std::vector<std::byte>& buffer, Callback&& callback) {
    std::size_t offset = 0;
    while (offset < buffer.size()) {
        const auto* info =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer.data() + offset);
        callback(*info);
        offset += info->Size;
    }
}

std::uint32_t encode_cpu_id(WORD group, BYTE number) noexcept {
    return (static_cast<std::uint32_t>(group) << 6U) | static_cast<std::uint32_t>(number);
}

CpuGroupSlot decode_cpu_id(std::uint32_t cpu) noexcept {
    return {static_cast<WORD>(cpu >> 6U), static_cast<BYTE>(cpu & 0x3fU)};
}

} // namespace

struct CpuTopology::Impl {
    CpuTopologyInfo info;
    std::vector<std::uint32_t> allowed_cpus;
};

CpuTopology::CpuTopology() : impl_(std::make_unique<Impl>()) {
    auto& state = *impl_;

    GROUP_AFFINITY current_affinity{};
    if (!::GetThreadGroupAffinity(::GetCurrentThread(), &current_affinity)) {
        throw_win32("read CPU affinity");
    }
    DWORD_PTR process_mask = 0;
    DWORD_PTR system_mask  = 0;
    const bool has_process_mask =
        ::GetProcessAffinityMask(::GetCurrentProcess(), &process_mask, &system_mask) != 0;

    std::map<std::uint32_t, std::uint32_t> cpu_to_core;
    std::map<std::uint32_t, std::uint8_t> core_efficiency;
    std::uint32_t next_core = 0;
    const auto core_buf     = query_topology_info(RelationProcessorCore);
    for_each_relationship(core_buf, [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& item) {
        if (item.Relationship != RelationProcessorCore) return;
        const std::uint32_t core_id = next_core++;
        core_efficiency[core_id]    = item.Processor.EfficiencyClass;
        for (WORD g = 0; g < item.Processor.GroupCount; ++g) {
            const GROUP_AFFINITY& gm = item.Processor.GroupMask[g];
            KAFFINITY mask           = gm.Mask;
            while (mask != 0) {
                const auto bit = static_cast<BYTE>(std::countr_zero(mask));
                mask &= (mask - 1);
                cpu_to_core[encode_cpu_id(gm.Group, bit)] = core_id;
            }
        }
    });

    std::map<std::uint32_t, std::uint32_t> cpu_to_cache;
    const auto cache_buf = query_topology_info(RelationCache);
    for_each_relationship(cache_buf, [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX& item) {
        if (item.Relationship != RelationCache) return;
        if (item.Cache.Type != CacheData && item.Cache.Type != CacheUnified) return;
        const std::uint32_t cache_id = static_cast<std::uint32_t>(state.info.caches.size());
        state.info.caches.push_back(CpuCache{
            .id         = cache_id,
            .level      = item.Cache.Level,
            .bytes      = item.Cache.CacheSize,
            .line_bytes = item.Cache.LineSize,
        });
        for (WORD g = 0; g < item.Cache.GroupCount; ++g) {
            const GROUP_AFFINITY& gm = item.Cache.GroupMasks[g];
            KAFFINITY mask           = gm.Mask;
            while (mask != 0) {
                const auto bit = static_cast<BYTE>(std::countr_zero(mask));
                mask &= (mask - 1);
                const auto cpu = encode_cpu_id(gm.Group, bit);
                auto it        = cpu_to_cache.find(cpu);
                if (it == cpu_to_cache.end() ||
                    state.info.caches[cache_id].level > state.info.caches[it->second].level) {
                    cpu_to_cache[cpu] = cache_id;
                }
            }
        }
    });

    const WORD group_count = ::GetActiveProcessorGroupCount();
    for (WORD g = 0; g < group_count; ++g) {
        const DWORD procs = ::GetActiveProcessorCount(g);
        for (DWORD p = 0; p < procs; ++p) {
            const KAFFINITY bit_mask = KAFFINITY{1} << p;
            if (g == current_affinity.Group && (current_affinity.Mask & bit_mask) == 0) continue;
            if (has_process_mask && group_count == 1 && (process_mask & bit_mask) == 0) continue;
            const auto cpu = encode_cpu_id(g, static_cast<BYTE>(p));
            CpuProcessor proc{.cpu = cpu};
            if (const auto it = cpu_to_core.find(cpu); it != cpu_to_core.end()) {
                proc.core = it->second;
                if (const auto eff = core_efficiency.find(it->second);
                    eff != core_efficiency.end()) {
                    proc.efficiency_class = eff->second;
                }
            }
            if (const auto it = cpu_to_cache.find(cpu); it != cpu_to_cache.end()) {
                proc.cache = it->second;
            }
            state.info.processors.push_back(proc);
            state.allowed_cpus.push_back(cpu);
        }
    }
    if (state.info.processors.empty()) throw std::runtime_error("no available CPUs");
}

CpuTopology::~CpuTopology() = default;

const CpuTopologyInfo& CpuTopology::info() const noexcept { return impl_->info; }

CpuAffinity current_thread_affinity(const CpuTopology&) {
    GROUP_AFFINITY affinity{};
    if (!::GetThreadGroupAffinity(::GetCurrentThread(), &affinity)) {
        throw_win32("read CPU affinity");
    }
    CpuAffinity result;
    KAFFINITY mask = affinity.Mask;
    while (mask != 0) {
        const auto bit = static_cast<BYTE>(std::countr_zero(mask));
        mask &= (mask - 1);
        result.push_back(encode_cpu_id(affinity.Group, bit));
    }
    return result;
}

void validate_cpu_affinity(const CpuTopologyInfo& topology, std::span<const std::uint32_t> cpus) {
    if (cpus.empty()) throw std::invalid_argument("CPU affinity must not be empty");
    std::set<std::uint32_t> seen;
    for (const auto cpu : cpus) {
        const auto found = std::find_if(topology.processors.begin(), topology.processors.end(),
                                        [=](const auto& p) { return p.cpu == cpu; });
        if (found == topology.processors.end() || !seen.insert(cpu).second) {
            throw std::invalid_argument("CPU affinity is unavailable or duplicated");
        }
    }
}

void bind_current_thread(const CpuTopology& topology, std::span<const std::uint32_t> cpus) {
    validate_cpu_affinity(topology.info(), cpus);
    GROUP_AFFINITY requested{};
    requested.Group = decode_cpu_id(cpus[0]).group;
    for (const auto cpu : cpus) {
        const auto slot = decode_cpu_id(cpu);
        if (slot.group != requested.Group) {
            throw std::invalid_argument("CPU affinity cannot span multiple Windows processor groups");
        }
        requested.Mask |= (KAFFINITY{1} << slot.number);
    }
    GROUP_AFFINITY previous{};
    if (!::SetThreadGroupAffinity(::GetCurrentThread(), &requested, &previous)) {
        throw_win32("bind CPU thread");
    }
    GROUP_AFFINITY actual{};
    if (!::GetThreadGroupAffinity(::GetCurrentThread(), &actual)) {
        throw_win32("verify CPU affinity");
    }
    if (actual.Group != requested.Group || actual.Mask != requested.Mask) {
        throw std::runtime_error("CPU affinity did not match the requested set");
    }
}

CpuAffinity cpu_worker_order(const CpuTopologyInfo& topology, bool use_smt) {
    auto processors = topology.processors;
    std::sort(processors.begin(), processors.end(), [](const auto& a, const auto& b) {
        if (a.efficiency_class != b.efficiency_class) {
            return a.efficiency_class > b.efficiency_class;
        }
        return std::tie(a.cache, a.core, a.cpu) < std::tie(b.cache, b.core, b.cpu);
    });
    CpuAffinity result, siblings;
    std::set<std::uint32_t> cores;
    for (const auto& p : processors) {
        if (!p.core || cores.insert(*p.core).second)
            result.push_back(p.cpu);
        else
            siblings.push_back(p.cpu);
    }
    if (use_smt) result.insert(result.end(), siblings.begin(), siblings.end());
    return result;
}

CpuTeamPlan plan_cpu_team(const CpuTopologyInfo& topology, std::uint32_t workers, bool use_smt) {
    auto cpus = cpu_worker_order(topology, use_smt);
    if (workers == 0 || workers > cpus.size())
        throw std::invalid_argument("CPU team size exceeds the selected processors");
    cpus.resize(workers);
    return {std::move(cpus)};
}

std::optional<unsigned long> exempt_process_from_power_throttling() noexcept {
    static std::once_flag once;
    static std::optional<unsigned long> refused;
    try {
        std::call_once(once, [] {
            PROCESS_POWER_THROTTLING_STATE state{};
            state.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
            state.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
            state.StateMask   = 0;
            if (::SetProcessInformation(::GetCurrentProcess(), ProcessPowerThrottling, &state,
                                        sizeof(state)) == FALSE) {
                refused = ::GetLastError();
            }
        });
    } catch (...) {}
    return refused;
}

std::vector<std::thread> cpu_detail::start_workers(std::uint32_t count,
                                                   std::function<void(std::uint32_t)> initialize,
                                                   WorkerBody body, void* argument) {
    if (count == 0 || !initialize || !body)
        throw std::invalid_argument("invalid CPU worker startup");

    struct Startup {
        std::mutex mutex;
        std::condition_variable changed;
        std::uint32_t ready                                   = 0;
        enum class Decision { Pending, Run, Cancel } decision = Decision::Pending;
        std::exception_ptr error;
        std::function<void(std::uint32_t)> initialize;
    };

    auto startup        = std::make_shared<Startup>();
    startup->initialize = std::move(initialize);
    std::vector<std::thread> threads;
    threads.reserve(count);
    try {
        for (std::uint32_t rank = 0; rank < count; ++rank) {
            threads.emplace_back([startup, body, argument, rank]() mutable {
                std::exception_ptr error;
                try {
                    startup->initialize(rank);
                } catch (...) { error = std::current_exception(); }
                bool run;
                {
                    std::unique_lock lock(startup->mutex);
                    if (error && !startup->error) startup->error = error;
                    ++startup->ready;
                    startup->changed.notify_all();
                    startup->changed.wait(
                        lock, [&] { return startup->decision != Startup::Decision::Pending; });
                    run = startup->decision == Startup::Decision::Run;
                }
                startup.reset();
                if (run) body(argument, rank);
            });
        }
        {
            std::unique_lock lock(startup->mutex);
            startup->changed.wait(lock, [&] { return startup->ready == count; });
            if (startup->error) std::rethrow_exception(startup->error);
            startup->decision = Startup::Decision::Run;
        }
        startup->changed.notify_all();
    } catch (...) {
        {
            std::lock_guard lock(startup->mutex);
            startup->decision = Startup::Decision::Cancel;
        }
        startup->changed.notify_all();
        join_workers(threads);
        throw;
    }
    return threads;
}

void cpu_detail::join_workers(std::span<std::thread> workers) noexcept {
    for (auto& worker : workers)
        if (worker.joinable()) worker.join();
}

} // namespace ninfer
