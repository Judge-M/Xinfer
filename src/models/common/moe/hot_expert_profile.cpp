#include "models/common/moe/hot_expert_profile.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <system_error>

namespace ninfer::models::moe {
namespace {

constexpr std::array<char, 4> kMagic{'X', 'P', 'R', 'F'};
constexpr std::uint32_t kVersion = 1;

std::string hex_id(const std::array<std::byte, 16>& id) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(id.size() * 2);
    for (std::byte raw : id) {
        const auto byte = std::to_integer<std::uint8_t>(raw);
        out.push_back(kHex[(byte >> 4) & 0x0f]);
        out.push_back(kHex[byte & 0x0f]);
    }
    return out;
}

template <class T>
bool write_pod(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    return static_cast<bool>(out);
}

template <class T>
bool read_pod(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}

} // namespace

std::filesystem::path default_expert_profile_path(const std::array<std::byte, 16>& artifact_id) {
    std::filesystem::path base;
#ifdef _WIN32
    if (const char* local = std::getenv("LOCALAPPDATA"); local && *local) {
        base = std::filesystem::path(local) / "Xinfer" / "expert-profiles";
    } else if (const char* profile = std::getenv("USERPROFILE"); profile && *profile) {
        base = std::filesystem::path(profile) / "AppData" / "Local" / "Xinfer" / "expert-profiles";
    } else {
        base = std::filesystem::temp_directory_path() / "xinfer-expert-profiles";
    }
#else
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
        base = std::filesystem::path(xdg) / "xinfer" / "expert-profiles";
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::filesystem::path(home) / ".cache" / "xinfer" / "expert-profiles";
    } else {
        base = std::filesystem::temp_directory_path() / "xinfer-expert-profiles";
    }
#endif
    return base / (hex_id(artifact_id) + ".xprof");
}

HotExpertProfile::HotExpertProfile(std::filesystem::path path,
                                   std::array<std::byte, 16> artifact_id)
    : path_(std::move(path)), artifact_id_(artifact_id) {}

void HotExpertProfile::configure(std::filesystem::path path,
                                 std::array<std::byte, 16> artifact_id) {
    std::lock_guard lock(mutex_);
    path_        = std::move(path);
    artifact_id_ = artifact_id;
}

void HotExpertProfile::register_layer(ExpertBankId bank, std::int32_t expert_count) {
    if (expert_count <= 0) return;
    std::lock_guard lock(mutex_);
    if (auto* existing = find_layer_locked(bank.index)) {
        existing->hits.resize(static_cast<std::size_t>(expert_count), 0);
        return;
    }
    layers_.push_back(
        LayerEntry{bank.index, std::vector<std::uint64_t>(static_cast<std::size_t>(expert_count), 0)});
}

HotExpertProfile::LayerEntry* HotExpertProfile::find_layer_locked(std::uint32_t bank_index) noexcept {
    for (auto& entry : layers_) {
        if (entry.bank_index == bank_index) return &entry;
    }
    return nullptr;
}

const HotExpertProfile::LayerEntry*
HotExpertProfile::find_layer_locked(std::uint32_t bank_index) const noexcept {
    for (const auto& entry : layers_) {
        if (entry.bank_index == bank_index) return &entry;
    }
    return nullptr;
}

bool HotExpertProfile::load() {
    std::lock_guard lock(mutex_);
    if (path_.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::exists(path_, ec)) return false;

    std::ifstream in(path_, std::ios::binary);
    if (!in) return false;

    std::array<char, 4> magic{};
    std::uint32_t version = 0;
    std::array<std::byte, 16> file_id{};
    std::uint32_t count = 0;
    if (!read_pod(in, magic) || magic != kMagic) return false;
    if (!read_pod(in, version) || version != kVersion) return false;
    if (!read_pod(in, file_id) || file_id != artifact_id_) return false;
    if (!read_pod(in, count)) return false;

    std::vector<LayerEntry> loaded;
    loaded.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint32_t bank_index   = 0;
        std::uint32_t expert_count = 0;
        if (!read_pod(in, bank_index) || !read_pod(in, expert_count) || expert_count == 0 ||
            expert_count > (1U << 20)) {
            return false;
        }
        std::vector<std::uint64_t> hits(expert_count);
        in.read(reinterpret_cast<char*>(hits.data()),
                static_cast<std::streamsize>(hits.size() * sizeof(std::uint64_t)));
        if (!in) return false;
        loaded.push_back(LayerEntry{bank_index, std::move(hits)});
    }

    if (layers_.empty()) {
        layers_ = std::move(loaded);
    } else {
        for (const auto& item : loaded) {
            if (auto* target = find_layer_locked(item.bank_index);
                target && target->hits.size() == item.hits.size()) {
                target->hits = item.hits;
            }
        }
    }
    dirty_ = false;
    return true;
}

bool HotExpertProfile::apply_priority(ExpertBankId bank,
                                      std::vector<std::uint32_t>& priority) const {
    std::lock_guard lock(mutex_);
    const auto* entry = find_layer_locked(bank.index);
    if (!entry || entry->hits.size() != priority.size()) return false;
    bool any_nonzero = false;
    for (const auto count : entry->hits) {
        if (count != 0) {
            any_nonzero = true;
            break;
        }
    }
    if (!any_nonzero) return false;
    std::stable_sort(priority.begin(), priority.end(), [&](std::uint32_t a, std::uint32_t b) {
        const auto ha = a < entry->hits.size() ? entry->hits[a] : 0;
        const auto hb = b < entry->hits.size() ? entry->hits[b] : 0;
        return ha > hb;
    });
    return true;
}

void HotExpertProfile::record_hits(ExpertBankId bank, std::span<const std::int32_t> expert_ids) {
    if (expert_ids.empty() || path_.empty()) return;
    std::lock_guard lock(mutex_);
    auto* entry = find_layer_locked(bank.index);
    if (!entry) return;
    const auto limit = entry->hits.size();
    for (const std::int32_t id : expert_ids) {
        if (id >= 0 && static_cast<std::size_t>(id) < limit) {
            ++entry->hits[static_cast<std::size_t>(id)];
            dirty_ = true;
        }
    }
}

void HotExpertProfile::on_step_complete(std::size_t flush_interval) {
    std::lock_guard lock(mutex_);
    if (path_.empty() || !dirty_) return;
    ++steps_;
    if (flush_interval == 0 || (steps_ % flush_interval) == 0) {
        (void)save_locked();
    }
}

bool HotExpertProfile::save() {
    std::lock_guard lock(mutex_);
    return save_locked();
}

bool HotExpertProfile::save_locked() {
    if (path_.empty() || !dirty_) return false;
    std::error_code ec;
    const auto parent = path_.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) return false;
    }

    auto tmp_path = path_;
    tmp_path += ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        const auto count = static_cast<std::uint32_t>(layers_.size());
        if (!write_pod(out, kMagic) || !write_pod(out, kVersion) || !write_pod(out, artifact_id_) ||
            !write_pod(out, count)) {
            return false;
        }
        for (const auto& entry : layers_) {
            const auto n = static_cast<std::uint32_t>(entry.hits.size());
            if (!write_pod(out, entry.bank_index) || !write_pod(out, n)) return false;
            if (!entry.hits.empty()) {
                out.write(reinterpret_cast<const char*>(entry.hits.data()),
                          static_cast<std::streamsize>(entry.hits.size() * sizeof(std::uint64_t)));
                if (!out) return false;
            }
        }
        out.flush();
        if (!out) return false;
    }
    std::filesystem::rename(tmp_path, path_, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    dirty_ = false;
    return true;
}

} // namespace ninfer::models::moe
