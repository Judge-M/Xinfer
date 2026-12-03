#include "models/qwen3_5/session/disk_kv.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>

namespace ninfer::models::qwen3_5::detail {
namespace {

constexpr std::uint64_t kManifestMagic   = 0x34314B4353444E49ULL; // "INDSCK14"
constexpr std::uint32_t kManifestVersion = 1;

struct SerializedManifest {
    std::uint64_t magic              = kManifestMagic;
    std::uint32_t version            = kManifestVersion;
    std::uint32_t domain_tag         = 0;
    std::uint64_t hash_lo            = 0;
    std::uint64_t hash_hi            = 0;
    std::uint32_t frontier           = 0;
    std::uint32_t backend_frontier   = 0;
    std::uint32_t main_page_count    = 0;
    std::uint32_t backend_page_count = 0;
    ContinuationMetadata metadata{};
};

std::uint32_t salt_for_kind(std::uint8_t kind) noexcept {
    switch (kind) {
    case 0:
        return kDiskFamilySaltMainKV;
    case 1:
        return kDiskFamilySaltBackendKV;
    default:
        return kDiskFamilySaltState;
    }
}

std::string manifest_filename(const DiskCheckpointManifest& m) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << m.hash_hi << "_" << std::setw(16)
        << m.hash_lo << "_" << std::dec << m.frontier << ".dckpt";
    return oss.str();
}

} // namespace

DiskCheckpointCatalog::DiskCheckpointCatalog(std::filesystem::path profile_dir,
                                             std::uint32_t expected_domain_tag)
    : manifest_dir_(profile_dir.empty() ? std::filesystem::path{} : (profile_dir / "manifests")),
      domain_tag_(expected_domain_tag) {
    if (!manifest_dir_.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(manifest_dir_, ec);
        if (ec) {
            manifest_dir_.clear();
            return;
        }
        load_existing();
    }
}

void DiskCheckpointCatalog::load_existing() {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(manifest_dir_, ec)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".dckpt") continue;
        std::ifstream in(entry.path(), std::ios::binary);
        if (!in) continue;
        SerializedManifest disk{};
        in.read(reinterpret_cast<char*>(&disk), sizeof(disk));
        if (!in || disk.magic != kManifestMagic || disk.version != kManifestVersion ||
            disk.frontier == 0) {
            continue;
        }
        if (disk.domain_tag != domain_tag_) continue;
        manifests_.push_back(DiskCheckpointManifest{
            .hash_lo            = disk.hash_lo,
            .hash_hi            = disk.hash_hi,
            .domain_tag         = disk.domain_tag,
            .frontier           = disk.frontier,
            .backend_frontier   = disk.backend_frontier,
            .main_page_count    = disk.main_page_count,
            .backend_page_count = disk.backend_page_count,
            .metadata           = disk.metadata,
        });
    }
    std::sort(manifests_.begin(), manifests_.end(),
              [](const auto& a, const auto& b) { return a.frontier > b.frontier; });
}

void DiskCheckpointCatalog::save_manifest(const DiskCheckpointManifest& m) const {
    if (manifest_dir_.empty()) return;
    const auto final_path = manifest_dir_ / manifest_filename(m);
    const auto tmp_path   = std::filesystem::path(final_path.string() + ".tmp");
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) return;
        SerializedManifest disk{
            .magic              = kManifestMagic,
            .version            = kManifestVersion,
            .domain_tag         = m.domain_tag,
            .hash_lo            = m.hash_lo,
            .hash_hi            = m.hash_hi,
            .frontier           = m.frontier,
            .backend_frontier   = m.backend_frontier,
            .main_page_count    = m.main_page_count,
            .backend_page_count = m.backend_page_count,
            .metadata           = m.metadata,
        };
        out.write(reinterpret_cast<const char*>(&disk), sizeof(disk));
        out.flush();
        if (!out) return;
    }
    std::error_code ec;
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
    }
}

void DiskCheckpointCatalog::register_manifest(const DiskCheckpointManifest& manifest) {
    if (manifest_dir_.empty() || manifest.frontier == 0) return;
    for (const auto& existing : manifests_) {
        if (existing.hash_lo == manifest.hash_lo && existing.hash_hi == manifest.hash_hi &&
            existing.frontier == manifest.frontier && existing.domain_tag == manifest.domain_tag) {
            return;
        }
    }
    manifests_.push_back(manifest);
    std::sort(manifests_.begin(), manifests_.end(),
              [](const auto& a, const auto& b) { return a.frontier > b.frontier; });
    save_manifest(manifest);
}

DiskSpillEntry DiskCheckpointCatalog::make_spill(std::uint64_t lo, std::uint64_t hi,
                                                 std::uint32_t frontier, std::uint32_t page_idx,
                                                 std::uint8_t kind, context::ContextRange source) {
    return DiskSpillEntry{
        .hash_lo       = lo,
        .hash_hi       = hi,
        .prefix_tokens = frontier,
        .page_index    = page_idx,
        .family_salt   = salt_for_kind(kind),
        .kind          = kind,
        .source        = source,
    };
}

DiskRestoreEntry DiskCheckpointCatalog::make_restore(std::uint64_t lo, std::uint64_t hi,
                                                     std::uint32_t frontier,
                                                     std::uint32_t page_idx, std::uint8_t kind,
                                                     context::ContextRange destination) {
    return DiskRestoreEntry{
        .hash_lo       = lo,
        .hash_hi       = hi,
        .prefix_tokens = frontier,
        .page_index    = page_idx,
        .family_salt   = salt_for_kind(kind),
        .kind          = kind,
        .destination   = destination,
    };
}

} // namespace ninfer::models::qwen3_5::detail
