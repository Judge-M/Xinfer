#include "models/common/moe/hot_expert_profile.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::moe;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

} // namespace

int main() {
    try {
        const auto unique = static_cast<std::uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto dir = std::filesystem::temp_directory_path() /
                         ("ninfer_hot_profile_test_" + std::to_string(unique));
        std::filesystem::create_directories(dir);
        const auto profile_path = dir / "test_model.xprof";

        std::array<std::byte, 16> artifact{};
        for (std::size_t i = 0; i < artifact.size(); ++i) {
            artifact[i] = static_cast<std::byte>(i + 1);
        }

        const ExpertBankId bank0{0};
        const ExpertBankId bank1{2};

        {
            HotExpertProfile writer(profile_path, artifact);
            writer.register_layer(bank0, 8);
            writer.register_layer(bank1, 6);

            // Empty hits should preserve initial order.
            std::vector<std::uint32_t> p(8);
            std::iota(p.begin(), p.end(), 0U);
            require(!writer.apply_priority(bank0, p), "zero hits should not apply priority");

            // Record hits: expert 5 highest (4x), expert 2 second (2x), expert 7 third (1x).
            const std::int32_t b0_hits[] = {5, 5, 5, 5, 2, 2, 7, -1, 99};
            const std::int32_t b1_hits[] = {4, 4, 1};
            writer.record_hits(bank0, b0_hits);
            writer.record_hits(bank1, b1_hits);

            // Step 63 should not auto-flush; step 64 should auto-flush.
            for (int s = 0; s < 63; ++s) writer.on_step_complete(64);
            require(!std::filesystem::exists(profile_path), "unexpected flush before step 64");
            writer.on_step_complete(64);
            require(std::filesystem::exists(profile_path), "expected atomic flush at step 64");
        }

        {
            HotExpertProfile reader(profile_path, artifact);
            reader.register_layer(bank0, 8);
            reader.register_layer(bank1, 6);
            require(reader.load(), "failed to load persisted .xprof");

            std::vector<std::uint32_t> prio0(8);
            std::iota(prio0.begin(), prio0.end(), 0U);
            require(reader.apply_priority(bank0, prio0), "expected loaded hits for bank0");
            require(prio0[0] == 5 && prio0[1] == 2 && prio0[2] == 7,
                    "unexpected descending hit ordering for bank0");
            // Zero-hit experts retain original tie order.
            require(prio0[3] == 0 && prio0[4] == 1 && prio0[5] == 3,
                    "tie order preservation failed for zero-hit experts");

            // Artifact mismatch must safely fail load without throwing.
            auto other_artifact = artifact;
            other_artifact[0]   = static_cast<std::byte>(std::to_integer<unsigned>(other_artifact[0]) ^ 0xffU);
            HotExpertProfile mismatch(profile_path, other_artifact);
            mismatch.register_layer(bank0, 8);
            require(!mismatch.load(), "mismatched artifact_id must be rejected");
        }

        // Corrupt file resilience.
        {
            std::ofstream corrupt(profile_path, std::ios::binary | std::ios::trunc);
            corrupt << "BAD!";
        }
        {
            HotExpertProfile corrupt_reader(profile_path, artifact);
            corrupt_reader.register_layer(bank0, 8);
            require(!corrupt_reader.load(), "corrupt file must be ignored cleanly");
        }

        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_hot_expert_profile_test failed: " << e.what() << "\n";
        return 1;
    }
}
