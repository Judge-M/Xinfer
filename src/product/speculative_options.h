#pragma once

#include "ninfer/types.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none" || value == "off") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    if (value == "dspark") { return SpeculativeBackend::DSpark; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

inline void apply_speculative_backend(SpeculativeOptions& options, std::string_view value) {
    options.backend_auto = value == "auto";
    options.backend =
        options.backend_auto ? SpeculativeBackend::None : parse_speculative_backend(value);
    if (options.backend_auto && options.draft_tokens == 0) { options.draft_tokens_auto = true; }
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    case SpeculativeBackend::DSpark:
        return "dspark";
    }
    return "unknown";
}

[[nodiscard]] inline SpeculativeLengthPolicy
parse_speculative_length_policy(std::string_view value) {
    if (value == "adaptive") return SpeculativeLengthPolicy::Adaptive;
    if (value == "fixed") return SpeculativeLengthPolicy::Fixed;
    throw std::invalid_argument("invalid speculative length policy: " + std::string(value));
}

[[nodiscard]] inline const char*
speculative_length_policy_name(SpeculativeLengthPolicy policy) noexcept {
    switch (policy) {
    case SpeculativeLengthPolicy::Adaptive:
        return "adaptive";
    case SpeculativeLengthPolicy::Fixed:
        return "fixed";
    }
    return "unknown";
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    if (options.ngram_draft_tokens != 0 &&
        (options.ngram_draft_tokens > 63 || options.ngram_min_match < 4 ||
         options.ngram_min_match > 64)) {
        throw std::invalid_argument("--ngram-draft-tokens must be in [1,63] with "
                                    "--ngram-min-match in [4,64]");
    }
    if (options.backend_auto) {
        if (options.draft_tokens != 0 && !options.draft_tokens_auto &&
            options.draft_tokens > 15) {
            throw std::invalid_argument("--draft-tokens must be in [1,15] or auto");
        }
        return;
    }
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("nonzero drafts or an optimized proposal head require an "
                                        "enabled speculative backend");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (!options.draft_tokens_auto && (options.draft_tokens == 0 || options.draft_tokens > 5)) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,5] or auto");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (!options.draft_tokens_auto &&
            (options.draft_tokens == 0 || options.draft_tokens > 15)) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15] or auto");
        }
        return;
    case SpeculativeBackend::DFlash2:
        if (!options.draft_tokens_auto &&
            (options.draft_tokens == 0 || options.draft_tokens > 15)) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,15] or auto");
        }
        return;
    case SpeculativeBackend::DSpark:
        if (!options.draft_tokens_auto && (options.draft_tokens == 0 || options.draft_tokens > 7)) {
            throw std::invalid_argument("--spec dspark requires --draft-tokens in [1,7] or auto");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

} // namespace ninfer::product
