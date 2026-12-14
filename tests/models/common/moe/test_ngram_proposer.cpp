#include "models/common/speculative/ngram_proposer.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using ninfer::TokenId;
using ninfer::models::speculative::NgramProposer;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
} // namespace

int main() {
    NgramProposer proposer(1024, 512);
    // Construct a repeated 14-token block followed by a unique continuation [90, 91, 92, 93].
    std::vector<TokenId> prompt;
    for (TokenId i = 10; i < 24; ++i) prompt.push_back(i);
    prompt.push_back(90);
    prompt.push_back(91);
    prompt.push_back(92);
    prompt.push_back(93);
    proposer.ingest(prompt);

    // Current history ends with the first 12 tokens [10..21]: should propose [22, 23, 90, 91, 92, 93].
    std::vector<TokenId> history;
    for (TokenId i = 10; i < 22; ++i) history.push_back(i);
    const auto match = proposer.propose(history, 6, 8);
    require(match.matched == 12, "expected exact 12-token prefix match");
    require(match.tokens.size() == 6 && match.tokens[0] == 22 && match.tokens[5] == 93,
            "unexpected ngram continuation tokens");

    // Boundary check: clear() invalidates older ring entries in O(1).
    proposer.clear();
    const auto after_clear = proposer.propose(history, 6, 8);
    require(after_clear.tokens.empty() && after_clear.matched == 0,
            "clear() must prevent stale ring proposals");

    std::cout << "ninfer_ngram_proposer_test passed\n";
    return 0;
}
