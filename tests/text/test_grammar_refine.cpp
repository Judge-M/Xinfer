#include "text/grammar.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::text;

void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
} // namespace

int main() {
    // Simple fixed-byte vocabulary: 0='a', 1='b', 2='c', 3='d', 4='<eos>'.
    std::vector<std::string> vocab{"a", "b", "c", "d", "<eos>"};
    GrammarCompiler compiler(vocab, {4}, 4ULL << 20);
    // Grammar forces exact prefix "ab", then either 'c' or 'd'.
    const OutputConstraint ebnf = OutputConstraint::grammar(R"(root ::= "ab" ("c" | "d"))");
    auto session                = compiler.compile(ebnf, "", "");

    std::vector<std::int32_t> refined;
    // Empty input drafts: uniquely forced tokens 'a' (0) and 'b' (1) should be auto-appended!
    const auto forced = session->refine_drafts({}, refined, 8, true);
    require(!forced.pruned, "empty draft must not be marked pruned");
    require(forced.kept == 0, "kept count must be 0");
    require(forced.forced == 2, "must auto-append the 2 uniquely forced tokens");
    require(refined.size() == 2 && refined[0] == 0 && refined[1] == 1,
            "forced tokens must spell 'ab'");

    // Draft ['a', 'd', 'c']: 'a' valid, 'd' invalid after 'a' (must be 'b'), so 'a' kept + 'b' forced!
    const std::vector<std::int32_t> bad_mid{0, 3, 2};
    const auto res_bad = session->refine_drafts(bad_mid, refined, 8, true);
    require(res_bad.pruned, "invalid draft token must be pruned");
    require(res_bad.kept == 1 && refined[0] == 0, "only valid prefix 'a' is kept");
    require(res_bad.forced == 1 && refined[1] == 1, "missing forced 'b' should be appended");

    // Verify refine_drafts left session state unmutated by accepting actual valid sequence a->b->c->eos.
    session->accept(0);
    session->accept(1);
    session->accept(2);
    session->confirm();
    std::cout << "ninfer_grammar_refine_test passed\n";
    return 0;
}
