#include "core/io/file.h"
#include "ninfer/ops/moe.h"
#include "ops/common/host/operands.h"
#include "ops/moe/routed_swiglu/cpu/dispatch.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ninfer::ops {
namespace {
namespace impl            = detail::moe_routed_cpu;
namespace kernel          = detail::moe_cpu;
namespace operand         = common::operand;
constexpr int max_experts = 512;
constexpr auto op         = "routed_swiglu CPU";

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

class Operands {
public:
    Operands(const Tensor& x, Tensor& out, ConstMemorySpan scratch, int hidden) {
        operand::tensor(x, DType::BF16, {hidden, x.ne[1]}, 2, op, "x", Device::cpu());
        operand::tensor(out, DType::FP32, {hidden, x.ne[1]}, 4, op, "destination", Device::cpu());
        operand::device(scratch.device, Device::cpu(), op, "workspace");
        output_ = operand::range(out, op);
        if (scratch.bytes) {
            scratch_ = operand::range(scratch.data, scratch.bytes, op);
            operand::disjoint(output_, scratch_, op);
        }
        read(x.data, x.bytes());
    }

    void tensor(const Tensor& value, DType dtype, std::initializer_list<int> shape,
                const char* name) const {
        operand::tensor(value, dtype, shape, dtype_size(dtype), op, name, Device::cpu());
        read(value.data, value.bytes());
    }

    void bank(const WeightBankView& bank, std::span<const CpuExpertPlanes> overrides, QType type,
              QuantLayout format_layout, int rows, int columns, int count,
              const std::array<bool, max_experts>& selected) const {
        require(bank.parent && (bank.parent->data || !bank.parent->mapped_segments.empty()),
                "routed_swiglu CPU: missing weight bank");
        require(overrides.empty() || overrides.size() == static_cast<std::size_t>(count),
                "routed_swiglu CPU: invalid override span");
        operand::device(bank.parent->device, Device::cpu(), op, "weight bank");
        const auto& layout       = bank.layout;
        const auto& geometry     = bank.parent->geometry;
        const auto elements      = std::size_t(rows) * columns;
        const bool nvfp4         = type == QType::NVFP4 || type == QType::NVFP4_MUL;
        const bool mxfp8         = type == QType::MXFP8;
        const auto native_layout = layout.layout == QuantLayout::BatchedBlockScaleK16M128x4
                                       ? QuantLayout::BlockScaleK16M128x4
                                       : layout.layout;
        const auto code_bytes    = mxfp8 ? elements : elements / 2;
        const auto high_bytes    = type == QType::Q5_G64_FP16   ? elements / 8
                                   : type == QType::Q6_G64_FP16 ? elements / 4
                                                                : 0;
        require(layout.format == type && native_layout == format_layout &&
                    layout.region.count == unsigned(count) &&
                    layout.region.rows == unsigned(rows) && layout.columns == unsigned(columns),
                "routed_swiglu CPU: weight bank differs from the profile");
        require(geometry.group_size == (nvfp4 ? 16 : mxfp8 ? 32 : 64) &&
                    geometry.padded_columns == unsigned(columns) &&
                    geometry.scale_block_rows == 1 && layout.has_matrix_scales == nvfp4,
                "routed_swiglu CPU: invalid weight geometry");
        require(layout.codes.expert_bytes == code_bytes &&
                    layout.high.expert_bytes == high_bytes &&
                    layout.scales.expert_bytes == elements / (nvfp4 ? 16 : 32) &&
                    layout == describe_weight_bank(geometry, layout.region),
                "routed_swiglu CPU: invalid native weight planes");
        require(bank.parent->matrix_scales.size() == geometry.matrix_scale_count,
                "routed_swiglu CPU: invalid divisor storage");
        for (int expert = 0; expert < count; ++expert) {
            if (!selected[expert]) { continue; }
            const CpuExpertPlanes* ov =
                !overrides.empty() && overrides[expert].codes != nullptr ? &overrides[expert] : nullptr;
            if (ov) {
                const auto check_ptr = [&](const std::byte* ptr, std::size_t bytes) {
                    if (!bytes) return;
                    require(ptr != nullptr && operand::aligned(ptr, 16),
                            "routed_swiglu CPU: cached weight plane must be 16-byte aligned");
                    read(ptr, bytes);
                };
                check_ptr(ov->codes, layout.codes.expert_bytes);
                check_ptr(ov->high, layout.high.expert_bytes);
                check_ptr(ov->scales, layout.scales.expert_bytes);
            } else {
                for (const auto& plane : {layout.codes, layout.high, layout.scales}) {
                    if (!plane.expert_bytes) { continue; }
                    const auto memory = bank.plane(plane, expert);
                    require(operand::aligned(memory.data, 16),
                            "routed_swiglu CPU: weight plane must be 16-byte aligned");
                    read(memory.data, memory.bytes);
                }
            }
            if (nvfp4) {
                if (ov && ov->divisor > 0.0F) {
                    require(std::isfinite(ov->divisor), "routed_swiglu CPU: invalid cached divisor");
                } else {
                    const auto* divisor = bank.parent->matrix_scales.data() +
                                          layout.matrix_scale_begin +
                                          expert * layout.matrix_scale_stride;
                    require(std::isfinite(*divisor) && *divisor > 0,
                            "routed_swiglu CPU: invalid expert divisor");
                    read(divisor, sizeof(float));
                }
            }
        }
    }

private:
    void read(const void* pointer, std::size_t bytes) const {
        if (!bytes) { return; }
        const auto range = operand::range(pointer, bytes, op);
        operand::disjoint(output_, range, op);
        if (scratch_.begin != scratch_.end) { operand::disjoint(scratch_, range, op); }
    }

    operand::Range output_{}, scratch_{};
};

} // namespace

namespace {
void read_parent_segments(const WeightParent& parent, std::uint64_t offset, std::span<std::byte> dst,
                          std::unordered_map<const std::filesystem::path*, std::unique_ptr<io::ReadOnlyFile>>&
                              files) {
    std::uint64_t pos   = 0;
    std::size_t written = 0;
    const std::uint64_t want_begin = offset;
    const std::uint64_t want_end   = offset + dst.size();
    for (const auto& seg : parent.mapped_segments) {
        const std::uint64_t seg_end = pos + seg.bytes;
        if (seg_end > want_begin && pos < want_end) {
            const std::uint64_t from = std::max(pos, want_begin);
            const std::uint64_t to   = std::min(seg_end, want_end);
            const std::size_t len    = static_cast<std::size_t>(to - from);
            auto& f                  = files[seg.path];
            if (!f) { f = std::make_unique<io::ReadOnlyFile>(*seg.path, io::ReadMode::Buffered); }
            f->read_exact(seg.file_offset + (from - pos), dst.subspan(written, len));
            written += len;
        }
        pos = seg_end;
    }
    if (written != dst.size()) {
        throw std::runtime_error("routed_swiglu CPU: short read across mapped segments");
    }
}

bool needs_segment_fallback(const WeightBankView& bank, std::span<const CpuExpertPlanes> overrides,
                            int count, const std::array<bool, max_experts>& selected) {
    if (!bank.parent || bank.parent->data != nullptr || bank.parent->mapped_segments.empty()) {
        return false;
    }
    for (int e = 0; e < count; ++e) {
        if (!selected[e]) continue;
        if (overrides.empty() || overrides[e].codes == nullptr) return true;
    }
    return false;
}

void populate_segment_overrides(const WeightBankView& bank, std::span<const CpuExpertPlanes> existing,
                                int count, const std::array<bool, max_experts>& selected,
                                std::vector<CpuExpertPlanes>& out_ov,
                                std::vector<std::byte>& storage,
                                std::unordered_map<const std::filesystem::path*,
                                                   std::unique_ptr<io::ReadOnlyFile>>& files) {
    out_ov.resize(count);
    if (!existing.empty()) {
        std::copy(existing.begin(), existing.end(), out_ov.begin());
    }
    const auto& l = bank.layout;
    const auto align16 = [](std::size_t v) { return (v + 15) & ~std::size_t(15); };
    std::size_t missing = 0;
    for (int e = 0; e < count; ++e) {
        if (selected[e] && out_ov[e].codes == nullptr) ++missing;
    }
    const std::size_t per_expert = align16(l.codes.expert_bytes) + align16(l.high.expert_bytes) +
                                   align16(l.scales.expert_bytes) + 16;
    storage.resize(missing * per_expert + 16);
    const auto raw_addr = reinterpret_cast<std::uintptr_t>(storage.data());
    std::byte* cur      = storage.data() + ((16 - (raw_addr & 15)) & 15);
    for (int e = 0; e < count; ++e) {
        if (!selected[e] || out_ov[e].codes != nullptr) continue;
        CpuExpertPlanes planes{};
        const auto load_plane = [&](const WeightBankPlane& p) -> const std::byte* {
            if (!p.expert_bytes) return nullptr;
            std::byte* dst = cur;
            cur += align16(static_cast<std::size_t>(p.expert_bytes));
            const std::uint64_t off = p.offset + static_cast<std::uint64_t>(e) * p.expert_stride;
            read_parent_segments(*bank.parent, off, {dst, static_cast<std::size_t>(p.expert_bytes)},
                                 files);
            return dst;
        };
        planes.codes  = load_plane(l.codes);
        planes.high   = load_plane(l.high);
        planes.scales = load_plane(l.scales);
        if (l.has_matrix_scales) { planes.divisor = bank.matrix_scale(static_cast<std::uint32_t>(e)); }
        out_ov[e] = planes;
    }
}
} // namespace

std::size_t routed_swiglu_workspace_capacity_bytes(const RoutedSwiGLUProfile& profile,
                                                   ExpertSubsetKind subset, std::int32_t first,
                                                   std::int32_t last) {
    const auto& shape = impl::shape_dispatch(profile);
    impl::validate_capacity(subset, first, last);
    return subset == ExpertSubsetKind::None ? 0 : shape.capacity(last);
}

void routed_swiglu(const Tensor& x, const RoutedSwiGLUProfile& profile,
                   const CpuSwiGLUExperts& experts, const ExpertRoutes& routes, ExpertSubset subset,
                   Tensor& destination, MemoryArena& workspace, CpuExecutionView execution) {
    const auto& shape = impl::shape_dispatch(profile);
    const int tokens  = x.ne[1];
    impl::validate_capacity(subset.kind, tokens, tokens);
    const auto capacity = subset.kind == ExpertSubsetKind::None ? 0 : shape.capacity(tokens);
    auto scope          = workspace.scope();
    MemoryArena scratch(capacity ? workspace.alloc_bytes(capacity)
                                 : MemorySpan{nullptr, 0, workspace.device()});
    const Operands operands(x, destination, scratch.storage(), profile.ffn.hidden);
    if (subset.kind == ExpertSubsetKind::None) {
        std::memset(destination.data, 0, destination.bytes());
        return;
    }

    operands.tensor(routes.ids, DType::I32, {profile.top_k, tokens}, "route IDs");
    operands.tensor(routes.coefficients, DType::FP32, {profile.top_k, tokens}, "coefficients");
    const std::int32_t* mask = nullptr;
    if (subset.kind == ExpertSubsetKind::MaskOnes || subset.kind == ExpertSubsetKind::MaskZeros) {
        operands.tensor(subset.mask, DType::I32, {profile.experts}, "mask");
        mask = static_cast<const std::int32_t*>(subset.mask.data);
        for (int e = 0; e < profile.experts; ++e) {
            require(mask[e] == 0 || mask[e] == 1, "routed_swiglu CPU: mask must be binary");
        }
    }
    const auto* ids          = static_cast<const std::int32_t*>(routes.ids.data);
    const auto* coefficients = static_cast<const float*>(routes.coefficients.data);
    std::array<bool, max_experts> selected{};
    bool has_work = false;
    for (int t = 0; t < tokens; ++t) {
        const auto offset = std::size_t(t) * profile.top_k;
        for (int j = 0; j < profile.top_k; ++j) {
            const int expert = ids[offset + j];
            require(expert >= -1 && expert < profile.experts,
                    "routed_swiglu CPU: invalid route ID");
            if (expert == -1) continue;
            require(std::isfinite(coefficients[offset + j]),
                    "routed_swiglu CPU: invalid route coefficient");
            for (int previous = 0; previous < j; ++previous) {
                require(expert != ids[offset + previous], "routed_swiglu CPU: duplicate route ID");
            }
            if (kernel::participates(subset.kind, mask, expert)) {
                selected[expert] = true;
                has_work         = true;
            }
        }
    }
    if (!has_work) {
        std::memset(destination.data, 0, destination.bytes());
        return;
    }
    CpuSwiGLUExperts resolved = experts;
    std::vector<CpuExpertPlanes> fallback_gu_ov, fallback_dn_ov;
    std::vector<std::byte> fallback_gu_storage, fallback_dn_storage;
    if (needs_segment_fallback(experts.gate_up, experts.gate_up_overrides, profile.experts, selected) ||
        needs_segment_fallback(experts.down, experts.down_overrides, profile.experts, selected)) {
        std::unordered_map<const std::filesystem::path*, std::unique_ptr<io::ReadOnlyFile>> files;
        if (needs_segment_fallback(experts.gate_up, experts.gate_up_overrides, profile.experts,
                                   selected)) {
            populate_segment_overrides(experts.gate_up, experts.gate_up_overrides, profile.experts,
                                       selected, fallback_gu_ov, fallback_gu_storage, files);
            resolved.gate_up_overrides = fallback_gu_ov;
        }
        if (needs_segment_fallback(experts.down, experts.down_overrides, profile.experts,
                                   selected)) {
            populate_segment_overrides(experts.down, experts.down_overrides, profile.experts,
                                       selected, fallback_dn_ov, fallback_dn_storage, files);
            resolved.down_overrides = fallback_dn_ov;
        }
    }
    operands.bank(resolved.gate_up, resolved.gate_up_overrides, profile.ffn.gate_up_type,
                  profile.ffn.gate_up_layout, 2 * profile.ffn.intermediate, profile.ffn.hidden,
                  profile.experts, selected);
    operands.bank(resolved.down, resolved.down_overrides, profile.ffn.down_type,
                  profile.ffn.down_layout, profile.ffn.hidden, profile.ffn.intermediate,
                  profile.experts, selected);
    const kernel::Invocation args{.input        = static_cast<const std::uint16_t*>(x.data),
                                  .ids          = ids,
                                  .coefficients = coefficients,
                                  .experts      = resolved,
                                  .subset       = subset.kind,
                                  .mask         = mask,
                                  .output       = static_cast<float*>(destination.data),
                                  .tokens       = tokens,
                                  .softcap      = profile.ffn.softcap,
                                  .clamp_limit  = profile.ffn.clamp_limit};
    shape.launch(args, scratch, execution);
}

} // namespace ninfer::ops
