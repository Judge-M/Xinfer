#include "ops/common/cpu/avx_vnni.h"
#include "ops/moe/kernels/cpu/nvfp4/compute.h"

#include <algorithm>
#include <array>

namespace ninfer::ops::detail::moe_cpu::nvfp4 {
namespace {

struct Simd : common::cpu::avx2::F32 {
    static constexpr int rows = 4, max_columns = 8;
    static constexpr bool bf16_gate = false;

    static Float decode(const std::uint8_t* codes, std::uint8_t scale) noexcept {
        return common::cpu::avx2::decode_nvfp4(codes, scale);
    }
};

// 8-row Q8 x NVFP4 vpdpbusd dot kernel using AVX-VNNI _mm256_dpbusd_avx_epi32.
template <int K, int Rows, int Columns, class Input>
void dot_q8_vnni(const Matrix& matrix, const int (&rows)[Rows], const Input* const (&x)[Columns],
                 float (&out)[Rows][Columns]) noexcept {
    static_assert(K <= 4096);
    using common::cpu::avx_vnni::Q8Block32;
    alignas(32) thread_local std::array<Q8Block32, 4096 / 32> q_buf[8];
    const common::cpu::avx_vnni::Q8Block32* act[Columns];
    for (int c = 0; c < Columns; ++c) {
        common::cpu::avx_vnni::quantize_q8_block32(x[c], K, q_buf[c].data());
        act[c] = q_buf[c].data();
    }
    const std::uint8_t* codes[Rows];
    const std::uint8_t* scales[Rows];
    float divisors[Rows];
    for (int r = 0; r < Rows; ++r) {
        codes[r]    = matrix.codes + rows[r] * (K / 2);
        scales[r]   = matrix.scales + common::nvfp4_scale_byte_offset(rows[r], 0, K);
        divisors[r] = matrix.divisor;
    }
    common::cpu::avx_vnni::dot_nvfp4_q8_rows<Rows, Columns>(codes, scales, divisors, act, K, out);
}

template <Shape S, int Columns>
void gate_up_q8(Work& work, const Task& task, int channel, int begin) noexcept {
    // Interleave up to 4 gate/up pairs = 8 physical rows per pass matching Basalt 8-row layout.
    constexpr int rows = Columns > 4 ? 4 : 8;
    const auto& matrix = work.scratch.groups[task.group_index].gate_up;
    const std::uint16_t* input[Columns];
    for (int c = 0; c < Columns; ++c) {
        const int token = work.scratch.members[task.first_member + c].token;
        input[c]        = work.args.input + std::size_t(begin + token) * S.hidden;
    }
    for (int i = channel; i < channel + channel_block; i += rows / 2) {
        int indices[rows];
        for (int r = 0; r < rows / 2; ++r) {
            indices[2 * r]     = i + r;
            indices[2 * r + 1] = S.intermediate + i + r;
        }
        float values[rows][Columns];
        dot_q8_vnni<S.hidden, rows, Columns>(matrix, indices, input, values);
        for (int r = 0; r < rows / 2; ++r) {
            for (int c = 0; c < Columns; ++c) {
                const float gate = values[2 * r][c];
                const float up   = values[2 * r + 1][c];
                if constexpr (S.clamped) {
                    const float limit = *work.args.clamp_limit;
                    work.scratch.activation[(task.first_member + c) * S.intermediate + i + r] =
                        common::silu_stable(std::min(gate, limit)) *
                        std::clamp(up, -limit, limit);
                } else {
                    work.scratch.activation[(task.first_member + c) * S.intermediate + i + r] =
                        common::silu_stable(gate) * up;
                }
            }
        }
    }
}

template <Shape S, int Columns>
void down_q8(Work& work, const Task& task, int channel,
             float (&out)[max_token_block][channel_block]) noexcept {
    constexpr int rows = Columns > 4 ? 4 : 8;
    const auto& matrix = work.scratch.groups[task.group_index].down;
    const float* input[Columns];
    for (int c = 0; c < Columns; ++c) {
        input[c] = work.scratch.activation + (task.first_member + c) * S.intermediate;
    }
    for (int i = channel; i < channel + channel_block; i += rows) {
        int indices[rows];
        for (int r = 0; r < rows; ++r) { indices[r] = channel + i + r; }
        float values[rows][Columns];
        dot_q8_vnni<S.intermediate, rows, Columns>(matrix, indices, input, values);
        for (int c = 0; c < Columns; ++c) {
            const auto& member = work.scratch.members[task.first_member + c];
            for (int r = 0; r < rows; ++r) {
                out[member.token][i + r] += member.coefficient * values[r][c];
            }
        }
    }
}

template <Shape S>
void compute_q8(void* argument, const CpuWorkerContext& worker) noexcept {
    auto& work = *static_cast<Work*>(argument);
    for (int begin = 0; begin < work.args.tokens;) {
        const int columns = std::min(work.plan.token_block, work.args.tokens - begin);
        if (begin != 0) {
            if (worker.rank() == 0) { prepare_chunk(work, begin, columns); }
            worker.barrier();
        }
        constexpr int blocks = S.intermediate / channel_block;
        const auto tasks     = worker.range(work.task_count * blocks);
        for (auto i = tasks.begin; i < tasks.end; ++i) {
            const auto& task  = work.scratch.tasks[i / blocks];
            const int channel = (i % blocks) * channel_block;
            with_columns<8>(task.columns, [&]<int Columns>() {
                gate_up_q8<S, Columns>(work, task, channel, begin);
            });
        }
        worker.barrier();
        const auto outputs = worker.range(S.hidden / channel_block);
        for (auto block = outputs.begin; block < outputs.end; ++block) {
            const int channel = block * channel_block;
            float accumulated[max_token_block][channel_block];
            for (int t = 0; t < columns; ++t) { std::fill_n(accumulated[t], channel_block, 0.0F); }
            for (int i = 0; i < work.task_count; ++i) {
                const auto& task = work.scratch.tasks[i];
                with_columns<8>(task.columns, [&]<int Columns>() {
                    down_q8<S, Columns>(work, task, channel, accumulated);
                });
            }
            for (int t = 0; t < columns; ++t) {
                std::copy_n(accumulated[t], channel_block,
                            work.args.output + std::size_t(begin + t) * S.hidden + channel);
            }
        }
        begin += columns;
        if (begin < work.args.tokens) { worker.barrier(); }
    }
}

} // namespace

void run_avx_vnni(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<Simd, kQwenShape>(argument, worker);
}

void run_q8_avx_vnni(void* argument, const CpuWorkerContext& worker) noexcept {
    compute_q8<kQwenShape>(argument, worker);
}

void run_clamped_avx_vnni(void* argument, const CpuWorkerContext& worker) noexcept {
    compute<Simd, kGlmClampedShape>(argument, worker);
}

} // namespace ninfer::ops::detail::moe_cpu::nvfp4
