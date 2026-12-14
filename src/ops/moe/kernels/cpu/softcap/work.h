#pragma once

#include "ops/moe/kernels/cpu/invocation.h"

namespace ninfer::ops::detail::moe_cpu::softcap {

inline constexpr int hidden = 2304, intermediate = 1152, experts = 128, top_k = 8;
inline constexpr int max_token_block = 256;

enum class Format : std::uint8_t { Nvfp4Mul, Mxfp8 };

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float multiplier;
};

struct Group {
    Matrix gate_up;
    Matrix down;
    int first_member;
    int count;
};

struct Member {
    int token;
    float coefficient;
};

struct Task {
    int group_index;
    int first_member;
    int columns;
};

struct Scratch {
    Group* groups;
    Task* tasks;
    Member* members;
    float* activation;
};

struct Plan {
    CpuWork run;
    Format format;
    int token_block;
    int max_columns;
};

struct Work {
    Invocation args;
    Plan plan;
    Scratch scratch;
    float gate_cap  = 0.0F;
    float up_cap    = 0.0F;
    int group_count = 0;
    int task_count  = 0;
};

[[nodiscard]] std::size_t capacity(int tokens, int token_block);

void prepare_chunk(Work&, int begin, int columns) noexcept;
void launch(const Invocation&, const Plan&, MemoryArena&, CpuExecutionView);
void run_nvfp4_avx2(void*, const CpuWorkerContext&) noexcept;
void run_nvfp4_avx_vnni(void*, const CpuWorkerContext&) noexcept;
void run_nvfp4_avx512(void*, const CpuWorkerContext&) noexcept;
void run_nvfp4_avx512_bf16(void*, const CpuWorkerContext&) noexcept;
void run_mxfp8_avx2(void*, const CpuWorkerContext&) noexcept;
void run_mxfp8_avx_vnni(void*, const CpuWorkerContext&) noexcept;
void run_mxfp8_avx512(void*, const CpuWorkerContext&) noexcept;
void run_mxfp8_avx512_bf16(void*, const CpuWorkerContext&) noexcept;

} // namespace ninfer::ops::detail::moe_cpu::softcap
