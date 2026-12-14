#pragma once

#include "ops/moe/kernels/cpu/invocation.h"

namespace ninfer::ops::detail::moe_cpu::nvfp4 {

struct Shape {
    int hidden;
    int intermediate;
    int experts;
    int top_k;
    bool clamped;
};

inline constexpr Shape kQwenShape{2560, 640, 512, 10, false};
inline constexpr Shape kGlmClampedShape{4096, 2048, 288, 8, true};
inline constexpr int max_token_block = 256;
inline constexpr int max_experts     = 512;

struct Matrix {
    const std::uint8_t* codes;
    const std::uint8_t* scales;
    float divisor;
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
    int token_block;
    int max_columns;
};

struct Work {
    Invocation args;
    Shape shape;
    Plan plan;
    Scratch scratch;
    int group_count = 0;
    int task_count  = 0;
};

std::size_t capacity(const Shape&, int tokens, int token_block);

void prepare_chunk(Work&, int begin, int columns) noexcept;
void launch(const Invocation&, const Shape&, const Plan&, MemoryArena&, CpuExecutionView);
void run_avx2(void*, const CpuWorkerContext&) noexcept;
void run_avx_vnni(void*, const CpuWorkerContext&) noexcept;
void run_q8_avx_vnni(void*, const CpuWorkerContext&) noexcept;
void run_avx512(void*, const CpuWorkerContext&) noexcept;
void run_avx512_bf16(void*, const CpuWorkerContext&) noexcept;
void run_clamped_avx2(void*, const CpuWorkerContext&) noexcept;
void run_clamped_avx_vnni(void*, const CpuWorkerContext&) noexcept;
void run_clamped_avx512(void*, const CpuWorkerContext&) noexcept;
void run_clamped_avx512_bf16(void*, const CpuWorkerContext&) noexcept;

} // namespace ninfer::ops::detail::moe_cpu::nvfp4
