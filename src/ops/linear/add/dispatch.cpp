#include "ops/linear/add/dispatch.h"
#include "core/platform.h"

#include <stdexcept>

namespace ninfer::ops::detail {
LinearAddLaunch try_select_a16_linear_add(QType type, std::int32_t rows, std::int32_t k,
                                        std::int32_t tokens) {
    if (tokens <= 0) return nullptr;
    switch (type) {
    case QType::BF16:
        if (rows == 5120 && k == 6144) return select_bf16_linear_add_n5120_k6144(tokens);
#if NINFER_TARGET_RTX5090
        if (rows == 2304 && k == 3072) return select_bf16_linear_add_n2304_k3072(tokens);
        if (rows == 2304 && k == 9216) return select_bf16_linear_add_n2304_k9216(tokens);
#endif
        return nullptr;
    case QType::Q4_G64_FP16:
        if (rows == 5120 && k == 6144) return select_q4_linear_add_n5120_k6144(tokens);
        if (rows == 5120 && k == 17408) return select_q4_linear_add_n5120_k17408(tokens);
        return nullptr;
    case QType::Q5_G64_FP16:
        if (rows == 5120 && k == 6144) return select_q5_linear_add_n5120_k6144(tokens);
        if (rows == 5120 && k == 17408) return select_q5_linear_add_n5120_k17408(tokens);
        return nullptr;
    case QType::Q8_G32_FP16:
        if (rows == 2048 && k == 4096) return select_q8_linear_add_n2048_k4096(tokens);
        if (rows == 2048 && k == 6144) return select_q8_linear_add_n2048_k6144(tokens);
        if (rows == 5120 && k == 6144) return select_q8_linear_add_n5120_k6144(tokens);
        if (rows == 5120 && k == 17408) return select_q8_linear_add_n5120_k17408(tokens);
        return nullptr;
    default:
        return nullptr;
    }
}

LinearAddLaunch select_bf16_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens > 0) {
        if (rows == 5120 && k == 6144) return select_bf16_linear_add_n5120_k6144(tokens);
#if NINFER_TARGET_RTX5090
        if (rows == 2304 && k == 3072) return select_bf16_linear_add_n2304_k3072(tokens);
        if (rows == 2304 && k == 9216) return select_bf16_linear_add_n2304_k9216(tokens);
#endif
    }
    throw std::invalid_argument("bf16 linear_add: unsupported shape or token extent");
}

LinearAddLaunch select_q4_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens > 0) {
        if (rows == 5120 && k == 6144) return select_q4_linear_add_n5120_k6144(tokens);
        if (rows == 5120 && k == 17408) return select_q4_linear_add_n5120_k17408(tokens);
    }
    throw std::invalid_argument("q4 linear_add: unsupported shape or token extent");
}

LinearAddLaunch select_q5_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens > 0) {
        if (rows == 5120 && k == 6144) return select_q5_linear_add_n5120_k6144(tokens);
        if (rows == 5120 && k == 17408) return select_q5_linear_add_n5120_k17408(tokens);
    }
    throw std::invalid_argument("q5 linear_add: unsupported shape or token extent");
}

LinearAddLaunch select_q8_linear_add(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens > 0) {
        if (rows == 2048 && k == 4096) return select_q8_linear_add_n2048_k4096(tokens);
        if (rows == 2048 && k == 6144) return select_q8_linear_add_n2048_k6144(tokens);
        if (rows == 5120 && k == 6144) return select_q8_linear_add_n5120_k6144(tokens);
        if (rows == 5120 && k == 17408) return select_q8_linear_add_n5120_k17408(tokens);
    }
    throw std::invalid_argument("q8 linear_add: unsupported shape or token extent");
}

} // namespace ninfer::ops::detail
