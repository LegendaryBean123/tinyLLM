#pragma once

#include <cstddef>
#include <cstdint>

#include "quant.h"

// AVX2 kernels for quantized weights. Each has a second version using AVX-VNNI,
// which does the int8 multiply-and-add in one instruction. The integer sums are
// exactly those of the scalar kernels; only the final float additions can round
// differently.

// For vectors 0 to n - 1 of x, computes w[rows, cols] * x. Vector t's results go to
// out[t * out_stride], out[t * out_stride + 1], ...
// The result for a row and a vector is the same whatever n and rows are. Fastest when
// `rows` is a multiple of kQuantRows.
inline constexpr std::size_t kQuantRows = 4;
void matmul_quantized_avx2(float* out, std::size_t out_stride, WeightType type,
                           const std::byte* w, const QuantizedInput& x, std::size_t n,
                           std::size_t rows, std::size_t cols, bool vnni);

// For tests.
std::int32_t block_dot_avx2(const BlockQ8& w, const std::int8_t* x, bool vnni);
std::int32_t block_dot_avx2(const BlockQ4& w, const std::int8_t* x, std::int32_t sum8, bool vnni);
