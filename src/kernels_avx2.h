#pragma once

#include <cstddef>

// AVX2 + FMA versions of the kernels in kernels.h. Results differ from the scalar
// ones only by rounding.

float dot_avx2(const float* a, const float* b, std::size_t n);

// matmul_batch_avx2 is fastest when `rows` is a multiple of this.
inline constexpr std::size_t kBlockRows = 3;

// For each of n vectors x[n, cols], computes w[rows, cols] * x. Vector t's results go
// to out[t * out_stride], out[t * out_stride + 1], ...
void matmul_batch_avx2(float* out, std::size_t out_stride, const float* w, const float* x,
                       std::size_t n, std::size_t rows, std::size_t cols);
