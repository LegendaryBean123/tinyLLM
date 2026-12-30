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

void rmsnorm_avx2(float* out, const float* x, const float* weight, std::size_t n, float eps);

// In place, like softmax() and silu() in kernels.h.
void softmax_avx2(float* x, std::size_t n);

// The gate of SwiGLU: gate[i] = silu(gate[i]) * up[i]. Each element's result doesn't
// depend on where in the range it is, so any split into ranges gives the same values.
void silu_gate_avx2(float* gate, const float* up, std::size_t n);

// One attention head for one token. Row s of the keys starts at keys + s * stride, and
// the same for the values. scores[n_keys] is working space.
//   scores = softmax(scale * keys * query), out[head_dim] = scores * values
void attend_avx2(float* out, float* scores, const float* query, const float* keys,
                 const float* values, std::size_t stride, std::size_t n_keys,
                 std::size_t head_dim, float scale);
