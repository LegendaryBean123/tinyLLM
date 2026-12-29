#include "kernels_avx2.h"

#include <immintrin.h>

#include <algorithm>

namespace {

float horizontal_sum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

constexpr std::size_t kBlockVectors = 4;
// Keeps one block's rows and vectors, 7 x 4 KB, inside the L1 cache.
constexpr std::size_t kBlockCols = 1024;

// Adds the 12 dot products of 3 rows with 4 vectors to out. Each weight is loaded
// once and used four times. The 12 sums and 3 loaded rows use 15 of the CPU's 16
// vector registers.
void add_block(float* out, std::size_t out_stride, const float* w, std::size_t w_stride,
               const float* x, std::size_t x_stride, std::size_t cols) {
    const float *w0 = w, *w1 = w + w_stride, *w2 = w + 2 * w_stride;
    const float *x0 = x, *x1 = x + x_stride, *x2 = x + 2 * x_stride, *x3 = x + 3 * x_stride;
    __m256 s00 = _mm256_setzero_ps(), s01 = s00, s02 = s00, s03 = s00;
    __m256 s10 = s00, s11 = s00, s12 = s00, s13 = s00;
    __m256 s20 = s00, s21 = s00, s22 = s00, s23 = s00;
    std::size_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        const __m256 r0 = _mm256_loadu_ps(w0 + i);
        const __m256 r1 = _mm256_loadu_ps(w1 + i);
        const __m256 r2 = _mm256_loadu_ps(w2 + i);
        s00 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(x0 + i), s00);
        s10 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(x0 + i), s10);
        s20 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(x0 + i), s20);
        s01 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(x1 + i), s01);
        s11 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(x1 + i), s11);
        s21 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(x1 + i), s21);
        s02 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(x2 + i), s02);
        s12 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(x2 + i), s12);
        s22 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(x2 + i), s22);
        s03 = _mm256_fmadd_ps(r0, _mm256_loadu_ps(x3 + i), s03);
        s13 = _mm256_fmadd_ps(r1, _mm256_loadu_ps(x3 + i), s13);
        s23 = _mm256_fmadd_ps(r2, _mm256_loadu_ps(x3 + i), s23);
    }
    float sums[kBlockVectors][kBlockRows] = {
        {horizontal_sum(s00), horizontal_sum(s10), horizontal_sum(s20)},
        {horizontal_sum(s01), horizontal_sum(s11), horizontal_sum(s21)},
        {horizontal_sum(s02), horizontal_sum(s12), horizontal_sum(s22)},
        {horizontal_sum(s03), horizontal_sum(s13), horizontal_sum(s23)},
    };
    for (std::size_t t = 0; t < kBlockVectors; ++t) {
        for (std::size_t r = 0; r < kBlockRows; ++r) {
            for (std::size_t j = i; j < cols; ++j) {
                sums[t][r] += w[r * w_stride + j] * x[t * x_stride + j];
            }
            out[t * out_stride + r] += sums[t][r];
        }
    }
}

}  // namespace

float dot_avx2(const float* a, const float* b, std::size_t n) {
    // A fused multiply-add takes several cycles, but the CPU can start more than
    // one per cycle. Eight independent sums keep it busy while each one finishes.
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    __m256 s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    const auto add = [&](__m256& sum, std::size_t i) {
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
    };
    std::size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        add(s0, i);
        add(s1, i + 8);
        add(s2, i + 16);
        add(s3, i + 24);
        add(s4, i + 32);
        add(s5, i + 40);
        add(s6, i + 48);
        add(s7, i + 56);
    }
    for (; i + 8 <= n; i += 8) add(s0, i);

    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    s4 = _mm256_add_ps(_mm256_add_ps(s4, s5), _mm256_add_ps(s6, s7));
    float sum = horizontal_sum(_mm256_add_ps(s0, s4));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

void matmul_batch_avx2(float* out, std::size_t out_stride, const float* w, const float* x,
                       std::size_t n, std::size_t rows, std::size_t cols) {
    // Whole blocks first, then the leftover vectors and rows one at a time.
    const std::size_t block_rows = n < kBlockVectors ? 0 : rows - rows % kBlockRows;
    const std::size_t block_n = n - n % kBlockVectors;
    for (std::size_t r = 0; r < block_rows; r += kBlockRows) {
        for (std::size_t t = 0; t < block_n; ++t) {
            std::fill_n(out + t * out_stride + r, kBlockRows, 0.0f);
        }
        for (std::size_t c = 0; c < cols; c += kBlockCols) {
            for (std::size_t t = 0; t < block_n; t += kBlockVectors) {
                add_block(out + t * out_stride + r, out_stride, w + r * cols + c, cols,
                          x + t * cols + c, cols, std::min(kBlockCols, cols - c));
            }
        }
    }
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t t = r < block_rows ? block_n : 0; t < n; ++t) {
            out[t * out_stride + r] = dot_avx2(w + r * cols, x + t * cols, cols);
        }
    }
}
