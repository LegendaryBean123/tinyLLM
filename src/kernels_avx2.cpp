#include "kernels_avx2.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>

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

// e^x to within a few units in the last place. Inputs are clamped to a range where the
// result is a normal number.
__m256 exp8(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    // x = n * ln(2) + r, so e^x = 2^n * e^r. ln(2) is split in two to keep r exact.
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    // The Taylor series up to r^7 / 7!, with r at most 0.35.
    __m256 p = _mm256_set1_ps(1.0f / 5040);
    for (const float c : {1.0f / 720, 1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    const __m256i exponent = _mm256_slli_epi32(_mm256_cvtps_epi32(n), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), exponent));
}

// Applies fn to n floats, eight at a time. The last few go through a padded copy, so
// that they get exactly the same arithmetic.
template <typename Fn>
void for_each_8(std::size_t n, Fn fn) {
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) fn(i, std::size_t{8});
    if (i < n) fn(i, n - i);
}
__m256 load_part(const float* x, std::size_t n) {
    if (n == 8) return _mm256_loadu_ps(x);
    float copy[8] = {};
    std::copy_n(x, n, copy);
    return _mm256_loadu_ps(copy);
}
void store_part(float* out, __m256 v, std::size_t n) {
    if (n == 8) {
        _mm256_storeu_ps(out, v);
        return;
    }
    float copy[8];
    _mm256_storeu_ps(copy, v);
    std::copy_n(copy, n, out);
}

// The dot products of `query` with four rows.
__m128 dot4(const float* rows, std::size_t stride, const float* query, std::size_t n) {
    const float *r0 = rows, *r1 = rows + stride, *r2 = rows + 2 * stride, *r3 = rows + 3 * stride;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 q = _mm256_loadu_ps(query + i);
        s0 = _mm256_fmadd_ps(q, _mm256_loadu_ps(r0 + i), s0);
        s1 = _mm256_fmadd_ps(q, _mm256_loadu_ps(r1 + i), s1);
        s2 = _mm256_fmadd_ps(q, _mm256_loadu_ps(r2 + i), s2);
        s3 = _mm256_fmadd_ps(q, _mm256_loadu_ps(r3 + i), s3);
    }
    const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(s0, s1), _mm256_hadd_ps(s2, s3));
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
    for (; i < n; ++i) {
        sum = _mm_fmadd_ps(_mm_set1_ps(query[i]), _mm_setr_ps(r0[i], r1[i], r2[i], r3[i]), sum);
    }
    return sum;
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

void rmsnorm_avx2(float* out, const float* x, const float* weight, std::size_t n, float eps) {
    const float mean = dot_avx2(x, x, n) / static_cast<float>(n);
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt(mean + eps));
    for_each_8(n, [&](std::size_t i, std::size_t part) {
        const __m256 v = _mm256_mul_ps(load_part(x + i, part), scale);
        store_part(out + i, _mm256_mul_ps(v, load_part(weight + i, part)), part);
    });
}

void softmax_avx2(float* x, std::size_t n) {
    __m256 max8 = _mm256_set1_ps(x[0]);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) max8 = _mm256_max_ps(max8, _mm256_loadu_ps(x + i));
    float lanes[8];
    _mm256_storeu_ps(lanes, max8);
    float max = *std::max_element(lanes, lanes + 8);
    for (; i < n; ++i) max = std::max(max, x[i]);

    // Subtracting the maximum keeps exp from overflowing.
    __m256 sum8 = _mm256_setzero_ps();
    float rest = 0;
    for_each_8(n, [&](std::size_t j, std::size_t part) {
        const __m256 v = exp8(_mm256_sub_ps(load_part(x + j, part), _mm256_set1_ps(max)));
        store_part(x + j, v, part);
        if (part == 8) {
            sum8 = _mm256_add_ps(sum8, v);
        } else {
            for (std::size_t k = 0; k < part; ++k) rest += x[j + k];
        }
    });
    const __m256 inverse = _mm256_set1_ps(1.0f / (horizontal_sum(sum8) + rest));
    for_each_8(n, [&](std::size_t j, std::size_t part) {
        store_part(x + j, _mm256_mul_ps(load_part(x + j, part), inverse), part);
    });
}

void silu_gate_avx2(float* gate, const float* up, std::size_t n) {
    const __m256 one = _mm256_set1_ps(1.0f);
    for_each_8(n, [&](std::size_t i, std::size_t part) {
        const __m256 x = load_part(gate + i, part);
        const __m256 e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), x));
        const __m256 silu = _mm256_div_ps(x, _mm256_add_ps(one, e));
        store_part(gate + i, _mm256_mul_ps(silu, load_part(up + i, part)), part);
    });
}

void attend_avx2(float* out, float* scores, const float* query, const float* keys,
                 const float* values, std::size_t stride, std::size_t n_keys,
                 std::size_t head_dim, float scale) {
    std::size_t s = 0;
    for (; s + 4 <= n_keys; s += 4) {
        const __m128 dots = dot4(keys + s * stride, stride, query, head_dim);
        _mm_storeu_ps(scores + s, _mm_mul_ps(dots, _mm_set1_ps(scale)));
    }
    for (; s < n_keys; ++s) scores[s] = dot_avx2(keys + s * stride, query, head_dim) * scale;
    softmax_avx2(scores, n_keys);

    // Sums stay in registers, 64 columns at a time, instead of going through memory
    // for every row.
    std::size_t c = 0;
    for (; c + 64 <= head_dim; c += 64) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
        for (s = 0; s < n_keys; ++s) {
            const __m256 weight = _mm256_broadcast_ss(scores + s);
            const float* v = values + s * stride + c;
            s0 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v), s0);
            s1 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 8), s1);
            s2 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 16), s2);
            s3 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 24), s3);
            s4 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 32), s4);
            s5 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 40), s5);
            s6 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 48), s6);
            s7 = _mm256_fmadd_ps(weight, _mm256_loadu_ps(v + 56), s7);
        }
        _mm256_storeu_ps(out + c, s0);
        _mm256_storeu_ps(out + c + 8, s1);
        _mm256_storeu_ps(out + c + 16, s2);
        _mm256_storeu_ps(out + c + 24, s3);
        _mm256_storeu_ps(out + c + 32, s4);
        _mm256_storeu_ps(out + c + 40, s5);
        _mm256_storeu_ps(out + c + 48, s6);
        _mm256_storeu_ps(out + c + 56, s7);
    }
    for (; c + 8 <= head_dim; c += 8) {
        __m256 sum = _mm256_setzero_ps();
        for (s = 0; s < n_keys; ++s) {
            sum = _mm256_fmadd_ps(_mm256_broadcast_ss(scores + s), _mm256_loadu_ps(values + s * stride + c), sum);
        }
        _mm256_storeu_ps(out + c, sum);
    }
    for (; c < head_dim; ++c) {
        out[c] = 0;
        for (s = 0; s < n_keys; ++s) out[c] += scores[s] * values[s * stride + c];
    }
}
