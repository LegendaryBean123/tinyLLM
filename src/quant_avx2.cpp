#include "quant_avx2.h"

#include <immintrin.h>

namespace {

// Eight int32 sums of four products each. u is unsigned, s is signed. The version
// without VNNI adds pairs in int16, so 2 x u x s must stay below 32768.
template <bool kVnni>
__m256i dot_u8_s8(__m256i u, __m256i s) {
    if constexpr (kVnni) {
        return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
    } else {
        return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
    }
}

// The weights of a block in the form the dot product needs, so that several inputs can
// share the work of preparing them.
struct PreparedQ8 {
    __m256i weights, magnitudes;
    explicit PreparedQ8(const BlockQ8& w)
        : weights(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.q))),
          magnitudes(_mm256_abs_epi8(weights)) {}
    template <bool kVnni>
    __m256i sums(const std::int8_t* x, std::int32_t) const {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
        // One side must be unsigned, so move the weight's sign over to x. That way round
        // is safe for a weight of -128, because x never goes below -127.
        return dot_u8_s8<kVnni>(magnitudes, _mm256_sign_epi8(v, weights));
    }
};
struct PreparedQ4 {
    __m256i nibbles;
    explicit PreparedQ4(const BlockQ4& w) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.q));
        const __m256i both = _mm256_set_m128i(_mm_srli_epi16(bytes, 4), bytes);
        nibbles = _mm256_and_si256(both, _mm256_set1_epi8(0x0F));
    }
    template <bool kVnni>
    __m256i sums(const std::int8_t* x, std::int32_t sum8) const {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
        // The nibbles are already unsigned: sum((nibble - 8) * x) is
        // sum(nibble * x) - 8 * sum(x), and the second part is known in advance.
        const __m256i offset = _mm256_zextsi128_si256(_mm_cvtsi32_si128(sum8));
        return _mm256_sub_epi32(dot_u8_s8<kVnni>(nibbles, v), offset);
    }
};
PreparedQ8 prepare(const BlockQ8& w) { return PreparedQ8(w); }
PreparedQ4 prepare(const BlockQ4& w) { return PreparedQ4(w); }

float horizontal_sum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// sum += block sums x weight scale x input scale. Every kernel below adds up a row in
// this one way, so a result doesn't depend on which of them computed it.
template <bool kVnni, typename Prepared>
__forceinline void add_block(__m256& sum, const Prepared& w, __m128 w_scale, const std::int8_t* x,
                             const float* x_scale, const std::int32_t* sum8) {
    const __m256 values = _mm256_cvtepi32_ps(w.template sums<kVnni>(x, *sum8));
    const __m256 scale = _mm256_broadcastss_ps(_mm_mul_ss(w_scale, _mm_load_ss(x_scale)));
    sum = _mm256_fmadd_ps(values, scale, sum);
}

template <typename Block>
__forceinline __m128 weight_scale(const Block& w) {
    return _mm_cvtph_ps(_mm_cvtsi32_si128(w.scale));
}

// One row with four inputs, for prompts: each block of weights is prepared once.
template <typename Block, bool kVnni>
void row_x4(float* out, std::size_t out_stride, const Block* w, const QuantizedInput& x,
            std::size_t t, std::size_t n_blocks) {
    const std::int8_t *x0 = x.values(t), *x1 = x.values(t + 1), *x2 = x.values(t + 2),
                      *x3 = x.values(t + 3);
    const float *c0 = x.scales(t), *c1 = x.scales(t + 1), *c2 = x.scales(t + 2), *c3 = x.scales(t + 3);
    const std::int32_t *e0 = x.sums8(t), *e1 = x.sums8(t + 1), *e2 = x.sums8(t + 2), *e3 = x.sums8(t + 3);
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const auto p = prepare(w[b]);
        const __m128 scale = weight_scale(w[b]);
        const std::size_t i = b * kQuantBlock;
        add_block<kVnni>(s0, p, scale, x0 + i, c0 + b, e0 + b);
        add_block<kVnni>(s1, p, scale, x1 + i, c1 + b, e1 + b);
        add_block<kVnni>(s2, p, scale, x2 + i, c2 + b, e2 + b);
        add_block<kVnni>(s3, p, scale, x3 + i, c3 + b, e3 + b);
    }
    out[0] = horizontal_sum(s0);
    out[out_stride] = horizontal_sum(s1);
    out[2 * out_stride] = horizontal_sum(s2);
    out[3 * out_stride] = horizontal_sum(s3);
}

// Four rows with one input, for generation. Four independent sums keep the CPU busy
// while each addition finishes.
template <typename Block, bool kVnni>
void rows_x4(float* out, const Block* w, const std::int8_t* x, const float* scales,
             const std::int32_t* sums8, std::size_t n_blocks) {
    const Block *w0 = w, *w1 = w + n_blocks, *w2 = w + 2 * n_blocks, *w3 = w + 3 * n_blocks;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::int8_t* v = x + b * kQuantBlock;
        add_block<kVnni>(s0, prepare(w0[b]), weight_scale(w0[b]), v, scales + b, sums8 + b);
        add_block<kVnni>(s1, prepare(w1[b]), weight_scale(w1[b]), v, scales + b, sums8 + b);
        add_block<kVnni>(s2, prepare(w2[b]), weight_scale(w2[b]), v, scales + b, sums8 + b);
        add_block<kVnni>(s3, prepare(w3[b]), weight_scale(w3[b]), v, scales + b, sums8 + b);
    }
    out[0] = horizontal_sum(s0);
    out[1] = horizontal_sum(s1);
    out[2] = horizontal_sum(s2);
    out[3] = horizontal_sum(s3);
}

template <typename Block, bool kVnni>
float dot_row(const Block* w, const std::int8_t* x, const float* scales, const std::int32_t* sums8,
              std::size_t n_blocks) {
    __m256 sum = _mm256_setzero_ps();
    for (std::size_t b = 0; b < n_blocks; ++b) {
        add_block<kVnni>(sum, prepare(w[b]), weight_scale(w[b]), x + b * kQuantBlock, scales + b,
                         sums8 + b);
    }
    return horizontal_sum(sum);
}

template <typename Block, bool kVnni>
void matmul(float* out, std::size_t out_stride, const std::byte* w, const QuantizedInput& x,
            std::size_t n, std::size_t rows, std::size_t cols) {
    const std::size_t n_blocks = cols / kQuantBlock;
    const Block* blocks = reinterpret_cast<const Block*>(w);
    const std::size_t block_n = n - n % 4;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t t = 0; t < block_n; t += 4) {
            row_x4<Block, kVnni>(out + t * out_stride + r, out_stride, blocks + r * n_blocks, x, t,
                                 n_blocks);
        }
    }
    for (std::size_t t = block_n; t < n; ++t) {
        float* results = out + t * out_stride;
        std::size_t r = 0;
        for (; r + 4 <= rows; r += 4) {
            rows_x4<Block, kVnni>(results + r, blocks + r * n_blocks, x.values(t), x.scales(t),
                                  x.sums8(t), n_blocks);
        }
        for (; r < rows; ++r) {
            results[r] = dot_row<Block, kVnni>(blocks + r * n_blocks, x.values(t), x.scales(t),
                                               x.sums8(t), n_blocks);
        }
    }
}

std::int32_t add_all(__m256i v) {
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v);
    std::int32_t sum = 0;
    for (const std::int32_t lane : lanes) sum += lane;
    return sum;
}

}  // namespace

void matmul_quantized_avx2(float* out, std::size_t out_stride, WeightType type,
                           const std::byte* w, const QuantizedInput& x, std::size_t n,
                           std::size_t rows, std::size_t cols, bool vnni) {
    if (type == WeightType::q8_0) {
        const auto kernel = vnni ? matmul<BlockQ8, true> : matmul<BlockQ8, false>;
        kernel(out, out_stride, w, x, n, rows, cols);
    } else {
        const auto kernel = vnni ? matmul<BlockQ4, true> : matmul<BlockQ4, false>;
        kernel(out, out_stride, w, x, n, rows, cols);
    }
}

std::int32_t block_dot_avx2(const BlockQ8& w, const std::int8_t* x, bool vnni) {
    return add_all(vnni ? prepare(w).sums<true>(x, 0) : prepare(w).sums<false>(x, 0));
}

std::int32_t block_dot_avx2(const BlockQ4& w, const std::int8_t* x, std::int32_t sum8, bool vnni) {
    return add_all(vnni ? prepare(w).sums<true>(x, sum8) : prepare(w).sums<false>(x, sum8));
}

void QuantizedInput::set_avx2(std::size_t t, const float* x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    for (std::size_t b = 0; b < cols_ / kQuantBlock; ++b, x += kQuantBlock) {
        const std::size_t block = t * cols_ / kQuantBlock + b;
        const __m256 v[4] = {_mm256_loadu_ps(x), _mm256_loadu_ps(x + 8), _mm256_loadu_ps(x + 16),
                             _mm256_loadu_ps(x + 24)};
        __m256 m = _mm256_setzero_ps();
        for (const __m256& part : v) m = _mm256_max_ps(m, _mm256_andnot_ps(sign_bit, part));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        const float max = _mm_cvtss_f32(_mm_max_ss(m4, _mm_movehdup_ps(m4)));

        const __m256 inverse = _mm256_set1_ps(max > 1e-30f ? 127.0f / max : 0.0f);
        const auto to_int = [&](const __m256& part) {
            return _mm256_cvtps_epi32(_mm256_mul_ps(part, inverse));
        };
        // Packing interleaves the two 128-bit halves, so put the groups back in order.
        const __m256i q = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(_mm256_packs_epi32(to_int(v[0]), to_int(v[1])),
                               _mm256_packs_epi32(to_int(v[2]), to_int(v[3]))),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(&values_[block * kQuantBlock]), q);
        scales_[block] = max / 127.0f;
        sums8_[block] = 8 * add_all(dot_u8_s8<false>(_mm256_set1_epi8(1), q));
    }
}
