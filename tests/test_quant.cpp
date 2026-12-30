// Quantized formats and kernels.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "cpu_info.h"
#include "quant.h"
#include "quant_avx2.h"

std::mt19937 g_random(1);

std::vector<float> random_floats(std::size_t n) {
    std::normal_distribution<float> normal(0, 0.1f);
    std::vector<float> v(n);
    std::generate(v.begin(), v.end(), [&] { return normal(g_random); });
    return v;
}

void test_layout() {
    float x[32] = {};
    x[0] = -1.0f;    // furthest from zero, so it maps to one end
    x[1] = 0.5f;
    x[17] = 0.875f;

    BlockQ8 q8;
    quantize_row(WeightType::q8_0, reinterpret_cast<std::byte*>(&q8), x, 32);
    CHECK(q8.scale == float_to_fp16(1.0f / 127));
    CHECK(q8.q[0] == -127 && q8.q[1] == 64 && q8.q[2] == 0 && q8.q[17] == 111);

    // The scale is 1/8, so the values are -8, 4 and 7, stored with 8 added.
    BlockQ4 q4;
    quantize_row(WeightType::q4_0, reinterpret_cast<std::byte*>(&q4), x, 32);
    CHECK(q4.scale == float_to_fp16(0.125f));
    CHECK(q4.q[0] == 0x80);  // weight 0 low, weight 16 high
    CHECK(q4.q[1] == 0xFC);  // weight 1 low, weight 17 high
    CHECK(q4.q[2] == 0x88);
    float back[32];
    dequantize_row(WeightType::q4_0, back, reinterpret_cast<std::byte*>(&q4), 32);
    CHECK(std::equal(x, x + 32, back));

    const float zeros[32] = {};
    for (const WeightType type : {WeightType::q8_0, WeightType::q4_0}) {
        std::vector<std::byte> row(row_bytes(type, 32));
        quantize_row(type, row.data(), zeros, 32);
        dequantize_row(type, back, row.data(), 32);
        CHECK(std::all_of(back, back + 32, [](float v) { return v == 0; }));
        bool rejected = false;
        try {
            quantize_row(type, row.data(), zeros, 31);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        CHECK(rejected);
    }
    CHECK(row_bytes(WeightType::q8_0, 64) == 68);
    CHECK(row_bytes(WeightType::q4_0, 64) == 36);
}

// Every value must come back within half a step (one step at the clipped end of Q4_0).
void test_round_trip() {
    const std::vector<float> x = random_floats(32 * 200);
    for (const WeightType type : {WeightType::q8_0, WeightType::q4_0}) {
        std::vector<std::byte> row(row_bytes(type, x.size()));
        std::vector<float> back(x.size());
        quantize_row(type, row.data(), x.data(), x.size());
        dequantize_row(type, back.data(), row.data(), x.size());
        bool ok = true;
        for (std::size_t b = 0; b < x.size(); b += 32) {
            float max = 0;
            for (std::size_t i = b; i < b + 32; ++i) max = std::max(max, std::abs(x[i]));
            const float limit = type == WeightType::q8_0 ? max / 127 * 0.51f + max * 6e-4f
                                                         : max / 8 * 1.01f;
            for (std::size_t i = b; i < b + 32; ++i) ok = ok && std::abs(x[i] - back[i]) <= limit;
        }
        CHECK(ok);
    }
}

template <typename Block, typename Dot>
void compare_block_sums(Block& w, const std::int8_t* x, Dot dot) {
    std::int32_t sum8 = 0;
    for (int i = 0; i < 32; ++i) sum8 += 8 * x[i];
    const std::int32_t expected = block_dot(w, x);
    CHECK(dot(w, x, sum8, false) == expected);
    if (detect_cpu_features().avx_vnni) CHECK(dot(w, x, sum8, true) == expected);
}

// The integer sums must be identical, including at the extremes where 16-bit
// arithmetic could overflow.
void test_integer_sums() {
    const auto q8 = [](const BlockQ8& w, const std::int8_t* x, std::int32_t, bool vnni) {
        return block_dot_avx2(w, x, vnni);
    };
    const auto q4 = [](const BlockQ4& w, const std::int8_t* x, std::int32_t sum8, bool vnni) {
        return block_dot_avx2(w, x, sum8, vnni);
    };
    std::int8_t x[32];
    for (const int xv : {-127, -1, 0, 1, 127}) {
        std::memset(x, xv, sizeof x);
        for (const int wv : {-128, -127, -1, 0, 1, 127}) {
            BlockQ8 w{};
            std::memset(w.q, wv, sizeof w.q);
            CHECK(block_dot(w, x) == 32 * wv * xv);
            compare_block_sums(w, x, q8);
        }
        for (int nibble = 0; nibble < 16; ++nibble) {
            BlockQ4 w{};
            std::memset(w.q, nibble * 17, sizeof w.q);
            CHECK(block_dot(w, x) == 32 * (nibble - 8) * xv);
            compare_block_sums(w, x, q4);
        }
    }
    std::uniform_int_distribution<int> byte(-128, 127), input(-127, 127);
    for (int i = 0; i < 2000; ++i) {
        for (std::int8_t& v : x) v = static_cast<std::int8_t>(input(g_random));
        BlockQ8 w8{};
        for (std::int8_t& v : w8.q) v = static_cast<std::int8_t>(byte(g_random));
        compare_block_sums(w8, x, q8);
        BlockQ4 w4{};
        for (std::uint8_t& v : w4.q) v = static_cast<std::uint8_t>(byte(g_random));
        compare_block_sums(w4, x, q4);
    }
}

void test_matmul() {
    constexpr std::size_t kRows = 6, kVectors = 6;  // whole groups of 4 and leftovers
    for (const std::size_t cols : {32, 64, 96, 128, 160, 768}) {
        std::vector<float> x = random_floats(kVectors * cols);
        std::fill_n(x.begin(), 32, 0.0f);  // an all-zero block
        x[cols] = 1e-38f;
        QuantizedInput scalar, fast;
        scalar.resize(kVectors, cols);
        fast.resize(kVectors, cols);
        for (std::size_t t = 0; t < kVectors; ++t) {
            scalar.set(t, &x[t * cols]);
            fast.set_avx2(t, &x[t * cols]);
            CHECK(std::equal(scalar.values(t), scalar.values(t) + cols, fast.values(t)));
            CHECK(std::equal(scalar.scales(t), scalar.scales(t) + cols / 32, fast.scales(t)));
            CHECK(std::equal(scalar.sums8(t), scalar.sums8(t) + cols / 32, fast.sums8(t)));
        }

        const std::vector<float> w = random_floats(kRows * cols);
        for (const WeightType type : {WeightType::q8_0, WeightType::q4_0}) {
            const std::size_t bytes = row_bytes(type, cols);
            std::vector<std::byte> q(kRows * bytes);
            for (std::size_t r = 0; r < kRows; ++r) {
                quantize_row(type, &q[r * bytes], &w[r * cols], cols);
            }
            for (const bool vnni : {false, true}) {
                if (vnni && !detect_cpu_features().avx_vnni) continue;
                std::vector<float> out(kVectors * (kRows + 1), 99.0f);
                matmul_quantized_avx2(out.data(), kRows + 1, type, q.data(), fast, kVectors, kRows,
                                      cols, vnni);
                double squares = 0;
                for (std::size_t t = 0; t < kVectors; ++t) {
                    for (std::size_t r = 0; r < kRows; ++r) {
                        const float expected =
                            dot_quantized(type, &q[r * bytes], scalar, t, cols);
                        CHECK(std::abs(out[t * (kRows + 1) + r] - expected) < 1e-5);
                        // And they must be close to the fp32 answers.
                        double exact = 0;
                        for (std::size_t i = 0; i < cols; ++i) {
                            exact += double(w[r * cols + i]) * x[t * cols + i];
                        }
                        squares += (expected - exact) * (expected - exact);
                    }
                    CHECK(out[t * (kRows + 1) + kRows] == 99.0f);
                }
                // Inputs and weights are about 0.1. The error of one product is a fraction
                // of a step times that, and the errors of `cols` products partly cancel.
                const double step = type == WeightType::q8_0 ? 0.002 : 0.03;
                CHECK(std::sqrt(squares / (kRows * kVectors)) < step * 0.06 * std::sqrt(double(cols)));
                // Each row and vector alone must give exactly the same results.
                for (std::size_t r = 0; r < kRows; ++r) {
                    std::vector<float> alone(kVectors);
                    matmul_quantized_avx2(alone.data(), 1, type, &q[r * bytes], fast, kVectors, 1, cols,
                                          vnni);
                    for (std::size_t t = 0; t < kVectors; ++t) {
                        CHECK(alone[t] == out[t * (kRows + 1) + r]);
                    }
                }
            }
        }
    }
}

int main() {
    test_layout();
    test_round_trip();
    test_integer_sums();
    test_matmul();
    return test_result();
}
