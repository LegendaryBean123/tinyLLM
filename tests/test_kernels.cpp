// Kernel tests with expected values worked out by hand.
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "check.h"
#include "kernels.h"
#include "kernels_avx2.h"

bool near(float a, double b, double tolerance = 1e-6) { return std::abs(a - b) <= tolerance; }

// Rounding error grows with the size of the terms, not of their sum.
void test_avx2_matches_scalar() {
    std::mt19937 random(1);
    std::uniform_real_distribution<float> uniform(-1, 1);
    // Every length up to 200 covers all the leftover sizes. One offset float makes
    // the data unaligned, as it is in the model file.
    for (std::size_t n = 0; n <= 200; ++n) {
        std::vector<float> a(n + 1), b(n + 1);
        double scale = 1e-30;
        for (std::size_t i = 1; i <= n; ++i) {
            a[i] = uniform(random);
            b[i] = uniform(random);
            scale += std::abs(double(a[i]) * b[i]);
        }
        float expected;
        matmul(&expected, a.data() + 1, b.data() + 1, 1, n);
        CHECK(std::abs(dot_avx2(a.data() + 1, b.data() + 1, n) - expected) <= 2e-6 * scale);
    }

    // Sizes that leave a remainder in every direction, whatever the block size.
    for (const std::size_t rows : {1, 2, 3, 4, 7, 12}) {
        for (const std::size_t n : {1, 2, 3, 4, 5, 8, 11}) {
            for (const std::size_t cols : {1, 7, 8, 15, 172, 1030}) {
                const std::size_t stride = rows + 2;
                std::vector<float> w(rows * cols), x(n * cols), actual(n * stride, 99.0f);
                std::generate(w.begin(), w.end(), [&] { return uniform(random); });
                std::generate(x.begin(), x.end(), [&] { return uniform(random); });
                matmul_batch_avx2(actual.data(), stride, w.data(), x.data(), n, rows, cols);
                std::vector<float> expected(rows);
                for (std::size_t t = 0; t < n; ++t) {
                    matmul(expected.data(), w.data(), &x[t * cols], rows, cols);
                    for (std::size_t r = 0; r < rows; ++r) {
                        CHECK(near(actual[t * stride + r], expected[r], 1e-6 * cols + 1e-6));
                    }
                    // The gap between vectors must be left alone.
                    CHECK(actual[t * stride + rows] == 99.0f);
                }
            }
        }
    }
}

// Every length up to 40 tests the leftovers after whole groups of 8.
void test_vector_kernels() {
    std::mt19937 random(2);
    std::normal_distribution<float> normal(0, 5);
    const auto values = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = normal(random);
        return v;
    };
    const auto close = [](const std::vector<float>& a, const std::vector<float>& b, double limit) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!(std::abs(a[i] - b[i]) <= limit * std::max(1e-6, double(std::abs(b[i]))))) return false;
        }
        return true;
    };
    for (std::size_t n = 1; n <= 40; ++n) {
        const std::vector<float> x = values(n), y = values(n);
        std::vector<float> fast(n), expected(n);
        rmsnorm_avx2(fast.data(), x.data(), y.data(), n, 1e-5f);
        rmsnorm(expected.data(), x.data(), y.data(), n, 1e-5f);
        CHECK(close(fast, expected, 1e-6));

        fast = expected = x;
        softmax_avx2(fast.data(), n);
        softmax(expected.data(), n);
        CHECK(close(fast, expected, 2e-6));

        fast = x;
        silu_gate_avx2(fast.data(), y.data(), n);
        for (std::size_t i = 0; i < n; ++i) expected[i] = silu(x[i]) * y[i];
        CHECK(close(fast, expected, 2e-6));
        std::vector<float> split = x;  // the same values whatever the ranges
        silu_gate_avx2(split.data(), y.data(), n / 2);
        silu_gate_avx2(split.data() + n / 2, y.data() + n / 2, n - n / 2);
        CHECK(split == fast);
    }
    std::vector<float> extreme = {1000, -1000, 0, -200, 200, 90, -90, 1};
    const std::vector<float> ones(8, 1.0f), before = extreme;
    silu_gate_avx2(extreme.data(), ones.data(), 8);
    for (std::size_t i = 0; i < 8; ++i) CHECK(std::abs(extreme[i] - silu(before[i])) < 1e-4);
    extreme = before;
    softmax_avx2(extreme.data(), 8);
    CHECK(extreme[0] == 1.0f && extreme[1] < 1e-30f);

    for (const std::size_t head_dim : {2, 8, 14, 48, 64, 128, 134}) {
        for (const std::size_t n_keys : {1, 3, 4, 9, 70}) {
            const std::size_t stride = head_dim + 5;
            const std::vector<float> query = values(head_dim);
            const std::vector<float> keys = values(n_keys * stride), vals = values(n_keys * stride);
            std::vector<float> scores(n_keys), expected(head_dim), actual(head_dim), space(n_keys);
            for (std::size_t s = 0; s < n_keys; ++s) {
                matmul(&scores[s], &keys[s * stride], query.data(), 1, head_dim);
                scores[s] *= 0.01f;
            }
            softmax(scores.data(), n_keys);
            for (std::size_t s = 0; s < n_keys; ++s) {
                for (std::size_t i = 0; i < head_dim; ++i) expected[i] += scores[s] * vals[s * stride + i];
            }
            attend_avx2(actual.data(), space.data(), query.data(), keys.data(), vals.data(), stride,
                        n_keys, head_dim, 0.01f);
            double worst = 0;
            for (std::size_t i = 0; i < head_dim; ++i) {
                worst = std::max(worst, double(std::abs(actual[i] - expected[i])));
            }
            CHECK(worst < 5e-5);  // the values are about 5
        }
    }
}

int main() {
    test_avx2_matches_scalar();
    {  // Non-square, so swapping rows and columns fails.
        const float w[] = {1, 2, 3, 4, 5, 6};
        const float x[] = {1, 0, -2};
        float out[2];
        matmul(out, w, x, 2, 3);
        CHECK(out[0] == -5);
        CHECK(out[1] == -8);
    }
    {  // mean(x^2) = 12.5
        const float x[] = {3, 4};
        const float weight[] = {1, 2};
        float out[2];
        rmsnorm(out, x, weight, 2, 0.0f);
        CHECK(near(out[0], 3 / std::sqrt(12.5)));
        CHECK(near(out[1], 8 / std::sqrt(12.5)));
        rmsnorm(out, x, weight, 2, 3.5f);  // epsilon goes inside the root
        CHECK(near(out[0], 0.75));
        const float zero[] = {0, 0};
        rmsnorm(out, zero, weight, 2, 1e-5f);
        CHECK(out[0] == 0);
    }
    {
        float x[] = {0, std::log(2.0f), std::log(5.0f)};
        softmax(x, 3);
        CHECK(near(x[0], 0.125));
        CHECK(near(x[1], 0.25));
        CHECK(near(x[2], 0.625));
        float large[] = {1000, 1000};  // must not overflow
        softmax(large, 2);
        CHECK(large[0] == 0.5f);
        CHECK(large[1] == 0.5f);
    }
    CHECK(silu(0) == 0);
    CHECK(near(silu(1), 0.7310585786));
    CHECK(near(silu(-1), -0.2689414214));
    CHECK(near(silu(-50), 0));
    {
        float x[] = {1, 2, 3, 4};
        rope(x, 4, 0, 10000.0f);  // position 0 doesn't rotate
        CHECK(x[0] == 1 && x[1] == 2 && x[2] == 3 && x[3] == 4);
    }
    {  // Pair 0 turns by `position` radians, pair 1 by position / sqrt(theta).
        float x[] = {1, 0, 0, 1};
        rope(x, 4, 3, 10000.0f);
        CHECK(near(x[0], std::cos(3.0)));
        CHECK(near(x[1], std::sin(3.0)));
        CHECK(near(x[2], -std::sin(0.03)));
        CHECK(near(x[3], std::cos(0.03)));
    }
    {  // The two-step version gives exactly the same result.
        std::vector<float> x(64), y(64), angles(64);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = y[i] = 0.1f * static_cast<float>(i) - 3;
        rope(x.data(), 64, 777, 100000.0f);
        rope_angles(angles.data(), 64, 777, 100000.0f);
        rotate(y.data(), angles.data(), 64);
        CHECK(x == y);
    }
    test_vector_kernels();
    return test_result();
}
