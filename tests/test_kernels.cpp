// Kernel tests with expected values worked out by hand.
#include <cmath>

#include "check.h"
#include "kernels.h"

bool near(float a, double b, double tolerance = 1e-6) { return std::abs(a - b) <= tolerance; }

int main() {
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
    return test_result();
}
