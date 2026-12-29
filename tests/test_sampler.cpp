#include <cmath>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "sampler.h"

// Probabilities 0.1, 0.5, 0.05, 0.35 at temperature 1.
const std::vector<float> kLogits = {std::log(0.1f), std::log(0.5f), std::log(0.05f),
                                    std::log(0.35f)};

std::vector<double> frequencies(const SamplerOptions& options) {
    constexpr int kDraws = 100000;
    Sampler sampler(options);
    std::vector<double> f(kLogits.size());
    for (int i = 0; i < kDraws; ++i) f[sampler.sample(kLogits)] += 1.0 / kDraws;
    return f;
}

// The standard error is at most 0.0016, and the seed is fixed.
bool near(double a, double b) { return std::abs(a - b) < 0.008; }

bool rejects(const SamplerOptions& options) {
    try {
        Sampler s(options);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

int main() {
    Sampler greedy({0.0f, 1.0f, 1});
    CHECK(greedy.sample(kLogits) == 1);

    const std::vector<double> all = frequencies({1.0f, 1.0f, 1});
    CHECK(near(all[0], 0.1) && near(all[1], 0.5) && near(all[2], 0.05) && near(all[3], 0.35));

    // At temperature 0.5 the probabilities are squared, then rescaled.
    const std::vector<double> sharp = frequencies({0.5f, 1.0f, 2});
    CHECK(near(sharp[1], 0.25 / 0.385) && near(sharp[3], 0.1225 / 0.385));

    // 0.5 + 0.35 reaches 0.8, so only those two remain.
    const std::vector<double> top = frequencies({1.0f, 0.8f, 3});
    CHECK(top[0] == 0 && top[2] == 0);
    CHECK(near(top[1], 0.5 / 0.85) && near(top[3], 0.35 / 0.85));

    // There is always at least one candidate.
    CHECK(frequencies({1.0f, 0.001f, 4})[1] > 0.999);

    // A tiny temperature must not overflow.
    Sampler cold({1e-30f, 1.0f, 5});
    CHECK(cold.sample(kLogits) == 1);

    Sampler a({1.0f, 0.95f, 42}), b({1.0f, 0.95f, 42}), c({1.0f, 0.95f, 43});
    std::vector<int> from_a, from_b, from_c;
    for (int i = 0; i < 50; ++i) {
        from_a.push_back(a.sample(kLogits));
        from_b.push_back(b.sample(kLogits));
        from_c.push_back(c.sample(kLogits));
    }
    CHECK(from_a == from_b);
    CHECK(from_a != from_c);

    CHECK(rejects({-1.0f, 0.9f, 0}));
    CHECK(rejects({NAN, 0.9f, 0}));
    CHECK(rejects({1.0f, 0.0f, 0}));
    CHECK(rejects({1.0f, 1.1f, 0}));
    CHECK(rejects({1.0f, NAN, 0}));
    return test_result();
}
