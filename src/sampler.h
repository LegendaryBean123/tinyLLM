#pragma once

#include <cstdint>
#include <random>
#include <span>

struct SamplerOptions {
    float temperature = 0.8f;  // 0 always picks the most likely token
    float top_p = 0.9f;        // sample from the likeliest tokens that add up to this; 1 = all
    std::uint64_t seed = 0;
};

class Sampler {
public:
    // Throws std::invalid_argument if an option is out of range.
    explicit Sampler(const SamplerOptions& options);

    int sample(std::span<const float> logits);

private:
    SamplerOptions options_;
    std::mt19937_64 random_;
};
