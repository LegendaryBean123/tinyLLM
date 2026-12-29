#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "kernels.h"

Sampler::Sampler(const SamplerOptions& options) : options_(options), random_(options.seed) {
    if (!(options.temperature >= 0) || !std::isfinite(options.temperature)) {
        throw std::invalid_argument("temperature must be 0 or more");
    }
    if (!(options.top_p > 0 && options.top_p <= 1)) {
        throw std::invalid_argument("top-p must be above 0 and at most 1");
    }
}

int Sampler::sample(std::span<const float> logits) {
    if (logits.empty()) throw std::invalid_argument("no logits to sample from");
    const auto best = std::max_element(logits.begin(), logits.end());
    if (options_.temperature == 0) return static_cast<int>(best - logits.begin());

    // Subtracting the maximum first keeps tiny temperatures from overflowing.
    std::vector<float> probs(logits.size());
    for (std::size_t i = 0; i < probs.size(); ++i) {
        probs[i] = (logits[i] - *best) / options_.temperature;
    }
    softmax(probs.data(), probs.size());

    struct Candidate {
        float prob;
        int id;
    };
    std::vector<Candidate> candidates(probs.size());
    for (std::size_t i = 0; i < probs.size(); ++i) candidates[i] = {probs[i], static_cast<int>(i)};

    double total = 1.0;
    if (options_.top_p < 1) {
        std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.prob != b.prob ? a.prob > b.prob : a.id < b.id;
        });
        // Keep the smallest group whose probabilities reach top_p.
        total = 0;
        std::size_t kept = 0;
        while (kept < candidates.size() && total < options_.top_p) total += candidates[kept++].prob;
        candidates.resize(kept);
    }

    // The top 53 bits make a uniform double in [0, 1). The standard library's
    // distributions may differ between compilers; this gives the same text everywhere.
    double remaining = static_cast<double>(random_() >> 11) * 0x1.0p-53 * total;
    for (const Candidate& c : candidates) {
        remaining -= c.prob;
        if (remaining < 0) return c.id;
    }
    return candidates.back().id;  // only reached through rounding
}
