#include "perplexity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "forward.h"
#include "tokenizer.h"

double chunk_nll(const Model& model, std::span<const int> chunk) {
    if (chunk.empty()) throw std::invalid_argument("no tokens to measure");
    // BOS predicts the first token, and the last token predicts nothing.
    std::vector<int> input = {Tokenizer::kBos};
    input.insert(input.end(), chunk.begin(), chunk.end() - 1);
    const std::vector<float> logits = forward(model, input);

    const std::size_t vocab = static_cast<std::size_t>(model.config().vocab_size);
    double nll = 0;
    for (std::size_t t = 0; t < chunk.size(); ++t) {
        const std::span<const float> row(&logits[t * vocab], vocab);
        const double max = *std::max_element(row.begin(), row.end());
        double sum = 0;
        for (const float v : row) sum += std::exp(v - max);
        nll += max + std::log(sum) - row[static_cast<std::size_t>(chunk[t])];
    }
    return nll;
}

double perplexity(const Model& model, std::span<const int> tokens,
                  const std::function<void(std::size_t, std::size_t, double)>& on_chunk) {
    if (tokens.empty()) throw std::invalid_argument("no tokens to measure");
    const std::size_t n_chunks = (tokens.size() + kPerplexityChunk - 1) / kPerplexityChunk;
    double nll = 0, result = 0;
    std::size_t done = 0;
    for (std::size_t i = 0; i < n_chunks; ++i) {
        const std::size_t n = std::min(kPerplexityChunk, tokens.size() - done);
        nll += chunk_nll(model, tokens.subspan(done, n));
        done += n;
        result = std::exp(nll / static_cast<double>(done));
        if (on_chunk) on_chunk(i + 1, n_chunks, result);
    }
    return result;
}
