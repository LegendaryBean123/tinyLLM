#include "perplexity.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "decoder.h"
#include "tokenizer.h"

double chunk_nll(const Model& model, ThreadPool& pool, std::span<const int> chunk) {
    if (chunk.empty()) throw std::invalid_argument("no tokens to measure");
    Decoder decoder(model, pool, static_cast<int>(chunk.size()));
    double nll = 0;
    int input = Tokenizer::kBos;  // predicts the first token
    for (std::size_t t = 0; t < chunk.size(); ++t) {
        const std::span<const float> row = decoder.forward(input, static_cast<int>(t));
        input = chunk[t];
        const double max = *std::max_element(row.begin(), row.end());
        double sum = 0;
        for (const float v : row) sum += std::exp(v - max);
        nll += max + std::log(sum) - row[static_cast<std::size_t>(chunk[t])];
    }
    return nll;
}

double perplexity(const Model& model, ThreadPool& pool, std::span<const int> tokens,
                  const std::function<void(std::size_t, std::size_t, double)>& on_chunk) {
    if (tokens.empty()) throw std::invalid_argument("no tokens to measure");
    const std::size_t n_chunks = (tokens.size() + kPerplexityChunk - 1) / kPerplexityChunk;
    double nll = 0, result = 0;
    std::size_t done = 0;
    for (std::size_t i = 0; i < n_chunks; ++i) {
        const std::size_t n = std::min(kPerplexityChunk, tokens.size() - done);
        nll += chunk_nll(model, pool, tokens.subspan(done, n));
        done += n;
        result = std::exp(nll / static_cast<double>(done));
        if (on_chunk) on_chunk(i + 1, n_chunks, result);
    }
    return result;
}
