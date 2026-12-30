#pragma once

#include <cstddef>
#include <functional>
#include <span>

#include "model.h"
#include "threadpool.h"

// Perplexity splits the text into chunks of this many tokens and puts BOS in
// front of each. Changing it makes results incomparable with earlier ones.
inline constexpr std::size_t kPerplexityChunk = 255;

// Total negative log likelihood of one chunk (without BOS).
double chunk_nll(const Model& model, ThreadPool& pool, std::span<const int> chunk, int bos);

// Calls on_chunk(chunks_done, total_chunks, perplexity_so_far) after each chunk.
double perplexity(const Model& model, ThreadPool& pool, std::span<const int> tokens, int bos,
                  const std::function<void(std::size_t, std::size_t, double)>& on_chunk = {});
