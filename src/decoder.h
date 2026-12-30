#pragma once

#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

#include "model.h"
#include "threadpool.h"

// Runs the model on new tokens only. Each layer's keys and values are kept, so
// earlier tokens are never reprocessed.
//
// Uses the fast kernels, so its logits differ from those of forward() in forward.h
// only by rounding. forward() stays as the simple version to test against. The
// model and the pool must outlive the decoder.
class Decoder {
public:
    // prefill() works on this many tokens at once.
    static constexpr int kMaxBatch = 128;

    // `context` is the most tokens to hold; 0 means the model's maximum.
    Decoder(const Model& model, ThreadPool& pool, int context = 0);

    // Processes `token` at `position` and returns the logits [vocab_size], valid
    // until the next call. `position` may be at most length(); a smaller one goes
    // back and forgets everything from there on. Throws std::invalid_argument if
    // the token or position is out of range.
    std::span<const float> forward(int token, int position);

    // Processes several tokens starting at `position`, and returns the logits after
    // the last one. Same result as calling forward() on each, but faster: each
    // weight read from memory is used for a whole batch. Throws
    // std::invalid_argument, before doing any work, if anything is out of range.
    std::span<const float> prefill(std::span<const int> tokens, int position);

    int length() const { return length_; }  // tokens held so far
    int context() const { return context_; }
    std::size_t cache_bytes() const { return (keys_.size() + values_.size()) * sizeof(float); }

private:
    // These work on `n` tokens at once, the first of them at `position`.
    void run_layers(std::span<const int> tokens, int position);
    void attention(int layer, std::size_t position, std::size_t n);
    void feed_forward(int layer, std::size_t n);
    struct Product {
        float* out;  // [n, w->rows]
        const Matrix* w;
    };
    // Several matrices times the same input, as one job for the threads.
    void matmul(std::initializer_list<Product> products, const float* x, std::size_t n);
    void rmsnorm(float* out, const float* x, const float* weight, std::size_t n);
    void add_to_x(std::size_t n);  // x += out

    const Model* model_;
    ThreadPool* pool_;
    int context_;
    int length_ = 0;
    // [n_layers, n_kv_heads, context, head_dim]. Attention reads one head at a time, so
    // each head's rows are next to each other.
    std::vector<float> keys_, values_;

    // Working space, reused by every call. One row per token in the batch.
    std::vector<float> x_, normed_, out_;   // [kMaxBatch, dim]
    std::vector<float> query_, heads_out_;  // [kMaxBatch, dim]
    std::vector<float> new_keys_, new_values_;  // [kMaxBatch, kv_dim]
    std::vector<float> angles_;             // [kMaxBatch, head_dim], for RoPE
    std::vector<float> gate_, up_;          // [kMaxBatch, hidden_dim]
    std::vector<float> logits_;             // [vocab_size]
    QuantizedInput input_;                  // for matmul with quantized weights
    bool vnni_;
};
