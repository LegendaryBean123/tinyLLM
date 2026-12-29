#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "model.h"

// Runs the model one token at a time. Each layer's keys and values are kept, so
// earlier tokens are never reprocessed. All memory is allocated up front.
//
// Gives the same logits as forward() in forward.h, which stays as the simple
// version to test against. The model must outlive the decoder.
class Decoder {
public:
    // `context` is the most tokens to hold; 0 means the model's maximum.
    explicit Decoder(const Model& model, int context = 0);

    // Processes `token` at `position` and returns the logits [vocab_size], valid
    // until the next call. Without need_logits it skips that work and returns an
    // empty span. `position` may be at most length(); a smaller one goes back
    // and forgets everything from there on. Throws std::invalid_argument if the
    // token or position is out of range.
    std::span<const float> forward(int token, int position, bool need_logits = true);

    int length() const { return length_; }  // tokens held so far
    int context() const { return context_; }
    std::size_t cache_bytes() const { return (keys_.size() + values_.size()) * sizeof(float); }
    const Model& model() const { return *model_; }

private:
    void attention(int layer, int position);
    void feed_forward(int layer);

    const Model* model_;
    int context_;
    int length_ = 0;
    std::vector<float> keys_, values_;  // [n_layers, context, kv_dim]

    // Working space, reused for every token.
    std::vector<float> x_, normed_, out_;  // [dim]
    std::vector<float> query_, heads_out_;  // [dim]
    std::vector<float> scores_;             // [context]
    std::vector<float> gate_, up_;          // [hidden_dim]
    std::vector<float> logits_;             // [vocab_size]
};
