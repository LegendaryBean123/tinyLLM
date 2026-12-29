#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "kernels.h"

namespace {

int checked_context(const Model& model, int context) {
    const int max = model.config().max_seq_len;
    if (context < 0 || context > max) {
        throw std::invalid_argument("context must be between 1 and the model's maximum");
    }
    return context == 0 ? max : context;
}

std::size_t cache_floats(const ModelConfig& c, int context) {
    return static_cast<std::size_t>(c.n_layers) * static_cast<std::size_t>(context) *
           static_cast<std::size_t>(c.kv_dim());
}

}  // namespace

Decoder::Decoder(const Model& model, int context)
    : model_(&model),
      context_(checked_context(model, context)),
      keys_(cache_floats(model.config(), context_)),
      values_(cache_floats(model.config(), context_)),
      x_(model.config().dim),
      normed_(model.config().dim),
      out_(model.config().dim),
      query_(model.config().dim),
      heads_out_(model.config().dim),
      scores_(context_),
      gate_(model.config().hidden_dim),
      up_(model.config().hidden_dim),
      logits_(model.config().vocab_size) {}

std::span<const float> Decoder::forward(int token, int position, bool need_logits) {
    const ModelConfig& c = model_->config();
    const ModelWeights& w = model_->weights();
    if (token < 0 || token >= c.vocab_size) throw std::invalid_argument("token ID out of range");
    if (position >= context_) throw std::invalid_argument("the context is full");
    if (position < 0 || position > length_) throw std::invalid_argument("position out of range");

    const std::size_t dim = c.dim;
    std::copy_n(w.token_embedding + static_cast<std::size_t>(token) * dim, dim, x_.data());
    for (int layer = 0; layer < c.n_layers; ++layer) {
        attention(layer, position);
        feed_forward(layer);
    }
    length_ = position + 1;
    if (!need_logits) return {};

    rmsnorm(normed_.data(), x_.data(), w.final_norm, dim, c.norm_eps);
    matmul(logits_.data(), w.output, normed_.data(), c.vocab_size, dim);
    return logits_;
}

// x += wo(heads(norm(x)))
void Decoder::attention(int layer, int position) {
    const ModelConfig& c = model_->config();
    const ModelWeights& w = model_->weights();
    const std::size_t l = layer, dim = c.dim;
    const std::size_t head_dim = c.head_dim(), kv_dim = c.kv_dim();
    const std::size_t n_heads = c.n_heads, n_kv_heads = c.n_kv_heads;
    const std::size_t heads_per_kv = n_heads / n_kv_heads;
    const std::size_t n_keys = static_cast<std::size_t>(position) + 1;

    float* layer_keys = &keys_[l * context_ * kv_dim];
    float* layer_values = &values_[l * context_ * kv_dim];
    float* key = layer_keys + position * kv_dim;
    float* value = layer_values + position * kv_dim;

    rmsnorm(normed_.data(), x_.data(), w.attention_norm + l * dim, dim, c.norm_eps);
    matmul(query_.data(), w.wq + l * dim * dim, normed_.data(), dim, dim);
    matmul(key, w.wk + l * kv_dim * dim, normed_.data(), kv_dim, dim);
    matmul(value, w.wv + l * kv_dim * dim, normed_.data(), kv_dim, dim);

    // Keys are stored already rotated, because their position never changes.
    for (std::size_t h = 0; h < n_heads; ++h)
        rope(&query_[h * head_dim], head_dim, position, c.rope_theta);
    for (std::size_t h = 0; h < n_kv_heads; ++h)
        rope(key + h * head_dim, head_dim, position, c.rope_theta);

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::fill(heads_out_.begin(), heads_out_.end(), 0.0f);
    for (std::size_t h = 0; h < n_heads; ++h) {
        const std::size_t kv_offset = h / heads_per_kv * head_dim;
        const float* query = &query_[h * head_dim];
        for (std::size_t s = 0; s < n_keys; ++s) {
            float score;
            matmul(&score, layer_keys + s * kv_dim + kv_offset, query, 1, head_dim);
            scores_[s] = score * scale;
        }
        softmax(scores_.data(), n_keys);

        float* out = &heads_out_[h * head_dim];
        for (std::size_t s = 0; s < n_keys; ++s) {
            const float* v = layer_values + s * kv_dim + kv_offset;
            for (std::size_t i = 0; i < head_dim; ++i) out[i] += scores_[s] * v[i];
        }
    }

    matmul(out_.data(), w.wo + l * dim * dim, heads_out_.data(), dim, dim);
    for (std::size_t i = 0; i < dim; ++i) x_[i] += out_[i];
}

// SwiGLU: x += w2(silu(w1(norm(x))) * w3(norm(x)))
void Decoder::feed_forward(int layer) {
    const ModelConfig& c = model_->config();
    const ModelWeights& w = model_->weights();
    const std::size_t l = layer, dim = c.dim, hidden = c.hidden_dim;

    rmsnorm(normed_.data(), x_.data(), w.ffn_norm + l * dim, dim, c.norm_eps);
    matmul(gate_.data(), w.w1 + l * hidden * dim, normed_.data(), hidden, dim);
    matmul(up_.data(), w.w3 + l * hidden * dim, normed_.data(), hidden, dim);
    for (std::size_t i = 0; i < hidden; ++i) gate_[i] = silu(gate_[i]) * up_[i];
    matmul(out_.data(), w.w2 + l * dim * hidden, gate_.data(), dim, hidden);
    for (std::size_t i = 0; i < dim; ++i) x_[i] += out_[i];
}
