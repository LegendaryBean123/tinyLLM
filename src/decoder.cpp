#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "cpu_info.h"
#include "kernels.h"
#include "kernels_avx2.h"
#include "quant_avx2.h"

namespace {

constexpr std::size_t kChunksPerThread = 4;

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

std::size_t batch_floats(int width) {
    return static_cast<std::size_t>(Decoder::kMaxBatch) * static_cast<std::size_t>(width);
}

}  // namespace

Decoder::Decoder(const Model& model, ThreadPool& pool, int context)
    : model_(&model),
      pool_(&pool),
      context_(checked_context(model, context)),
      keys_(cache_floats(model.config(), context_)),
      values_(cache_floats(model.config(), context_)),
      x_(batch_floats(model.config().dim)),
      normed_(batch_floats(model.config().dim)),
      out_(batch_floats(model.config().dim)),
      query_(batch_floats(model.config().dim)),
      heads_out_(batch_floats(model.config().dim)),
      angles_(batch_floats(model.config().head_dim())),
      gate_(batch_floats(model.config().hidden_dim)),
      up_(batch_floats(model.config().hidden_dim)),
      logits_(model.config().vocab_size),
      vnni_(detect_cpu_features().avx_vnni) {}

std::span<const float> Decoder::forward(int token, int position) {
    return prefill({&token, 1}, position);
}

std::span<const float> Decoder::prefill(std::span<const int> tokens, int position) {
    const ModelConfig& c = model_->config();
    if (tokens.empty()) throw std::invalid_argument("no tokens to process");
    if (position < 0 || position > length_) throw std::invalid_argument("position out of range");
    if (tokens.size() > static_cast<std::size_t>(context_ - position)) {
        throw std::invalid_argument("the context is full");
    }
    for (const int token : tokens) {
        if (token < 0 || token >= c.vocab_size) throw std::invalid_argument("token ID out of range");
    }

    std::size_t n = 0;  // size of the latest batch
    for (std::size_t done = 0; done < tokens.size(); done += n) {
        n = std::min<std::size_t>(kMaxBatch, tokens.size() - done);
        run_layers(tokens.subspan(done, n), position + static_cast<int>(done));
    }
    length_ = position + static_cast<int>(tokens.size());

    // Only the last token's logits are needed.
    const std::size_t dim = c.dim;
    rmsnorm(normed_.data(), &x_[(n - 1) * dim], model_->weights().final_norm, 1);
    matmul(logits_.data(), model_->weights().output, normed_.data(), 1);
    return logits_;
}

void Decoder::run_layers(std::span<const int> tokens, int position) {
    const std::size_t dim = model_->config().dim;
    const Matrix& embedding = model_->weights().token_embedding;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        dequantize_row(embedding.type, &x_[t * dim], embedding.row(tokens[t]), dim);
    }
    const std::size_t head_dim = model_->config().head_dim();
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        rope_angles(&angles_[t * head_dim], head_dim, position + t, model_->config().rope_theta);
    }
    for (int layer = 0; layer < model_->config().n_layers; ++layer) {
        attention(layer, position, tokens.size());
        feed_forward(layer, tokens.size());
    }
}

// out[n, w.rows] = x[n, w.cols] * transpose(w)
void Decoder::matmul(float* out, const Matrix& w, const float* x, std::size_t n) {
    // Several chunks per thread, so that a slow core holding the last one costs little.
    const std::size_t n_chunks = static_cast<std::size_t>(pool_->size()) * kChunksPerThread;
    const std::size_t chunk = (w.rows / (n_chunks * kBlockRows) + 1) * kBlockRows;
    if (w.type == WeightType::f32) {
        pool_->parallel_for(w.rows, chunk, [&](std::size_t begin, std::size_t end) {
            matmul_batch_avx2(out + begin, w.rows, w.f32() + begin * w.cols, x, n, end - begin,
                              w.cols);
        });
        return;
    }
    input_.resize(n, w.cols);
    pool_->parallel_for(n, 1, [&](std::size_t begin, std::size_t end) {
        for (std::size_t t = begin; t < end; ++t) input_.set_avx2(t, x + t * w.cols);
    });
    pool_->parallel_for(w.rows, chunk, [&](std::size_t begin, std::size_t end) {
        matmul_quantized_avx2(out + begin, w.rows, w.type, w.row(begin), input_, n, end - begin,
                              w.cols, vnni_);
    });
}

void Decoder::rmsnorm(float* out, const float* x, const float* weight, std::size_t n) {
    const std::size_t dim = model_->config().dim;
    for (std::size_t t = 0; t < n; ++t) {
        ::rmsnorm(out + t * dim, x + t * dim, weight, dim, model_->config().norm_eps);
    }
}

// x += wo(heads(norm(x)))
void Decoder::attention(int layer, std::size_t position, std::size_t n) {
    const ModelConfig& c = model_->config();
    const LayerWeights& w = model_->weights().layers[layer];
    const std::size_t l = layer, dim = c.dim;
    const std::size_t head_dim = c.head_dim(), kv_dim = c.kv_dim();
    const std::size_t n_heads = c.n_heads, n_kv_heads = c.n_kv_heads;
    const std::size_t heads_per_kv = n_heads / n_kv_heads;

    float* layer_keys = &keys_[l * context_ * kv_dim];
    float* layer_values = &values_[l * context_ * kv_dim];
    float* new_keys = layer_keys + position * kv_dim;
    float* new_values = layer_values + position * kv_dim;

    rmsnorm(normed_.data(), x_.data(), w.attention_norm, n);
    matmul(query_.data(), w.wq, normed_.data(), n);
    matmul(new_keys, w.wk, normed_.data(), n);
    matmul(new_values, w.wv, normed_.data(), n);

    // Keys are stored already rotated, because their position never changes.
    for (std::size_t t = 0; t < n; ++t) {
        for (std::size_t h = 0; h < n_heads; ++h)
            rotate(&query_[t * dim + h * head_dim], &angles_[t * head_dim], head_dim);
        for (std::size_t h = 0; h < n_kv_heads; ++h)
            rotate(new_keys + t * kv_dim + h * head_dim, &angles_[t * head_dim], head_dim);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::fill_n(heads_out_.begin(), n * dim, 0.0f);
    pool_->parallel_for(n * n_heads, 1, [&](std::size_t begin, std::size_t end) {
        thread_local std::vector<float> scores;
        for (std::size_t i = begin; i < end; ++i) {
            const std::size_t t = i / n_heads, h = i % n_heads;
            const std::size_t kv_offset = h / heads_per_kv * head_dim;
            const std::size_t n_keys = position + t + 1;  // causal: itself and earlier tokens
            const float* query = &query_[t * dim + h * head_dim];
            scores.resize(n_keys);
            for (std::size_t s = 0; s < n_keys; ++s) {
                scores[s] = dot_avx2(layer_keys + s * kv_dim + kv_offset, query, head_dim) * scale;
            }
            softmax(scores.data(), n_keys);

            float* out = &heads_out_[t * dim + h * head_dim];
            for (std::size_t s = 0; s < n_keys; ++s) {
                const float weight = scores[s];
                const float* value = layer_values + s * kv_dim + kv_offset;
                for (std::size_t j = 0; j < head_dim; ++j) out[j] += weight * value[j];
            }
        }
    });

    matmul(out_.data(), w.wo, heads_out_.data(), n);
    for (std::size_t i = 0; i < n * dim; ++i) x_[i] += out_[i];
}

// SwiGLU: x += w2(silu(w1(norm(x))) * w3(norm(x)))
void Decoder::feed_forward(int layer, std::size_t n) {
    const ModelConfig& c = model_->config();
    const LayerWeights& w = model_->weights().layers[layer];
    const std::size_t dim = c.dim, hidden = c.hidden_dim;

    rmsnorm(normed_.data(), x_.data(), w.ffn_norm, n);
    matmul(gate_.data(), w.w1, normed_.data(), n);
    matmul(up_.data(), w.w3, normed_.data(), n);
    pool_->parallel_for(n * hidden, 512, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) gate_[i] = silu(gate_[i]) * up_[i];
    });
    matmul(out_.data(), w.w2, gate_.data(), n);
    for (std::size_t i = 0; i < n * dim; ++i) x_[i] += out_[i];
}
