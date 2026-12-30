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
// For light work on each token. Batches this small, and so generation, use one thread.
constexpr std::size_t kTokensPerChunk = 4;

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
      new_keys_(batch_floats(model.config().kv_dim())),
      new_values_(batch_floats(model.config().kv_dim())),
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
    matmul({{logits_.data(), &model_->weights().output}}, normed_.data(), 1);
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

// out[n, w.rows] = x[n, w.cols] * transpose(w), for each product
void Decoder::matmul(std::initializer_list<Product> products, const float* x, std::size_t n) {
    const std::size_t cols = products.begin()->w->cols;
    std::size_t total_rows = 0;
    bool quantized = false;
    for (const Product& p : products) {
        total_rows += p.w->rows;
        quantized = quantized || p.w->type != WeightType::f32;
    }
    if (quantized) {
        input_.resize(n, cols);
        pool_->parallel_for(n, 1, [&](std::size_t begin, std::size_t end) {
            for (std::size_t t = begin; t < end; ++t) input_.set_avx2(t, x + t * cols);
        });
    }

    // Several chunks per thread, so that a slow core holding the last one costs little.
    // Each chunk belongs to one matrix, and is a multiple of both kernels' group sizes.
    constexpr std::size_t kStep = kBlockRows * kQuantRows;
    const std::size_t n_chunks = static_cast<std::size_t>(pool_->size()) * kChunksPerThread;
    const std::size_t chunk = (total_rows / (n_chunks * kStep) + 1) * kStep;
    const auto chunks_in = [&](const Product& p) { return (p.w->rows + chunk - 1) / chunk; };
    std::size_t all_chunks = 0;
    for (const Product& p : products) all_chunks += chunks_in(p);

    pool_->parallel_for(all_chunks, 1, [&](std::size_t i, std::size_t) {
        const Product* p = products.begin();
        for (; i >= chunks_in(*p); ++p) i -= chunks_in(*p);
        const Matrix& w = *p->w;
        const std::size_t begin = i * chunk, rows = std::min(chunk, w.rows - begin);
        if (w.type == WeightType::f32) {
            matmul_batch_avx2(p->out + begin, w.rows, w.f32() + begin * cols, x, n, rows, cols);
        } else {
            matmul_quantized_avx2(p->out + begin, w.rows, w.type, w.row(begin), input_, n, rows, cols,
                                  vnni_);
        }
    });
}

void Decoder::rmsnorm(float* out, const float* x, const float* weight, std::size_t n) {
    const std::size_t dim = model_->config().dim;
    pool_->parallel_for(n, kTokensPerChunk, [&](std::size_t begin, std::size_t end) {
        for (std::size_t t = begin; t < end; ++t) {
            rmsnorm_avx2(out + t * dim, x + t * dim, weight, dim, model_->config().norm_eps);
        }
    });
}

void Decoder::add_to_x(std::size_t n) {
    const std::size_t dim = model_->config().dim;
    pool_->parallel_for(n, kTokensPerChunk, [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin * dim; i < end * dim; ++i) x_[i] += out_[i];
    });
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

    rmsnorm(normed_.data(), x_.data(), w.attention_norm, n);
    matmul({{query_.data(), &w.wq}, {new_keys_.data(), &w.wk}, {new_values_.data(), &w.wv}}, normed_.data(), n);

    // Keys are stored already rotated, because their position never changes.
    pool_->parallel_for(n, kTokensPerChunk, [&](std::size_t begin, std::size_t end) {
        for (std::size_t t = begin; t < end; ++t) {
            for (std::size_t h = 0; h < n_heads; ++h)
                rotate(&query_[t * dim + h * head_dim], &angles_[t * head_dim], head_dim);
            for (std::size_t h = 0; h < n_kv_heads; ++h) {
                float* key = &new_keys_[t * kv_dim + h * head_dim];
                rotate(key, &angles_[t * head_dim], head_dim);
                const std::size_t row = (h * context_ + position + t) * head_dim;
                std::copy_n(key, head_dim, layer_keys + row);
                std::copy_n(&new_values_[t * kv_dim + h * head_dim], head_dim, layer_values + row);
            }
        }
    });

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    pool_->parallel_for(n * n_heads, 1, [&](std::size_t begin, std::size_t end) {
        thread_local std::vector<float> scores;
        for (std::size_t i = begin; i < end; ++i) {
            const std::size_t t = i / n_heads, h = i % n_heads;
            const std::size_t first_row = h / heads_per_kv * context_ * head_dim;
            const std::size_t n_keys = position + t + 1;  // causal: itself and earlier tokens
            scores.resize(n_keys);
            attend_avx2(&heads_out_[t * dim + h * head_dim], scores.data(),
                        &query_[t * dim + h * head_dim], layer_keys + first_row,
                        layer_values + first_row, head_dim, n_keys, head_dim, scale);
        }
    });

    matmul({{out_.data(), &w.wo}}, heads_out_.data(), n);
    add_to_x(n);
}

// SwiGLU: x += w2(silu(w1(norm(x))) * w3(norm(x)))
void Decoder::feed_forward(int layer, std::size_t n) {
    const ModelConfig& c = model_->config();
    const LayerWeights& w = model_->weights().layers[layer];
    const std::size_t hidden = c.hidden_dim;

    rmsnorm(normed_.data(), x_.data(), w.ffn_norm, n);
    matmul({{gate_.data(), &w.w1}, {up_.data(), &w.w3}}, normed_.data(), n);
    pool_->parallel_for(n * hidden, 512, [&](std::size_t begin, std::size_t end) {
        silu_gate_avx2(&gate_[begin], &up_[begin], end - begin);
    });
    matmul({{out_.data(), &w.w2}}, gate_.data(), n);
    add_to_x(n);
}
