#include "forward.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "kernels.h"

namespace {

using std::size_t;
using Buffer = std::vector<float>;

// Applies w to each of n_tokens row vectors.
Buffer matmul_each(const Matrix& w, const Buffer& x, size_t n_tokens) {
    Buffer out(n_tokens * w.rows);
    QuantizedInput input;
    if (w.type != WeightType::f32) input.resize(1, w.cols);
    for (size_t t = 0; t < n_tokens; ++t) {
        if (w.type == WeightType::f32) {
            matmul(&out[t * w.rows], w.f32(), &x[t * w.cols], w.rows, w.cols);
            continue;
        }
        input.set(0, &x[t * w.cols]);
        for (size_t r = 0; r < w.rows; ++r) {
            out[t * w.rows + r] = dot_quantized(w.type, w.row(r), input, 0, w.cols);
        }
    }
    return out;
}

Buffer rmsnorm_each(const Buffer& x, const float* weight, size_t n_tokens, size_t dim, float eps) {
    Buffer out(x.size());
    for (size_t t = 0; t < n_tokens; ++t) rmsnorm(&out[t * dim], &x[t * dim], weight, dim, eps);
    return out;
}

// Rotates every head of every token by the token's position.
void rope_each(Buffer& x, size_t n_tokens, size_t n_heads, size_t head_dim, float theta) {
    for (size_t t = 0; t < n_tokens; ++t)
        for (size_t h = 0; h < n_heads; ++h)
            rope(&x[(t * n_heads + h) * head_dim], head_dim, t, theta);
}

void add_to(Buffer& x, const Buffer& y) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
}

}  // namespace

std::vector<float> forward(const Model& model, std::span<const int> tokens,
                           Logits which, const StepObserver& observe) {
    const ModelConfig& c = model.config();
    const ModelWeights& w = model.weights();
    const size_t n = tokens.size();
    const size_t dim = c.dim;
    const size_t n_heads = c.n_heads, n_kv_heads = c.n_kv_heads;
    const size_t head_dim = c.head_dim(), kv_dim = c.kv_dim();
    const size_t heads_per_kv = n_heads / n_kv_heads;

    if (n == 0) throw std::invalid_argument("no tokens to process");
    if (n > static_cast<size_t>(c.max_seq_len)) {
        throw std::invalid_argument("sequence is longer than the model's context");
    }
    for (const int id : tokens) {
        if (id < 0 || id >= c.vocab_size) throw std::invalid_argument("token ID out of range");
    }

    const auto emit = [&](const std::string& name, const Buffer& values) {
        if (observe) observe(name, values);
    };

    Buffer x(n * dim);
    for (size_t t = 0; t < n; ++t) {
        dequantize_row(w.token_embedding.type, &x[t * dim], w.token_embedding.row(tokens[t]), dim);
    }
    emit("embedding", x);

    for (size_t layer = 0; layer < static_cast<size_t>(c.n_layers); ++layer) {
        const LayerWeights& l = w.layers[layer];
        const std::string prefix = "layers." + std::to_string(layer) + ".";

        // Attention: x += wo(heads(norm(x)))
        const Buffer attn_in = rmsnorm_each(x, l.attention_norm, n, dim, c.norm_eps);
        emit(prefix + "attention_norm", attn_in);

        Buffer q = matmul_each(l.wq, attn_in, n);
        emit(prefix + "q", q);
        Buffer k = matmul_each(l.wk, attn_in, n);
        emit(prefix + "k", k);
        const Buffer v = matmul_each(l.wv, attn_in, n);
        emit(prefix + "v", v);

        rope_each(q, n, n_heads, head_dim, c.rope_theta);
        emit(prefix + "q_rope", q);
        rope_each(k, n, n_kv_heads, head_dim, c.rope_theta);
        emit(prefix + "k_rope", k);

        // [head, query position, key position]. Positions after the query stay 0.
        Buffer att(n_heads * n * n);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (size_t h = 0; h < n_heads; ++h) {
            const size_t kv_h = h / heads_per_kv;
            for (size_t t = 0; t < n; ++t) {
                const float* query = &q[t * dim + h * head_dim];
                for (size_t s = 0; s <= t; ++s) {  // causal: only earlier tokens and itself
                    float score = 0.0f;
                    matmul(&score, &k[s * kv_dim + kv_h * head_dim], query, 1, head_dim);
                    att[(h * n + t) * n + s] = score * scale;
                }
            }
        }
        emit(prefix + "scores", att);

        for (size_t h = 0; h < n_heads; ++h)
            for (size_t t = 0; t < n; ++t) softmax(&att[(h * n + t) * n], t + 1);
        emit(prefix + "attention_weights", att);

        Buffer heads_out(n * dim);
        for (size_t h = 0; h < n_heads; ++h) {
            const size_t kv_h = h / heads_per_kv;
            for (size_t t = 0; t < n; ++t) {
                float* out = &heads_out[t * dim + h * head_dim];
                for (size_t s = 0; s <= t; ++s) {
                    const float weight = att[(h * n + t) * n + s];
                    const float* value = &v[s * kv_dim + kv_h * head_dim];
                    for (size_t i = 0; i < head_dim; ++i) out[i] += weight * value[i];
                }
            }
        }
        emit(prefix + "heads_out", heads_out);

        const Buffer attn_out = matmul_each(l.wo, heads_out, n);
        emit(prefix + "attention_out", attn_out);
        add_to(x, attn_out);
        emit(prefix + "after_attention", x);

        // Feed-forward (SwiGLU): x += w2(silu(w1(norm(x))) * w3(norm(x)))
        const Buffer ffn_in = rmsnorm_each(x, l.ffn_norm, n, dim, c.norm_eps);
        emit(prefix + "ffn_norm", ffn_in);
        Buffer gated = matmul_each(l.w1, ffn_in, n);
        emit(prefix + "w1", gated);
        const Buffer up = matmul_each(l.w3, ffn_in, n);
        emit(prefix + "w3", up);
        for (size_t i = 0; i < gated.size(); ++i) gated[i] = silu(gated[i]) * up[i];
        emit(prefix + "gated", gated);
        const Buffer ffn_out = matmul_each(l.w2, gated, n);
        emit(prefix + "ffn_out", ffn_out);
        add_to(x, ffn_out);
        emit(prefix + "output", x);
    }

    x = rmsnorm_each(x, w.final_norm, n, dim, c.norm_eps);
    emit("final_norm", x);
    if (which == Logits::last) x.erase(x.begin(), x.end() - static_cast<std::ptrdiff_t>(dim));
    Buffer logits = matmul_each(w.output, x, x.size() / dim);
    emit("logits", logits);
    return logits;
}
