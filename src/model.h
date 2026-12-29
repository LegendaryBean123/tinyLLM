#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "mmap_file.h"
#include "quant.h"

struct ModelConfig {
    int dim = 0;
    int hidden_dim = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int vocab_size = 0;
    int max_seq_len = 0;
    bool shared_output = true;  // the output matrix is the token embeddings

    // Not stored in the file; these are what the stories models use.
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;

    int head_dim() const { return dim / n_heads; }
    int kv_dim() const { return head_dim() * n_kv_heads; }
};

// A row-major weight matrix inside the mapped file. Each matrix has its own type.
struct Matrix {
    const std::byte* data = nullptr;
    WeightType type = WeightType::f32;
    std::size_t rows = 0, cols = 0;

    const std::byte* row(std::size_t r) const { return data + r * row_bytes(type, cols); }
    const float* f32() const { return reinterpret_cast<const float*>(data); }  // if fp32
};

struct LayerWeights {
    const float* attention_norm = nullptr;  // [dim]
    Matrix wq;                              // [dim, dim]
    Matrix wk;                              // [kv_dim, dim]
    Matrix wv;                              // [kv_dim, dim]
    Matrix wo;                              // [dim, dim]
    const float* ffn_norm = nullptr;        // [dim]
    Matrix w1;                              // [hidden_dim, dim]
    Matrix w2;                              // [dim, hidden_dim]
    Matrix w3;                              // [hidden_dim, dim]
};

struct ModelWeights {
    Matrix token_embedding;  // [vocab_size, dim]
    std::vector<LayerWeights> layers;
    const float* final_norm = nullptr;  // [dim]
    Matrix output;                      // [vocab_size, dim]
};

// The exact size in bytes of a llama2.c file with this (valid) config.
std::uint64_t llama2c_file_size(const ModelConfig& config);

class Model {
public:
    // Loads a llama2.c .bin file or one written by quantize_model, without copying
    // the weights. Throws std::runtime_error if the header is invalid or the size
    // doesn't match it.
    static Model load(const std::filesystem::path& path);

    const ModelConfig& config() const { return config_; }
    const ModelWeights& weights() const { return weights_; }
    std::uint64_t file_size() const { return file_.size(); }

private:
    Model(MmapFile file, const ModelConfig& config, ModelWeights weights);

    MmapFile file_;
    ModelConfig config_;
    ModelWeights weights_;
};

// Writes a quantized copy of an fp32 model. Norms stay fp32. `embedding_type` is for
// the token embeddings and the output matrix. Throws std::runtime_error if the model
// is already quantized, if a row isn't a multiple of 32 long, or if writing fails.
void quantize_model(const Model& model, const std::filesystem::path& path, WeightType type,
                    WeightType embedding_type);
