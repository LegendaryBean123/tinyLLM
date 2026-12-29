#pragma once

#include <cstdint>
#include <filesystem>

#include "mmap_file.h"

struct ModelConfig {
    int dim = 0;
    int hidden_dim = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int vocab_size = 0;
    int max_seq_len = 0;
    bool shared_output = true;  // the output matrix is the token embeddings

    // Not stored in llama2.c files; these are what its models use.
    float rope_theta = 10000.0f;
    float norm_eps = 1e-5f;

    int head_dim() const { return dim / n_heads; }
    int kv_dim() const { return head_dim() * n_kv_heads; }
};

// Pointers into the mapped file. Matrices are row-major, [rows, columns].
// Per-layer tensors hold all layers back to back.
struct ModelWeights {
    const float* token_embedding = nullptr;  // [vocab_size, dim]
    const float* attention_norm = nullptr;   // [n_layers, dim]
    const float* wq = nullptr;               // [n_layers, dim, dim]
    const float* wk = nullptr;               // [n_layers, kv_dim, dim]
    const float* wv = nullptr;               // [n_layers, kv_dim, dim]
    const float* wo = nullptr;               // [n_layers, dim, dim]
    const float* ffn_norm = nullptr;         // [n_layers, dim]
    const float* w1 = nullptr;               // [n_layers, hidden_dim, dim]
    const float* w2 = nullptr;               // [n_layers, dim, hidden_dim]
    const float* w3 = nullptr;               // [n_layers, hidden_dim, dim]
    const float* final_norm = nullptr;       // [dim]
    const float* output = nullptr;           // [vocab_size, dim]
};

// The exact size in bytes of a llama2.c file with this (valid) config.
std::uint64_t llama2c_file_size(const ModelConfig& config);

class Model {
public:
    // Loads a llama2.c .bin file without copying the weights. Throws
    // std::runtime_error if the header is invalid or the size doesn't match it.
    static Model load_llama2c(const std::filesystem::path& path);

    const ModelConfig& config() const { return config_; }
    const ModelWeights& weights() const { return weights_; }
    std::uint64_t file_size() const { return file_.size(); }

private:
    Model(MmapFile file, const ModelConfig& config, const ModelWeights& weights);

    MmapFile file_;
    ModelConfig config_;
    ModelWeights weights_;
};
