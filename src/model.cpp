#include "model.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr std::size_t kHeaderInts = 7;
constexpr std::size_t kHeaderBytes = kHeaderInts * sizeof(std::int32_t);

[[noreturn]] void invalid(const std::string& reason) {
    throw std::runtime_error("invalid model file: " + reason);
}

// The upper limits are far above any real model, and keep the size
// calculation from overflowing 64 bits.
int check_range(const char* name, std::int64_t value, std::int64_t max) {
    if (value < 1 || value > max) {
        invalid(std::string(name) + " is " + std::to_string(value) + ", expected 1 to " +
                std::to_string(max));
    }
    return static_cast<int>(value);
}

ModelConfig parse_header(const MmapFile& file) {
    if (file.size() < kHeaderBytes) {
        invalid("only " + std::to_string(file.size()) + " bytes, too short for the header");
    }
    std::int32_t h[kHeaderInts];
    std::memcpy(h, file.data(), kHeaderBytes);

    ModelConfig c;
    c.dim = check_range("dim", h[0], 1 << 16);
    c.hidden_dim = check_range("hidden_dim", h[1], 1 << 20);
    c.n_layers = check_range("n_layers", h[2], 1 << 10);
    c.n_heads = check_range("n_heads", h[3], 1 << 16);
    c.n_kv_heads = check_range("n_kv_heads", h[4], 1 << 16);
    // A negative vocab_size means the output matrix is stored separately.
    const std::int64_t vocab = h[5];
    c.shared_output = vocab >= 0;
    c.vocab_size = check_range("vocab_size", vocab < 0 ? -vocab : vocab, 1 << 24);
    c.max_seq_len = check_range("max_seq_len", h[6], 1 << 24);

    if (c.dim % c.n_heads != 0) invalid("dim is not a multiple of n_heads");
    if (c.n_heads % c.n_kv_heads != 0) invalid("n_heads is not a multiple of n_kv_heads");
    if (c.head_dim() % 2 != 0) invalid("head size is odd, but RoPE needs pairs");
    return c;
}

// The one description of the file layout. Calls visit(pointer, float_count)
// for each tensor in file order; unused tensors have a null pointer.
template <typename Visit>
void for_each_tensor(const ModelConfig& c, ModelWeights& w, Visit visit) {
    using U = std::uint64_t;
    const U dim = c.dim, hidden = c.hidden_dim, layers = c.n_layers;
    const U kv_dim = c.kv_dim(), vocab = c.vocab_size;
    const U rope_table = U(c.max_seq_len) * U(c.head_dim() / 2);

    visit(&w.token_embedding, vocab * dim);
    visit(&w.attention_norm, layers * dim);
    visit(&w.wq, layers * dim * dim);
    visit(&w.wk, layers * kv_dim * dim);
    visit(&w.wv, layers * kv_dim * dim);
    visit(&w.wo, layers * dim * dim);
    visit(&w.ffn_norm, layers * dim);
    visit(&w.w1, layers * hidden * dim);
    visit(&w.w2, layers * dim * hidden);
    visit(&w.w3, layers * hidden * dim);
    visit(&w.final_norm, dim);
    visit(nullptr, rope_table);  // cosines, unused
    visit(nullptr, rope_table);  // sines, unused
    if (!c.shared_output) visit(&w.output, vocab * dim);
}

}  // namespace

std::uint64_t llama2c_file_size(const ModelConfig& config) {
    ModelWeights unused;
    std::uint64_t floats = 0;
    for_each_tensor(config, unused, [&](const float**, std::uint64_t n) { floats += n; });
    return kHeaderBytes + floats * sizeof(float);
}

Model Model::load_llama2c(const std::filesystem::path& path) {
    MmapFile file(path);
    const ModelConfig config = parse_header(file);

    const std::uint64_t expected = llama2c_file_size(config);
    if (file.size() != expected) {
        invalid(std::string(file.size() < expected ? "truncated" : "too large") +
                ": the header implies " + std::to_string(expected) + " bytes, but the file has " +
                std::to_string(file.size()));
    }

    // Safe to form these pointers now that the size is known to match. The
    // mapping is page-aligned and the header is 28 bytes, so floats are aligned.
    ModelWeights weights;
    const float* next = reinterpret_cast<const float*>(file.data() + kHeaderBytes);
    for_each_tensor(config, weights, [&](const float** tensor, std::uint64_t n) {
        if (tensor != nullptr) *tensor = next;
        next += n;
    });
    if (config.shared_output) weights.output = weights.token_embedding;

    return Model(std::move(file), config, weights);
}

Model::Model(MmapFile file, const ModelConfig& config, const ModelWeights& weights)
    : file_(std::move(file)), config_(config), weights_(weights) {}
