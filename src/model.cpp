#include "model.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr std::size_t kHeaderInts = 7;
constexpr std::size_t kHeaderBytes = kHeaderInts * sizeof(std::int32_t);

// Quantized files: this struct, then the tensors in the order of layout_quantized,
// each starting at a multiple of kAlignment.
struct QuantizedHeader {
    char magic[4];
    std::int32_t version;
    std::int32_t config[kHeaderInts];  // as in llama2.c files
    std::int32_t type, embedding_type;
};
constexpr char kMagic[4] = {'T', 'L', 'L', 'M'};
constexpr std::int32_t kVersion = 1;
constexpr std::uint64_t kAlignment = 32;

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

ModelConfig parse_config(const std::int32_t* h) {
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

template <typename T>
T read_header(const MmapFile& file) {
    if (file.size() < sizeof(T)) {
        invalid("only " + std::to_string(file.size()) + " bytes, too short for the header");
    }
    T header;
    std::memcpy(&header, file.data(), sizeof(T));
    return header;
}

// Hands out consecutive parts of the file. With no base address it only adds up
// the size, so the same layout code gives the expected size and the pointers.
class Cursor {
public:
    Cursor(const std::byte* base, std::uint64_t position, std::uint64_t alignment)
        : base_(base), position_(position), alignment_(alignment) {}

    const std::byte* take(std::uint64_t bytes) {
        position_ = (position_ + alignment_ - 1) / alignment_ * alignment_;
        const std::byte* p = base_ == nullptr ? nullptr : base_ + position_;
        position_ += bytes;
        return p;
    }
    void take(const float*& out, std::uint64_t n) {
        out = reinterpret_cast<const float*>(take(n * sizeof(float)));
    }
    void take(Matrix& out, WeightType type, std::uint64_t rows, std::uint64_t cols) {
        out = {take(rows * row_bytes(type, cols)), type, rows, cols};
    }
    std::uint64_t position() const { return position_; }

private:
    const std::byte* base_;
    std::uint64_t position_, alignment_;
};

// llama2.c files hold each kind of tensor for all layers together.
ModelWeights layout_llama2c(const ModelConfig& c, Cursor& file) {
    const std::uint64_t dim = c.dim, hidden = c.hidden_dim, kv_dim = c.kv_dim();
    const std::uint64_t rope_table = std::uint64_t(c.max_seq_len) * (c.head_dim() / 2);
    constexpr WeightType f32 = WeightType::f32;

    ModelWeights w;
    w.layers.resize(c.n_layers);
    file.take(w.token_embedding, f32, c.vocab_size, dim);
    for (LayerWeights& l : w.layers) file.take(l.attention_norm, dim);
    for (LayerWeights& l : w.layers) file.take(l.wq, f32, dim, dim);
    for (LayerWeights& l : w.layers) file.take(l.wk, f32, kv_dim, dim);
    for (LayerWeights& l : w.layers) file.take(l.wv, f32, kv_dim, dim);
    for (LayerWeights& l : w.layers) file.take(l.wo, f32, dim, dim);
    for (LayerWeights& l : w.layers) file.take(l.ffn_norm, dim);
    for (LayerWeights& l : w.layers) file.take(l.w1, f32, hidden, dim);
    for (LayerWeights& l : w.layers) file.take(l.w2, f32, dim, hidden);
    for (LayerWeights& l : w.layers) file.take(l.w3, f32, hidden, dim);
    file.take(w.final_norm, dim);
    file.take(2 * rope_table * sizeof(float));  // cosines and sines, unused
    if (c.shared_output) {
        w.output = w.token_embedding;
    } else {
        file.take(w.output, f32, c.vocab_size, dim);
    }
    return w;
}

// Our quantized files keep each layer together. quantize_model writes this order.
ModelWeights layout_quantized(const ModelConfig& c, WeightType type, WeightType embedding_type,
                              Cursor& file) {
    const std::uint64_t dim = c.dim, hidden = c.hidden_dim, kv_dim = c.kv_dim();
    ModelWeights w;
    w.layers.resize(c.n_layers);
    file.take(w.token_embedding, embedding_type, c.vocab_size, dim);
    for (LayerWeights& l : w.layers) {
        file.take(l.attention_norm, dim);
        file.take(l.wq, type, dim, dim);
        file.take(l.wk, type, kv_dim, dim);
        file.take(l.wv, type, kv_dim, dim);
        file.take(l.wo, type, dim, dim);
        file.take(l.ffn_norm, dim);
        file.take(l.w1, type, hidden, dim);
        file.take(l.w2, type, dim, hidden);
        file.take(l.w3, type, hidden, dim);
    }
    file.take(w.final_norm, dim);
    if (c.shared_output) {
        w.output = w.token_embedding;
    } else {
        file.take(w.output, embedding_type, c.vocab_size, dim);
    }
    return w;
}

// Lays the file out twice: first to check its size, and only then with pointers.
template <typename Layout>
ModelWeights map_weights(const MmapFile& file, std::uint64_t start, std::uint64_t alignment,
                         Layout layout) {
    Cursor sizes(nullptr, start, alignment);
    layout(sizes);
    if (file.size() != sizes.position()) {
        invalid(std::string(file.size() < sizes.position() ? "truncated" : "too large") +
                ": the header implies " + std::to_string(sizes.position()) +
                " bytes, but the file has " + std::to_string(file.size()));
    }
    Cursor pointers(file.data(), start, alignment);
    return layout(pointers);
}

bool is_quantized(WeightType type) {
    return type == WeightType::q8_0 || type == WeightType::q4_0;
}

}  // namespace

std::uint64_t llama2c_file_size(const ModelConfig& config) {
    Cursor sizes(nullptr, kHeaderBytes, 1);
    layout_llama2c(config, sizes);
    return sizes.position();
}

Model Model::load(const std::filesystem::path& path) {
    MmapFile file(path);
    ModelConfig config;
    ModelWeights weights;
    if (file.size() >= sizeof kMagic && std::memcmp(file.data(), kMagic, sizeof kMagic) == 0) {
        const auto header = read_header<QuantizedHeader>(file);
        if (header.version != kVersion) invalid("unsupported version");
        config = parse_config(header.config);
        const auto type = static_cast<WeightType>(header.type);
        const auto embedding_type = static_cast<WeightType>(header.embedding_type);
        if (!is_quantized(type) || !is_quantized(embedding_type)) invalid("unknown weight type");
        if (config.dim % kQuantBlock != 0 || config.hidden_dim % kQuantBlock != 0) {
            invalid("quantized rows must be a multiple of 32 long");
        }
        weights = map_weights(file, sizeof header, kAlignment, [&](Cursor& cursor) {
            return layout_quantized(config, type, embedding_type, cursor);
        });
    } else {
        struct Header {
            std::int32_t ints[kHeaderInts];
        };
        config = parse_config(read_header<Header>(file).ints);
        weights = map_weights(file, kHeaderBytes, 1,
                              [&](Cursor& cursor) { return layout_llama2c(config, cursor); });
    }
    return Model(std::move(file), config, std::move(weights));
}

Model::Model(MmapFile file, const ModelConfig& config, ModelWeights weights)
    : file_(std::move(file)), config_(config), weights_(std::move(weights)) {}

void quantize_model(const Model& model, const std::filesystem::path& path, WeightType type,
                    WeightType embedding_type) {
    const ModelConfig& c = model.config();
    const ModelWeights& w = model.weights();
    if (!is_quantized(type) || !is_quantized(embedding_type)) {
        throw std::runtime_error("choose a quantized type");
    }
    if (w.token_embedding.type != WeightType::f32) {
        throw std::runtime_error("the model is already quantized");
    }
    if (c.dim % kQuantBlock != 0 || c.hidden_dim % kQuantBlock != 0) {
        throw std::runtime_error("cannot quantize this model: its row lengths (" +
                                 std::to_string(c.dim) + " and " + std::to_string(c.hidden_dim) +
                                 ") are not multiples of 32");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create the output file");
    std::uint64_t position = 0;
    const auto write = [&](const void* data, std::size_t bytes) {
        const char padding[kAlignment] = {};
        const std::uint64_t gap = (kAlignment - position % kAlignment) % kAlignment;
        out.write(padding, static_cast<std::streamsize>(gap));
        out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        position += gap + bytes;
    };
    std::vector<std::byte> buffer;
    const auto write_matrix = [&](const Matrix& m, WeightType to) {
        const std::size_t bytes = row_bytes(to, m.cols);
        buffer.resize(m.rows * bytes);
        for (std::size_t r = 0; r < m.rows; ++r) {
            quantize_row(to, &buffer[r * bytes], m.f32() + r * m.cols, m.cols);
        }
        write(buffer.data(), buffer.size());
    };

    QuantizedHeader header{};
    std::copy(std::begin(kMagic), std::end(kMagic), header.magic);
    header.version = kVersion;
    const std::int32_t config[kHeaderInts] = {
        c.dim,        c.hidden_dim, c.n_layers, c.n_heads,
        c.n_kv_heads, c.shared_output ? c.vocab_size : -c.vocab_size, c.max_seq_len};
    std::copy(std::begin(config), std::end(config), header.config);
    header.type = static_cast<std::int32_t>(type);
    header.embedding_type = static_cast<std::int32_t>(embedding_type);
    write(&header, sizeof header);

    const std::size_t norm_bytes = static_cast<std::size_t>(c.dim) * sizeof(float);
    write_matrix(w.token_embedding, embedding_type);
    for (const LayerWeights& l : w.layers) {
        write(l.attention_norm, norm_bytes);
        for (const Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo}) write_matrix(*m, type);
        write(l.ffn_norm, norm_bytes);
        for (const Matrix* m : {&l.w1, &l.w2, &l.w3}) write_matrix(*m, type);
    }
    write(w.final_norm, norm_bytes);
    if (!c.shared_output) write_matrix(w.output, embedding_type);
    out.close();
    if (!out) throw std::runtime_error("writing the output file failed");
}
