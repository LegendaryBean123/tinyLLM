// Loader tests on small generated files, so they need no download.
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model.h"
#include "temp_file.h"

namespace fs = std::filesystem;

using Header = std::array<std::int32_t, 7>;

// dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len
constexpr Header kShared = {8, 12, 2, 4, 2, 16, 4};
constexpr Header kSeparate = {8, 12, 2, 4, 2, -16, 4};
constexpr int kSharedFloats = 1136;
constexpr int kSeparateFloats = 1264;

// Each float holds its own index, so a loaded pointer reveals its offset.
void write_model(const fs::path& path, const Header& header, int n_floats) {
    std::vector<float> data(n_floats);
    for (int i = 0; i < n_floats; ++i) data[i] = static_cast<float>(i);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
    out.close();
    if (!out) throw std::runtime_error("cannot write the test file");
}

// The load error, or "" if loading succeeded.
std::string load_error(const fs::path& path) {
    try {
        Model::load(path);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

bool contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

void test_layout(const fs::path& path) {
    write_model(path, kShared, kSharedFloats);
    {
        const Model m = Model::load(path);
        CHECK(m.config().shared_output);
        CHECK(m.config().vocab_size == 16);
        CHECK(m.config().head_dim() == 2);
        CHECK(m.config().kv_dim() == 4);
        const ModelWeights& w = m.weights();
        CHECK(*w.token_embedding.f32() == 0);
        CHECK(*w.layers[0].attention_norm == 128);
        CHECK(*w.layers[0].wq.f32() == 144);
        CHECK(*w.layers[0].wk.f32() == 272);
        CHECK(*w.layers[0].wv.f32() == 336);
        CHECK(*w.layers[0].wo.f32() == 400);
        CHECK(*w.layers[0].ffn_norm == 528);
        CHECK(*w.layers[0].w1.f32() == 544);
        CHECK(*w.layers[0].w2.f32() == 736);
        CHECK(*w.layers[0].w3.f32() == 928);
        CHECK(*w.final_norm == 1120);
        CHECK(w.output.data == w.token_embedding.data);
        // The second layer follows the first within each kind of tensor.
        CHECK(*w.layers[1].attention_norm == 136);
        CHECK(*w.layers[1].wq.f32() == 208);
        CHECK(*w.layers[1].wk.f32() == 304);
        CHECK(*w.layers[1].w2.f32() == 832);
        CHECK(w.layers[1].w2.rows == 8 && w.layers[1].w2.cols == 12);
    }

    write_model(path, kSeparate, kSeparateFloats);
    Model first = Model::load(path);
    const Model m = std::move(first);  // the pointers must survive a move
    CHECK(!m.config().shared_output);
    CHECK(m.config().vocab_size == 16);
    CHECK(*m.weights().final_norm == 1120);
    CHECK(m.weights().output.f32()[0] == 1136);
    CHECK(m.weights().output.f32()[127] == 1263);
}

void test_wrong_size(const fs::path& path) {
    const std::uintmax_t full = 28 + 4 * kSharedFloats;
    write_model(path, kShared, kSharedFloats);
    CHECK(load_error(path).empty());

    for (const std::uintmax_t size : {full - 1, full / 2, std::uintmax_t{28}}) {
        fs::resize_file(path, size);
        CHECK(contains(load_error(path), "truncated"));
    }
    fs::resize_file(path, 27);
    CHECK(contains(load_error(path), "too short for the header"));
    fs::resize_file(path, 0);
    CHECK(contains(load_error(path), "empty"));

    write_model(path, kShared, kSharedFloats + 1);
    CHECK(contains(load_error(path), "too large"));

    fs::remove(path);
    CHECK(contains(load_error(path), "cannot open"));
}

void test_bad_headers(const fs::path& path) {
    const auto error_with = [&](int field, std::int32_t value) {
        Header h = kShared;
        h[field] = value;
        write_model(path, h, kSharedFloats);
        return load_error(path);
    };
    const char* names[] = {"dim",        "hidden_dim", "n_layers",   "n_heads",
                           "n_kv_heads", "vocab_size", "max_seq_len"};
    for (int i = 0; i < 7; ++i) {
        for (const std::int32_t value : {0, INT_MAX, INT_MIN}) {
            CHECK(contains(error_with(i, value), (std::string(names[i]) + " is ").c_str()));
        }
        if (i != 5) CHECK(contains(error_with(i, -1), "is -1"));  // negative vocab is legal
    }
    CHECK(contains(error_with(3, 3), "dim is not a multiple of n_heads"));
    CHECK(contains(error_with(4, 3), "n_heads is not a multiple of n_kv_heads"));
    CHECK(contains(error_with(3, 8), "head size is odd"));
}

// Quantizing a small model and loading the result.
void test_quantized_files(const fs::path& path) {
    constexpr Header kHeader = {32, 64, 2, 4, 2, -48, 4};
    // Embeddings and output 1536 each, norms 5 x 32, attention 2 x 3072,
    // feed-forward 2 x 6144, RoPE tables 32.
    constexpr int kFloats = 2 * 1536 + 5 * 32 + 2 * 3072 + 2 * 6144 + 32;
    const fs::path output = path.string() + ".quantized";
    write_model(path, kHeader, kFloats);
    {
        const Model original = Model::load(path);
        quantize_model(original, output, WeightType::q4_0, WeightType::q8_0);
        const Model q = Model::load(output);
        CHECK(q.config().vocab_size == 48 && !q.config().shared_output);
        CHECK(q.config().hidden_dim == 64 && q.config().n_kv_heads == 2);
        CHECK(q.weights().token_embedding.type == WeightType::q8_0);
        CHECK(q.weights().output.type == WeightType::q8_0);

        // Each float is its own index, so a matrix read from the wrong place differs.
        const auto matches = [](const Matrix& a, const Matrix& b) {
            std::vector<float> values(a.cols);
            for (std::size_t r = 0; r < a.rows; ++r) {
                dequantize_row(b.type, values.data(), b.row(r), b.cols);
                for (std::size_t i = 0; i < a.cols; ++i) {
                    const float expected = a.f32()[r * a.cols + i];
                    if (std::abs(values[i] - expected) > 0.13f * (expected + 32)) return false;
                }
            }
            return a.rows == b.rows && a.cols == b.cols;
        };
        for (int l = 0; l < 2; ++l) {
            const LayerWeights &a = original.weights().layers[l], &b = q.weights().layers[l];
            CHECK(std::equal(a.attention_norm, a.attention_norm + 32, b.attention_norm));
            CHECK(std::equal(a.ffn_norm, a.ffn_norm + 32, b.ffn_norm));
            CHECK(b.wq.type == WeightType::q4_0);
            CHECK(matches(a.wq, b.wq) && matches(a.wk, b.wk) && matches(a.wv, b.wv));
            CHECK(matches(a.wo, b.wo) && matches(a.w1, b.w1) && matches(a.w2, b.w2));
            CHECK(matches(a.w3, b.w3));
        }
        const ModelWeights &a = original.weights(), &b = q.weights();
        CHECK(std::equal(a.final_norm, a.final_norm + 32, b.final_norm));
        CHECK(matches(a.token_embedding, b.token_embedding) && matches(a.output, b.output));

        bool rejected = false;
        try {
            quantize_model(q, path.string() + ".unused", WeightType::q8_0, WeightType::q8_0);
        } catch (const std::runtime_error& e) {
            rejected = contains(e.what(), "already quantized");
        }
        CHECK(rejected);
    }
    fs::resize_file(output, fs::file_size(output) - 1);
    CHECK(contains(load_error(output), "truncated"));
    fs::resize_file(output, 20);
    CHECK(contains(load_error(output), "too short for the header"));
    fs::remove(output);

    write_model(path, kShared, kSharedFloats);  // dim 8
    const Model small = Model::load(path);
    bool rejected = false;
    try {
        quantize_model(small, output, WeightType::q8_0, WeightType::q8_0);
    } catch (const std::runtime_error& e) {
        rejected = contains(e.what(), "not multiples of 32");
    }
    CHECK(rejected);
    CHECK(!fs::exists(output));
}

int main() {
    try {
        const TempFile file;
        test_quantized_files(file.path);
        test_layout(file.path);
        test_wrong_size(file.path);
        test_bad_headers(file.path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
