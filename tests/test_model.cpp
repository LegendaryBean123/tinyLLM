// Loader tests on small generated files, so they need no download.
#include <process.h>

#include <array>
#include <climits>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model.h"

namespace fs = std::filesystem;

using Header = std::array<std::int32_t, 7>;

// dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len
constexpr Header kShared = {8, 12, 2, 4, 2, 16, 4};
constexpr Header kSeparate = {8, 12, 2, 4, 2, -16, 4};
constexpr int kSharedFloats = 1136;
constexpr int kSeparateFloats = 1264;

// Deletes the file when the test ends. The process ID keeps parallel runs apart.
struct TempFile {
    fs::path path = fs::temp_directory_path() /
                    ("tinyllm_test_" + std::to_string(_getpid()) + ".bin");
    ~TempFile() {
        std::error_code ignored;
        fs::remove(path, ignored);
    }
};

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
        Model::load_llama2c(path);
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
        const Model m = Model::load_llama2c(path);
        CHECK(m.config().shared_output);
        CHECK(m.config().vocab_size == 16);
        CHECK(m.config().head_dim() == 2);
        CHECK(m.config().kv_dim() == 4);
        const ModelWeights& w = m.weights();
        CHECK(*w.token_embedding == 0);
        CHECK(*w.attention_norm == 128);
        CHECK(*w.wq == 144);
        CHECK(*w.wk == 272);
        CHECK(*w.wv == 336);
        CHECK(*w.wo == 400);
        CHECK(*w.ffn_norm == 528);
        CHECK(*w.w1 == 544);
        CHECK(*w.w2 == 736);
        CHECK(*w.w3 == 928);
        CHECK(*w.final_norm == 1120);
        CHECK(w.output == w.token_embedding);
    }

    write_model(path, kSeparate, kSeparateFloats);
    Model first = Model::load_llama2c(path);
    const Model m = std::move(first);  // the pointers must survive a move
    CHECK(!m.config().shared_output);
    CHECK(m.config().vocab_size == 16);
    CHECK(*m.weights().final_norm == 1120);
    CHECK(m.weights().output[0] == 1136);
    CHECK(m.weights().output[127] == 1263);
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

int main() {
    try {
        const TempFile file;
        test_layout(file.path);
        test_wrong_size(file.path);
        test_bad_headers(file.path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
