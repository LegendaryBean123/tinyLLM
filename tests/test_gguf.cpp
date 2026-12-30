// GGUF loader and GPT-2 tokenizer tests on small generated files, so they need no
// download.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bpe_tokenizer.h"
#include "check.h"
#include "gguf.h"
#include "model.h"
#include "temp_file.h"

// Builds a GGUF file. Settings and tensors can be changed before it is written.
struct Builder {
    struct Tensor {
        std::vector<std::uint64_t> dims;
        std::uint32_t type;
        std::string data;
    };
    std::map<std::string, std::string> settings;  // type and value, already encoded
    std::map<std::string, Tensor> tensors;
    std::uint32_t version = 3;

    template <typename T>
    static std::string raw(T value) {
        return std::string(reinterpret_cast<const char*>(&value), sizeof value);
    }
    static std::string text(const std::string& s) { return raw<std::uint64_t>(s.size()) + s; }

    void set_int(const std::string& key, std::uint32_t v) { settings[key] = raw(4u) + raw(v); }
    void set_float(const std::string& key, float v) { settings[key] = raw(6u) + raw(v); }
    void set_string(const std::string& key, const std::string& v) { settings[key] = raw(8u) + text(v); }
    void set_strings(const std::string& key, const std::vector<std::string>& v) {
        std::string s = raw(9u) + raw(8u) + raw<std::uint64_t>(v.size());
        for (const std::string& item : v) s += text(item);
        settings[key] = s;
    }
    void set_ints(const std::string& key, const std::vector<std::int32_t>& v) {
        std::string s = raw(9u) + raw(5u) + raw<std::uint64_t>(v.size());
        for (const std::int32_t item : v) s += raw(item);
        settings[key] = s;
    }
    // Filled with `first`, `first` + 1, ...
    void add_f32(const std::string& name, std::vector<std::uint64_t> dims, float first) {
        std::uint64_t n = 1;
        for (const std::uint64_t d : dims) n *= d;
        std::string data;
        for (std::uint64_t i = 0; i < n; ++i) data += raw(first + static_cast<float>(i));
        tensors[name] = {std::move(dims), 0, data};
    }

    std::string build() const {
        std::string out = "GGUF" + raw(version) + raw<std::uint64_t>(tensors.size()) +
                          raw<std::uint64_t>(settings.size());
        for (const auto& [key, value] : settings) out += text(key) + value;
        std::string data;
        for (const auto& [name, t] : tensors) {
            data.resize((data.size() + 31) / 32 * 32);
            out += text(name) + raw(static_cast<std::uint32_t>(t.dims.size()));
            for (const std::uint64_t d : t.dims) out += raw(d);
            out += raw(t.type) + raw<std::uint64_t>(data.size());
            data += t.data;
        }
        out.resize((out.size() + 31) / 32 * 32);
        return out + data;
    }
};

std::span<const std::byte> as_bytes(const std::string& s) {
    return {reinterpret_cast<const std::byte*>(s.data()), s.size()};
}

std::string error_of(const std::function<void()>& action) {
    try {
        action();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

bool contains(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

void write_file(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write the test file");
}

// dim 32, hidden 64, 2 layers, 4 heads, 2 KV heads, 5 tokens.
Builder small_model() {
    Builder b;
    b.set_string("general.architecture", "llama");
    b.set_int("llama.embedding_length", 32);
    b.set_int("llama.feed_forward_length", 64);
    b.set_int("llama.block_count", 2);
    b.set_int("llama.attention.head_count", 4);
    b.set_int("llama.attention.head_count_kv", 2);
    b.set_int("llama.context_length", 128);
    b.set_float("llama.rope.freq_base", 50000.0f);
    b.set_float("llama.attention.layer_norm_rms_epsilon", 1e-6f);
    b.add_f32("token_embd.weight", {32, 5}, 1000);
    b.add_f32("output_norm.weight", {32}, 2000);
    for (int i = 0; i < 2; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        const float base = 10000.0f * static_cast<float>(i + 1);
        b.add_f32(p + "attn_norm.weight", {32}, base);
        b.add_f32(p + "attn_q.weight", {32, 32}, base + 1000);
        b.add_f32(p + "attn_k.weight", {32, 16}, base + 2000);
        b.add_f32(p + "attn_v.weight", {32, 16}, base + 3000);
        b.add_f32(p + "attn_output.weight", {32, 32}, base + 4000);
        b.add_f32(p + "ffn_norm.weight", {32}, base + 5000);
        b.add_f32(p + "ffn_gate.weight", {32, 64}, base + 6000);
        b.add_f32(p + "ffn_down.weight", {64, 32}, base + 7000);
        b.add_f32(p + "ffn_up.weight", {32, 64}, base + 8000);
    }
    return b;
}

void test_model(const std::filesystem::path& path) {
    Builder b = small_model();
    // One matrix in another type, as in real files.
    b.tensors["blk.1.attn_k.weight"] = {{32, 16}, 8, std::string(16 * 34, '\0')};
    write_file(path, b.build());
    {
        const Model m = Model::load(path);
        const ModelConfig& c = m.config();
        CHECK(m.is_gguf());
        CHECK(c.dim == 32 && c.hidden_dim == 64 && c.n_layers == 2 && c.n_heads == 4);
        CHECK(c.n_kv_heads == 2 && c.vocab_size == 5 && c.max_seq_len == 128);
        CHECK(c.rope_theta == 50000.0f && c.norm_eps == 1e-6f && c.shared_output);
        const ModelWeights& w = m.weights();
        CHECK(w.token_embedding.f32()[0] == 1000 && w.output.data == w.token_embedding.data);
        CHECK(w.final_norm[31] == 2031);
        CHECK(w.layers[0].attention_norm[0] == 10000 && w.layers[0].wq.f32()[0] == 11000);
        CHECK(w.layers[0].wk.f32()[0] == 12000 && w.layers[0].wv.f32()[0] == 13000);
        CHECK(w.layers[0].wo.f32()[0] == 14000 && w.layers[0].ffn_norm[0] == 15000);
        CHECK(w.layers[0].w1.f32()[0] == 16000);
        CHECK(w.layers[1].w2.f32()[0] == 27000 && w.layers[1].w2.rows == 32 && w.layers[1].w2.cols == 64);
        CHECK(w.layers[1].w3.f32()[0] == 28000);
        CHECK(w.layers[1].wk.type == WeightType::q8_0 && w.layers[1].wq.type == WeightType::f32);
        CHECK(contains(error_of([&] {
            quantize_model(m, path.string() + ".unused", WeightType::q8_0, WeightType::q8_0);
        }), "GGUF"));
    }
    const auto error_with = [&](const std::function<void(Builder&)>& change) {
        Builder changed = small_model();
        change(changed);
        write_file(path, changed.build());
        return error_of([&] { Model::load(path); });
    };
    CHECK(error_with([](Builder&) {}).empty());
    CHECK(error_with([](Builder& x) { x.add_f32("output.weight", {32, 5}, 0); }).empty());
    CHECK(contains(error_with([](Builder& x) { x.set_string("general.architecture", "gemma"); }), "gemma"));
    CHECK(contains(error_with([](Builder& x) { x.settings.erase("llama.block_count"); }), "is missing"));
    CHECK(contains(error_with([](Builder& x) { x.set_string("llama.block_count", "2"); }), "not an integer"));
    CHECK(contains(error_with([](Builder& x) { x.set_int("llama.block_count", 1u << 31); }), "n_layers is"));
    CHECK(contains(error_with([](Builder& x) { x.set_int("llama.attention.head_count", 0); }), "n_heads is 0"));
    CHECK(contains(error_with([](Builder& x) { x.set_int("llama.attention.key_length", 16); }), "unusual"));
    CHECK(contains(error_with([](Builder& x) { x.set_string("llama.rope.scaling.type", "yarn"); }), "scaling"));
    CHECK(contains(error_with([](Builder& x) { x.tensors.erase("blk.1.ffn_up.weight"); }), "is missing"));
    CHECK(contains(error_with([](Builder& x) { x.add_f32("blk.0.attn_q.bias", {32}, 0); }), "doesn't use"));
    CHECK(contains(error_with([](Builder& x) { x.add_f32("blk.0.ffn_down.weight", {32, 64}, 0); }), "wrong shape"));
    CHECK(contains(error_with([](Builder& x) { x.tensors["blk.0.attn_q.weight"].type = 1; }), "has type 1"));
    CHECK(contains(error_with([](Builder& x) { x.tensors["output_norm.weight"].type = 8; }), "is not F32"));
}

// However a file is cut short, the result must be an error and not a crash.
void test_truncated() {
    const std::string bytes = small_model().build();
    const std::size_t header_end = bytes.size() - small_model().build().size() / 2;
    std::size_t accepted = 0;
    for (std::size_t n = 0; n < header_end; n += n < 4096 ? 1 : 997) {
        const std::string part = bytes.substr(0, n);
        const std::string error = error_of([&] {
            const GgufFile file(as_bytes(part));
            for (const auto& [name, t] : file.tensors()) {
                std::uint64_t size = 4;
                for (const std::uint64_t d : t.dims) size *= d;
                file.data(t, size);
            }
        });
        if (error.empty()) ++accepted;
    }
    CHECK(accepted == 0);

    Builder b = small_model();
    b.version = 1;
    CHECK(contains(error_of([&] { GgufFile(as_bytes(b.build())); }), "version 1"));
    // Absurd counts and lengths must not cause huge allocations.
    std::string huge = bytes;
    std::memset(huge.data() + 8, 0x7F, 16);
    CHECK(!error_of([&] { GgufFile(as_bytes(huge)); }).empty());
    b = Builder();
    b.settings["x"] = Builder::raw(9u) + Builder::raw(8u) + Builder::raw(~std::uint64_t{0});
    CHECK(contains(error_of([&] { GgufFile(as_bytes(b.build())); }), "truncated"));
    b.settings["x"] = Builder::raw(9u) + Builder::raw(9u) + Builder::raw(std::uint64_t{1});
    CHECK(contains(error_of([&] { GgufFile(as_bytes(b.build())); }), "unknown type"));
    b.settings["x"] = Builder::raw(99u);
    CHECK(contains(error_of([&] { GgufFile(as_bytes(b.build())); }), "unknown type"));
}

std::string split(std::string_view text) {
    std::string out;
    for (const std::size_t length : split_words(text)) {
        out += std::string(text.substr(0, length)) + "|";
        text.remove_prefix(length);
    }
    return out + std::string(text);
}

void test_split() {
    CHECK(split("") == "");
    CHECK(split("Hello world") == "Hello| world|");
    CHECK(split("  two  spaces ") == " | two| | spaces| |");
    CHECK(split("a 12b") == "a| |1|2|b|");
    CHECK(split("a  1") == "a|  |1|");
    CHECK(split("I'll we're 'tis") == "I|'ll| we|'re| '|tis|");
    CHECK(split("x!! ?y") == "x|!!| ?|y|");
    CHECK(split("a\n\n b") == "a|\n\n| b|");
    CHECK(split("a\nb") == "a|\n|b|");
    CHECK(split("caf\xC3\xA9 \xC2\xBD") == "caf\xC3\xA9| |\xC2\xBD|");
    CHECK(split("'") == "'|" && split("'l") == "'|l|" && split("'ll") == "'ll|");
}

void test_tokenizer() {
    Builder b;
    b.set_string("tokenizer.ggml.model", "gpt2");
    b.set_string("tokenizer.ggml.pre", "smollm");
    // \xC4\xA0 is the visible form of a space.
    b.set_strings("tokenizer.ggml.tokens", {"<end>", "a", "b", "c", "\xC4\xA0", "ab", "bc", "\xC4\xA0" "ab"});
    b.set_ints("tokenizer.ggml.token_type", {3, 1, 1, 1, 1, 1, 1, 1});
    b.set_strings("tokenizer.ggml.merges", {"b c", "a b", "\xC4\xA0 ab"});
    b.set_int("tokenizer.ggml.eos_token_id", 0);
    const auto load = [](const Builder& builder, int vocab) {
        const std::string bytes = builder.build();
        return BpeTokenizer(GgufFile(as_bytes(bytes)), vocab);  // keeps nothing of the file
    };
    const BpeTokenizer t = load(b, 8);
    CHECK(t.encode("abc") == (std::vector<int>{1, 6}));     // the earlier merge wins
    CHECK(t.encode("ab ab") == (std::vector<int>{5, 7}));
    CHECK(t.encode("<end>a") == (std::vector<int>{1}));     // unknown bytes are dropped
    CHECK(t.encode("").empty() && t.encode_prompt("") == std::vector<int>{0});
    CHECK(t.encode_prompt("a") == std::vector<int>{1});     // no BOS
    CHECK(t.decode(std::vector<int>{0, 5, 7, 0}) == "ab ab");
    CHECK(t.bos() == 0 && t.eos() == 0);

    CHECK(contains(error_of([&] { load(b, 9); }), "one token per row"));
    const auto error_with = [&](const std::function<void(Builder&)>& change) {
        Builder changed = b;
        change(changed);
        return error_of([&] { load(changed, 8); });
    };
    CHECK(contains(error_with([](Builder& x) { x.set_string("tokenizer.ggml.pre", "llama-bpe"); }), "llama-bpe"));
    CHECK(contains(error_with([](Builder& x) { x.set_string("tokenizer.ggml.model", "llama"); }), "unsupported"));
    CHECK(contains(error_with([](Builder& x) { x.set_strings("tokenizer.ggml.merges", {"a z"}); }), "unknown token"));
    CHECK(contains(error_with([](Builder& x) { x.set_strings("tokenizer.ggml.merges", {"ab"}); }), "not a pair"));
    CHECK(contains(error_with([](Builder& x) { x.set_int("tokenizer.ggml.eos_token_id", 8); }), "out of range"));
}

int main() {
    try {
        const TempFile file;
        test_model(file.path);
        test_truncated();
        test_split();
        test_tokenizer();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
