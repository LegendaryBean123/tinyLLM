// Compares the tokenizer, greedy generation and perplexity with results written
// by tools/dump_text_reference.py or tools/dump_smollm2_reference.py.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "forward.h"
#include "generate.h"
#include "cpu_info.h"
#include "perplexity.h"
#include "quant_avx2.h"
#include "temp_file.h"
#include "tokenizer.h"

struct Encoding {
    std::string text, decoded;
    std::vector<int> ids;
};

struct Chunk {
    std::size_t n_tokens;
    double nll;
};

struct TopTokens {
    std::vector<int> ids;
    std::vector<double> logprobs;
};

struct Reference {
    std::vector<Encoding> encodings;  // the last one is the whole perplexity text
    std::string prompt;
    std::vector<int> greedy;
    std::vector<Chunk> chunks;
    std::vector<TopTokens> tops;  // one per generated token, from llama.cpp
};

std::string from_hex(const std::string& hex) {
    std::string out;
    if (hex == "-") return out;
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        out += static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16));
    }
    return out;
}

std::vector<int> read_ids(std::istream& in) {
    std::size_t n = 0;
    in >> n;
    std::vector<int> ids(n);
    for (int& id : ids) in >> id;
    return ids;
}

Reference read_reference(const char* path) {
    std::ifstream in(path);
    Reference ref;
    std::string kind, a, b;
    while (in >> kind) {
        if (kind == "encode") {
            in >> a >> b;
            ref.encodings.push_back({from_hex(a), from_hex(b), read_ids(in)});
        } else if (kind == "greedy") {
            in >> a;
            ref.prompt = from_hex(a);
            ref.greedy = read_ids(in);
        } else if (kind == "chunk") {
            Chunk c{};
            in >> c.n_tokens >> c.nll;
            ref.chunks.push_back(c);
        } else if (kind == "top") {
            std::size_t n = 0;
            in >> n;
            TopTokens top{std::vector<int>(n), std::vector<double>(n)};
            for (std::size_t i = 0; i < n; ++i) in >> top.ids[i] >> top.logprobs[i];
            ref.tops.push_back(top);
        } else {
            throw std::runtime_error("unknown record in reference file: " + kind);
        }
        if (!in) throw std::runtime_error("reference file is damaged");
    }
    // The quantized SmolLM2 files hold only llama.cpp's greedy text and top tokens.
    if (ref.greedy.empty() || (ref.tops.empty() && (ref.encodings.empty() || ref.chunks.empty()))) {
        throw std::runtime_error("reference file is incomplete");
    }
    return ref;
}

void test_tokenizer(const Tokenizer& tokenizer, const Reference& ref) {
    for (const Encoding& e : ref.encodings) {
        const bool encode_ok = tokenizer.encode(e.text) == e.ids;
        const bool decode_ok = tokenizer.decode(e.ids) == e.decoded;
        CHECK(encode_ok);
        CHECK(decode_ok);
        if (!encode_ok || !decode_ok) {
            std::fprintf(stderr, "  for: %s\n", e.text.substr(0, 80).c_str());
        }
    }
    const std::string broken = "a\xFF\xC3 b\xE2\x96";
    const std::string result = tokenizer.decode(tokenizer.encode(broken));
    if (dynamic_cast<const SentencePieceTokenizer*>(&tokenizer) != nullptr) {
        CHECK(result == broken);  // falls back to raw bytes
    } else {
        const std::string bad = "\xEF\xBF\xBD";  // U+FFFD
        CHECK(result == "a" + bad + bad + " b" + bad + bad);
    }
    std::printf("%zu strings compared\n", ref.encodings.size());
}

std::vector<int> with_bos(const Tokenizer& tokenizer, const std::vector<int>& ids) {
    std::vector<int> out = tokenizer.encode_prompt("");  // just BOS
    if (tokenizer.encode_prompt("a").front() != tokenizer.bos()) out.clear();
    out.insert(out.end(), ids.begin(), ids.end());
    return out;
}

// If the top token after every prefix of the reference is the reference's next
// token, then greedy generation must produce the same text. Checking it this way
// takes one forward pass, not one per token.
void test_greedy(const Model& model, const Tokenizer& tokenizer, const Reference& ref) {
    const std::vector<int> prompt = tokenizer.encode_prompt(ref.prompt);
    const std::vector<int> expected = with_bos(tokenizer, ref.greedy);
    CHECK(std::equal(prompt.begin(), prompt.end(), expected.begin()));

    const std::vector<float> logits = forward(model, expected);
    const std::size_t vocab = model.config().vocab_size;
    std::size_t matches = 0;
    for (std::size_t t = prompt.size() - 1; t + 1 < expected.size(); ++t) {
        const float* row = &logits[t * vocab];
        if (std::max_element(row, row + vocab) - row == expected[t + 1]) ++matches;
    }
    std::printf("%zu of %zu greedy tokens match\n", matches, expected.size() - prompt.size());
    CHECK(matches == expected.size() - prompt.size());
}

// Follows llama.cpp's greedy text, comparing the log probabilities it gave its most
// likely tokens at each step. Quantized models amplify tiny differences in rounding
// (see test_decoder.cpp), so only fp32 can be held to a strict limit.
void test_top(const Model& model, const Tokenizer& tokenizer, const Reference& ref) {
    ThreadPool pool(4);
    Decoder decoder(model, pool, static_cast<int>(ref.greedy.size()));
    const std::size_t n_prompt = ref.greedy.size() - ref.tops.size();
    CHECK(tokenizer.encode_prompt(ref.prompt) ==
          std::vector<int>(ref.greedy.begin(), ref.greedy.begin() + static_cast<std::ptrdiff_t>(n_prompt)));

    std::span<const float> logits = decoder.prefill(std::span(ref.greedy).first(n_prompt), 0);
    std::size_t matches = 0, compared = 0;
    double worst = 0, total = 0;
    for (std::size_t i = 0; i < ref.tops.size(); ++i) {
        const auto top = std::max_element(logits.begin(), logits.end());
        matches += top - logits.begin() == ref.greedy[n_prompt + i];
        double sum = 0;
        for (const float v : logits) sum += std::exp(static_cast<double>(v) - *top);
        for (std::size_t k = 0; k < ref.tops[i].ids.size(); ++k) {
            const double logprob = logits[ref.tops[i].ids[k]] - *top - std::log(sum);
            const double difference = std::abs(logprob - ref.tops[i].logprobs[k]);
            worst = std::max(worst, difference);
            total += difference;
            ++compared;
        }
        logits = decoder.forward(ref.greedy[n_prompt + i], static_cast<int>(n_prompt + i));
    }
    const double mean = total / static_cast<double>(compared);
    std::printf("same token as llama.cpp at %zu of %zu steps; log probabilities differ by %.1e on "
                "average, %.1e at most\n", matches, ref.tops.size(), mean, worst);
    if (model.weights().layers[0].wq.type == WeightType::f32) {
        CHECK(matches == ref.tops.size());
        CHECK(worst < 0.01);
    } else {
        CHECK(matches * 100 >= ref.tops.size() * 95);
        CHECK(mean < 0.1);
    }
}

// Runs the real generation loop.
void test_generate(const Model& model, const Tokenizer& tokenizer, const Reference& ref) {
    const std::vector<int> prompt = tokenizer.encode_prompt(ref.prompt);
    const std::vector<int> all = with_bos(tokenizer, ref.greedy);
    const std::vector<int> expected(all.begin() + static_cast<std::ptrdiff_t>(prompt.size()), all.end());
    const int stop[] = {tokenizer.bos(), tokenizer.eos()};
    Sampler greedy({0.0f, 1.0f, 0});
    ThreadPool pool(4);
    Decoder decoder(model, pool);
    std::vector<int> streamed;
    const std::vector<int> tokens =
        generate(decoder, prompt, static_cast<int>(expected.size()), greedy, stop,
                 [&](int token) { streamed.push_back(token); });
    CHECK(tokens == expected);
    CHECK(streamed == expected);
    CHECK(generate(decoder, prompt, 0, greedy, stop).empty());

    // A context of 20 stops early: 20 tokens fit, and the last predicts one more.
    Decoder small(model, pool, 20);
    CHECK(generate(small, prompt, 200, greedy, stop) ==
          std::vector<int>(expected.begin(), expected.begin() + (21 - static_cast<int>(prompt.size()))));

    bool rejected = false;
    try {
        generate(small, std::vector<int>(21, prompt[1]), 1, greedy, stop);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
}

void test_perplexity(const Model& model, const Tokenizer& tokenizer, const Reference& ref,
                     std::size_t first, std::size_t count) {
    const std::vector<int> tokens = tokenizer.encode(ref.encodings.back().text);
    CHECK((tokens.size() + kPerplexityChunk - 1) / kPerplexityChunk == ref.chunks.size());
    const std::size_t end = std::min(first + count, ref.chunks.size());
    const std::size_t begin_token = first * kPerplexityChunk;
    const std::size_t end_token = std::min(end * kPerplexityChunk, tokens.size());

    double expected_nll = 0;
    std::size_t n = 0;
    for (std::size_t i = first; i < end; ++i) {
        expected_nll += ref.chunks[i].nll;
        n += ref.chunks[i].n_tokens;
    }
    CHECK(n == end_token - begin_token);
    const double expected = std::exp(expected_nll / static_cast<double>(n));
    ThreadPool pool(4);
    const double actual =
        perplexity(model, pool, std::span(tokens).subspan(begin_token, end_token - begin_token),
                   tokenizer.bos());
    std::printf("chunks %zu to %zu: perplexity %.6f, expected %.6f\n", first, end - 1, actual,
                expected);
    CHECK(std::abs(actual / expected - 1) < 1e-4);
}

// The scalar and AVX2 kernels must agree on every matrix of the real model.
void check_matrix(const Matrix& m, std::mt19937& random, double& worst) {
    std::normal_distribution<float> normal;
    std::vector<float> x(m.cols), fast(m.rows);
    for (float& v : x) v = normal(random);
    QuantizedInput input;
    input.resize(1, m.cols);
    input.set(0, x.data());
    const bool has_vnni = detect_cpu_features().avx_vnni;
    for (const bool vnni : {false, true}) {
        if (vnni && !has_vnni) continue;
        matmul_quantized_avx2(fast.data(), m.rows, m.type, m.data, input, 1, m.rows, m.cols, vnni);
        double max_diff = 0, sum = 0;
        for (std::size_t r = 0; r < m.rows; ++r) {
            const double expected = dot_quantized(m.type, m.row(r), input, 0, m.cols);
            max_diff = std::max(max_diff, std::abs(fast[r] - expected));
            sum += expected * expected;
        }
        worst = std::max(worst, max_diff / std::sqrt(sum / static_cast<double>(m.rows)));
    }
}

void test_quantized(const Model& model, const Tokenizer& tokenizer, const Reference& ref,
                    WeightType type) {
    const TempFile file;  // outlives the model that maps it
    quantize_model(model, file.path, type, WeightType::q8_0);
    const Model quantized = Model::load(file.path);

    std::mt19937 random(1);
    double worst = 0;
    check_matrix(quantized.weights().token_embedding, random, worst);
    for (const LayerWeights& l : quantized.weights().layers) {
        for (const Matrix* m : {&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2, &l.w3}) {
            check_matrix(*m, random, worst);
        }
    }
    std::printf("scalar and AVX2 kernels: worst error %.1e\n", worst);
    CHECK(worst < 1e-5);

    // Whole model, on real text: the scalar code should pick the same tokens.
    ThreadPool pool(4);
    std::vector<int> tokens = with_bos(tokenizer, ref.greedy);
    tokens.resize(64);
    const std::vector<float> expected = forward(quantized, tokens);
    const std::size_t vocab = model.config().vocab_size;
    Decoder decoder(quantized, pool);
    std::size_t matches = 0;
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        const std::span<const float> logits = decoder.forward(tokens[t], static_cast<int>(t));
        const float* row = &expected[t * vocab];
        const auto fast_pick = std::max_element(logits.begin(), logits.end()) - logits.begin();
        const auto pick = std::max_element(row, row + vocab) - row;
        // int8 rounding amplifies tiny differences: changing one norm by a few parts in a
        // million moves the scalar code's own logits by 0.03 to 0.1, and up to 2 of these
        // 64 picks. So allow a few different picks, if the reference finds them close.
        CHECK(row[pick] - row[fast_pick] < 0.3f);
        matches += fast_pick == pick;
    }
    std::printf("same top token at %zu of %zu positions\n", matches, tokens.size());
    CHECK(matches + 4 >= tokens.size());

    const std::vector<int> text = tokenizer.encode(ref.encodings.back().text);
    const std::span<const int> part = std::span(text).first(4 * kPerplexityChunk);
    const double before = perplexity(model, pool, part, tokenizer.bos());
    const double after = perplexity(quantized, pool, part, tokenizer.bos());
    std::printf("%s perplexity on 4 chunks: %.4f, fp32 %.4f (%+.2f%%)\n", type_name(type), after,
                before, 100 * (after / before - 1));
    CHECK(after / before < (type == WeightType::q8_0 ? 1.01 : 1.25));
    CHECK(after / before > 0.99);
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 7) {
        std::fputs("usage: test_text tokenizer|greedy|generate|top|q8_0|q4_0 model.bin tokenizer.bin reference\n"
                   "       test_text perplexity model.bin tokenizer.bin reference first count\n",
                   stderr);
        return 2;
    }
    for (int i = 2; i < 5; ++i) {
        if (!std::filesystem::exists(argv[i])) {
            std::printf("skipped: %s not found\n", argv[i]);
            return 77;
        }
    }
    try {
        const std::string mode = argv[1];
        const Model model = Model::load(argv[2]);
        const std::unique_ptr<Tokenizer> loaded = load_tokenizer(argv[3], model.config().vocab_size);
        const Tokenizer& tokenizer = *loaded;
        const Reference ref = read_reference(argv[4]);
        if (mode == "tokenizer") {
            test_tokenizer(tokenizer, ref);
        } else if (mode == "greedy") {
            test_greedy(model, tokenizer, ref);
        } else if (mode == "generate") {
            test_generate(model, tokenizer, ref);
        } else if (mode == "top") {
            test_top(model, tokenizer, ref);
        } else if (mode == "q8_0") {
            test_quantized(model, tokenizer, ref, WeightType::q8_0);
        } else if (mode == "q4_0") {
            test_quantized(model, tokenizer, ref, WeightType::q4_0);
        } else if (mode == "perplexity" && argc == 7) {
            test_perplexity(model, tokenizer, ref, std::stoul(argv[5]), std::stoul(argv[6]));
        } else {
            throw std::runtime_error("unknown mode: " + mode);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
