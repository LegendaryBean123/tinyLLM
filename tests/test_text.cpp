// Compares the tokenizer, greedy generation and perplexity with results written
// by tools/dump_text_reference.py.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "forward.h"
#include "generate.h"
#include "perplexity.h"
#include "tokenizer.h"

struct Encoding {
    std::string text, decoded;
    std::vector<int> ids;
};

struct Chunk {
    std::size_t n_tokens;
    double nll;
};

struct Reference {
    std::vector<Encoding> encodings;  // the last one is the whole perplexity text
    std::string prompt;
    std::vector<int> greedy;
    std::vector<Chunk> chunks;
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
        } else {
            throw std::runtime_error("unknown record in reference file: " + kind);
        }
        if (!in) throw std::runtime_error("reference file is damaged");
    }
    if (ref.encodings.empty() || ref.greedy.empty() || ref.chunks.empty()) {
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
    // Malformed UTF-8 falls back to raw bytes and survives a round trip.
    const std::string broken = "a\xFF\xC3 b\xE2\x96";
    CHECK(tokenizer.decode(tokenizer.encode(broken)) == broken);
    std::printf("%zu strings compared\n", ref.encodings.size());
}

std::vector<int> with_bos(const std::vector<int>& ids) {
    std::vector<int> out = {Tokenizer::kBos};
    out.insert(out.end(), ids.begin(), ids.end());
    return out;
}

// If the top token after every prefix of the reference is the reference's next
// token, then greedy generation must produce the same text. Checking it this way
// takes one forward pass, not one per token.
void test_greedy(const Model& model, const Tokenizer& tokenizer, const Reference& ref) {
    const std::vector<int> prompt = with_bos(tokenizer.encode(ref.prompt));
    const std::vector<int> expected = with_bos(ref.greedy);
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

// Runs the real generation loop.
void test_generate(const Model& model, const Tokenizer& tokenizer, const Reference& ref) {
    const std::vector<int> prompt = with_bos(tokenizer.encode(ref.prompt));
    const std::vector<int> expected(ref.greedy.begin() + static_cast<std::ptrdiff_t>(prompt.size()) - 1,
                                    ref.greedy.end());
    Sampler greedy({0.0f, 1.0f, 0});
    ThreadPool pool(4);
    Decoder decoder(model, pool);
    std::vector<int> streamed;
    const std::vector<int> tokens =
        generate(decoder, prompt, static_cast<int>(expected.size()), greedy,
                 [&](int token) { streamed.push_back(token); });
    CHECK(tokens == expected);
    CHECK(streamed == expected);
    CHECK(generate(decoder, prompt, 0, greedy).empty());

    // A context of 20 stops early: 20 tokens fit, and the last predicts one more.
    Decoder small(model, pool, 20);
    CHECK(generate(small, prompt, 200, greedy) ==
          std::vector<int>(expected.begin(), expected.begin() + (21 - static_cast<int>(prompt.size()))));

    bool rejected = false;
    try {
        generate(small, std::vector<int>(21, prompt[1]), 1, greedy);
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
        perplexity(model, pool, std::span(tokens).subspan(begin_token, end_token - begin_token));
    std::printf("chunks %zu to %zu: perplexity %.6f, expected %.6f\n", first, end - 1, actual,
                expected);
    CHECK(std::abs(actual / expected - 1) < 1e-4);
}

int main(int argc, char** argv) {
    if (argc != 5 && argc != 7) {
        std::fputs("usage: test_text tokenizer|greedy|generate model.bin tokenizer.bin reference\n"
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
        const Model model = Model::load_llama2c(argv[2]);
        const Tokenizer tokenizer = Tokenizer::load(argv[3], model.config().vocab_size);
        const Reference ref = read_reference(argv[4]);
        if (mode == "tokenizer") {
            test_tokenizer(tokenizer, ref);
        } else if (mode == "greedy") {
            test_greedy(model, tokenizer, ref);
        } else if (mode == "generate") {
            test_generate(model, tokenizer, ref);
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
