// Compares every step of the forward pass with a file written by
// tools/dump_reference.py, and names the first step that diverges.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "forward.h"

struct Step {
    std::string name;
    std::vector<float> values;
};

struct Reference {
    std::vector<int> tokens;
    std::vector<Step> steps;
};

template <typename T>
std::vector<T> read_array(std::ifstream& in, std::size_t n) {
    std::vector<T> v(n);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (!in) throw std::runtime_error("reference file is truncated");
    return v;
}

std::size_t read_count(std::ifstream& in) {
    const std::int32_t n = read_array<std::int32_t>(in, 1)[0];
    if (n < 1) throw std::runtime_error("reference file has an invalid count");
    return static_cast<std::size_t>(n);
}

Reference read_reference(const char* path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> magic = read_array<char>(in, 4);
    if (std::string(magic.begin(), magic.end()) != "TLRF") {
        throw std::runtime_error("not a reference file");
    }
    Reference ref;
    ref.tokens = read_array<int>(in, read_count(in));
    ref.steps.resize(read_count(in));
    for (Step& step : ref.steps) {
        const std::vector<char> name = read_array<char>(in, read_count(in));
        step.name.assign(name.begin(), name.end());
        step.values = read_array<float>(in, read_count(in));
    }
    return ref;
}

// Largest difference, relative to the typical size of the values. That is their
// RMS, except for attention weights: those are probabilities, so their scale is 1.
// Most are nearly zero, which makes their RMS so small that PyTorch's own fp32
// result is 3e-4 away from fp64 by that measure.
double relative_error(const std::string& name, std::span<const float> actual,
                      std::span<const float> expected) {
    double max_diff = 0, sum = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double diff = std::abs(double(actual[i]) - double(expected[i]));
        if (!std::isfinite(diff)) return INFINITY;
        max_diff = std::max(max_diff, diff);
        sum += double(expected[i]) * expected[i];
    }
    if (name.ends_with("attention_weights")) return max_diff;
    return max_diff / std::sqrt(sum / double(expected.size()));
}

template <typename F>
bool rejects(F call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void run(const char* model_path, const char* reference_path) {
    const Model model = Model::load_llama2c(model_path);
    const Reference ref = read_reference(reference_path);

    std::map<std::string, std::vector<float>> actual;
    for (const Step& step : ref.steps) actual[step.name];
    const std::vector<float> logits = forward(
        model, ref.tokens, Logits::all, [&](const std::string& name, std::span<const float> values) {
            const auto it = actual.find(name);
            if (it != actual.end()) it->second.assign(values.begin(), values.end());
        });

    std::string first_divergence;
    for (const Step& step : ref.steps) {
        const std::vector<float>& values = actual[step.name];
        const bool same_size = values.size() == step.values.size();
        const double error = same_size ? relative_error(step.name, values, step.values) : INFINITY;
        const bool ok = error <= (step.name == "logits" ? 1e-3 : 1e-4);
        std::printf("%-26s %.1e%s%s\n", step.name.c_str(), error, ok ? "" : "  DIVERGES",
                    same_size ? "" : " (wrong size)");
        if (!ok && first_divergence.empty()) first_divergence = step.name;
    }
    if (!first_divergence.empty()) {
        std::fprintf(stderr, "first step that diverges: %s\n", first_divergence.c_str());
    }
    CHECK(first_divergence.empty());

    const std::vector<float>& expected = ref.steps.back().values;
    CHECK(ref.steps.back().name == "logits");
    CHECK(logits.size() == expected.size());
    if (logits.size() == expected.size()) {
        const std::size_t vocab = model.config().vocab_size;
        std::size_t matches = 0;
        for (std::size_t t = 0; t < ref.tokens.size(); ++t) {
            const auto top = [&](const std::vector<float>& v) {
                const auto row = v.begin() + static_cast<std::ptrdiff_t>(t * vocab);
                return std::max_element(row, row + static_cast<std::ptrdiff_t>(vocab)) - row;
            };
            if (top(logits) == top(expected)) ++matches;
        }
        std::printf("top token matches at %zu of %zu positions\n", matches, ref.tokens.size());
        CHECK(matches == ref.tokens.size());
    }

    const std::vector<int> short_input(ref.tokens.begin(), ref.tokens.begin() + 8);
    const std::vector<float> last = forward(model, short_input, Logits::last);
    const std::vector<float> all = forward(model, short_input);
    CHECK(std::vector<float>(all.end() - model.config().vocab_size, all.end()) == last);

    const std::vector<int> too_long(static_cast<std::size_t>(model.config().max_seq_len) + 1, 1);
    CHECK(rejects([&] { forward(model, too_long); }));
    CHECK(rejects([&] { forward(model, {}); }));
    CHECK(rejects([&] { forward(model, std::vector<int>{-1}); }));
    CHECK(rejects([&] { forward(model, std::vector<int>{model.config().vocab_size}); }));
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fputs("usage: test_forward model.bin reference.ref\n", stderr);
        return 2;
    }
    for (int i = 1; i < 3; ++i) {
        if (!std::filesystem::exists(argv[i])) {
            std::printf("skipped: %s not found\n", argv[i]);
            return 77;
        }
    }
    try {
        run(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
