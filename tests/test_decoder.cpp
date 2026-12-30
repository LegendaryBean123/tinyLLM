// The decoder must agree with the simple forward(). The KV cache alone gave
// identical logits (checked in M4), but the fast kernels add numbers in a different
// order, so the results now differ by rounding.
//
// Quantized models can't be compared with forward() this way: a difference of one
// part in a million can flip an int8 rounding, and that grows from layer to layer.
// But their kernels do the same arithmetic for any batch and any thread count, so
// here every way of splitting the work must give identical logits. test_text checks
// the quantized kernels and the overall quality.
#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "decoder.h"
#include "forward.h"
#include "temp_file.h"

template <typename F>
bool rejects(F call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

std::vector<int> make_tokens(const Model& model, int n) {
    std::vector<int> tokens = {1};
    while (static_cast<int>(tokens.size()) < n) {
        tokens.push_back(
            static_cast<int>((tokens.size() * 7919 + 5) % std::size_t(model.config().vocab_size)));
    }
    return tokens;
}

// The logits at every position, from one token at a time on one thread.
std::vector<float> one_at_a_time(const Model& model, const std::vector<int>& tokens) {
    ThreadPool pool(1);
    Decoder decoder(model, pool);
    std::vector<float> all;
    for (int i = 0; i < static_cast<int>(tokens.size()); ++i) {
        const std::span<const float> logits = decoder.forward(tokens[i], i);
        all.insert(all.end(), logits.begin(), logits.end());
    }
    return all;
}

// `expected` holds the logits at every position; errors may be up to `limit`.
void run(const Model& model, const std::vector<int>& tokens, const std::vector<float>& expected,
         int n_threads, double limit) {
    const int n = static_cast<int>(tokens.size());
    const std::size_t vocab = model.config().vocab_size;
    double worst = 0;
    const auto same = [&](std::span<const float> logits, int position) {
        if (logits.size() != vocab) return false;
        const float* row = &expected[static_cast<std::size_t>(position) * vocab];
        double max_diff = 0, sum = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            const double diff = std::abs(double(logits[i]) - double(row[i]));
            if (!std::isfinite(diff)) return false;
            max_diff = std::max(max_diff, diff);
            sum += double(row[i]) * row[i];
        }
        const double error = max_diff / std::sqrt(sum / double(vocab));
        worst = std::max(worst, error);
        return error <= limit;
    };

    ThreadPool pool(n_threads);
    Decoder decoder(model, pool, n);  // a context of exactly n tokens
    CHECK(decoder.context() == n);
    CHECK(decoder.cache_bytes() == std::size_t{2} * model.config().n_layers * n *
                                       model.config().kv_dim() * sizeof(float));
    int matches = 0;
    for (int i = 0; i < n; ++i) matches += same(decoder.forward(tokens[i], i), i);
    std::printf("%d threads: logits agree at %d of %d positions, worst error %.1e\n", n_threads,
                matches, n, worst);
    CHECK(matches == n);

    // A full context is an error, and leaves the decoder usable.
    CHECK(decoder.length() == n);
    CHECK(rejects([&] { decoder.forward(1, n); }));

    // Going back and taking a different path must leave no trace.
    decoder.forward(7, n / 2);
    CHECK(decoder.length() == n / 2 + 1);
    CHECK(rejects([&] { decoder.forward(1, n / 2 + 2); }));  // skips a position
    CHECK(same(decoder.forward(tokens[n / 2], n / 2), n / 2));
    CHECK(same(decoder.forward(tokens[n / 2 + 1], n / 2 + 1), n / 2 + 1));

    // Batches of any size, ending anywhere, must match one token at a time.
    const auto part = [&](int begin, int end) {
        return std::span<const int>(tokens).subspan(begin, end - begin);
    };
    for (const int split : {1, 5, Decoder::kMaxBatch, Decoder::kMaxBatch + 1, n - 1}) {
        if (split >= n) continue;  // the stories260K test is long enough for all of them
        CHECK(same(decoder.prefill(part(0, split), 0), split - 1));
        CHECK(decoder.length() == split);
        CHECK(same(decoder.prefill(part(split, n), split), n - 1));
        CHECK(decoder.length() == n);
    }
    // The keys and values a batch leaves behind, checked through what they predict.
    // Going backwards, each check still sees the batch's own results before it.
    decoder.prefill(part(0, n), 0);
    for (int i = n - 1; i > 0; i -= 7) CHECK(same(decoder.forward(tokens[i], i), i));
    CHECK(rejects([&] { decoder.prefill({}, 0); }));
    CHECK(rejects([&] { decoder.prefill(part(0, n), 1); }));  // one too many

    CHECK(rejects([&] { decoder.forward(-1, 0); }));
    CHECK(rejects([&] { decoder.forward(static_cast<int>(vocab), 0); }));
    CHECK(rejects([&] { decoder.forward(1, -1); }));
    CHECK(rejects([&] { Decoder d(model, pool, -1); }));
    CHECK(rejects([&] { Decoder d(model, pool, model.config().max_seq_len + 1); }));
    CHECK(Decoder(model, pool).context() == model.config().max_seq_len);
}

int main(int argc, char** argv) {
    const std::string type = argc == 4 ? argv[3] : "f32";
    if ((argc != 3 && argc != 4) || (type != "f32" && type != "q8_0" && type != "q4_0")) {
        std::fputs("usage: test_decoder model.bin n_tokens [q8_0|q4_0]\n", stderr);
        return 2;
    }
    if (!std::filesystem::exists(argv[1])) {
        std::printf("skipped: %s not found\n", argv[1]);
        return 77;
    }
    try {
        const int n = std::stoi(argv[2]);
        const TempFile file;  // outlives the model that maps it
        const Model model = Model::load(argv[1]);
        if (type == "f32") {
            // Ten times stricter than M2's limit against PyTorch.
            const std::vector<int> tokens = make_tokens(model, n);
            const std::vector<float> expected = forward(model, tokens);
            for (const int n_threads : {1, 3, 8}) run(model, tokens, expected, n_threads, 1e-4);
        } else {
            quantize_model(model, file.path,
                           type == "q8_0" ? WeightType::q8_0 : WeightType::q4_0, WeightType::q8_0);
            const Model quantized = Model::load(file.path);
            const std::vector<int> tokens = make_tokens(quantized, n);
            const std::vector<float> expected = one_at_a_time(quantized, tokens);
            for (const int n_threads : {1, 3, 8}) run(quantized, tokens, expected, n_threads, 0);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
