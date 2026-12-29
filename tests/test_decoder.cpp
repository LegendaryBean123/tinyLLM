// The decoder must agree with the simple forward(). The KV cache alone gave
// identical logits (checked in M4), but the fast kernels add numbers in a different
// order, so the results now differ by rounding.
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

template <typename F>
bool rejects(F call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

void run(const Model& model, int n, int n_threads) {
    const std::size_t vocab = model.config().vocab_size;
    std::vector<int> tokens = {1};
    while (static_cast<int>(tokens.size()) < n) {
        tokens.push_back(static_cast<int>((tokens.size() * 7919 + 5) % vocab));
    }
    const std::vector<float> expected = forward(model, tokens);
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
        return error < 1e-4;  // ten times stricter than M2's limit against PyTorch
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
    if (argc != 3) {
        std::fputs("usage: test_decoder model.bin n_tokens\n", stderr);
        return 2;
    }
    if (!std::filesystem::exists(argv[1])) {
        std::printf("skipped: %s not found\n", argv[1]);
        return 77;
    }
    try {
        const Model model = Model::load_llama2c(argv[1]);
        for (const int n_threads : {1, 3, 8}) run(model, std::stoi(argv[2]), n_threads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
