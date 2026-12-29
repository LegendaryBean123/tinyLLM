// The KV cache must not change the results. The decoder does the same arithmetic
// in the same order as forward(), so the logits must be identical, not just close.
//
// If M5 gives the two different kernels, compare with a tolerance instead.
#include <algorithm>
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

void run(const char* path, int n) {
    const Model model = Model::load_llama2c(path);
    const std::size_t vocab = model.config().vocab_size;
    std::vector<int> tokens = {1};
    while (static_cast<int>(tokens.size()) < n) {
        tokens.push_back(static_cast<int>((tokens.size() * 7919 + 5) % vocab));
    }
    const std::vector<float> expected = forward(model, tokens);
    const auto same = [&](std::span<const float> logits, int position) {
        const float* row = &expected[static_cast<std::size_t>(position) * vocab];
        return logits.size() == vocab && std::equal(logits.begin(), logits.end(), row);
    };

    Decoder decoder(model, n);  // a context of exactly n tokens
    CHECK(decoder.context() == n);
    CHECK(decoder.cache_bytes() == std::size_t{2} * model.config().n_layers * n *
                                       model.config().kv_dim() * sizeof(float));
    int matches = 0;
    for (int i = 0; i < n; ++i) matches += same(decoder.forward(tokens[i], i), i);
    std::printf("logits identical at %d of %d positions\n", matches, n);
    CHECK(matches == n);

    // A full context is an error, and leaves the decoder usable.
    CHECK(decoder.length() == n);
    CHECK(rejects([&] { decoder.forward(1, n); }));

    // Going back and taking a different path must leave no trace.
    decoder.forward(7, n / 2);
    CHECK(decoder.length() == n / 2 + 1);
    CHECK(rejects([&] { decoder.forward(1, n / 2 + 2); }));  // skips a position
    CHECK(decoder.forward(tokens[n / 2], n / 2, false).empty());
    CHECK(same(decoder.forward(tokens[n / 2 + 1], n / 2 + 1), n / 2 + 1));

    CHECK(rejects([&] { decoder.forward(-1, 0); }));
    CHECK(rejects([&] { decoder.forward(static_cast<int>(vocab), 0); }));
    CHECK(rejects([&] { decoder.forward(1, -1); }));
    CHECK(rejects([&] { Decoder d(model, -1); }));
    CHECK(rejects([&] { Decoder d(model, model.config().max_seq_len + 1); }));
    CHECK(Decoder(model).context() == model.config().max_seq_len);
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
        run(argv[1], std::stoi(argv[2]));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    return test_result();
}
