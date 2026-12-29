// Shows how the time per token depends on its position, with and without the KV cache.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <vector>

#include "decoder.h"
#include "forward.h"

namespace {

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fputs("usage: token_times model.bin\n", stderr);
        return 2;
    }
    try {
        const Model model = Model::load_llama2c(argv[1]);
        const int context = model.config().max_seq_len;
        const std::vector<int> tokens(static_cast<std::size_t>(context), 5);

        // The fastest of three passes at each position, to filter out interruptions.
        ThreadPool pool(1);
        Decoder decoder(model, pool);
        std::vector<double> cached(tokens.size(), 1e9);
        for (int pass = 0; pass < 3; ++pass) {
            for (int i = 0; i < context; ++i) {
                const auto start = std::chrono::steady_clock::now();
                decoder.forward(tokens[i], i);
                cached[i] = std::min(cached[i], ms_since(start));
            }
        }

        // Skip the slow uncached runs that would take minutes on a large model.
        constexpr int kUncachedLimit = 256;
        std::printf("tokens so far   with cache   without cache\n");
        for (int n = 16; n <= context; n *= 2) {
            double sum = 0;
            for (int i = n - 8; i < n; ++i) sum += cached[i];
            std::printf("%13d %9.2f ms", n, sum / 8);
            if (n <= kUncachedLimit) {
                const auto start = std::chrono::steady_clock::now();
                forward(model, std::span(tokens).first(n), Logits::last);
                std::printf(" %12.2f ms", ms_since(start));
            }
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
