#include "bench.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "decoder.h"
#include "tokenizer.h"

namespace {

// Keep these fixed, so that rows in bench/RESULTS.md stay comparable.
constexpr int kPromptTokens = 128;
constexpr int kGeneratedTokens = 64;
constexpr int kRuns = 5;

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int top_token(std::span<const float> logits) {
    return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

void print_speed(const char* name, std::vector<double> speeds) {
    std::sort(speeds.begin(), speeds.end());
    std::printf("  %-11s %8.2f tokens/s  (range %.2f to %.2f)\n", name, speeds[speeds.size() / 2],
                speeds.front(), speeds.back());
}

}  // namespace

void run_bench(const Model& model) {
    const int vocab = model.config().vocab_size;
    if (model.config().max_seq_len < kPromptTokens + kGeneratedTokens) {
        throw std::runtime_error("the model's context is too short for the benchmark");
    }
    Decoder decoder(model);

    // The speed doesn't depend on which tokens these are.
    std::vector<int> prompt = {Tokenizer::kBos};
    while (prompt.size() < kPromptTokens) {
        prompt.push_back(3 + static_cast<int>(prompt.size() * 7919 % (vocab - 3)));
    }

    std::vector<double> prompt_speeds, generation_speeds;
    for (int run = -1; run < kRuns; ++run) {  // run -1 is the warm-up
        auto start = std::chrono::steady_clock::now();
        std::span<const float> logits;
        for (int i = 0; i < kPromptTokens; ++i) {
            logits = decoder.forward(prompt[i], i, i + 1 == kPromptTokens);
        }
        const double prompt_seconds = seconds_since(start);

        // Greedy, and carries on past an end-of-text token.
        start = std::chrono::steady_clock::now();
        for (int i = 0; i < kGeneratedTokens; ++i) {
            logits = decoder.forward(top_token(logits), kPromptTokens + i);
        }
        const double generation_seconds = seconds_since(start);

        if (run >= 0) {
            prompt_speeds.push_back(kPromptTokens / prompt_seconds);
            generation_speeds.push_back(kGeneratedTokens / generation_seconds);
        }
    }

    PROCESS_MEMORY_COUNTERS memory{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof memory)) {
        throw std::runtime_error("cannot read the process's memory use");
    }
    constexpr double kMB = 1e6;
    std::printf("Benchmark: %d prompt + %d generated tokens, median of %d runs\n", kPromptTokens,
                kGeneratedTokens, kRuns);
    print_speed("prompt", prompt_speeds);
    print_speed("generation", generation_speeds);
    std::printf("  model       %8.1f MB\n", static_cast<double>(model.file_size()) / kMB);
    std::printf("  KV cache    %8.1f MB\n", static_cast<double>(decoder.cache_bytes()) / kMB);
    // The first includes the parts of the mapped model file that were read.
    std::printf("  peak memory %8.1f MB\n", static_cast<double>(memory.PeakWorkingSetSize) / kMB);
    std::printf("  peak private%8.1f MB\n", static_cast<double>(memory.PeakPagefileUsage) / kMB);
}
