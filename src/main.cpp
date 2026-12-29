#include <cstdio>
#include <cstring>
#include <exception>

#include "cpu_info.h"
#include "model.h"

namespace {

void print_model(const Model& model) {
    const ModelConfig& c = model.config();
    std::printf("Model\n");
    std::printf("  dim:         %d\n", c.dim);
    std::printf("  hidden_dim:  %d\n", c.hidden_dim);
    std::printf("  layers:      %d\n", c.n_layers);
    std::printf("  heads:       %d\n", c.n_heads);
    std::printf("  KV heads:    %d\n", c.n_kv_heads);
    std::printf("  vocab_size:  %d\n", c.vocab_size);
    std::printf("  max_seq_len: %d\n", c.max_seq_len);
    std::printf("  output:      %s\n", c.shared_output ? "shared with embeddings" : "separate");
    std::printf("  file size:   %llu bytes\n",
                static_cast<unsigned long long>(model.file_size()));
}

}  // namespace

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    if (argc == 3 && std::strcmp(argv[1], "-m") == 0) {
        model_path = argv[2];
    } else if (argc != 1) {
        std::fputs("usage: tinyllm [-m model.bin]\n", stderr);
        return 2;
    }

    const CpuFeatures cpu = detect_cpu_features();
    std::fputs(format_cpu_report(cpu).c_str(), stdout);
    if (!cpu.avx2 || !cpu.fma || !cpu.f16c) {
        std::fputs("error: tinyLLM needs AVX2, FMA, and F16C\n", stderr);
        return 1;
    }

    try {
        if (model_path != nullptr) print_model(Model::load_llama2c(model_path));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
