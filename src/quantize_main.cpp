#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

#include "model.h"

int wmain(int argc, wchar_t** argv) {
    const std::wstring format = argc == 4 ? argv[3] : L"";
    WeightType type, embedding_type;
    if (format == L"q8_0") {
        type = embedding_type = WeightType::q8_0;
    } else if (format == L"q4_0") {
        type = WeightType::q4_0;
        embedding_type = WeightType::q8_0;
    } else if (format == L"q4_0-pure") {
        type = embedding_type = WeightType::q4_0;
    } else {
        std::fputs(
            "usage: quantize input.bin output.bin format\n"
            "\n"
            "formats:\n"
            "  q8_0       8-bit weights\n"
            "  q4_0       4-bit weights with 8-bit token embeddings, as llama.cpp does\n"
            "  q4_0-pure  4-bit weights, embeddings included\n",
            stderr);
        return 2;
    }
    try {
        const std::filesystem::path input = argv[1], output = argv[2];
        if (std::filesystem::exists(output)) {
            throw std::runtime_error("the output file already exists");
        }
        const Model model = Model::load(input);
        quantize_model(model, output, type, embedding_type);
        const Model result = Model::load(output);
        std::printf("%.1f MB -> %.1f MB (%.2fx smaller)\n",
                    static_cast<double>(model.file_size()) / 1e6,
                    static_cast<double>(result.file_size()) / 1e6,
                    static_cast<double>(model.file_size()) /
                        static_cast<double>(result.file_size()));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
