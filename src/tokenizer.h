#pragma once

#include <array>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// SentencePiece-style BPE tokenizer, loaded from llama2.c's tokenizer.bin format.
class Tokenizer {
public:
    static constexpr int kBos = 1;
    static constexpr int kEos = 2;

    // The file doesn't store its vocabulary size, so pass the model's. Throws
    // std::runtime_error if the file doesn't hold exactly that many tokens.
    static Tokenizer load(const std::filesystem::path& path, int vocab_size);

    Tokenizer(Tokenizer&&) = default;
    Tokenizer& operator=(Tokenizer&&) = default;
    Tokenizer(const Tokenizer&) = delete;  // ids_ points into pieces_
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Text is UTF-8. The result doesn't include BOS.
    std::vector<int> encode(std::string_view text) const;

    // The bytes `token` adds after `previous` (kBos at the start). A character
    // can be split across several tokens, so one result may not be valid UTF-8.
    std::string decode(int previous, int token) const;
    std::string decode(std::span<const int> tokens) const;

private:
    Tokenizer() = default;
    int find(std::string_view piece) const;  // -1 if there is no such token

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string_view, int> ids_;  // text tokens only
    std::array<int, 256> byte_ids_{};
};
