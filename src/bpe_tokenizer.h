#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "gguf.h"
#include "tokenizer.h"

// GPT-2-style BPE tokenizer with SmolLM's splitting rules, loaded from a GGUF file.
// The text is first split into words, and merges never cross from one to the next.
//
// Special tokens such as <|endoftext|> are never produced from text. SmolLM2 has no
// token for 21 of the 256 bytes, such as 0x04; like llama.cpp, encode() drops those.
// Malformed UTF-8 becomes U+FFFD.
class BpeTokenizer : public Tokenizer {
public:
    // Throws std::runtime_error if the file's tokenizer is invalid or of another kind.
    BpeTokenizer(const GgufFile& file, int vocab_size);

    std::vector<int> encode(std::string_view text) const override;
    std::string decode(int previous, int token) const override;
    using Tokenizer::decode;

private:
    struct Merge {
        int rank, id;
    };
    static std::uint64_t pair_key(int left, int right) {
        return static_cast<std::uint64_t>(left) << 32 | static_cast<std::uint32_t>(right);
    }

    std::vector<std::string> pieces_;  // as plain bytes; empty for special tokens
    std::array<int, 256> byte_ids_{};
    std::unordered_map<std::uint64_t, Merge> merges_;
};

// The length in bytes of each word of valid UTF-8 text. These are the matches of
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
// after setting each \p{N} character apart, and whatever lies between the matches.
std::vector<std::size_t> split_words(std::string_view text);
