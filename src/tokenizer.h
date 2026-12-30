#pragma once

#include <array>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class Tokenizer {
public:
    virtual ~Tokenizer() = default;

    // Text is UTF-8. The result doesn't include BOS.
    virtual std::vector<int> encode(std::string_view text) const = 0;

    // The bytes `token` adds after `previous` (bos() at the start). A character
    // can be split across several tokens, so one result may not be valid UTF-8.
    virtual std::string decode(int previous, int token) const = 0;
    std::string decode(std::span<const int> tokens) const;

    // What to feed the model: the text's tokens, after BOS if this model expects it.
    // Never empty, because a model needs at least one token.
    std::vector<int> encode_prompt(std::string_view text) const;

    int bos() const { return bos_; }  // marks the start of a text
    int eos() const { return eos_; }  // the model emits it at the end of a text

protected:
    int bos_ = 1, eos_ = 2;
    bool adds_bos_ = true;
};

// SentencePiece-style BPE tokenizer, loaded from llama2.c's tokenizer.bin format.
class SentencePieceTokenizer : public Tokenizer {
public:
    // The file doesn't store its vocabulary size, so pass the model's. Throws
    // std::runtime_error if the file doesn't hold exactly that many tokens.
    SentencePieceTokenizer(const std::filesystem::path& path, int vocab_size);
    SentencePieceTokenizer(const SentencePieceTokenizer&) = delete;  // ids_ points into pieces_
    SentencePieceTokenizer& operator=(const SentencePieceTokenizer&) = delete;

    std::vector<int> encode(std::string_view text) const override;
    std::string decode(int previous, int token) const override;
    using Tokenizer::decode;

private:
    int find(std::string_view piece) const;  // -1 if there is no such token

    std::vector<std::string> pieces_;
    std::vector<float> scores_;
    std::unordered_map<std::string_view, int> ids_;  // text tokens only
    std::array<int, 256> byte_ids_{};
};

// Loads the tokenizer from a GGUF file or a llama2.c tokenizer.bin.
std::unique_ptr<Tokenizer> load_tokenizer(const std::filesystem::path& path, int vocab_size);
