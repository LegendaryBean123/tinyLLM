#include "tokenizer.h"

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>

#include "bpe_tokenizer.h"
#include "gguf.h"
#include "merge.h"
#include "mmap_file.h"

namespace {

constexpr int kFirstNormalId = 3;  // after <unk>, BOS, and EOS

int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// The value of a raw-byte token such as "<0x0A>", or -1 for any other token.
int byte_value(std::string_view piece) {
    if (piece.size() != 6 || !piece.starts_with("<0x") || piece[5] != '>') return -1;
    const int high = hex_digit(piece[3]), low = hex_digit(piece[4]);
    return high < 0 || low < 0 ? -1 : high * 16 + low;
}

// Length of the UTF-8 character at the start of `s`, or 1 if it is malformed.
std::size_t char_length(std::string_view s) {
    const auto lead = static_cast<unsigned char>(s[0]);
    const std::size_t n = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (n > s.size()) return 1;
    for (std::size_t i = 1; i < n; ++i) {
        if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) return 1;
    }
    return n;
}

// Adds the leading space, and turns SentencePiece's visible space (U+2581) into
// the ordinary space that tokenizer.bin uses.
std::string normalize(std::string_view text) {
    constexpr std::string_view kVisibleSpace = "\xE2\x96\x81";
    std::string out = " ";
    while (!text.empty()) {
        const bool visible_space = text.starts_with(kVisibleSpace);
        out += visible_space ? ' ' : text[0];
        text.remove_prefix(visible_space ? kVisibleSpace.size() : 1);
    }
    return out;
}

}  // namespace

SentencePieceTokenizer::SentencePieceTokenizer(const std::filesystem::path& path, int vocab_size) {
    const MmapFile file(path);
    std::size_t pos = 0;
    const auto take = [&](std::size_t n) {
        if (n > file.size() - pos) {
            throw std::runtime_error("invalid tokenizer file: it holds fewer than " +
                                     std::to_string(vocab_size) + " tokens");
        }
        const std::byte* p = file.data() + pos;
        pos += n;
        return p;
    };
    const auto read_int = [&] {
        std::int32_t v;
        std::memcpy(&v, take(sizeof v), sizeof v);
        return v;
    };

    const std::int32_t max_length = read_int();
    byte_ids_.fill(-1);
    for (int id = 0; id < vocab_size; ++id) {
        float score;
        std::memcpy(&score, take(sizeof score), sizeof score);
        const std::int32_t length = read_int();
        if (length < 0 || length > max_length) {
            throw std::runtime_error("invalid tokenizer file: bad length for token " +
                                     std::to_string(id));
        }
        const std::byte* bytes = take(static_cast<std::size_t>(length));
        pieces_.emplace_back(reinterpret_cast<const char*>(bytes),
                             static_cast<std::size_t>(length));
        scores_.push_back(score);
    }
    if (pos != file.size()) {
        throw std::runtime_error("invalid tokenizer file: it holds more than " +
                                 std::to_string(vocab_size) + " tokens");
    }

    // Special and raw-byte tokens stay out of ids_, so that typing "<0x0A>"
    // gives those six characters and not a newline.
    for (int id = kFirstNormalId; id < vocab_size; ++id) {
        const int byte = byte_value(pieces_[id]);
        if (byte >= 0) {
            byte_ids_[byte] = id;
        } else {
            ids_.emplace(pieces_[id], id);
        }
    }
    for (const int id : byte_ids_) {
        if (id < 0) throw std::runtime_error("invalid tokenizer file: missing raw-byte tokens");
    }
}

int SentencePieceTokenizer::find(std::string_view piece) const {
    const auto it = ids_.find(piece);
    return it == ids_.end() ? -1 : it->second;
}

std::vector<int> SentencePieceTokenizer::encode(std::string_view input) const {
    if (input.empty()) return {};
    const std::string normalized = normalize(input);
    const std::string_view text = normalized;

    // Start with one symbol per character.
    std::vector<Symbol> symbols;
    for (std::size_t pos = 0; pos < text.size();) {
        const std::size_t n = char_length(text.substr(pos));
        symbols.push_back({pos, n, find(text.substr(pos, n))});
        pos += n;
    }

    merge_symbols(symbols, [&](const Symbol& a, const Symbol& b) -> std::optional<MergeResult> {
        const int id = find(text.substr(a.start, a.length + b.length));
        if (id < 0) return std::nullopt;
        return MergeResult{scores_[id], id};
    });

    std::vector<int> tokens;
    for (int i = 0; i >= 0; i = symbols[i].next) {
        if (symbols[i].id >= 0) {
            tokens.push_back(symbols[i].id);
        } else {
            for (const char c : text.substr(symbols[i].start, symbols[i].length)) tokens.push_back(byte_ids_[static_cast<unsigned char>(c)]);
        }
    }
    return tokens;
}

std::string SentencePieceTokenizer::decode(int previous, int token) const {
    if (token < 0 || token >= static_cast<int>(pieces_.size())) {
        throw std::invalid_argument("token ID out of range");
    }
    if (token == bos() || token == eos()) return "";
    const std::string& piece = pieces_[token];
    const int byte = byte_value(piece);
    if (byte >= 0) return std::string(1, static_cast<char>(byte));
    // Undo the space that encode adds.
    if (previous == bos() && piece.starts_with(' ')) return piece.substr(1);
    return piece;
}

std::string Tokenizer::decode(std::span<const int> tokens) const {
    std::string text;
    int previous = bos();
    for (const int token : tokens) {
        text += decode(previous, token);
        previous = token;
    }
    return text;
}

std::vector<int> Tokenizer::encode_prompt(std::string_view text) const {
    std::vector<int> tokens = encode(text);
    if (adds_bos_ || tokens.empty()) tokens.insert(tokens.begin(), bos());
    return tokens;
}

std::unique_ptr<Tokenizer> load_tokenizer(const std::filesystem::path& path, int vocab_size) {
    {
        const MmapFile file(path);
        const std::span<const std::byte> bytes(file.data(), file.size());
        if (GgufFile::has_magic(bytes)) {
            return std::make_unique<BpeTokenizer>(GgufFile(bytes), vocab_size);
        }
    }
    return std::make_unique<SentencePieceTokenizer>(path, vocab_size);
}
