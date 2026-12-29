#include "tokenizer.h"

#include <cstdint>
#include <cstring>
#include <queue>
#include <stdexcept>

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

// A piece of the text being merged. Pieces form a linked list in text order.
struct Symbol {
    std::size_t start, length;  // length 0 means merged into its neighbour
    int previous, next;         // -1 at the ends
};

struct Merge {
    float score;
    int left, right;
    std::size_t length;  // to detect merges that are out of date

    // The best score comes first, then the leftmost pair.
    bool operator<(const Merge& other) const {
        return score != other.score ? score < other.score : left > other.left;
    }
};

}  // namespace

Tokenizer Tokenizer::load(const std::filesystem::path& path, int vocab_size) {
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
    Tokenizer t;
    t.byte_ids_.fill(-1);
    for (int id = 0; id < vocab_size; ++id) {
        float score;
        std::memcpy(&score, take(sizeof score), sizeof score);
        const std::int32_t length = read_int();
        if (length < 0 || length > max_length) {
            throw std::runtime_error("invalid tokenizer file: bad length for token " +
                                     std::to_string(id));
        }
        const std::byte* bytes = take(static_cast<std::size_t>(length));
        t.pieces_.emplace_back(reinterpret_cast<const char*>(bytes),
                               static_cast<std::size_t>(length));
        t.scores_.push_back(score);
    }
    if (pos != file.size()) {
        throw std::runtime_error("invalid tokenizer file: it holds more than " +
                                 std::to_string(vocab_size) + " tokens");
    }

    // Special and raw-byte tokens stay out of ids_, so that typing "<0x0A>"
    // gives those six characters and not a newline.
    for (int id = kFirstNormalId; id < vocab_size; ++id) {
        const int byte = byte_value(t.pieces_[id]);
        if (byte >= 0) {
            t.byte_ids_[byte] = id;
        } else {
            t.ids_.emplace(t.pieces_[id], id);
        }
    }
    for (const int id : t.byte_ids_) {
        if (id < 0) throw std::runtime_error("invalid tokenizer file: missing raw-byte tokens");
    }
    return t;
}

int Tokenizer::find(std::string_view piece) const {
    const auto it = ids_.find(piece);
    return it == ids_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(std::string_view input) const {
    if (input.empty()) return {};
    const std::string normalized = normalize(input);
    const std::string_view text = normalized;

    // Start with one symbol per character.
    std::vector<Symbol> symbols;
    for (std::size_t pos = 0; pos < text.size();) {
        const std::size_t n = char_length(text.substr(pos));
        const int i = static_cast<int>(symbols.size());
        symbols.push_back({pos, n, i - 1, i + 1});
        pos += n;
    }
    symbols.back().next = -1;

    // Repeatedly apply the best merge. A queue keeps this fast on long text.
    std::priority_queue<Merge> merges;
    const auto consider = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const std::size_t length = symbols[left].length + symbols[right].length;
        const int id = find(text.substr(symbols[left].start, length));
        if (id >= 0) merges.push({scores_[id], left, right, length});
    };
    for (int i = 1; i < static_cast<int>(symbols.size()); ++i) consider(i - 1, i);
    while (!merges.empty()) {
        const Merge m = merges.top();
        merges.pop();
        Symbol& left = symbols[m.left];
        Symbol& right = symbols[m.right];
        if (left.length == 0 || right.length == 0 || left.length + right.length != m.length) {
            continue;  // one side has changed since this was queued
        }
        left.length = m.length;
        left.next = right.next;
        right.length = 0;
        if (left.next >= 0) symbols[left.next].previous = m.left;
        consider(left.previous, m.left);
        consider(m.left, left.next);
    }

    std::vector<int> tokens;
    for (int i = 0; i >= 0; i = symbols[i].next) {
        const std::string_view piece = text.substr(symbols[i].start, symbols[i].length);
        const int id = find(piece);
        if (id >= 0) {
            tokens.push_back(id);
        } else {
            for (const char c : piece) tokens.push_back(byte_ids_[static_cast<unsigned char>(c)]);
        }
    }
    return tokens;
}

std::string Tokenizer::decode(int previous, int token) const {
    if (token < 0 || token >= static_cast<int>(pieces_.size())) {
        throw std::invalid_argument("token ID out of range");
    }
    if (token == kBos || token == kEos) return "";
    const std::string& piece = pieces_[token];
    const int byte = byte_value(piece);
    if (byte >= 0) return std::string(1, static_cast<char>(byte));
    // Undo the space that encode adds.
    if (previous == kBos && piece.starts_with(' ')) return piece.substr(1);
    return piece;
}

std::string Tokenizer::decode(std::span<const int> tokens) const {
    std::string text;
    int previous = kBos;
    for (const int token : tokens) {
        text += decode(previous, token);
        previous = token;
    }
    return text;
}
