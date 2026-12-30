#include "bpe_tokenizer.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>

#include "merge.h"
#include "unicode_ranges.h"

namespace {

// Values of tokenizer.ggml.token_type.
constexpr std::int64_t kNormalToken = 1;
constexpr std::int64_t kControlToken = 3;

[[noreturn]] void invalid(const std::string& reason) {
    throw std::runtime_error("invalid tokenizer in the GGUF file: " + reason);
}

struct Character {
    char32_t code;
    std::size_t length;  // in bytes; 0 if malformed
};

// The UTF-8 character at the start of `s`, which must not be empty.
Character read_character(std::string_view s) {
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(s[i]); };
    const unsigned lead = byte(0);
    if (lead < 0x80) return {lead, 1};
    const std::size_t length = lead < 0xC2 ? 0 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : lead < 0xF5 ? 4 : 0;
    if (length == 0 || length > s.size()) return {0, 0};
    char32_t code = lead & (0x7F >> length);
    for (std::size_t i = 1; i < length; ++i) {
        if ((byte(i) & 0xC0) != 0x80) return {0, 0};
        code = code << 6 | (byte(i) & 0x3F);
    }
    const bool too_long = (length == 3 && code < 0x800) || (length == 4 && code < 0x10000);
    if (too_long || (code >= 0xD800 && code < 0xE000) || code > 0x10FFFF) return {0, 0};
    return {code, length};
}

std::string replace_malformed(std::string_view text) {
    std::string out;
    while (!text.empty()) {
        const std::size_t length = read_character(text).length;
        if (length == 0) {
            out += "\xEF\xBF\xBD";  // U+FFFD
        } else {
            out += text.substr(0, length);
        }
        text.remove_prefix(std::max<std::size_t>(length, 1));
    }
    return out;
}

bool in_ranges(std::span<const UnicodeRange> ranges, char32_t c) {
    const auto it = std::upper_bound(ranges.begin(), ranges.end(), c,
                                     [](char32_t code, const UnicodeRange& r) { return code < r.first; });
    return it != ranges.begin() && c <= std::prev(it)->last;
}

enum class Kind { letter, number, space, other, end };

Kind kind_of(char32_t c) {
    if (in_ranges(kLetterRanges, c)) return Kind::letter;
    if (in_ranges(kNumberRanges, c)) return Kind::number;
    if (in_ranges(kSpaceRanges, c)) return Kind::space;
    return Kind::other;
}

// GPT-2 vocabularies write every byte as a visible character: printable ones as
// themselves, the other 68 as U+0100 onwards. Returns the byte, or -1.
int visible_to_byte(char32_t c) {
    const auto is_printable = [](char32_t b) {
        return (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xFF && b != 0xAD);
    };
    if (c < 0x100) return is_printable(c) ? static_cast<int>(c) : -1;
    char32_t next = 0x100;
    for (char32_t b = 0; b < 0x100; ++b) {
        if (!is_printable(b) && next++ == c) return static_cast<int>(b);
    }
    return -1;
}

std::string visible_to_bytes(std::string_view s) {
    std::string out;
    while (!s.empty()) {
        const Character c = read_character(s);
        const int byte = c.length == 0 ? -1 : visible_to_byte(c.code);
        if (byte < 0) invalid("a token has an unexpected character");
        out += static_cast<char>(byte);
        s.remove_prefix(c.length);
    }
    return out;
}

}  // namespace

std::vector<std::size_t> split_words(std::string_view text) {
    struct Char {
        char32_t code;
        Kind kind;
        std::size_t start;
    };
    std::vector<Char> chars;
    for (std::size_t at = 0; at < text.size();) {
        const Character c = read_character(text.substr(at));
        if (c.length == 0) throw std::invalid_argument("the text is not valid UTF-8");
        chars.push_back({c.code, kind_of(c.code), at});
        at += c.length;
    }
    const std::size_t n = chars.size();
    chars.push_back({0, Kind::end, text.size()});
    const auto run_end = [&](std::size_t i) {
        const Kind kind = chars[i].kind;
        while (chars[i].kind == kind) ++i;
        return i;
    };

    std::vector<std::size_t> lengths;
    for (std::size_t i = 0; i < n;) {
        std::size_t end = i + 1;
        const Kind kind = chars[i].kind;
        const char32_t next = chars[i + 1].code;
        const Kind next_kind = chars[i + 1].kind;
        if (kind == Kind::number) {
            // Alone.
        } else if (chars[i].code == '\'' && (next == 's' || next == 't' || next == 'm' || next == 'd')) {
            end = i + 2;
        } else if (chars[i].code == '\'' && i + 2 < n &&
                   ((next == 'r' && chars[i + 2].code == 'e') ||
                    (next == 'v' && chars[i + 2].code == 'e') ||
                    (next == 'l' && chars[i + 2].code == 'l'))) {
            end = i + 3;
        } else if (kind != Kind::space) {
            end = run_end(i);
        } else if (chars[i].code == ' ' && (next_kind == Kind::letter || next_kind == Kind::other)) {
            end = run_end(i + 1);  // one space joins the word after it
        } else {
            // The last space of a run is left for the next word. Numbers were set apart
            // first, so nothing follows a run in front of one.
            end = run_end(i);
            const bool word_follows = chars[end].kind == Kind::letter || chars[end].kind == Kind::other;
            if (word_follows && end > i + 1) --end;
        }
        lengths.push_back(chars[end].start - chars[i].start);
        i = end;
    }
    return lengths;
}

BpeTokenizer::BpeTokenizer(const GgufFile& file, int vocab_size) {
    const std::string_view model = file.get_string("tokenizer.ggml.model");
    const std::string_view rules =
        file.has("tokenizer.ggml.pre") ? file.get_string("tokenizer.ggml.pre") : "";
    if (model != "gpt2" || rules != "smollm") {
        throw std::runtime_error("unsupported tokenizer: '" + std::string(model) + "' with '" +
                                 std::string(rules) + "' splitting rules; only 'gpt2' with 'smollm' is");
    }
    const auto tokens = file.get_strings("tokenizer.ggml.tokens");
    const auto types = file.get_ints("tokenizer.ggml.token_type");
    if (tokens.size() != static_cast<std::size_t>(vocab_size) || types.size() != tokens.size()) {
        invalid("it doesn't have one token per row of the embeddings");
    }

    std::unordered_map<std::string_view, int> ids;  // normal tokens only
    byte_ids_.fill(-1);
    for (int id = 0; id < vocab_size; ++id) {
        if (types[id] == kNormalToken) {
            pieces_.push_back(visible_to_bytes(tokens[id]));
            if (!ids.emplace(tokens[id], id).second) invalid("a token appears twice");
            if (pieces_.back().size() == 1) {
                byte_ids_[static_cast<unsigned char>(pieces_.back()[0])] = id;
            }
        } else if (types[id] == kControlToken) {
            pieces_.emplace_back();
        } else {
            invalid("token type " + std::to_string(types[id]) + " is not supported");
        }
    }

    const auto merges = file.get_strings("tokenizer.ggml.merges");
    const auto find = [&](const std::string& piece) {
        const auto it = ids.find(piece);
        if (it == ids.end()) invalid("a merge uses an unknown token");
        return it->second;
    };
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const std::size_t space = merges[rank].find(' ');
        if (space == std::string_view::npos) invalid("a merge is not a pair");
        const std::string left(merges[rank].substr(0, space));
        const std::string right(merges[rank].substr(space + 1));
        merges_.emplace(pair_key(find(left), find(right)),
                        Merge{static_cast<int>(rank), find(left + right)});
    }

    const auto token_id = [&](std::string_view key) {
        const std::int64_t id = file.get_int(key);
        if (id < 0 || id >= vocab_size) invalid("a special token is out of range");
        return static_cast<int>(id);
    };
    eos_ = token_id("tokenizer.ggml.eos_token_id");
    bos_ = file.has("tokenizer.ggml.bos_token_id") ? token_id("tokenizer.ggml.bos_token_id") : eos_;
    adds_bos_ = file.has("tokenizer.ggml.add_bos_token") && file.get_bool("tokenizer.ggml.add_bos_token");
}

std::vector<int> BpeTokenizer::encode(std::string_view input) const {
    const std::string text = replace_malformed(input);
    std::vector<int> tokens;
    std::vector<Symbol> symbols;
    std::size_t at = 0;
    for (const std::size_t length : split_words(text)) {
        symbols.clear();
        for (const std::size_t end = at + length; at < end; ++at) {
            symbols.push_back({at, 1, byte_ids_[static_cast<unsigned char>(text[at])]});
        }
        merge_symbols(symbols, [&](const Symbol& a, const Symbol& b) -> std::optional<MergeResult> {
            if (a.id < 0 || b.id < 0) return std::nullopt;
            const auto it = merges_.find(pair_key(a.id, b.id));
            if (it == merges_.end()) return std::nullopt;
            return MergeResult{-static_cast<float>(it->second.rank), it->second.id};
        });
        for (int i = 0; i >= 0; i = symbols[i].next) {
            if (symbols[i].id >= 0) tokens.push_back(symbols[i].id);
        }
    }
    return tokens;
}

std::string BpeTokenizer::decode(int, int token) const {
    if (token < 0 || token >= static_cast<int>(pieces_.size())) {
        throw std::invalid_argument("token ID out of range");
    }
    return pieces_[token];
}
