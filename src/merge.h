#pragma once

#include <cstddef>
#include <optional>
#include <queue>
#include <vector>

// The part of byte-pair encoding that both tokenizers share.

// A piece of the text being merged. Pieces form a linked list in text order.
struct Symbol {
    std::size_t start, length;  // length 0 means merged into its neighbour
    int id;                     // the token for this piece, or -1 if there is none
    int previous = -1, next = -1;
};

struct MergeResult {
    float score;  // higher merges first
    int id;       // the merged token
};

// Repeatedly applies the best merge, the leftmost one first among equals, until none
// is left. `find` returns the result of merging two neighbours, or std::nullopt. The
// queue keeps this fast on long text. Follow `next` from symbol 0 for the result.
template <typename Find>
void merge_symbols(std::vector<Symbol>& symbols, Find find) {
    struct Merge {
        float score;
        int left, right, id;
        std::size_t length;  // to detect merges that are out of date
        bool operator<(const Merge& other) const {
            return score != other.score ? score < other.score : left > other.left;
        }
    };
    const int n = static_cast<int>(symbols.size());
    for (int i = 0; i < n; ++i) {
        symbols[i].previous = i - 1;
        symbols[i].next = i + 1 < n ? i + 1 : -1;
    }

    std::priority_queue<Merge> merges;
    const auto consider = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const Symbol &a = symbols[left], &b = symbols[right];
        if (const std::optional<MergeResult> m = find(a, b)) {
            merges.push({m->score, left, right, m->id, a.length + b.length});
        }
    };
    for (int i = 1; i < n; ++i) consider(i - 1, i);
    while (!merges.empty()) {
        const Merge m = merges.top();
        merges.pop();
        Symbol& left = symbols[m.left];
        Symbol& right = symbols[m.right];
        if (left.length == 0 || right.length == 0 || left.length + right.length != m.length) {
            continue;  // one side has changed since this was queued
        }
        left.length = m.length;
        left.id = m.id;
        left.next = right.next;
        right.length = 0;
        if (left.next >= 0) symbols[left.next].previous = m.left;
        consider(left.previous, m.left);
        consider(m.left, left.next);
    }
}
