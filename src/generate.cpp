#include "generate.h"

#include <stdexcept>
#include <string>

#include "tokenizer.h"

std::vector<int> generate(Decoder& decoder, std::span<const int> prompt, int max_new_tokens,
                          Sampler& sampler, const std::function<void(int)>& on_token) {
    if (prompt.empty()) throw std::invalid_argument("the prompt is empty");
    if (prompt.size() > static_cast<std::size_t>(decoder.context())) {
        throw std::invalid_argument("the prompt is " + std::to_string(prompt.size()) +
                                    " tokens, but the context holds " +
                                    std::to_string(decoder.context()));
    }
    std::vector<int> generated;
    if (max_new_tokens <= 0) return generated;

    // Only the last prompt token's logits are needed.
    int position = 0;
    std::span<const float> logits;
    for (const int token : prompt) {
        const bool last = static_cast<std::size_t>(position) + 1 == prompt.size();
        logits = decoder.forward(token, position++, last);
    }
    while (true) {
        const int token = sampler.sample(logits);
        if (token == Tokenizer::kBos || token == Tokenizer::kEos) break;
        generated.push_back(token);
        if (on_token) on_token(token);
        if (static_cast<int>(generated.size()) == max_new_tokens) break;
        if (position == decoder.context()) break;
        logits = decoder.forward(token, position++);
    }
    return generated;
}
