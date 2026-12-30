#include "generate.h"

#include <algorithm>
#include <stdexcept>
#include <string>

std::vector<int> generate(Decoder& decoder, std::span<const int> prompt, int max_new_tokens,
                          Sampler& sampler, std::span<const int> stop,
                          const std::function<void(int)>& on_token) {
    if (prompt.empty()) throw std::invalid_argument("the prompt is empty");
    if (prompt.size() > static_cast<std::size_t>(decoder.context())) {
        throw std::invalid_argument("the prompt is " + std::to_string(prompt.size()) +
                                    " tokens, but the context holds " +
                                    std::to_string(decoder.context()));
    }
    std::vector<int> generated;
    if (max_new_tokens <= 0) return generated;

    std::span<const float> logits = decoder.prefill(prompt, 0);
    int position = static_cast<int>(prompt.size());
    while (true) {
        const int token = sampler.sample(logits);
        if (std::find(stop.begin(), stop.end(), token) != stop.end()) break;
        generated.push_back(token);
        if (on_token) on_token(token);
        if (static_cast<int>(generated.size()) == max_new_tokens) break;
        if (position == decoder.context()) break;
        logits = decoder.forward(token, position++);
    }
    return generated;
}
