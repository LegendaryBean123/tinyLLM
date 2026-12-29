#include "generate.h"

#include "forward.h"
#include "tokenizer.h"

std::vector<int> generate(const Model& model, std::span<const int> prompt, int max_new_tokens,
                          Sampler& sampler, const std::function<void(int)>& on_token) {
    std::vector<int> sequence(prompt.begin(), prompt.end());
    std::vector<int> generated;
    const auto context = static_cast<std::size_t>(model.config().max_seq_len);
    for (int i = 0; i < max_new_tokens && sequence.size() <= context; ++i) {
        const int token = sampler.sample(forward(model, sequence, Logits::last));
        if (token == Tokenizer::kBos || token == Tokenizer::kEos) break;
        sequence.push_back(token);
        generated.push_back(token);
        if (on_token) on_token(token);
    }
    return generated;
}
