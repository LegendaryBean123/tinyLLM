#pragma once

#include <functional>
#include <span>
#include <vector>

#include "decoder.h"
#include "sampler.h"

// Continues `prompt` from an empty context. Calls
// on_token for each new token and returns them all. Stops after max_new_tokens,
// when the model emits one of `stop` (which isn't returned), or when the context is
// full. Throws std::invalid_argument if the prompt is empty or doesn't fit.
std::vector<int> generate(Decoder& decoder, std::span<const int> prompt, int max_new_tokens,
                          Sampler& sampler, std::span<const int> stop,
                          const std::function<void(int)>& on_token = {});
