#pragma once

#include <functional>
#include <span>
#include <string>
#include <vector>

#include "model.h"

// Called with the name and values of each intermediate step, for tests.
// Names match those written by tools/dump_reference.py.
using StepObserver = std::function<void(const std::string& name, std::span<const float> values)>;

enum class Logits { all, last };

// Runs the whole sequence from scratch. Returns logits [n_tokens, vocab_size], or
// only the last position's [vocab_size] with Logits::last, which is much faster.
// Throws std::invalid_argument if the sequence is empty or too long, or if a
// token is out of range.
std::vector<float> forward(const Model& model, std::span<const int> tokens,
                           Logits which = Logits::all, const StepObserver& observe = {});
