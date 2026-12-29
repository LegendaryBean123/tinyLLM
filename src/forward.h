#pragma once

#include <functional>
#include <span>
#include <string>
#include <vector>

#include "model.h"

// Called with the name and values of each intermediate step, for tests.
// Names match those written by tools/dump_reference.py.
using StepObserver = std::function<void(const std::string& name, std::span<const float> values)>;

// Runs the whole sequence from scratch and returns logits [n_tokens, vocab_size].
// Throws std::invalid_argument if the sequence is empty or too long, or if a
// token is out of range.
std::vector<float> forward(const Model& model, std::span<const int> tokens,
                           const StepObserver& observe = {});
