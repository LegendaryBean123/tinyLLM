#pragma once

#include "model.h"
#include "threadpool.h"

// Measures prompt and generation speed and peak memory, and prints the results.
// `context` is as for Decoder; its cache counts towards the memory.
void run_bench(const Model& model, ThreadPool& pool, int context);
