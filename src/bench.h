#pragma once

#include "model.h"
#include "threadpool.h"

// Measures prompt and generation speed and peak memory, and prints the results.
void run_bench(const Model& model, ThreadPool& pool);
