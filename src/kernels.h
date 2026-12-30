#pragma once

#include <cstddef>

// Plain scalar kernels. They stay in the project permanently, as the reference
// the fast versions are tested against.

// out[rows] = w[rows, cols] * x[cols]
void matmul(float* out, const float* w, const float* x, std::size_t rows, std::size_t cols);

// out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]
void rmsnorm(float* out, const float* x, const float* weight, std::size_t n, float eps);

// In place.
void softmax(float* x, std::size_t n);

// x * sigmoid(x)
float silu(float x);

// Rotates adjacent pairs (0,1), (2,3), ... of one head's vector in place.
void rope(float* x, std::size_t head_dim, std::size_t position, float theta);

// The same in two steps, because one position's angles are the same in every head and
// layer: rope_angles writes head_dim values, a cosine and a sine for each pair.
void rope_angles(float* angles, std::size_t head_dim, std::size_t position, float theta);
void rotate(float* x, const float* angles, std::size_t head_dim);
