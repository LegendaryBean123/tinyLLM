#include "kernels.h"

#include <algorithm>
#include <cmath>

void matmul(float* out, const float* w, const float* x, std::size_t rows, std::size_t cols) {
    for (std::size_t r = 0; r < rows; ++r) {
        const float* row = w + r * cols;
        float sum = 0.0f;
        for (std::size_t c = 0; c < cols; ++c) sum += row[c] * x[c];
        out[r] = sum;
    }
}

void rmsnorm(float* out, const float* x, const float* weight, std::size_t n, float eps) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) sum += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(sum / static_cast<float>(n) + eps);
    for (std::size_t i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

void softmax(float* x, std::size_t n) {
    // Subtracting the maximum keeps exp from overflowing.
    const float max = *std::max_element(x, x + n);
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max);
        sum += x[i];
    }
    for (std::size_t i = 0; i < n; ++i) x[i] /= sum;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

void rope(float* x, std::size_t head_dim, std::size_t position, float theta) {
    for (std::size_t i = 0; i < head_dim; i += 2) {
        const float exponent = static_cast<float>(i) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(position) / std::pow(theta, exponent);
        const float c = std::cos(angle), s = std::sin(angle);
        const float a = x[i], b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}

void rope_angles(float* angles, std::size_t head_dim, std::size_t position, float theta) {
    for (std::size_t i = 0; i < head_dim; i += 2) {
        const float exponent = static_cast<float>(i) / static_cast<float>(head_dim);
        const float angle = static_cast<float>(position) / std::pow(theta, exponent);
        angles[i] = std::cos(angle);
        angles[i + 1] = std::sin(angle);
    }
}

void rotate(float* x, const float* angles, std::size_t head_dim) {
    for (std::size_t i = 0; i < head_dim; i += 2) {
        const float c = angles[i], s = angles[i + 1];
        const float a = x[i], b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}
