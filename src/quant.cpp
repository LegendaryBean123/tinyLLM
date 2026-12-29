#include "quant.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {

void quantize_block(BlockQ8& out, const float* x) {
    float max = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) max = std::max(max, std::abs(x[i]));
    const float scale = max / 127.0f;
    const float inverse = scale != 0 ? 1.0f / scale : 0.0f;
    out.scale = float_to_fp16(scale);
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
        out.q[i] = static_cast<std::int8_t>(std::round(x[i] * inverse));
    }
}

void quantize_block(BlockQ4& out, const float* x) {
    // The value furthest from zero maps to -8, the one end without a positive twin.
    float furthest = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
        if (std::abs(x[i]) > std::abs(furthest)) furthest = x[i];
    }
    const float scale = furthest / -8.0f;
    const float inverse = scale != 0 ? 1.0f / scale : 0.0f;
    out.scale = float_to_fp16(scale);
    const auto nibble = [&](float v) {
        return static_cast<std::uint8_t>(std::min(15, static_cast<int>(v * inverse + 8.5f)));
    };
    for (std::size_t i = 0; i < 16; ++i) {
        out.q[i] = static_cast<std::uint8_t>(nibble(x[i]) | nibble(x[i + 16]) << 4);
    }
}

int q4_value(const BlockQ4& b, std::size_t i) {
    return (i < 16 ? b.q[i] & 0x0F : b.q[i - 16] >> 4) - 8;
}

template <typename Block>
float dot_row(const std::byte* row, const std::int8_t* x, const float* scales, std::size_t cols) {
    const Block* blocks = reinterpret_cast<const Block*>(row);
    float sum = 0;
    for (std::size_t b = 0; b < cols / kQuantBlock; ++b) {
        sum += static_cast<float>(block_dot(blocks[b], x + b * kQuantBlock)) *
               (fp16_to_float(blocks[b].scale) * scales[b]);
    }
    return sum;
}

}  // namespace

const char* type_name(WeightType type) {
    switch (type) {
        case WeightType::f32: return "fp32";
        case WeightType::q4_0: return "Q4_0";
        case WeightType::q8_0: return "Q8_0";
    }
    return "unknown";
}

std::size_t row_bytes(WeightType type, std::size_t cols) {
    switch (type) {
        case WeightType::f32: return cols * sizeof(float);
        case WeightType::q4_0: return cols / kQuantBlock * sizeof(BlockQ4);
        case WeightType::q8_0: return cols / kQuantBlock * sizeof(BlockQ8);
    }
    throw std::invalid_argument("unknown weight type");
}

float fp16_to_float(std::uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

std::uint16_t float_to_fp16(float f) {
    return static_cast<std::uint16_t>(
        _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
}

void quantize_row(WeightType type, std::byte* out, const float* x, std::size_t cols) {
    if (cols % kQuantBlock != 0) throw std::invalid_argument("row length is not a multiple of 32");
    const std::size_t n = cols / kQuantBlock;
    if (type == WeightType::q8_0) {
        BlockQ8* blocks = reinterpret_cast<BlockQ8*>(out);
        for (std::size_t b = 0; b < n; ++b) quantize_block(blocks[b], x + b * kQuantBlock);
    } else if (type == WeightType::q4_0) {
        BlockQ4* blocks = reinterpret_cast<BlockQ4*>(out);
        for (std::size_t b = 0; b < n; ++b) quantize_block(blocks[b], x + b * kQuantBlock);
    } else {
        throw std::invalid_argument("not a quantized type");
    }
}

void dequantize_row(WeightType type, float* out, const std::byte* row, std::size_t cols) {
    if (type == WeightType::f32) {
        std::copy_n(reinterpret_cast<const float*>(row), cols, out);
        return;
    }
    for (std::size_t i = 0; i < cols; ++i) {
        const std::size_t b = i / kQuantBlock, j = i % kQuantBlock;
        if (type == WeightType::q8_0) {
            const BlockQ8& block = reinterpret_cast<const BlockQ8*>(row)[b];
            out[i] = fp16_to_float(block.scale) * static_cast<float>(block.q[j]);
        } else {
            const BlockQ4& block = reinterpret_cast<const BlockQ4*>(row)[b];
            out[i] = fp16_to_float(block.scale) * static_cast<float>(q4_value(block, j));
        }
    }
}

void QuantizedInput::resize(std::size_t n, std::size_t cols) {
    cols_ = cols;
    const std::size_t size = n * cols;
    if (values_.size() < size) {
        values_.resize(size);
        scales_.resize(size / kQuantBlock);
        sums8_.resize(size / kQuantBlock);
    }
}

void QuantizedInput::set(std::size_t t, const float* x) {
    for (std::size_t b = 0; b < cols_ / kQuantBlock; ++b, x += kQuantBlock) {
        const std::size_t block = t * cols_ / kQuantBlock + b;
        float max = 0;
        for (std::size_t i = 0; i < kQuantBlock; ++i) max = std::max(max, std::abs(x[i]));
        // Too small to divide by; it contributes nothing anyway.
        const float inverse = max > 1e-30f ? 127.0f / max : 0.0f;
        std::int32_t sum = 0;
        for (std::size_t i = 0; i < kQuantBlock; ++i) {
            // Halves round to even, like the AVX2 conversion.
            const auto q = static_cast<std::int8_t>(std::lrint(x[i] * inverse));
            values_[block * kQuantBlock + i] = q;
            sum += q;
        }
        scales_[block] = max / 127.0f;
        sums8_[block] = 8 * sum;
    }
}

std::int32_t block_dot(const BlockQ8& w, const std::int8_t* x) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) sum += w.q[i] * x[i];
    return sum;
}

std::int32_t block_dot(const BlockQ4& w, const std::int8_t* x) {
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) sum += q4_value(w, i) * x[i];
    return sum;
}

float dot_quantized(WeightType type, const std::byte* row, const QuantizedInput& x, std::size_t t,
                    std::size_t cols) {
    return type == WeightType::q8_0 ? dot_row<BlockQ8>(row, x.values(t), x.scales(t), cols)
                                    : dot_row<BlockQ4>(row, x.values(t), x.scales(t), cols);
}
