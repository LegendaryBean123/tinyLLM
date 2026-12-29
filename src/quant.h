#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// Weight formats, with the same names, numbers and layouts as in GGUF files.
enum class WeightType : std::int32_t { f32 = 0, q4_0 = 2, q8_0 = 8 };

inline constexpr std::size_t kQuantBlock = 32;  // weights per block

struct BlockQ8 {
    std::uint16_t scale;  // fp16
    std::int8_t q[32];    // weight = scale * q
};
static_assert(sizeof(BlockQ8) == 34);

struct BlockQ4 {
    std::uint16_t scale;  // fp16
    // Weight = scale * (nibble - 8). Byte i holds weight i in its low half and
    // weight i + 16 in its high half.
    std::uint8_t q[16];
};
static_assert(sizeof(BlockQ4) == 18);

const char* type_name(WeightType type);

// Bytes needed for one row. Quantized rows must be a multiple of 32 long.
std::size_t row_bytes(WeightType type, std::size_t cols);

float fp16_to_float(std::uint16_t h);
std::uint16_t float_to_fp16(float f);

// Converts one row of weights. `cols` must be a multiple of 32.
void quantize_row(WeightType type, std::byte* out, const float* x, std::size_t cols);
void dequantize_row(WeightType type, float* out, const std::byte* row, std::size_t cols);

// Input vectors for a quantized matmul, converted to int8 with one scale per 32.
class QuantizedInput {
public:
    void resize(std::size_t n, std::size_t cols);  // allocates only if it must grow
    void set(std::size_t t, const float* x);       // scalar
    void set_avx2(std::size_t t, const float* x);  // same result, faster

    const std::int8_t* values(std::size_t t) const { return &values_[t * cols_]; }
    const float* scales(std::size_t t) const { return &scales_[t * cols_ / kQuantBlock]; }
    // 8 x the sum of each block's values, which the 4-bit kernel needs.
    const std::int32_t* sums8(std::size_t t) const { return &sums8_[t * cols_ / kQuantBlock]; }

private:
    std::size_t cols_ = 0;
    std::vector<std::int8_t> values_;
    std::vector<float> scales_;
    std::vector<std::int32_t> sums8_;
};

// Scalar kernels: the reference for the ones in quant_avx2.h.
std::int32_t block_dot(const BlockQ8& w, const std::int8_t* x);
std::int32_t block_dot(const BlockQ4& w, const std::int8_t* x);
float dot_quantized(WeightType type, const std::byte* row, const QuantizedInput& x, std::size_t t,
                    std::size_t cols);
