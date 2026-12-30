#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

// Reads the structure of a GGUF file (version 2 or 3): settings of various types,
// followed by named tensors. Strings and tensors point into the file's bytes, which
// must outlive this object. Every error is a std::runtime_error.
class GgufFile {
public:
    struct Tensor {
        std::vector<std::uint64_t> dims;  // the row length comes first
        std::uint32_t type;               // ggml's number for it; see WeightType
        std::uint64_t offset;             // from the start of the tensor data
    };

    static bool has_magic(std::span<const std::byte> bytes);
    explicit GgufFile(std::span<const std::byte> bytes);

    // The getters throw if the setting is missing or has another kind of type.
    bool has(std::string_view key) const { return values_.contains(key); }
    std::int64_t get_int(std::string_view key) const;
    double get_float(std::string_view key) const;
    bool get_bool(std::string_view key) const;
    std::string_view get_string(std::string_view key) const;
    std::vector<std::int64_t> get_ints(std::string_view key) const;
    std::vector<std::string_view> get_strings(std::string_view key) const;

    const std::map<std::string_view, Tensor>& tensors() const { return tensors_; }
    // The tensor's bytes. Throws if they don't all lie inside the file.
    const std::byte* data(const Tensor& tensor, std::uint64_t bytes) const;

private:
    using Value = std::variant<std::int64_t, double, bool, std::string_view,
                               std::vector<std::int64_t>, std::vector<double>,
                               std::vector<std::string_view>>;
    template <typename T>
    const T& get(std::string_view key, const char* kind) const;

    std::map<std::string_view, Value> values_;
    std::map<std::string_view, Tensor> tensors_;
    std::span<const std::byte> tensor_data_;
    std::uint64_t alignment_ = 32;
};
