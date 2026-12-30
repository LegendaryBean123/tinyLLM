#include "gguf.h"

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr char kMagic[4] = {'G', 'G', 'U', 'F'};

[[noreturn]] void invalid(const std::string& reason) {
    throw std::runtime_error("invalid GGUF file: " + reason);
}

std::string quoted(std::string_view s) { return "'" + std::string(s) + "'"; }

class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes) : bytes_(bytes) {}

    std::span<const std::byte> take(std::uint64_t n) {
        if (n > bytes_.size() - position_) invalid("truncated");
        const auto part = bytes_.subspan(position_, static_cast<std::size_t>(n));
        position_ += part.size();
        return part;
    }
    template <typename T>
    T number() {
        T value;
        std::memcpy(&value, take(sizeof value).data(), sizeof value);
        return value;
    }
    std::string_view string() {
        const auto part = take(number<std::uint64_t>());
        return {reinterpret_cast<const char*>(part.data()), part.size()};
    }
    std::size_t position() const { return position_; }

private:
    std::span<const std::byte> bytes_;
    std::size_t position_ = 0;
};

enum ValueType : std::uint32_t {
    kU8, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64
};

bool is_integer(std::uint32_t type) {
    return type <= kI32 || type == kU64 || type == kI64;
}

std::int64_t read_int(Reader& in, std::uint32_t type) {
    switch (type) {
        case kU8: return in.number<std::uint8_t>();
        case kI8: return in.number<std::int8_t>();
        case kU16: return in.number<std::uint16_t>();
        case kI16: return in.number<std::int16_t>();
        case kU32: return in.number<std::uint32_t>();
        case kI32: return in.number<std::int32_t>();
        case kI64: return in.number<std::int64_t>();
        default: break;
    }
    const auto value = in.number<std::uint64_t>();
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        invalid("a number is too large");
    }
    return static_cast<std::int64_t>(value);
}

double read_float(Reader& in, std::uint32_t type) {
    return type == kF32 ? in.number<float>() : in.number<double>();
}

// Grows as it reads, so a false count can't ask for a huge allocation.
template <typename Read>
auto read_array(std::uint64_t count, Read read) {
    std::vector<decltype(read())> out;
    for (std::uint64_t i = 0; i < count; ++i) out.push_back(read());
    return out;
}

}  // namespace

bool GgufFile::has_magic(std::span<const std::byte> bytes) {
    return bytes.size() >= sizeof kMagic && std::memcmp(bytes.data(), kMagic, sizeof kMagic) == 0;
}

GgufFile::GgufFile(std::span<const std::byte> bytes) {
    if (!has_magic(bytes)) invalid("it doesn't start with GGUF");
    Reader in(bytes);
    in.take(sizeof kMagic);
    const auto version = in.number<std::uint32_t>();
    if (version != 2 && version != 3) {
        invalid("version " + std::to_string(version) + " is not supported");
    }
    const auto n_tensors = in.number<std::uint64_t>();
    const auto n_values = in.number<std::uint64_t>();

    for (std::uint64_t i = 0; i < n_values; ++i) {
        const std::string_view key = in.string();
        const auto type = in.number<std::uint32_t>();
        Value value;
        if (is_integer(type)) {
            value = read_int(in, type);
        } else if (type == kF32 || type == kF64) {
            value = read_float(in, type);
        } else if (type == kBool) {
            value = in.number<std::uint8_t>() != 0;
        } else if (type == kString) {
            value = in.string();
        } else if (type == kArray) {
            const auto element = in.number<std::uint32_t>();
            const auto count = in.number<std::uint64_t>();
            if (is_integer(element)) {
                value = read_array(count, [&] { return read_int(in, element); });
            } else if (element == kBool) {
                value = read_array(count, [&] { return read_int(in, kU8); });
            } else if (element == kF32 || element == kF64) {
                value = read_array(count, [&] { return read_float(in, element); });
            } else if (element == kString) {
                value = read_array(count, [&] { return in.string(); });
            } else {
                invalid(quoted(key) + " is an array of an unknown type");
            }
        } else {
            invalid(quoted(key) + " has an unknown type");
        }
        if (!values_.emplace(key, std::move(value)).second) invalid(quoted(key) + " appears twice");
    }

    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        const std::string_view name = in.string();
        const auto n_dims = in.number<std::uint32_t>();
        if (n_dims < 1 || n_dims > 4) invalid(quoted(name) + " has a bad number of dimensions");
        Tensor tensor;
        tensor.dims = read_array(n_dims, [&] { return in.number<std::uint64_t>(); });
        tensor.type = in.number<std::uint32_t>();
        tensor.offset = in.number<std::uint64_t>();
        if (!tensors_.emplace(name, std::move(tensor)).second) {
            invalid(quoted(name) + " appears twice");
        }
    }

    if (has("general.alignment")) {
        const std::int64_t alignment = get_int("general.alignment");
        if (alignment < 8 || alignment > 1 << 20 || (alignment & (alignment - 1)) != 0) {
            invalid("bad alignment");
        }
        alignment_ = static_cast<std::uint64_t>(alignment);
    }
    const std::uint64_t start = (in.position() + alignment_ - 1) / alignment_ * alignment_;
    if (n_tensors > 0) {
        if (start > bytes.size()) invalid("truncated");
        tensor_data_ = bytes.subspan(static_cast<std::size_t>(start));
    }
}

template <typename T>
const T& GgufFile::get(std::string_view key, const char* kind) const {
    const auto it = values_.find(key);
    if (it == values_.end()) invalid("the setting " + quoted(key) + " is missing");
    const T* value = std::get_if<T>(&it->second);
    if (value == nullptr) invalid("the setting " + quoted(key) + " is not " + kind);
    return *value;
}

std::int64_t GgufFile::get_int(std::string_view key) const {
    return get<std::int64_t>(key, "an integer");
}
double GgufFile::get_float(std::string_view key) const { return get<double>(key, "a float"); }
bool GgufFile::get_bool(std::string_view key) const { return get<bool>(key, "a boolean"); }
std::string_view GgufFile::get_string(std::string_view key) const {
    return get<std::string_view>(key, "a string");
}
std::vector<std::int64_t> GgufFile::get_ints(std::string_view key) const {
    return get<std::vector<std::int64_t>>(key, "an array of integers");
}
std::vector<std::string_view> GgufFile::get_strings(std::string_view key) const {
    return get<std::vector<std::string_view>>(key, "an array of strings");
}

const std::byte* GgufFile::data(const Tensor& tensor, std::uint64_t bytes) const {
    if (tensor.offset % alignment_ != 0) invalid("a tensor is not aligned");
    if (tensor.offset > tensor_data_.size() || bytes > tensor_data_.size() - tensor.offset) {
        invalid("truncated: a tensor lies outside the file");
    }
    return tensor_data_.data() + tensor.offset;
}
