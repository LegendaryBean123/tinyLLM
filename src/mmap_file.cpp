#include "mmap_file.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace {

struct HandleCloser {
    HANDLE handle;
    ~HandleCloser() { CloseHandle(handle); }
};

[[noreturn]] void fail(const std::filesystem::path& path, const char* action, DWORD error) {
    // u8string can represent any file name; string() throws on some of them.
    const std::u8string name = path.u8string();
    throw std::runtime_error(std::string("cannot ") + action + " '" +
                             std::string(name.begin(), name.end()) + "': " +
                             std::system_category().message(static_cast<int>(error)));
}

}  // namespace

MmapFile::MmapFile(const std::filesystem::path& path) {
    const HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) fail(path, "open", GetLastError());
    const HandleCloser close_file{file};

    LARGE_INTEGER size;
    if (!GetFileSizeEx(file, &size)) fail(path, "get the size of", GetLastError());
    // Windows can't map an empty file.
    if (size.QuadPart == 0) fail(path, "map empty file", ERROR_FILE_INVALID);

    const HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (mapping == nullptr) fail(path, "map", GetLastError());
    const HandleCloser close_mapping{mapping};

    // The view keeps the mapping alive after both handles are closed.
    const void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) fail(path, "map", GetLastError());

    data_ = static_cast<const std::byte*>(view);
    size_ = static_cast<std::size_t>(size.QuadPart);
}

MmapFile::~MmapFile() {
    if (data_ != nullptr) UnmapViewOfFile(data_);
}

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    return *this;
}
