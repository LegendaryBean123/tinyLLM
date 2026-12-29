#pragma once

#include <cstddef>
#include <filesystem>

// Read-only memory mapping of a whole file. Throws std::runtime_error if the
// file can't be opened or is empty. The mapped address survives a move.
class MmapFile {
public:
    explicit MmapFile(const std::filesystem::path& path);
    ~MmapFile();

    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    const std::byte* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    const std::byte* data_ = nullptr;
    std::size_t size_ = 0;
};
