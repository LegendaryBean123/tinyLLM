#pragma once

#include <process.h>

#include <filesystem>
#include <string>
#include <system_error>

// A path in the temp folder, deleted at the end of the test. The process ID keeps
// parallel runs apart.
struct TempFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
                                 ("tinyllm_test_" + std::to_string(_getpid()) + ".bin");
    TempFile() = default;
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};
