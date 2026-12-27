#pragma once

#include <string>

struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx_vnni = false;
};

// A feature is reported only if both the CPU and the operating system support it.
CpuFeatures detect_cpu_features();

std::string format_cpu_report(const CpuFeatures& features);
