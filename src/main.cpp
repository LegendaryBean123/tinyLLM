#include <cstdio>

#include "cpu_info.h"

int main() {
    const CpuFeatures cpu = detect_cpu_features();
    std::fputs(format_cpu_report(cpu).c_str(), stdout);

    if (!cpu.avx2 || !cpu.fma || !cpu.f16c) {
        std::fputs("error: tinyLLM needs AVX2, FMA, and F16C\n", stderr);
        return 1;
    }
    return 0;
}
