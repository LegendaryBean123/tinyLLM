#include "check.h"
#include "cpu_info.h"

int main() {
    CpuFeatures f;
    f.avx2 = true;
    f.f16c = true;
    CHECK(format_cpu_report(f) ==
          "CPU features\n"
          "  AVX2:     yes\n"
          "  FMA:      no\n"
          "  F16C:     yes\n"
          "  AVX-VNNI: no\n");

    // The build targets AVX2, so the machine running it must have these.
    const CpuFeatures cpu = detect_cpu_features();
    CHECK(cpu.avx2);
    CHECK(cpu.fma);
    CHECK(cpu.f16c);

    return test_result();
}
