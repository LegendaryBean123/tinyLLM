#include "cpu_info.h"

#include <immintrin.h>
#include <intrin.h>

namespace {

struct CpuidRegs {
    int eax, ebx, ecx, edx;
};

CpuidRegs cpuid(int leaf, int subleaf) {
    int r[4];
    __cpuidex(r, leaf, subleaf);
    return {r[0], r[1], r[2], r[3]};
}

bool bit(int value, int index) {
    return ((static_cast<unsigned>(value) >> index) & 1u) != 0;
}

}  // namespace

CpuFeatures detect_cpu_features() {
    CpuFeatures f;
    const int max_leaf = cpuid(0, 0).eax;
    if (max_leaf < 1) return f;

    const CpuidRegs leaf1 = cpuid(1, 0);
    const bool osxsave = bit(leaf1.ecx, 27);
    const bool avx = bit(leaf1.ecx, 28);
    if (!osxsave || !avx) return f;

    // XCR0 bits 1 and 2: the OS saves the XMM and YMM registers.
    if ((_xgetbv(0) & 0x6) != 0x6) return f;

    f.fma = bit(leaf1.ecx, 12);
    f.f16c = bit(leaf1.ecx, 29);

    if (max_leaf >= 7) {
        const CpuidRegs leaf7 = cpuid(7, 0);
        f.avx2 = bit(leaf7.ebx, 5);
        // For leaf 7, eax of subleaf 0 is the highest valid subleaf.
        if (leaf7.eax >= 1) f.avx_vnni = bit(cpuid(7, 1).eax, 4);
    }
    return f;
}

std::string format_cpu_report(const CpuFeatures& f) {
    const auto yes_no = [](bool b) { return b ? "yes\n" : "no\n"; };
    std::string s = "CPU features\n";
    s += std::string("  AVX2:     ") + yes_no(f.avx2);
    s += std::string("  FMA:      ") + yes_no(f.fma);
    s += std::string("  F16C:     ") + yes_no(f.f16c);
    s += std::string("  AVX-VNNI: ") + yes_no(f.avx_vnni);
    return s;
}
