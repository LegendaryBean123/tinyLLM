// Measures how fast the CPU cores can read memory together. This sets the ceiling
// on tokens/s for models too big for the cache.
//
// Usage: memory_bandwidth [threads]   (default: every count up to the number of cores)
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kBufferBytes = std::size_t{1} << 29;  // 512 MB, far above the caches
constexpr std::size_t kChunkBytes = std::size_t{1} << 20;
constexpr std::size_t kChunks = kBufferBytes / kChunkBytes;
constexpr int kPasses = 16;
constexpr int kRuns = 5;

std::uint64_t read_chunk(const std::uint8_t* p) {
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (std::size_t i = 0; i < kChunkBytes; i += 128) {
        const __m256i* v = reinterpret_cast<const __m256i*>(p + i);
        a = _mm256_xor_si256(a, _mm256_loadu_si256(v));
        b = _mm256_xor_si256(b, _mm256_loadu_si256(v + 1));
        c = _mm256_xor_si256(c, _mm256_loadu_si256(v + 2));
        d = _mm256_xor_si256(d, _mm256_loadu_si256(v + 3));
    }
    a = _mm256_xor_si256(_mm256_xor_si256(a, b), _mm256_xor_si256(c, d));
    return static_cast<std::uint64_t>(_mm256_extract_epi64(a, 0) ^ _mm256_extract_epi64(a, 1) ^
                                      _mm256_extract_epi64(a, 2) ^ _mm256_extract_epi64(a, 3));
}

std::atomic<std::uint64_t> g_result;  // using the result stops the reads being removed

double gigabytes_per_second(const std::vector<std::uint8_t>& buffer, int n_threads) {
    // Threads take chunks on demand, so fast cores don't wait for slow ones.
    std::atomic<std::size_t> next{0};
    std::barrier ready(n_threads + 1);
    std::vector<std::jthread> threads;
    for (int t = 0; t < n_threads; ++t) {
        threads.emplace_back([&] {
            std::uint64_t sum = 0;
            ready.arrive_and_wait();
            for (std::size_t i; (i = next.fetch_add(1)) < kChunks * kPasses;) {
                sum ^= read_chunk(buffer.data() + i % kChunks * kChunkBytes);
            }
            g_result ^= sum;
        });
    }
    ready.arrive_and_wait();
    const auto start = std::chrono::steady_clock::now();
    threads.clear();  // joins them all
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    return static_cast<double>(kBufferBytes) * kPasses / elapsed.count() / 1e9;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::uint8_t> buffer(kBufferBytes);
    for (std::size_t i = 0; i < buffer.size(); ++i) buffer[i] = static_cast<std::uint8_t>(i * 31);

    const int max_threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    const int only = argc > 1 ? std::atoi(argv[1]) : 0;
    if (argc > 2 || only < 0 || only > max_threads || (argc == 2 && only == 0)) {
        std::fputs("usage: memory_bandwidth [threads]\n", stderr);
        return 2;
    }
    std::printf("threads   median GB/s   best GB/s\n");
    for (int n = only ? only : 1; n <= (only ? only : max_threads); ++n) {
        std::vector<double> speeds;
        for (int run = 0; run < kRuns; ++run) speeds.push_back(gigabytes_per_second(buffer, n));
        std::sort(speeds.begin(), speeds.end());
        std::printf("%7d %13.1f %11.1f\n", n, speeds[kRuns / 2], speeds.back());
        std::fflush(stdout);
    }
    return 0;
}
