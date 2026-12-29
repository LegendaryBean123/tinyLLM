#include "threadpool.h"

#include <immintrin.h>

#include <algorithm>
#include <stdexcept>

namespace {

// Jobs follow each other within microseconds, and waking a sleeping thread takes
// longer than that. So workers keep checking for this many pauses before sleeping.
constexpr int kSpins = 2000;

}  // namespace

ThreadPool::ThreadPool(int n_threads) {
    if (n_threads < 1) throw std::invalid_argument("the thread count must be at least 1");
    for (int i = 1; i < n_threads; ++i) workers_.emplace_back([this] { work(); });
}

ThreadPool::~ThreadPool() {
    stopping_ = true;
    job_.fetch_add(1, std::memory_order_release);
    job_.notify_all();
}  // the jthreads join here

void ThreadPool::run(std::size_t n, std::size_t chunk, Function function, void* argument) {
    if (n == 0) return;
    chunk = std::max<std::size_t>(chunk, 1);
    if (n <= chunk) {
        function(argument, 0, n);
        return;
    }
    function_ = function;
    argument_ = argument;
    n_ = n;
    chunk_ = chunk;
    next_.store(0, std::memory_order_relaxed);
    if (workers_.empty()) {
        take_chunks();
        return;
    }
    busy_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);
    job_.fetch_add(1, std::memory_order_release);  // publishes everything above
    job_.notify_all();

    take_chunks();
    // Every worker must finish with this job before the next one can be set up.
    for (int spins = 0; busy_.load(std::memory_order_acquire) != 0; ++spins) {
        if (spins < kSpins) {
            _mm_pause();
        } else {
            std::this_thread::yield();
        }
    }
}

void ThreadPool::take_chunks() {
    while (true) {
        const std::size_t begin = next_.fetch_add(chunk_, std::memory_order_relaxed);
        if (begin >= n_) return;
        function_(argument_, begin, std::min(begin + chunk_, n_));
    }
}

void ThreadPool::work() {
    std::uint32_t seen = 0;
    while (true) {
        for (int i = 0; i < kSpins && job_.load(std::memory_order_relaxed) == seen; ++i) {
            _mm_pause();
        }
        job_.wait(seen, std::memory_order_acquire);  // returns at once if there is a job
        ++seen;  // no job can be missed, because run() waits for every worker
        if (stopping_) return;
        take_chunks();
        busy_.fetch_sub(1, std::memory_order_release);
    }
}
