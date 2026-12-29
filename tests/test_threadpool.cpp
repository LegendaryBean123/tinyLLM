#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <vector>

#include "check.h"
#include "threadpool.h"

int main() {
    for (const int n_threads : {1, 2, 3, 8, 16}) {
        ThreadPool pool(n_threads);
        CHECK(pool.size() == n_threads);
        // Many short jobs in a row, to expose mistakes in handing over between them.
        for (int job = 0; job < 2000; ++job) {
            const std::size_t n = static_cast<std::size_t>(job) % 70;
            const std::size_t chunk = static_cast<std::size_t>(job) % 9;  // 0 acts as 1
            std::vector<std::atomic<int>> visits(n);
            std::atomic<bool> ranges_ok = true;
            pool.parallel_for(n, chunk, [&](std::size_t begin, std::size_t end) {
                if (begin >= end || end > n) ranges_ok = false;
                for (std::size_t i = begin; i < end; ++i) ++visits[i];
            });
            bool once = true;
            for (const auto& v : visits) once = once && v == 1;
            CHECK(ranges_ok);
            CHECK(once);
        }
        // Long enough for the workers to fall asleep; they must wake up again.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        std::atomic<int> count = 0;
        pool.parallel_for(100, 1, [&](std::size_t, std::size_t) { ++count; });
        CHECK(count == 100);
    }
    { ThreadPool unused(8); }  // must shut down without ever getting a job

    bool rejected = false;
    try {
        ThreadPool pool(0);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
    return test_result();
}
