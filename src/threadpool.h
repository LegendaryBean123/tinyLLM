#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#pragma warning(push)
#pragma warning(disable : 4324)  // padding from alignas, which is the point of it

// Worker threads that stay alive between jobs. One job runs at a time, started
// from one thread at a time.
class ThreadPool {
public:
    // The calling thread also works, so this starts n_threads - 1 workers.
    // Throws std::invalid_argument if n_threads is less than 1.
    explicit ThreadPool(int n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return static_cast<int>(workers_.size()) + 1; }

    // Calls fn(begin, end) on ranges that together cover [0, n), each at most
    // `chunk` long, and returns when all are done. Threads take ranges on demand,
    // so fast cores do more of the work. fn must not throw or start another job.
    template <typename F>
    void parallel_for(std::size_t n, std::size_t chunk, F&& fn) {
        using Fn = std::remove_reference_t<F>;
        run(n, chunk, [](void* f, std::size_t begin, std::size_t end) {
            (*static_cast<Fn*>(f))(begin, end);
        }, const_cast<void*>(static_cast<const void*>(std::addressof(fn))));
    }

private:
    using Function = void (*)(void*, std::size_t, std::size_t);

    void run(std::size_t n, std::size_t chunk, Function function, void* argument);
    void take_chunks();
    void work();

    // The current job. Written only while every worker is idle.
    Function function_ = nullptr;
    void* argument_ = nullptr;
    std::size_t n_ = 0, chunk_ = 1;
    bool stopping_ = false;

    // On separate cache lines, because different threads write them.
    alignas(64) std::atomic<std::size_t> next_{0};    // first index not yet taken
    alignas(64) std::atomic<std::uint32_t> job_{0};   // goes up by one per job
    alignas(64) std::atomic<int> busy_{0};            // workers still on this job

    std::vector<std::jthread> workers_;
};

#pragma warning(pop)
