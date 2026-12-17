#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <system_error>
#include <thread>
#include <vector>

namespace boundary {

// Use the calling thread too. Each work item owns its output slot, making
// selection order independent of thread scheduling. Join and propagate
// failures before returning through the Python binding.
template <class Work> void parallel_for(int count, int threads, Work&& work) {
    threads = std::min(count, threads);
    if (threads <= 1) {
        for (int i = 0; i < count; ++i)
            work(i, 0);
        return;
    }
    std::atomic<int> next{};
    std::vector<std::exception_ptr> errors(threads);
    auto run = [&](int id) {
        try {
            while (true) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= count)
                    return;
                work(i, id);
            }
        } catch (...) {
            errors[id] = std::current_exception();
        }
    };
    {
        std::vector<std::jthread> workers;
        for (int i = 1; i < threads; ++i) {
            try {
                workers.emplace_back(run, i);
            } catch (const std::system_error&) {
                break;
            } // fewer available CPU workers
        }
        run(0);
    }
    for (const auto& error : errors)
        if (error)
            std::rethrow_exception(error);
}

} // namespace boundary
