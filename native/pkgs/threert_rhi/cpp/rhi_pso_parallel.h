#pragma once
// Three-Rattle Native RHI — Phase 23 Parallel Pipeline State Initialization Helper
// Runs independent NVRHI/D3D12 PSO creation tasks concurrently across worker threads.
// Strictly game-agnostic; zero external dependencies.

#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace threert_rhi {

class ParallelPsoBatch {
public:
    void reserve(size_t n) { tasks_.reserve(n); }

    template <typename Fn>
    void add(Fn &&fn) {
        tasks_.emplace_back(std::forward<Fn>(fn));
    }

    void run(bool allow_parallel = true) {
        const size_t n = tasks_.size();
        if (n == 0u) return;
        if (!allow_parallel || n <= 1u) {
            for (auto &fn : tasks_) fn();
            tasks_.clear();
            return;
        }
        const unsigned hw = std::thread::hardware_concurrency();
        // Keep 2..4 worker threads: avoids D3D12 ID3D12PipelineLibrary driver mutex contention on warm boots.
        const size_t n_threads = std::min<size_t>(n, std::clamp<size_t>(hw > 0u ? hw / 2u : 4u, 2u, 4u));
        std::atomic<size_t> cursor{ 0u };
        auto worker = [&]() {
            for (;;) {
                const size_t idx = cursor.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n) break;
                tasks_[idx]();
            }
        };
        std::vector<std::thread> threads;
        threads.reserve(n_threads - 1u);
        for (size_t t = 1u; t < n_threads; ++t) {
            threads.emplace_back(worker);
        }
        worker();
        for (auto &th : threads) {
            if (th.joinable()) th.join();
        }
        tasks_.clear();
    }

private:
    std::vector<std::function<void()>> tasks_;
};

} // namespace threert_rhi
