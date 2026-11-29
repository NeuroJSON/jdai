// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file threads.cpp  @brief The process-wide thread count of jdai's parallel work */

#include <algorithm>
#include <atomic>
#include <exception>
#include <thread>
#include <vector>

#include "jdai/codec.hpp"
#include "threads.hpp"

namespace jdai {

namespace {

std::atomic<int> g_threads(0);
thread_local int t_share = 0;               // inside a parallel job: this thread's share

} // namespace

int threads() {
    if (t_share > 0) {
        return t_share;
    }

    const int t = g_threads.load(std::memory_order_relaxed);

    if (t > 0) {
        return t;
    }

    // 8 by default (fewer on smaller machines): the codecs scale to about the physical core
    // count of common machines, and simultaneous-multithreading siblings add little
    static const int hw = static_cast<int>(std::min(8u, std::max(1u, std::thread::hardware_concurrency())));
    return hw;
}

void set_threads(int n) {
    g_threads.store(n > 0 ? n : 0, std::memory_order_relaxed);
}

void parallel_jobs(std::size_t n, const std::function<void(std::size_t)>& job) {
    const std::size_t total = static_cast<std::size_t>(threads());
    const std::size_t workers = std::min(n, total);

    if (workers <= 1) {
        for (std::size_t k = 0; k < n; ++k) {
            job(k);
        }

        return;
    }

    const int share = static_cast<int>(std::max<std::size_t>(1, total / workers));
    std::atomic<std::size_t> next(0);
    std::atomic<bool> failed(false);
    std::exception_ptr error;
    std::atomic<int> error_set(0);
    auto work = [&]() {
        const int saved = t_share;
        t_share = share;

        for (std::size_t k = next++; k < n && !failed.load(); k = next++) {
            try {
                job(k);
            } catch (...) {
                if (error_set.exchange(1) == 0) {
                    error = std::current_exception();
                }

                failed.store(true);
            }
        }

        t_share = saved;
    };
    std::vector<std::thread> pool;

    for (std::size_t t = 1; t < workers; ++t) {
        pool.push_back(std::thread(work));
    }

    work();

    for (std::size_t t = 0; t < pool.size(); ++t) {
        pool[t].join();
    }

    if (error) {
        std::rethrow_exception(error);
    }
}

} // namespace jdai
