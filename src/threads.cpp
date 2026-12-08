// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file threads.cpp  @brief The process-wide thread count of jdai's parallel work */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "jdai/codec.hpp"
#include "threads.hpp"

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    #include <emscripten/threading.h>
#endif

namespace jdai {

namespace {

std::atomic<int> g_threads(0);
thread_local int t_share = 0;               // inside a parallel job: this thread's share

} // namespace

int threads() {
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    return 1;                               // WebAssembly without pthreads: no thread can start
#endif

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
    fork_join(workers, [&](std::size_t) {
        work();
    });

    if (error) {
        std::rethrow_exception(error);
    }
}

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)

namespace {

/** @brief Threads kept for every fork_join; a thread waiting for its own tasks runs queued ones */
class Pool {
  public:
    void run(std::size_t n, const std::function<void(std::size_t)>& f) {
        struct Group {
            std::atomic<std::size_t> left;
            std::exception_ptr error;
            std::atomic<int> error_set{0};
        } g;
        g.left = n;
        auto task = [&g, &f](std::size_t k) {
            try {
                f(k);
            } catch (...) {
                if (g.error_set.exchange(1) == 0) {
                    g.error = std::current_exception();
                }
            }

            g.left.fetch_sub(1);
        };

        {
            std::lock_guard<std::mutex> lock(m_);

            for (std::size_t k = 1; k < n; ++k) {
                q_.push_back([task, k]() {
                    task(k);
                });
            }

            // threads start on the main thread only: one a pthread starts is proxied to the main
            // thread, which may be busy waiting here; the tasks get done either way, since a
            // waiting thread runs queued tasks itself
            while (emscripten_is_main_runtime_thread() && workers_.size() + 1 < std::min<std::size_t>(std::max<std::size_t>(n, static_cast<std::size_t>(threads())), kMax)) {
                workers_.push_back(std::thread([this]() {
                    loop();
                }));
                workers_.back().detach();
            }
        }

        cv_.notify_all();
        task(0);

        // help with what is queued (perhaps another group's tasks) until this group is done
        while (g.left.load() > 0) {
            std::function<void()> t;

            {
                std::lock_guard<std::mutex> lock(m_);

                if (!q_.empty()) {
                    t = std::move(q_.front());
                    q_.pop_front();
                }
            }

            if (t) {
                t();
            } else {
                std::this_thread::yield();
            }
        }

        if (g.error) {
            std::rethrow_exception(g.error);
        }
    }

  private:
    static const std::size_t kMax = 64;
    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
    std::vector<std::thread> workers_;

    void loop() {
        for (;;) {
            std::function<void()> t;

            {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [this]() {
                    return !q_.empty();
                });
                t = std::move(q_.front());
                q_.pop_front();
            }

            t();
        }
    }
};

} // namespace

void fork_join(std::size_t n, const std::function<void(std::size_t)>& f) {
    if (n <= 1) {
        if (n == 1) {
            f(0);
        }

        return;
    }

    static Pool* pool = new Pool();         // never destroyed: its threads run to the end
    pool->run(n, f);
}

#else

void fork_join(std::size_t n, const std::function<void(std::size_t)>& f) {
    if (n <= 1) {
        if (n == 1) {
            f(0);
        }

        return;
    }

    std::exception_ptr error;
    std::atomic<int> error_set(0);
    auto task = [&](std::size_t k) {
        try {
            f(k);
        } catch (...) {
            if (error_set.exchange(1) == 0) {
                error = std::current_exception();
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(n - 1);

    try {
        for (std::size_t k = 1; k < n; ++k) {
            pool.push_back(std::thread(task, k));
        }
    } catch (...) {
        // a thread could not start: finish what started, then report it
        for (std::thread& t : pool) {
            t.join();
        }

        throw;
    }

    task(0);

    for (std::thread& t : pool) {
        t.join();
    }

    if (error) {
        std::rethrow_exception(error);
    }
}

#endif

} // namespace jdai
