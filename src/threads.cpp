// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file threads.cpp  @brief The process-wide thread count of jdai's parallel work */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "jdai/codec.hpp"
#include "threads.hpp"

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    #include <emscripten/threading.h>
#endif

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <process.h>
    #define JDAI_STACK_BOUNDS 1
#elif (defined(__linux__) || defined(__APPLE__) || defined(__FreeBSD__)) && !defined(__EMSCRIPTEN__)
    #include <pthread.h>
    #if defined(__FreeBSD__)
        #include <pthread_np.h>
    #endif
    #define JDAI_STACK_BOUNDS 1
#endif

namespace jdai {

namespace {

std::atomic<int> g_threads(0);
thread_local int t_share = 0;               // inside a parallel job: this thread's share
std::atomic<const StackHopHooks*> g_hop_hooks(nullptr);   // set_stack_hop_hooks (read where stacks hop)

#ifdef JDAI_STACK_BOUNDS
const std::size_t kStackRedZone = std::size_t(128) << 10;   // stack_low below this much left
const std::size_t kNewStack = std::size_t(8) << 20;         // the stack on_new_stack gives

/** @brief The lowest address the calling thread may use before stack_low says so (0: unknown) */
std::uintptr_t stack_floor() {
    std::uintptr_t lo = 0;
#if defined(_WIN32)
    // the base of the region the stack was reserved in, what GetCurrentThreadStackLimits gives as its low end;
    // that call is declared only for _WIN32_WINNT >= 0x0602, and MinGW's default is lower
    MEMORY_BASIC_INFORMATION mbi;
    volatile char here = 0;

    if (::VirtualQuery(const_cast<char*>(&here), &mbi, sizeof(mbi)) == sizeof(mbi)) {
        lo = reinterpret_cast<std::uintptr_t>(mbi.AllocationBase);
    }

#elif defined(__APPLE__)
    const std::uintptr_t top = reinterpret_cast<std::uintptr_t>(::pthread_get_stackaddr_np(::pthread_self()));
    lo = top - ::pthread_get_stacksize_np(::pthread_self());
#else
    pthread_attr_t a;
#if defined(__FreeBSD__)
    ::pthread_attr_init(&a);

    if (::pthread_attr_get_np(::pthread_self(), &a) == 0) {
#else

    if (::pthread_getattr_np(::pthread_self(), &a) == 0) {
#endif
        void* addr = nullptr;
        std::size_t size = 0;

        if (::pthread_attr_getstack(&a, &addr, &size) == 0) {
            lo = reinterpret_cast<std::uintptr_t>(addr);
        }

        ::pthread_attr_destroy(&a);
    }

#endif
    return lo ? lo + kStackRedZone : 0;
}

struct NewStackJob {
    const std::function<void()>* f;
    int share;
    std::exception_ptr error;
    const StackHopHooks* hooks;
    void* state;
};

#if defined(_WIN32)
    unsigned __stdcall new_stack_main(void* p)
#else
    void* new_stack_main(void* p)
#endif
{
    NewStackJob* j = static_cast<NewStackJob*>(p);
    t_share = j->share;
    void* entered = j->hooks ? j->hooks->enter(j->state) : nullptr;

    try {
        (*j->f)();
    } catch (...) {
        j->error = std::current_exception();
    }

    if (j->hooks) {
        j->hooks->exit(entered, j->state);
    }

    return 0;
}

#endif

} // namespace

namespace detail {

JDAI_TLS std::uintptr_t t_stack_floor = 0;

#if !defined(__GNUC__) && !defined(__clang__) && !defined(_MSC_VER)
std::uintptr_t frame_address() {
    // (an address in this frame, on compilers without a frame-address builtin)
    volatile char here = 0;
    const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(&here);
    return a;
}
#endif

std::uintptr_t stack_floor_init() {
#ifdef JDAI_STACK_BOUNDS
    const std::uintptr_t f = stack_floor();
    t_stack_floor = f ? f : 1;
#else
    t_stack_floor = 1;
#endif
    return t_stack_floor;
}

} // namespace detail

void set_stack_hop_hooks(const StackHopHooks* h) {
    g_hop_hooks.store(h);
}

void on_new_stack(const std::function<void()>& f) {
#ifdef JDAI_STACK_BOUNDS
    NewStackJob j;
    j.f = &f;
    j.share = t_share;
    j.hooks = g_hop_hooks.load();
    j.state = j.hooks ? j.hooks->leave() : nullptr;
    bool started = false;
#if defined(_WIN32)
    const uintptr_t h = ::_beginthreadex(nullptr, static_cast<unsigned>(kNewStack), new_stack_main, &j, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);

    if (h) {
        started = true;
        ::WaitForSingleObject(reinterpret_cast<HANDLE>(h), INFINITE);
        ::CloseHandle(reinterpret_cast<HANDLE>(h));
    }

#else
    pthread_attr_t a;
    ::pthread_attr_init(&a);
    ::pthread_attr_setstacksize(&a, kNewStack);
    pthread_t t;

    if (::pthread_create(&t, &a, new_stack_main, &j) == 0) {
        started = true;
        ::pthread_join(t, nullptr);
    }

    ::pthread_attr_destroy(&a);
#endif

    if (j.hooks) {
        j.hooks->back(j.state);
    }

    if (!started) {
        throw std::runtime_error("jdai: cannot start a thread for a deeply nested document");
    }

    if (j.error) {
        std::rethrow_exception(j.error);
    }

#else
    f();
#endif
}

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
