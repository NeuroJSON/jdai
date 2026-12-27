// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file threads.hpp  @brief Running independent jobs on threads (internal) */

#pragma once

#include <cstddef>
#include <cstdint>
#ifdef _MSC_VER
    #include <intrin.h>
#endif
#include <functional>
#include <memory>
#include <utility>

namespace jdai {

/**
 * @brief Run job(k) for k in [0, n) on up to jdai::threads() workers. While a worker runs a job,
 * jdai::threads() on that thread returns its share of the threads (threads / workers, at least
 * 1), so a job's own parallel steps do not oversubscribe the machine. A single job runs on the
 * calling thread with all threads. The first exception a job throws is rethrown here, after all
 * jobs have stopped.
 */
void parallel_jobs(std::size_t n, const std::function<void(std::size_t)>& job);

/**
 * @brief Run f(k) for k in [0, n): f(0) on the calling thread, the others each on a thread of its
 * own, and return when all have finished; the first exception one throws is rethrown here. Every
 * thread jdai starts goes through this. Natively each call starts and joins std::threads; in
 * WebAssembly with pthreads the threads are kept for later calls, since a finished thread's Web
 * Worker only returns to Emscripten's pool when the thread that started it next yields to its event
 * loop, so a synchronous call that kept starting threads would run out of them.
 */
void fork_join(std::size_t n, const std::function<void(std::size_t)>& f);

struct Buffer;

/** @brief allocate_bytes; touch: whether the pages of new large memory are mapped in at once (on
 *  threads), or left to the threads that write them (value.cpp) */
Buffer allocate_buffer(std::size_t n, bool touch);

/** @brief Memory for a step of some work, of any size, taken from the freed buffers and given back to
 *  them: threads that come and go would fault in new memory for each piece (value.cpp) */
Buffer allocate_scratch(std::size_t n);

class Value;
class Allocator;

/** @brief v with the arrays held by owner copied; v itself when it has none (builder.cpp) */
Value owned(const Value& v, const std::shared_ptr<void>& owner, Allocator* alloc);

#if defined(__GNUC__) || defined(__clang__)
    #define JDAI_COLD __attribute__((noinline, cold))
    #define JDAI_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
    #define JDAI_COLD __declspec(noinline)
    #define JDAI_UNLIKELY(x) (x)
#else
    #define JDAI_COLD
    #define JDAI_UNLIKELY(x) (x)
#endif

// the stack floor is read on every guarded call: a plain TLS word (no C++ thread_local init
// wrapper), and the frame address rather than a local's (which would add a stack-protector canary
// to every caller). JDAI_TLS_INITIAL_EXEC (glibc only) reads that word with one load in a shared
// library too, 2% faster on average for documents, up to 10%. But it marks the whole library jdai is
// linked into as static TLS, and dlopen then refuses one with more than a little thread-local data of its
// own ("cannot allocate memory in static TLS block"): only for a library known to have none, as
// the Python wheel is
#if (defined(__GNUC__) || defined(__clang__)) && defined(__ELF__)
    #if defined(JDAI_TLS_INITIAL_EXEC) && defined(__GLIBC__)
        #define JDAI_TLS __thread __attribute__((tls_model("initial-exec")))
    #else
        #define JDAI_TLS __thread
    #endif
    #define JDAI_FRAME_ADDRESS() reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0))
#elif defined(__SEH__) && defined(__x86_64__)
    // MinGW-w64: in a function that uses __builtin_frame_address, GCC (14.2) writes unwind records with wrong
    // places for the saved xmm6-xmm15, so an exception passing through it left garbage in its caller's doubles
    #define JDAI_TLS __thread
    #define JDAI_FRAME_ADDRESS() jdai::detail::stack_pointer()
#elif defined(__GNUC__) || defined(__clang__)
    #define JDAI_TLS __thread
    #define JDAI_FRAME_ADDRESS() reinterpret_cast<std::uintptr_t>(__builtin_frame_address(0))
#elif defined(_MSC_VER)
    #define JDAI_TLS __declspec(thread)
    #define JDAI_FRAME_ADDRESS() reinterpret_cast<std::uintptr_t>(_AddressOfReturnAddress())
#else
    #define JDAI_TLS thread_local
    #define JDAI_FRAME_ADDRESS() jdai::detail::frame_address()
#endif

namespace detail {

/** @brief The lowest address the calling thread's stack may reach before stack_low says so; 0
 *  until stack_floor_init has set it (1 where the bounds are unknown: never low) */
extern JDAI_TLS std::uintptr_t t_stack_floor;
std::uintptr_t stack_floor_init();
std::uintptr_t frame_address();

#if defined(__SEH__) && defined(__x86_64__)
inline std::uintptr_t stack_pointer() {
    std::uintptr_t a;
    __asm__ __volatile__("movq %%rsp, %0" : "=r"(a));
    return a;
}
#endif

} // namespace detail

/** @brief Whether the calling thread has less than 128 KiB of stack left (always false where its
 *  stack bounds are unknown) */
inline bool stack_low() {
    std::uintptr_t f = detail::t_stack_floor;

    if (JDAI_UNLIKELY(!f)) {
        f = detail::stack_floor_init();
    }

    return JDAI_FRAME_ADDRESS() < f;
}

/** @brief Run f on a new thread with an 8 MiB stack and wait for it; its exception is rethrown
 *  here. The thread keeps the caller's share of jdai::threads(). */
void on_new_stack(const std::function<void()>& f);

/**
 * @brief What a host runtime does around each on_new_stack, for a caller whose callbacks need a
 *  per-thread state (the Python module: the GIL and a thread state, as its builder makes Python
 *  objects inside the readers): leave() on the calling thread before the new thread starts
 *  (returns a state), enter(state) and exit(entered, state) on the new thread around the work
 *  (exit also after an exception), back(state) on the calling thread after it has finished.
 */
struct StackHopHooks {
    void* (*leave)();
    void* (*enter)(void* state);
    void (*exit)(void* entered, void* state);
    void (*back)(void* state);
};

/** @brief Install hooks for every later on_new_stack in this copy of jdai (nullptr: none) */
void set_stack_hop_hooks(const StackHopHooks* h);

namespace detail {

template <typename R>
struct NewStack {
    template <typename F>
    JDAI_COLD static R run(F& f) {
        std::unique_ptr<R> r;
        on_new_stack([&]() {
            r.reset(new R(f()));
        });
        return std::move(*r);
    }
};

template <>
struct NewStack<void> {
    template <typename F>
    JDAI_COLD static void run(F& f) {
        on_new_stack([&]() {
            f();
        });
    }
};

} // namespace detail

/** @brief f() on a new 8 MiB stack (out of line: the callers' hot paths stay small) */
template <typename F>
JDAI_COLD auto stack_hop(F&& f) -> decltype(f()) {
    return detail::NewStack<decltype(f())>::run(f);
}

/**
 * @brief f(), on a new 8 MiB stack when the calling thread's is nearly used up: wrapped around
 *  each level of a recursive reader, writer or walk, a document nested to max_depth reads on a
 *  small-stack thread (512 KiB on macOS secondary threads, 128 KiB with musl) as it does on the
 *  main thread, rather than overflowing it. Otherwise it costs a comparison.
 */
template <typename F>
auto stack_guard(F&& f) -> decltype(f()) {
    if (JDAI_UNLIKELY(stack_low())) {
        return detail::NewStack<decltype(f())>::run(f);
    }

    return f();
}

} // namespace jdai
