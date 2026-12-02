// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file threads.hpp  @brief Running independent jobs on threads (internal) */

#pragma once

#include <cstddef>
#include <functional>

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

} // namespace jdai
