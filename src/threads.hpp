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

} // namespace jdai
