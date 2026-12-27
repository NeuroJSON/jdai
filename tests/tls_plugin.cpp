// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file tls_plugin.cpp  @brief A plugin that uses jdai and has 64 KiB of thread-local data */

#include "jdai/jdai.hpp"
#include "jdai/json.hpp"

static thread_local char t_data[64 << 10];

extern "C" int plugin_run(int k) {
    t_data[k] = 1;
    const jdai::Value v = jdai::parse_json("[1, [2, [3]]]");
    return static_cast<int>(v.array_items().size()) + t_data[k];
}
