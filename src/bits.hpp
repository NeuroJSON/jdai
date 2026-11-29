// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    bits.hpp
 * @brief   Bit scans for GCC/Clang and MSVC: trailing zeros of a 64-bit word, the highest set bit
 *          of a 32-bit one (both for nonzero arguments)
 */

#pragma once

#include <cstdint>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

namespace jdai {
namespace bits {

inline int ctz64(std::uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;
#if defined(_M_X64) || defined(_M_ARM64)
    _BitScanForward64(&i, x);
    return static_cast<int>(i);
#else
    if (_BitScanForward(&i, static_cast<unsigned long>(x))) {
        return static_cast<int>(i);
    }

    _BitScanForward(&i, static_cast<unsigned long>(x >> 32));
    return static_cast<int>(i) + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

/** @brief The index of the highest set bit (31 - count of leading zeros) */
inline int highbit32(std::uint32_t x) {
#if defined(_MSC_VER) && !defined(__clang__)
    unsigned long i;
    _BitScanReverse(&i, x);
    return static_cast<int>(i);
#else
    return 31 - __builtin_clz(x);
#endif
}

} // namespace bits
} // namespace jdai
