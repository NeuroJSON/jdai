// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    bits.hpp
 * @brief   Bit scans for GCC/Clang and MSVC: trailing zeros of a 64-bit word, the highest set bit
 *          of a 32-bit one (both for nonzero arguments); little-endian integers appended to a byte
 *          vector; the element count of array dimensions, checked against kMaxElements; the
 *          empty rows that dimensions stand for; doubles to 64-bit integers without undefined behaviour
 */

#pragma once

#include <cstdint>
#include <vector>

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

/** @brief Append the n low bytes of v, least significant first */
template <class Bytes>
inline void put_le(Bytes& out, std::uint64_t v, int n) {
    for (int k = 0; k < n; ++k) {
        out.push_back(static_cast<std::uint8_t>(v >> (8 * k)));
    }
}

/** @brief The most elements an array may have (2^56): room left to multiply by an element size */
const std::uint64_t kMaxElements = std::uint64_t(1) << 56;

/** @brief The product of dims into n; false when it would exceed kMaxElements */
inline bool dims_product(const std::vector<std::uint64_t>& d, std::uint64_t& n) {
    n = 1;

    for (std::size_t k = 0; k < d.size(); ++k) {
        if (d[k] && n > kMaxElements / d[k]) {
            return false;
        }

        n *= d[k];
    }

    return true;
}

/** @brief The most empty rows a structure-of-arrays may have, or an array without elements that is
 *  written as lists, and the most zero-length elements a counted UBJSON array may have beyond the bytes left */
const std::uint64_t kMaxEmptyRows = std::uint64_t(1) << 20;

/** @brief Whether an array of these dimensions has no elements and yet stands for more than
 *  kMaxEmptyRows lists: {1000000000, 0} is a billion of them, and a file of a few bytes can declare it */
inline bool too_many_empty_rows(const std::vector<std::uint64_t>& d) {
    std::uint64_t rows = 1, lists = 0;

    for (std::size_t k = 0; k < d.size(); ++k) {
        if (d[k] == 0) {
            return lists > kMaxEmptyRows;
        }

        // (past the limit, the exact number does not matter)
        rows = d[k] > kMaxEmptyRows || rows > kMaxEmptyRows ? kMaxEmptyRows + 1 : rows * d[k];
        lists = lists > kMaxEmptyRows ? lists : lists + rows;
    }

    return false;
}

/** @brief d as an int64, toward zero; the nearest limit when it is out of range, 0 for NaN (a plain
 *  cast of such a value, which a hostile file can hold, is undefined) */
inline std::int64_t to_i64(double d) {
    if (!(d > -9223372036854775808.0)) {
        return d == d ? INT64_MIN : 0;
    }

    return d < 9223372036854775808.0 ? static_cast<std::int64_t>(d) : INT64_MAX;
}

/** @brief d as a uint64, toward zero; negative values wrap as int64's do, the largest value when
 *  it is above the range, 0 for NaN */
inline std::uint64_t to_u64(double d) {
    if (d >= 9223372036854775808.0) {
        return d < 18446744073709551616.0 ? static_cast<std::uint64_t>(d) : UINT64_MAX;
    }

    return static_cast<std::uint64_t>(to_i64(d));
}

} // namespace bits
} // namespace jdai
