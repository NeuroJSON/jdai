// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    ndops.hpp
 * @brief   The array operations the readers and writers need (internal)
 *
 * They replace the interpreter calls of the mimagen code (permute, reshape, typecast, complex,
 * real/imag): an N-D order conversion, a typed element conversion, and complex split/join.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "jdai/value.hpp"

namespace jdai {
namespace nd {

/** @brief Copy row-major data of logical dims to column-major (elements of es bytes, on threads
 *  when large); src and dst must not overlap */
void rowmajor_to_colmajor(const std::uint8_t* src, std::uint8_t* dst, const std::vector<std::uint64_t>& dims, std::size_t es);
/** @brief The reverse */
void colmajor_to_rowmajor(const std::uint8_t* src, std::uint8_t* dst, const std::vector<std::uint64_t>& dims, std::size_t es);

/** @brief Convert n elements of type from to type to (C casts; integers saturate when narrowing
 *  from floats, NaN becomes 0; Half through float). Complex pairs count as 2n elements. */
void convert(const std::uint8_t* src, DType from, std::uint8_t* dst, DType to, std::size_t n);

/** @brief An NDArray of another element type (shared when it is already that type) */
NDArray cast(const NDArray& a, DType to, Allocator* alloc = nullptr);

/** @brief Interleave separate real and imaginary planes (n elements of es bytes each) */
void join_complex(const std::uint8_t* re, const std::uint8_t* im, std::uint8_t* dst, std::size_t n, std::size_t es);
/** @brief Split interleaved pairs into planes */
void split_complex(const std::uint8_t* src, std::uint8_t* re, std::uint8_t* im, std::size_t n, std::size_t es);

/** @brief jdai::threads() and jdai::set_threads() (kept for the internal callers) */
int threads();
void set_threads(int n);

} // namespace nd
} // namespace jdai
