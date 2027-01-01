// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    chunks.hpp
 * @brief   The geometry of chunked arrays (JData _ArrayChunks_): the tile grid of an array, and the
 *          copies between a tile's buffer, the whole array and a region of it
 *
 * Everything is in the array's storage order, taken as row-major (a column-major array passes its
 * dimensions reversed). A buffer holds `planes` planes one after another (2 for complex arrays: the
 * real parts, then the imaginary parts), in the whole array and in each tile alike. With `pairs`
 * (2 planes) only the tiles do: the whole array, or the region, holds the two values of each element
 * next to each other, as complex arrays are in memory.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace jdai {
namespace chunks {

struct Grid {
    std::vector<std::uint64_t> full;        ///< the array's dimensions
    std::vector<std::uint64_t> cs;          ///< the tile shape (clamped to full)
    std::vector<std::uint64_t> count;       ///< tiles along each dimension
    std::uint64_t ntiles = 0;
    std::size_t es = 1;                     ///< bytes per element
    std::size_t planes = 1;
    bool pairs = false;                     ///< the whole array or region is interleaved (planes == 2)

    /** @brief full: dimensions; shape: tile shape (missing trailing entries: the full extent) */
    Grid(const std::vector<std::uint64_t>& full, std::vector<std::uint64_t> shape, std::size_t es, std::size_t planes);

    /** @brief Tile c's first index and extent along each dimension */
    void tile(std::uint64_t c, std::vector<std::uint64_t>& origin, std::vector<std::uint64_t>& ext) const;

    /** @brief Elements in one plane of tile c */
    std::uint64_t tile_numel(std::uint64_t c) const;

    std::uint64_t numel() const;

    /** @brief Whether tile c is one contiguous range of each plane of the whole array */
    bool contiguous(std::uint64_t c) const;

    /** @brief The element offset of tile c's first element in the whole array (one plane) */
    std::uint64_t first(std::uint64_t c) const;

    /** @brief Tile c's buffer into the whole array (dst), or the whole array into it */
    void scatter(std::uint64_t c, const std::uint8_t* tile, std::uint8_t* dst) const;
    void gather(std::uint64_t c, const std::uint8_t* src, std::uint8_t* tile) const;

    /** @brief The tiles a region [lo, hi) meets, in grid order */
    std::vector<std::uint64_t> meeting(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi) const;

    /** @brief The part of tile c inside region [lo, hi) into the region's buffer (row-major, extent hi-lo, planes) */
    void to_region(std::uint64_t c, const std::uint8_t* tile, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi,
                   std::uint8_t* out) const;
};

} // namespace chunks
} // namespace jdai
