// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file chunks.cpp  @brief The tile grid of chunked arrays and the copies in and out of tiles */

#include "chunks.hpp"
#include "ndops.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace jdai {
namespace chunks {

Grid::Grid(const std::vector<std::uint64_t>& f, std::vector<std::uint64_t> shape, std::size_t e, std::size_t p)
    : full(f), es(e), planes(p) {
    const std::size_t nd = full.size();

    if (shape.size() > nd) {
        throw std::invalid_argument("_ArrayChunks_ has more dimensions than the array");
    }

    for (std::size_t k = shape.size(); k < nd; ++k) {
        shape.push_back(full[k]);
    }

    cs.resize(nd);
    count.resize(nd);
    ntiles = 1;

    for (std::size_t k = 0; k < nd; ++k) {
        if (shape[k] == 0) {
            throw std::invalid_argument("_ArrayChunks_ holds a zero");
        }

        cs[k] = std::max<std::uint64_t>(1, std::min(shape[k], full[k]));
        count[k] = full[k] ? (full[k] + cs[k] - 1) / cs[k] : 0;
        ntiles *= count[k];
    }
}

void Grid::tile(std::uint64_t c, std::vector<std::uint64_t>& origin, std::vector<std::uint64_t>& ext) const {
    const std::size_t nd = full.size();
    origin.resize(nd);
    ext.resize(nd);

    for (std::size_t k = nd; k-- > 0;) {
        const std::uint64_t t = c % count[k];
        c /= count[k];
        origin[k] = t * cs[k];
        ext[k] = std::min(cs[k], full[k] - origin[k]);
    }
}

std::uint64_t Grid::tile_numel(std::uint64_t c) const {
    std::vector<std::uint64_t> o, e;
    tile(c, o, e);
    std::uint64_t n = 1;

    for (std::size_t k = 0; k < e.size(); ++k) {
        n *= e[k];
    }

    return n;
}

std::uint64_t Grid::numel() const {
    std::uint64_t n = 1;

    for (std::size_t k = 0; k < full.size(); ++k) {
        n *= full[k];
    }

    return n;
}

bool Grid::contiguous(std::uint64_t) const {
    // all dimensions after the first one taken whole
    for (std::size_t k = 1; k < full.size(); ++k) {
        if (cs[k] != full[k]) {
            return false;
        }
    }

    return true;
}

std::uint64_t Grid::first(std::uint64_t c) const {
    std::vector<std::uint64_t> o, e;
    tile(c, o, e);
    std::uint64_t off = 0;

    for (std::size_t k = 0; k < full.size(); ++k) {
        off = off * full[k] + o[k];
    }

    return off;
}

namespace {

/** @brief Copy a row: inline, as most rows are short (32 floats of a 32^3 tile) */
inline void copy_row(std::uint8_t* d, const std::uint8_t* s, std::size_t n) {
    if (n < 16 || n > 1024) {
        std::memcpy(d, s, n);
        return;
    }

    std::size_t k = 0;

    for (; k + 32 <= n; k += 32) {
        std::uint64_t w[4];
        std::memcpy(w, s + k, 32);
        std::memcpy(d + k, w, 32);
    }

    if (k + 16 < n) {
        std::memcpy(d + k, s + k, 16);
    }

    std::memcpy(d + n - 16, s + n - 16, 16);        // the last bytes, some of them again
}

/** @brief Calls run(offset in the whole array, offset in the tile, elements in a row, rows, elements from a
 *  row to the next in the whole array) for each plane of rows (runs along the last dimension) of the box
 *  origin+[0, ext) of an array of dimensions full; elements counted in one plane of values */
template <class F>
void rows(const std::vector<std::uint64_t>& full, const std::vector<std::uint64_t>& origin, const std::vector<std::uint64_t>& ext, F run) {
    const std::size_t nd = full.size();

    if (nd == 0) {
        run(0, 0, 1, 1, 0);
        return;
    }

    for (std::size_t k = 0; k < nd; ++k) {
        if (ext[k] == 0) {
            return;
        }
    }

    if (nd == 1) {
        run(origin[0], 0, ext[0], 1, 0);
        return;
    }

    std::vector<std::uint64_t> stride(nd, 1);

    for (std::size_t k = nd - 1; k-- > 0;) {
        stride[k] = stride[k + 1] * full[k + 1];
    }

    const std::uint64_t len = ext[nd - 1], count = ext[nd - 2];
    std::vector<std::uint64_t> idx(nd, 0);
    std::uint64_t t = 0;

    for (;;) {
        std::uint64_t off = 0;

        for (std::size_t k = 0; k < nd; ++k) {
            off += (origin[k] + idx[k]) * stride[k];
        }

        run(off, t, len, count, stride[nd - 2]);
        t += len * count;
        std::size_t k = nd - 2;

        for (;;) {
            if (k == 0) {
                return;
            }

            --k;

            if (++idx[k] < ext[k]) {
                break;
            }

            idx[k] = 0;
        }
    }
}

} // namespace

void Grid::scatter(std::uint64_t c, const std::uint8_t* tile_buf, std::uint8_t* dst) const {
    std::vector<std::uint64_t> o, e;
    tile(c, o, e);
    const std::uint64_t tn = tile_numel(c), n = numel();

    if (pairs) {
        rows(full, o, e, [&](std::uint64_t off, std::uint64_t t, std::uint64_t len, std::uint64_t nrows, std::uint64_t step) {
            for (std::uint64_t k = 0; k < nrows; ++k) {
                const std::uint8_t* const re = tile_buf + (t + k * len) * es;
                nd::join_complex(re, re + tn * es, dst + 2 * (off + k * step) * es, static_cast<std::size_t>(len), es);
            }
        });
        return;
    }

    for (std::size_t p = 0; p < planes; ++p) {
        const std::uint8_t* src = tile_buf + p * tn * es;
        std::uint8_t* d = dst + p * n * es;
        rows(full, o, e, [&](std::uint64_t off, std::uint64_t t, std::uint64_t len, std::uint64_t nrows, std::uint64_t step) {
            for (std::uint64_t k = 0; k < nrows; ++k) {
                copy_row(d + (off + k * step) * es, src + (t + k * len) * es, static_cast<std::size_t>(len * es));
            }
        });
    }
}

void Grid::gather(std::uint64_t c, const std::uint8_t* src, std::uint8_t* tile_buf) const {
    std::vector<std::uint64_t> o, e;
    tile(c, o, e);
    const std::uint64_t tn = tile_numel(c), n = numel();

    if (pairs) {
        rows(full, o, e, [&](std::uint64_t off, std::uint64_t t, std::uint64_t len, std::uint64_t nrows, std::uint64_t step) {
            for (std::uint64_t k = 0; k < nrows; ++k) {
                std::uint8_t* const re = tile_buf + (t + k * len) * es;
                nd::split_complex(src + 2 * (off + k * step) * es, re, re + tn * es, static_cast<std::size_t>(len), es);
            }
        });
        return;
    }

    for (std::size_t p = 0; p < planes; ++p) {
        const std::uint8_t* s = src + p * n * es;
        std::uint8_t* d = tile_buf + p * tn * es;
        rows(full, o, e, [&](std::uint64_t off, std::uint64_t t, std::uint64_t len, std::uint64_t nrows, std::uint64_t step) {
            for (std::uint64_t k = 0; k < nrows; ++k) {
                copy_row(d + (t + k * len) * es, s + (off + k * step) * es, static_cast<std::size_t>(len * es));
            }
        });
    }
}

std::vector<std::uint64_t> Grid::meeting(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi) const {
    const std::size_t nd = full.size();
    std::vector<std::uint64_t> a(nd), b(nd), out;

    for (std::size_t k = 0; k < nd; ++k) {
        if (hi[k] <= lo[k]) {
            return out;
        }

        a[k] = lo[k] / cs[k];
        b[k] = (hi[k] - 1) / cs[k] + 1;
    }

    std::vector<std::uint64_t> t = a;

    for (;;) {
        std::uint64_t c = 0;

        for (std::size_t k = 0; k < nd; ++k) {
            c = c * count[k] + t[k];
        }

        out.push_back(c);
        std::size_t k = nd;

        for (;;) {
            if (k == 0) {
                return out;
            }

            --k;

            if (++t[k] < b[k]) {
                break;
            }

            t[k] = a[k];
        }
    }
}

void Grid::to_region(std::uint64_t c, const std::uint8_t* tile_buf, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi,
                     std::uint8_t* out) const {
    const std::size_t nd = full.size();

    if (nd == 0) {
        return;                             // (no grid has no dimensions; ext[nd - 1] below needs one)
    }

    std::vector<std::uint64_t> o, e;
    tile(c, o, e);
    // the intersection, in tile coordinates and in region coordinates
    std::vector<std::uint64_t> at(nd), ext(nd), rext(nd), rat(nd);
    std::uint64_t tn = 1, rn = 1;

    for (std::size_t k = 0; k < nd; ++k) {
        const std::uint64_t a = std::max(lo[k], o[k]), b = std::min(hi[k], o[k] + e[k]);

        if (b <= a) {
            return;
        }

        at[k] = a - o[k];
        rat[k] = a - lo[k];
        ext[k] = b - a;
        rext[k] = hi[k] - lo[k];
        tn *= e[k];
        rn *= rext[k];
    }

    // walk the intersection's rows: source in the tile (dimensions e), destination in the region
    std::vector<std::uint64_t> ts(nd, 1), rs(nd, 1);

    for (std::size_t k = nd - 1; k-- > 0;) {
        ts[k] = ts[k + 1] * e[k + 1];
        rs[k] = rs[k + 1] * rext[k + 1];
    }

    const std::uint64_t len = ext[nd - 1];
    std::vector<std::uint64_t> idx(nd, 0);

    for (;;) {
        std::uint64_t so = 0, ro = 0;

        for (std::size_t k = 0; k < nd; ++k) {
            so += (at[k] + idx[k]) * ts[k];
            ro += (rat[k] + idx[k]) * rs[k];
        }

        if (pairs) {
            nd::join_complex(tile_buf + so * es, tile_buf + (tn + so) * es, out + 2 * ro * es, static_cast<std::size_t>(len), es);
        }

        for (std::size_t p = 0; p < planes && !pairs; ++p) {
            copy_row(out + (p * rn + ro) * es, tile_buf + (p * tn + so) * es, static_cast<std::size_t>(len * es));
        }

        std::size_t k = nd - 1;

        for (;;) {
            if (k == 0) {
                return;
            }

            --k;

            if (++idx[k] < ext[k]) {
                break;
            }

            idx[k] = 0;
        }
    }
}

} // namespace chunks
} // namespace jdai
