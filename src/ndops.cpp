// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file ndops.cpp  @brief N-D order conversion, element-type conversion, complex planes */

#include "ndops.hpp"

#include "jdai/codec.hpp"
#include "threads.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace jdai {
namespace nd {

namespace {

/** @brief Run body(k) for k in [0, n) on up to `want` threads, each taking one contiguous range */
template <typename F>
void parallel_for(std::size_t n, int want, F body) {
    const std::size_t nt = std::min<std::size_t>(n, static_cast<std::size_t>(want > 0 ? want : 1));

    if (nt <= 1) {
        for (std::size_t k = 0; k < n; ++k) {
            body(k);
        }

        return;
    }

    fork_join(nt, [&body, n, nt](std::size_t t) {
        const std::size_t k0 = n * t / nt, k1 = n * (t + 1) / nt;

        for (std::size_t k = k0; k < k1; ++k) {
            body(k);
        }
    });
}

template <std::size_t ES>
struct Elem {
    unsigned char b[ES];
};

/**
 * A tile of the transpose: dst[i0 + j * dstride] = src[i0 * sstride + j] for i0 in [r0, r1),
 * j in [c0, c1), in elements of ES bytes. Tiles are small enough to stay in L1.
 */
template <std::size_t ES>
void tile(const std::uint8_t* src, std::uint8_t* dst, std::size_t sstride, std::size_t dstride, std::size_t r0, std::size_t r1,
          std::size_t c0, std::size_t c1) {
    const Elem<ES>* s = reinterpret_cast<const Elem<ES>*>(src);
    Elem<ES>* d = reinterpret_cast<Elem<ES>*>(dst);

    for (std::size_t j = c0; j < c1; ++j) {
        Elem<ES>* dj = d + j * dstride;

        for (std::size_t i = r0; i < r1; ++i) {
            std::memcpy(&dj[i], &s[i * sstride + j], ES);
        }
    }
}

void tile_any(const std::uint8_t* src, std::uint8_t* dst, std::size_t sstride, std::size_t dstride, std::size_t r0, std::size_t r1,
              std::size_t c0, std::size_t c1, std::size_t es) {
    switch (es) {
        case 1:
            tile<1>(src, dst, sstride, dstride, r0, r1, c0, c1);
            return;

        case 2:
            tile<2>(src, dst, sstride, dstride, r0, r1, c0, c1);
            return;

        case 4:
            tile<4>(src, dst, sstride, dstride, r0, r1, c0, c1);
            return;

        case 8:
            tile<8>(src, dst, sstride, dstride, r0, r1, c0, c1);
            return;

        case 16:
            tile<16>(src, dst, sstride, dstride, r0, r1, c0, c1);
            return;

        default:
            for (std::size_t j = c0; j < c1; ++j) {
                for (std::size_t i = r0; i < r1; ++i) {
                    std::memcpy(dst + (j * dstride + i) * es, src + (i * sstride + j) * es, es);
                }
            }
    }
}

} // namespace

void rowmajor_to_colmajor(const std::uint8_t* src, std::uint8_t* dst, const std::vector<std::uint64_t>& dims0, std::size_t es) {
    // extents of 1 do not move memory
    std::vector<std::size_t> d;
    std::size_t total = 1;

    for (std::size_t k = 0; k < dims0.size(); ++k) {
        total *= static_cast<std::size_t>(dims0[k]);

        if (dims0[k] != 1) {
            d.push_back(static_cast<std::size_t>(dims0[k]));
        }
    }

    if (total == 0) {
        return;
    }

    if (d.size() <= 1) {
        std::memcpy(dst, src, total * es);
        return;
    }

    // axis 0 is contiguous in dst, the last axis in src: transpose those two in tiles, for each
    // index of the middle axes. Strides in elements.
    const std::size_t n = d.size(), L = n - 1;
    std::vector<std::size_t> ss(n), ds(n);
    ss[L] = 1;

    for (std::size_t k = L; k-- > 0;) {
        ss[k] = ss[k + 1] * d[k + 1];
    }

    ds[0] = 1;

    for (std::size_t k = 1; k < n; ++k) {
        ds[k] = ds[k - 1] * d[k - 1];
    }

    std::size_t middle = 1;

    for (std::size_t k = 1; k < L; ++k) {
        middle *= d[k];
    }

    const std::size_t T = es >= 8 ? 16 : 32;  // tile edge
    const std::size_t rows = d[0], cols = d[L];
    const std::size_t rt = (rows + T - 1) / T;
    const std::size_t units = middle * rt;   // a work unit: one middle index, one band of rows
    const int nt = total * es >= (std::size_t(8) << 20) ? jdai::threads() : 1;

    parallel_for(units, nt, [&](std::size_t u) {
        std::size_t m = u / rt;
        const std::size_t r0 = (u % rt) * T, r1 = std::min(rows, r0 + T);
        std::size_t bs = 0, bd = 0;

        // unravel the middle index (axis 1 fastest; the order does not matter)
        for (std::size_t k = 1; k < L; ++k) {
            const std::size_t i = m % d[k];
            m /= d[k];
            bs += i * ss[k];
            bd += i * ds[k];
        }

        for (std::size_t c0 = 0; c0 < cols; c0 += T) {
            tile_any(src + bs * es, dst + bd * es, ss[0], ds[L], r0, r1, c0, std::min(cols, c0 + T), es);
        }
    });
}

void colmajor_to_rowmajor(const std::uint8_t* src, std::uint8_t* dst, const std::vector<std::uint64_t>& dims, std::size_t es) {
    // column-major of d is row-major of reversed d, and the other way round
    std::vector<std::uint64_t> r(dims.rbegin(), dims.rend());
    rowmajor_to_colmajor(src, dst, r, es);
}

namespace {

template <typename T>
double load_as(const std::uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof(T));
    return static_cast<double>(v);
}

double load(const std::uint8_t* p, DType t) {
    switch (t) {
        case DType::Int8:
            return load_as<std::int8_t>(p);

        case DType::UInt8:
        case DType::Bool:
        case DType::Char:
        case DType::Byte:
            return *p;

        case DType::Int16:
            return load_as<std::int16_t>(p);

        case DType::UInt16:
            return load_as<std::uint16_t>(p);

        case DType::Int32:
            return load_as<std::int32_t>(p);

        case DType::UInt32:
            return load_as<std::uint32_t>(p);

        case DType::Int64:
            return load_as<std::int64_t>(p);

        case DType::UInt64:
            return load_as<std::uint64_t>(p);

        case DType::Half: {
            std::uint16_t h;
            std::memcpy(&h, p, 2);
            return half_to_float(h);
        }

        case DType::Single:
            return load_as<float>(p);

        case DType::Double:
            return load_as<double>(p);
    }

    return 0;
}

template <typename T>
void store_int(std::uint8_t* p, double x) {
    T v;

    if (x != x) {
        v = 0;
    } else if (x <= static_cast<double>(std::numeric_limits<T>::min())) {
        v = std::numeric_limits<T>::min();
    } else if (x >= static_cast<double>(std::numeric_limits<T>::max())) {
        v = std::numeric_limits<T>::max();
    } else {
        v = static_cast<T>(x);
    }

    std::memcpy(p, &v, sizeof(T));
}

void store(std::uint8_t* p, DType t, double x) {
    switch (t) {
        case DType::Int8:
            store_int<std::int8_t>(p, x);
            return;

        case DType::UInt8:
        case DType::Char:
        case DType::Byte:
            store_int<std::uint8_t>(p, x);
            return;

        case DType::Bool:
            *p = x != 0 ? 1 : 0;
            return;

        case DType::Int16:
            store_int<std::int16_t>(p, x);
            return;

        case DType::UInt16:
            store_int<std::uint16_t>(p, x);
            return;

        case DType::Int32:
            store_int<std::int32_t>(p, x);
            return;

        case DType::UInt32:
            store_int<std::uint32_t>(p, x);
            return;

        case DType::Int64:
            store_int<std::int64_t>(p, x);
            return;

        case DType::UInt64:
            store_int<std::uint64_t>(p, x);
            return;

        case DType::Half: {
            const std::uint16_t h = float_to_half(static_cast<float>(x));
            std::memcpy(p, &h, 2);
            return;
        }

        case DType::Single: {
            const float f = static_cast<float>(x);
            std::memcpy(p, &f, 4);
            return;
        }

        case DType::Double:
            std::memcpy(p, &x, 8);
            return;
    }
}

} // namespace

void convert(const std::uint8_t* src, DType from, std::uint8_t* dst, DType to, std::size_t n) {
    if (n == 0) {
        return;    // (src and dst may be null)
    }

    const std::size_t a = dtype_size(from), b = dtype_size(to);

    if (from == to || (a == b && a == 1 && to != DType::Bool && from != DType::Int8 && to != DType::Int8)) {
        std::memcpy(dst, src, n * a);
        return;
    }

    // 64-bit integers between themselves exactly (a double would lose bits)
    if ((from == DType::Int64 || from == DType::UInt64) && (to == DType::Int64 || to == DType::UInt64)) {
        for (std::size_t k = 0; k < n; ++k) {
            std::uint64_t v;
            std::memcpy(&v, src + k * 8, 8);

            if (from == DType::Int64 && to == DType::UInt64 && static_cast<std::int64_t>(v) < 0) {
                v = 0;
            } else if (from == DType::UInt64 && to == DType::Int64 && v > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                v = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
            }

            std::memcpy(dst + k * 8, &v, 8);
        }

        return;
    }

    for (std::size_t k = 0; k < n; ++k) {
        store(dst + k * b, to, load(src + k * a, from));
    }
}

NDArray cast(const NDArray& a, DType to, Allocator* alloc) {
    if (a.dtype == to && !alloc) {
        return a;
    }

    NDArray r = NDArray::make(to, a.dims, a.order, a.complex, alloc);
    convert(a.buf.data, a.dtype, r.buf.data, to, static_cast<std::size_t>(a.numel()) * (a.complex ? 2 : 1));
    return r;
}

namespace {

// (es a constant where these are called for the usual types: each copy is then one load and one store)
inline void join_pairs(const std::uint8_t* re, const std::uint8_t* im, std::uint8_t* dst, std::size_t n, std::size_t es) {
    for (std::size_t k = 0; k < n; ++k) {
        std::memcpy(dst + 2 * k * es, re + k * es, es);
        std::memcpy(dst + (2 * k + 1) * es, im + k * es, es);
    }
}

inline void split_pairs(const std::uint8_t* src, std::uint8_t* re, std::uint8_t* im, std::size_t n, std::size_t es) {
    for (std::size_t k = 0; k < n; ++k) {
        std::memcpy(re + k * es, src + 2 * k * es, es);
        std::memcpy(im + k * es, src + (2 * k + 1) * es, es);
    }
}

} // namespace

void join_complex(const std::uint8_t* re, const std::uint8_t* im, std::uint8_t* dst, std::size_t n, std::size_t es) {
    if (es == 8) {
        join_pairs(re, im, dst, n, 8);
    } else if (es == 4) {
        join_pairs(re, im, dst, n, 4);
    } else {
        join_pairs(re, im, dst, n, es);
    }
}

void split_complex(const std::uint8_t* src, std::uint8_t* re, std::uint8_t* im, std::size_t n, std::size_t es) {
    if (es == 8) {
        split_pairs(src, re, im, n, 8);
    } else if (es == 4) {
        split_pairs(src, re, im, n, 4);
    } else {
        split_pairs(src, re, im, n, es);
    }
}

} // namespace nd
} // namespace jdai
