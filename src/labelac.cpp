// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    labelac.cpp
 * @brief   labelac (experimental): a lossless codec for label arrays (segmentations, parcellations,
 *          masks): 3-D neighbour contexts, adaptive counts and interleaved rANS coding
 *
 * Every element is predicted from its left, up and front neighbours (the elements before it along
 * the three fastest-varying dimensions of the row-major array). Their labels pick a context with
 * adaptive counts, and an rANS coder codes the element with them: inside a region all three agree
 * and an element costs a small fraction of a bit, so nearly all the bits go to boundaries. The
 * elements are coded in wavefront planes (equal x + y + z), each plane with the counts from the
 * planes before it, so a whole plane decodes at once (vectorized readers in MATLAB and numpy, and
 * interleaved rANS lanes). Integer arithmetic throughout: bit-exact everywhere.
 *
 * The stream, version 1 (integers are LEB128 varints unless noted):
 *   1                       version
 *   es                      element size in bytes: 1, 2, 4 or 8
 *   nx, ny                  the fastest and second-fastest dimensions (1 when absent)
 *   count                   the number of elements
 *   K, value[0..K-1]        the distinct values, ascending, es bytes each (little-endian, unsigned);
 *                           an element's symbol is its value's index
 *   (when K > 1 and count > 0)
 *   N                       the number of rANS lanes
 *   state[0..N-1]           every lane's final state, uint32 little-endian
 *   word[...]               the rest: uint16 little-endian words
 *
 * The model. Element i (row-major) has x = i % nx, y = (i / nx) % ny, z = i / (nx ny); its context
 * is (L, U, F), the symbols of elements i - 1 (if x > 0), i - nx (if y > 0) and i - nx ny (if z > 0),
 * an absent neighbour being symbol 0. The elements are coded in planes t = x + y + z, t = 0, 1, ...,
 * a plane's elements in increasing i: that is the coding order, position j = 0, 1, ... A context's
 * counts start, when it is first met, at 1 for every symbol plus kVote for each of L, U and F (so a
 * symbol named twice gets 2 kVote). Every element of a plane is coded with its context's counts as
 * they were before the plane; then each element adds kInc to its symbol's count, and every context
 * the plane touched is halved, c = (c + 1) / 2 for all its counts, while its total is above kLimit.
 *
 * The quantized table of counts c[0..K-1] (total T): f[s] = 1 + floor(c[s] (M - K) / T), and the
 * rest, M - sum f, is added to the symbol with the largest count (the first of equal ones);
 * start[s] = f[0] + ... + f[s-1]. M = 2^16.
 *
 * The coder: rANS with states in [2^16, 2^32) and 16-bit words. Position j is coded in lane j % N.
 * Encoding runs from the last position to the first; before coding a symbol of frequency f a lane
 * whose state x is at least 2^16 f writes its low 16 bits and shifts them out; then
 * x = floor(x / f) M + x % f + start. Every lane starts at 2^16; their final states are stored. The
 * words are stored in the order the decoder reads them, by increasing position: to decode position
 * j, s is the symbol whose [start, start + f) holds x % M, x = f (x >> 16) + x % M - start, and when
 * x is below 2^16 the next word w is read: x = (x << 16) | w.
 */

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "jdai/codec.hpp"
#include "jdai/value.hpp"

#ifndef JDAI_NO_LABELAC
namespace jdai {
namespace codec {

namespace {

const std::uint64_t kM = 1u << 16;           ///< the scale of every quantized table
const std::uint64_t kLow = 1u << 16;         ///< rANS states live in [kLow, 2^32)
const std::uint64_t kInc = 128;              ///< added to a coded symbol's count
const std::uint64_t kVote = 128;             ///< a new context's start for each neighbour's label
const std::uint64_t kLimit = 65535;          ///< a context is halved while its total is above this
const std::size_t kMaxSymbols = 65536;       ///< the distinct values the codec takes
const std::size_t kLanes = 256;              ///< the encoder's most lanes (one per 8192 elements, at least 1)

void put_varint(Bytes& out, std::uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(v | 0x80));
        v >>= 7;
    }

    out.push_back(static_cast<std::uint8_t>(v));
}

std::uint64_t get_varint(const std::uint8_t* p, std::size_t n, std::size_t& at) {
    std::uint64_t v = 0;

    for (int shift = 0; shift < 64; shift += 7) {
        if (at >= n) {
            throw BadData("labelac: the header ends early");
        }

        const std::uint8_t b = p[at++];
        v |= static_cast<std::uint64_t>(b & 0x7F) << shift;

        if (!(b & 0x80)) {
            return v;
        }
    }

    throw BadData("labelac: a malformed number in the header");
}

/**
 * @brief The planes of an nx x ny x nz array: fn(i, x, y, z) for every element of plane t (the
 *        elements with x + y + z = t) in increasing i, with no division per element
 */
template <typename Fn>
void each_in_plane(std::int64_t t, std::int64_t nx, std::int64_t ny, std::int64_t nz, Fn fn) {
    const std::int64_t z_lo = std::max<std::int64_t>(0, t - (nx - 1) - (ny - 1)), z_hi = std::min(nz - 1, t);

    for (std::int64_t z = z_lo; z <= z_hi; ++z) {
        const std::int64_t y_lo = std::max<std::int64_t>(0, t - z - (nx - 1)), y_hi = std::min(ny - 1, t - z);

        for (std::int64_t y = y_lo; y <= y_hi; ++y) {
            const std::int64_t x = t - z - y;
            fn(static_cast<std::uint64_t>((z * ny + y) * nx + x), x, y, z);
        }
    }
}

/** @brief The adaptive counts of the contexts met so far, and their quantized tables */
struct Model {
    std::uint32_t k;
    std::vector<std::uint64_t> counts;       ///< k counts per context, in order of first use
    std::vector<std::uint64_t> total;        ///< each context's total count
    std::vector<std::uint32_t> freq, start;  ///< k quantized frequencies and starts per context
    std::vector<std::uint32_t> big;          ///< each context's most frequent symbol (in its table)
    std::vector<std::uint8_t> dirty;         ///< whether a context's counts changed since its table was made
    std::vector<std::uint64_t> mark;         ///< the plane (+1) that last touched each context
    std::vector<std::int32_t> dense;         ///< context id -> table (small alphabets)
    std::unordered_map<std::uint64_t, std::uint32_t> sparse;   ///< (large alphabets)
    std::vector<std::uint32_t> touched;      ///< the contexts the current plane touched, once each

    explicit Model(std::uint32_t symbols) : k(symbols) {
        const std::uint64_t ids = static_cast<std::uint64_t>(k) * k * k;

        if (ids <= (1u << 22)) {
            dense.assign(static_cast<std::size_t>(ids), -1);
        }
    }

    std::uint32_t context(std::uint32_t l, std::uint32_t u, std::uint32_t f) {
        const std::uint64_t id = (static_cast<std::uint64_t>(l) * k + u) * k + f;
        std::int32_t* slot = nullptr;

        if (!dense.empty()) {
            slot = &dense[static_cast<std::size_t>(id)];

            if (*slot >= 0) {
                return static_cast<std::uint32_t>(*slot);
            }
        } else {
            const std::unordered_map<std::uint64_t, std::uint32_t>::const_iterator it = sparse.find(id);

            if (it != sparse.end()) {
                return it->second;
            }
        }

        const std::uint32_t c = static_cast<std::uint32_t>(total.size());
        counts.resize(counts.size() + k, 1);
        std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];
        row[l] += kVote;
        row[u] += kVote;
        row[f] += kVote;
        total.push_back(k + 3 * kVote);
        freq.resize(freq.size() + k);
        start.resize(start.size() + k);
        big.push_back(0);
        dirty.push_back(1);
        mark.push_back(0);

        if (slot) {
            *slot = static_cast<std::int32_t>(c);
        } else {
            sparse[id] = c;
        }

        return c;
    }

    /** @brief Context c's quantized table, made again only when its counts changed */
    void table(std::uint32_t c) {
        if (!dirty[c]) {
            return;
        }

        dirty[c] = 0;
        const std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];
        std::uint32_t* fr = &freq[static_cast<std::size_t>(c) * k];
        std::uint32_t* st = &start[static_cast<std::size_t>(c) * k];
        const std::uint64_t tot = total[c];
        std::uint32_t b = 0;

        for (std::uint32_t s = 1; s < k; ++s) {
            b = row[s] > row[b] ? s : b;
        }

        std::uint64_t sum = 0;

        for (std::uint32_t s = 0; s < k; ++s) {
            fr[s] = static_cast<std::uint32_t>(1 + row[s] * (kM - k) / tot);
            sum += fr[s];
        }

        fr[b] += static_cast<std::uint32_t>(kM - sum);
        std::uint32_t acc = 0;

        for (std::uint32_t s = 0; s < k; ++s) {
            st[s] = acc;
            acc += fr[s];
        }

        big[c] = b;                         // (the largest count also has the largest frequency)
    }

    void add(std::uint32_t c, std::uint32_t s, std::uint64_t plane) {
        counts[static_cast<std::size_t>(c) * k + s] += kInc;
        total[c] += kInc;

        if (mark[c] != plane) {
            mark[c] = plane;
            touched.push_back(c);
        }
    }

    /** @brief After a plane: halve every touched context while its total is above kLimit */
    void settle() {
        for (std::size_t q = 0; q < touched.size(); ++q) {
            const std::uint32_t c = touched[q];
            std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];
            dirty[c] = 1;

            while (total[c] > kLimit) {
                std::uint64_t tot = 0;

                for (std::uint32_t s = 0; s < k; ++s) {
                    row[s] = (row[s] + 1) >> 1;
                    tot += row[s];
                }

                total[c] = tot;
            }
        }

        touched.clear();
    }
};

/** @brief The array's shape for the walk: nx, ny and nz = count / (nx ny), as signed numbers */
struct Shape {
    std::int64_t nx, ny, nz, planes;
    std::uint64_t layer;                     ///< nx ny: the step to the front neighbour

    Shape(std::uint64_t x, std::uint64_t y, std::uint64_t count)
        : nx(static_cast<std::int64_t>(x)), ny(static_cast<std::int64_t>(y)), nz(static_cast<std::int64_t>(count / (x * y))),
          planes(nx + ny + nz - 2), layer(x * y) {}
};

std::uint64_t value_at(const std::uint8_t* p, std::size_t es) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, es);                 // little-endian hosts
    return v;
}

void put_value(std::uint8_t* o, std::uint64_t v, std::size_t es) {
    for (std::size_t b = 0; b < es; ++b) {
        o[b] = static_cast<std::uint8_t>(v >> (8 * b));
    }
}

} // namespace

Bytes labelac_compress(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t nx, std::uint64_t ny) {
    if (es != 1 && es != 2 && es != 4 && es != 8) {
        throw std::invalid_argument("labelac: elements must be 1, 2, 4 or 8 bytes");
    }

    if (n % es != 0) {
        throw std::invalid_argument("labelac: the data is not a whole number of elements");
    }

    const std::size_t count = n / es;
    nx = std::max<std::uint64_t>(nx, 1);
    ny = std::max<std::uint64_t>(ny, 1);

    if (count && count % (nx * ny) != 0) {
        nx = count;                         // (a shape that does not fit: coded as one row)
        ny = 1;
    }

    // the distinct values, ascending: the symbols
    std::vector<std::uint64_t> values;
    std::vector<std::uint32_t> sym(count);

    if (es <= 2) {
        std::vector<std::uint32_t> index(es == 1 ? 256 : 65536, 0xFFFFFFFFu);

        for (std::size_t k = 0; k < count; ++k) {
            index[static_cast<std::size_t>(value_at(p + k * es, es))] = 0;
        }

        for (std::size_t v = 0; v < index.size(); ++v) {
            if (index[v] == 0) {
                index[v] = static_cast<std::uint32_t>(values.size());
                values.push_back(v);
            }
        }

        for (std::size_t k = 0; k < count; ++k) {
            sym[k] = index[static_cast<std::size_t>(value_at(p + k * es, es))];
        }
    } else {
        for (std::size_t k = 0; k < count; ++k) {
            values.push_back(value_at(p + k * es, es));
        }

        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());

        if (values.size() > kMaxSymbols) {
            throw std::invalid_argument("labelac: more than 65536 distinct values (not a label array)");
        }

        for (std::size_t k = 0; k < count; ++k) {
            sym[k] = static_cast<std::uint32_t>(std::lower_bound(values.begin(), values.end(), value_at(p + k * es, es)) - values.begin());
        }
    }

    Bytes out;
    out.push_back(1);
    put_varint(out, es);
    put_varint(out, nx);
    put_varint(out, ny);
    put_varint(out, count);
    put_varint(out, values.size());

    for (std::size_t k = 0; k < values.size(); ++k) {
        for (std::size_t b = 0; b < es; ++b) {
            out.push_back(static_cast<std::uint8_t>(values[k] >> (8 * b)));
        }
    }

    const std::uint32_t K = static_cast<std::uint32_t>(values.size());

    if (K <= 1 || count == 0) {
        return out;
    }

    // every position's frequency and start, plane by plane
    const Shape g(nx, ny, count);
    Model m(K);
    std::vector<std::uint32_t> fq(count), st(count);
    std::vector<std::uint32_t> ctx;          // the plane's contexts and symbols, in coding order
    std::vector<std::uint32_t> syms;
    std::size_t j = 0;

    for (std::int64_t t = 0; t < g.planes; ++t) {
        ctx.clear();
        syms.clear();
        each_in_plane(t, g.nx, g.ny, g.nz, [&](std::uint64_t i, std::int64_t x, std::int64_t y, std::int64_t z) {
            const std::size_t e = static_cast<std::size_t>(i);
            const std::uint32_t c = m.context(x ? sym[e - 1] : 0, y ? sym[e - static_cast<std::size_t>(nx)] : 0,
                                              z ? sym[e - static_cast<std::size_t>(g.layer)] : 0);
            m.table(c);
            const std::uint32_t s = sym[e];
            fq[j] = m.freq[static_cast<std::size_t>(c) * K + s];
            st[j] = m.start[static_cast<std::size_t>(c) * K + s];
            ++j;
            ctx.push_back(c);
            syms.push_back(s);
        });

        for (std::size_t q = 0; q < ctx.size(); ++q) {
            m.add(ctx[q], syms[q], static_cast<std::uint64_t>(t) + 1);
        }

        m.settle();
    }

    // interleaved rANS, from the last position to the first
    const std::size_t N = std::max<std::size_t>(1, std::min<std::size_t>(kLanes, count >> 13));
    std::vector<std::uint64_t> state(N, kLow);
    std::vector<std::uint16_t> words;
    words.reserve(count / 8);
    std::size_t lane = (count - 1) % N;

    for (std::size_t q = count; q-- > 0;) {
        std::uint64_t& x = state[lane];
        lane = lane ? lane - 1 : N - 1;
        const std::uint64_t f = fq[q];

        if (x >= (f << 16)) {
            words.push_back(static_cast<std::uint16_t>(x & 0xFFFF));
            x >>= 16;
        }

        x = (x / f) * kM + x % f + st[q];
    }

    put_varint(out, N);

    for (std::size_t k = 0; k < N; ++k) {
        for (int b = 0; b < 4; ++b) {
            out.push_back(static_cast<std::uint8_t>(state[k] >> (8 * b)));
        }
    }

    for (std::size_t w = words.size(); w-- > 0;) {
        out.push_back(static_cast<std::uint8_t>(words[w]));
        out.push_back(static_cast<std::uint8_t>(words[w] >> 8));
    }

    return out;
}

Bytes labelac_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    if (n < 1 || p[0] != 1) {
        throw BadData("labelac: not a version-1 stream");
    }

    std::size_t at = 1;
    const std::uint64_t es = get_varint(p, n, at);
    const std::uint64_t nx = get_varint(p, n, at);
    const std::uint64_t ny = get_varint(p, n, at);
    const std::uint64_t count = get_varint(p, n, at);
    const std::uint64_t K = get_varint(p, n, at);

    if ((es != 1 && es != 2 && es != 4 && es != 8) || nx == 0 || ny == 0 || nx > (std::uint64_t(1) << 40) || ny > (std::uint64_t(1) << 40) ||
            (count && count % (nx * ny) != 0) || K > kMaxSymbols || (count && K == 0) || count > (std::uint64_t(1) << 56) / es ||
            (limit && count * es > limit)) {
        throw BadData("labelac: a malformed header");
    }

    if (n - at < K * es) {
        throw BadData("labelac: the value table ends early");
    }

    std::vector<std::uint64_t> values(static_cast<std::size_t>(K));

    for (std::size_t k = 0; k < values.size(); ++k) {
        std::uint64_t v = 0;

        for (std::size_t b = 0; b < es; ++b) {
            v |= static_cast<std::uint64_t>(p[at++]) << (8 * b);
        }

        values[k] = v;
    }

    Bytes out(static_cast<std::size_t>(count * es));

    if (count == 0) {
        return out;
    }

    if (K == 1) {                           // one value: nothing coded
        for (std::size_t i = 0; i < count; ++i) {
            put_value(&out[i * es], values[0], static_cast<std::size_t>(es));
        }

        return out;
    }

    const std::uint64_t N = get_varint(p, n, at);

    if (N == 0 || N > count || (n - at) / 4 < N) {
        throw BadData("labelac: a malformed lane count");
    }

    std::vector<std::uint64_t> state(static_cast<std::size_t>(N));

    for (std::size_t k = 0; k < state.size(); ++k) {
        std::uint64_t v = 0;

        for (int b = 0; b < 4; ++b) {
            v |= static_cast<std::uint64_t>(p[at++]) << (8 * b);
        }

        state[k] = v;
    }

    const Shape g(nx, ny, count);
    Model m(static_cast<std::uint32_t>(K));
    std::vector<std::uint32_t> sym(static_cast<std::size_t>(count), 0);
    std::vector<std::uint32_t> ctx;          // the plane's contexts and elements, in coding order
    std::vector<std::size_t> where;
    std::size_t lane = 0;

    for (std::int64_t t = 0; t < g.planes; ++t) {
        ctx.clear();
        where.clear();
        each_in_plane(t, g.nx, g.ny, g.nz, [&](std::uint64_t i, std::int64_t x, std::int64_t y, std::int64_t z) {
            const std::size_t e = static_cast<std::size_t>(i);
            const std::uint32_t c = m.context(x ? sym[e - 1] : 0, y ? sym[e - static_cast<std::size_t>(nx)] : 0,
                                              z ? sym[e - static_cast<std::size_t>(g.layer)] : 0);
            m.table(c);
            const std::uint32_t* fr = &m.freq[static_cast<std::size_t>(c) * K];
            const std::uint32_t* sr = &m.start[static_cast<std::size_t>(c) * K];
            std::uint64_t& xs = state[lane];
            lane = lane + 1 == N ? 0 : lane + 1;
            const std::uint32_t slot = static_cast<std::uint32_t>(xs & 0xFFFF);
            std::uint32_t s = m.big[c];     // nearly always the one inside a region

            if (slot < sr[s] || slot - sr[s] >= fr[s]) {
                s = 0;

                while (s + 1 < K && sr[s + 1] <= slot) {
                    ++s;
                }
            }

            xs = fr[s] * (xs >> 16) + slot - sr[s];

            if (xs < kLow) {
                if (at + 2 > n) {
                    throw BadData("labelac: the data ends early");
                }

                xs = (xs << 16) | p[at] | (static_cast<std::uint64_t>(p[at + 1]) << 8);
                at += 2;
            }

            sym[e] = s;
            ctx.push_back(c);
            where.push_back(e);
        });

        for (std::size_t q = 0; q < ctx.size(); ++q) {
            m.add(ctx[q], sym[where[q]], static_cast<std::uint64_t>(t) + 1);
        }

        m.settle();
    }

    if (es == 2) {
        for (std::size_t i = 0; i < sym.size(); ++i) {
            const std::uint64_t v = values[sym[i]];
            out[2 * i] = static_cast<std::uint8_t>(v);
            out[2 * i + 1] = static_cast<std::uint8_t>(v >> 8);
        }
    } else {
        for (std::size_t i = 0; i < sym.size(); ++i) {
            put_value(&out[i * static_cast<std::size_t>(es)], values[sym[i]], static_cast<std::size_t>(es));
        }
    }

    return out;
}

} // namespace codec
} // namespace jdai

#else // JDAI_NO_LABELAC: the codec is left out (CMake JDAI_WITH_LABELAC off)

namespace jdai {
namespace codec {

Bytes labelac_compress(const std::uint8_t*, std::size_t, std::size_t, std::uint64_t, std::uint64_t) {
    throw Error("labelac is not in this build of jdai");
}

Bytes labelac_decompress(const std::uint8_t*, std::size_t, std::size_t) {
    throw Error("labelac is not in this build of jdai");
}

} // namespace codec
} // namespace jdai

#endif // JDAI_NO_LABELAC
