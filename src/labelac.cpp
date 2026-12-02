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

/** @brief The geometry: each element's neighbours, and the coding (wavefront) order */
struct Geometry {
    std::uint64_t nx, ny, count;
    std::vector<std::uint64_t> order;        ///< position j -> element i
    std::vector<std::uint64_t> plane;        ///< plane t's positions: [plane[t], plane[t + 1])

    Geometry(std::uint64_t x, std::uint64_t y, std::uint64_t n) : nx(x), ny(y), count(n) {
        const std::uint64_t nz = n / (nx * ny);
        const std::uint64_t planes = (nx - 1) + (ny - 1) + (nz ? nz - 1 : 0) + 1;
        plane.assign(static_cast<std::size_t>(planes + 1), 0);

        for (std::uint64_t i = 0; i < n; ++i) {
            ++plane[static_cast<std::size_t>(t(i) + 1)];
        }

        for (std::size_t k = 1; k < plane.size(); ++k) {
            plane[k] += plane[k - 1];
        }

        std::vector<std::uint64_t> fill(plane.begin(), plane.end() - 1);
        order.resize(static_cast<std::size_t>(n));

        for (std::uint64_t i = 0; i < n; ++i) {
            order[static_cast<std::size_t>(fill[static_cast<std::size_t>(t(i))]++)] = i;
        }
    }

    std::uint64_t t(std::uint64_t i) const {
        return i % nx + (i / nx) % ny + i / (nx * ny);
    }

    /** @brief The context symbols of element i */
    void context(const std::vector<std::uint32_t>& sym, std::uint64_t i, std::uint32_t& l, std::uint32_t& u, std::uint32_t& f) const {
        l = i % nx ? sym[static_cast<std::size_t>(i - 1)] : 0;
        u = (i / nx) % ny ? sym[static_cast<std::size_t>(i - nx)] : 0;
        f = i >= nx * ny ? sym[static_cast<std::size_t>(i - nx * ny)] : 0;
    }
};

/** @brief The adaptive counts of the contexts met so far, and their quantized tables per plane */
struct Model {
    std::uint32_t k;
    std::vector<std::uint64_t> counts;       ///< k counts per context, in order of first use
    std::vector<std::uint32_t> freq, start;  ///< k quantized frequencies and starts per context
    std::vector<std::uint64_t> stamp;        ///< the plane (+1) each context's table was made for
    std::vector<std::int32_t> dense;         ///< context id -> table (small alphabets)
    std::unordered_map<std::uint64_t, std::uint32_t> sparse;   ///< (large alphabets)
    std::vector<std::uint32_t> touched;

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

        const std::uint32_t c = static_cast<std::uint32_t>(stamp.size());
        counts.resize(counts.size() + k, 1);
        std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];
        row[l] += kVote;
        row[u] += kVote;
        row[f] += kVote;
        freq.resize(freq.size() + k);
        start.resize(start.size() + k);
        stamp.push_back(0);

        if (slot) {
            *slot = static_cast<std::int32_t>(c);
        } else {
            sparse[id] = c;
        }

        return c;
    }

    /** @brief Context c's quantized table for plane t (made once per plane) */
    void table(std::uint32_t c, std::uint64_t t) {
        if (stamp[c] == t + 1) {
            return;
        }

        stamp[c] = t + 1;
        const std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];
        std::uint32_t* fr = &freq[static_cast<std::size_t>(c) * k];
        std::uint32_t* st = &start[static_cast<std::size_t>(c) * k];
        std::uint64_t tot = 0;
        std::uint32_t big = 0;

        for (std::uint32_t s = 0; s < k; ++s) {
            tot += row[s];
            big = row[s] > row[big] ? s : big;
        }

        std::uint64_t sum = 0;

        for (std::uint32_t s = 0; s < k; ++s) {
            fr[s] = static_cast<std::uint32_t>(1 + row[s] * (kM - k) / tot);
            sum += fr[s];
        }

        fr[big] += static_cast<std::uint32_t>(kM - sum);
        std::uint32_t acc = 0;

        for (std::uint32_t s = 0; s < k; ++s) {
            st[s] = acc;
            acc += fr[s];
        }
    }

    void add(std::uint32_t c, std::uint32_t s) {
        counts[static_cast<std::size_t>(c) * k + s] += kInc;
        touched.push_back(c);
    }

    /** @brief After a plane: halve every touched context while its total is above kLimit */
    void settle() {
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());

        for (std::size_t q = 0; q < touched.size(); ++q) {
            std::uint64_t* row = &counts[static_cast<std::size_t>(touched[q]) * k];

            while (true) {
                std::uint64_t tot = 0;

                for (std::uint32_t s = 0; s < k; ++s) {
                    tot += row[s];
                }

                if (tot <= kLimit) {
                    break;
                }

                for (std::uint32_t s = 0; s < k; ++s) {
                    row[s] = (row[s] + 1) >> 1;
                }
            }
        }

        touched.clear();
    }
};

std::uint64_t value_at(const std::uint8_t* p, std::size_t es) {
    std::uint64_t v = 0;
    std::memcpy(&v, p, es);                 // little-endian hosts
    return v;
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
    const Geometry g(nx, ny, count);
    Model m(K);
    std::vector<std::uint32_t> fq(count), st(count), ctx(count);

    for (std::size_t t = 0; t + 1 < g.plane.size(); ++t) {
        for (std::uint64_t j = g.plane[t]; j < g.plane[t + 1]; ++j) {
            const std::uint64_t i = g.order[static_cast<std::size_t>(j)];
            std::uint32_t l, u, f;
            g.context(sym, i, l, u, f);
            const std::uint32_t c = m.context(l, u, f);
            m.table(c, t);
            const std::uint32_t s = sym[static_cast<std::size_t>(i)];
            fq[static_cast<std::size_t>(j)] = m.freq[static_cast<std::size_t>(c) * K + s];
            st[static_cast<std::size_t>(j)] = m.start[static_cast<std::size_t>(c) * K + s];
            ctx[static_cast<std::size_t>(j)] = c;
        }

        for (std::uint64_t j = g.plane[t]; j < g.plane[t + 1]; ++j) {
            m.add(ctx[static_cast<std::size_t>(j)], sym[static_cast<std::size_t>(g.order[static_cast<std::size_t>(j)])]);
        }

        m.settle();
    }

    // interleaved rANS, from the last position to the first
    const std::size_t N = std::max<std::size_t>(1, std::min<std::size_t>(kLanes, count >> 13));
    std::vector<std::uint64_t> state(N, kLow);
    std::vector<std::uint16_t> words;
    words.reserve(count / 8);

    for (std::size_t j = count; j-- > 0;) {
        std::uint64_t& x = state[j % N];
        const std::uint64_t f = fq[j];

        if (x >= (f << 16)) {
            words.push_back(static_cast<std::uint16_t>(x & 0xFFFF));
            x >>= 16;
        }

        x = (x / f) * kM + x % f + st[j];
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

    std::vector<std::uint32_t> sym(static_cast<std::size_t>(count), 0);

    if (K > 1) {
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

        const Geometry g(nx, ny, count);
        Model m(static_cast<std::uint32_t>(K));
        std::vector<std::uint32_t> ctx;

        for (std::size_t t = 0; t + 1 < g.plane.size(); ++t) {
            ctx.clear();

            for (std::uint64_t j = g.plane[t]; j < g.plane[t + 1]; ++j) {
                const std::uint64_t i = g.order[static_cast<std::size_t>(j)];
                std::uint32_t l, u, f;
                g.context(sym, i, l, u, f);
                const std::uint32_t c = m.context(l, u, f);
                m.table(c, t);
                const std::uint32_t* fr = &m.freq[static_cast<std::size_t>(c) * K];
                const std::uint32_t* sr = &m.start[static_cast<std::size_t>(c) * K];
                std::uint64_t& x = state[static_cast<std::size_t>(j % N)];
                const std::uint32_t slot = static_cast<std::uint32_t>(x & 0xFFFF);
                std::uint32_t s = 0;

                while (s + 1 < K && sr[s + 1] <= slot) {
                    ++s;
                }

                x = fr[s] * (x >> 16) + slot - sr[s];

                if (x < kLow) {
                    if (at + 2 > n) {
                        throw BadData("labelac: the data ends early");
                    }

                    x = (x << 16) | p[at] | (static_cast<std::uint64_t>(p[at + 1]) << 8);
                    at += 2;
                }

                sym[static_cast<std::size_t>(i)] = s;
                ctx.push_back(c);
            }

            for (std::uint64_t j = g.plane[t]; j < g.plane[t + 1]; ++j) {
                m.add(ctx[static_cast<std::size_t>(j - g.plane[t])], sym[static_cast<std::size_t>(g.order[static_cast<std::size_t>(j)])]);
            }

            m.settle();
        }
    }

    for (std::size_t i = 0; i < sym.size(); ++i) {
        const std::uint64_t v = values[sym[i]];

        for (std::size_t b = 0; b < es; ++b) {
            out[i * es + b] = static_cast<std::uint8_t>(v >> (8 * b));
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
