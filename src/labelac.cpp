// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    labelac.cpp
 * @brief   labelac and slabelac (experimental): lossless codecs for label arrays (segmentations,
 *          parcellations, masks): 3-D neighbour contexts, adaptive counts and interleaved rANS coding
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
 * the plane touched is halved, c = (c + 1) / 2 for all its counts, while its total is above kLimit
 * (and until every count is 1: with K = 65536 symbols the total never gets below the limit).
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
 *
 * slabelac, the stream's version 2: labelac for sparse labels, where most of an array is regions of
 * one label. Its 4 x 4 x 4 blocks of one label are coded first, as a coarse label array; then only
 * the elements of the other blocks, in version 1's order. Several times fewer elements to decode,
 * about the same size, and like version 1 a plane at a time (vectorized readers). The stream:
 *   2                       version
 *   es, nx, ny, count, K, value[0..K-1]     as in version 1
 *   (when K > 1 and count > 0)
 *   b                       the blocks' edge is 2^b (b = 2: 4 x 4 x 4; at most 6)
 *   N, state[0..N-1], word[...]             one rANS stream, as in version 1, of the positions of
 *                           the two passes below in turn (position j in lane j % N throughout);
 *                           jdai's encoder takes a lane per 2048 positions (version 1: 8192), at
 *                           most 256: readers that decode a plane at a time go as many lanes at once
 * The block pass. The blocks tile the array from element 0, nbx = ceil(nx / 2^b) by nby =
 * ceil(ny / 2^b) by nbz = ceil(nz / 2^b), those at the far edges cut short. A block's symbol is its
 * elements' one symbol, or K (mixed) when they differ; the nbx x nby x nbz array of block symbols
 * is coded exactly as version 1 codes an array, with K + 1 symbols (so K is at most 65535: 65537
 * symbols do not fit the 16-bit tables). Then every element of a single-label block is its block's
 * symbol.
 * The element pass. The elements of the mixed blocks, coded exactly as version 1 codes an array
 * (planes x + y + z = t, increasing index in each; contexts (L, U, F) from the array, whether in a
 * single-label block or a mixed one; a model of K symbols, the counts updated after each plane)
 * but with the elements of the single-label blocks left out: they are neither coded nor counted.
 */

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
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
/// slabelac's block pass codes K + 1 symbols (the labels and "mixed"), each with a frequency of at
/// least 1 out of kM: K = 65536 does not fit (kM - k wraps), and its stream decodes to zeros. So
/// slabelac takes at most 65535 labels; labelac takes 65536.
const std::size_t kSparseMaxSymbols = kMaxSymbols - 1;
const std::size_t kLanes = 256;              ///< the encoder's most lanes (at least 1)
const unsigned kLaneBits = 13;               ///< labelac's encoder: a lane per 2^13 positions
const unsigned kSparseLaneBits = 11;         ///< slabelac's: a lane per 2^11 (more lanes: vectorized readers go faster)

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

#if defined(_MSC_VER)
    #define JDAI_LAC_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    #define JDAI_LAC_NOINLINE __attribute__((noinline))
#else
    #define JDAI_LAC_NOINLINE
#endif

const std::uint32_t kDenseSymbols = 256;     ///< larger alphabets keep a context's counts sparse

/**
 * @brief A context's counts for a large alphabet, and its quantized table. A count of 1 stays 1
 *        when halved, and many distinct labels make about as many contexts, each meeting only a
 *        few symbols: so only the counts other than 1 are kept (k per context would grow as the
 *        square of the labels). Its table holds those symbols (and the one given the rounding
 *        rest), with their frequencies and their starts' excess over d per symbol before them;
 *        every other symbol has frequency d. The same numbers as a full table, by the same
 *        integer arithmetic.
 */
struct Row {
    std::vector<std::uint32_t> sym;          ///< the symbols counted, ascending
    std::vector<std::uint64_t> cnt;          ///< their counts
    std::vector<std::uint32_t> tsym, tfr;    ///< the table's symbols and frequencies
    std::vector<std::uint64_t> texc;         ///< their starts minus d per symbol before them
    std::uint32_t d = 1;                     ///< every other symbol's frequency

    /** @brief Symbol s's count, 1 when not counted yet, raised by inc */
    void add(std::uint32_t s, std::uint64_t inc) {
        const std::vector<std::uint32_t>::iterator it = std::lower_bound(sym.begin(), sym.end(), s);
        const std::size_t i = static_cast<std::size_t>(it - sym.begin());

        if (it != sym.end() && *it == s) {
            cnt[i] += inc;
            return;
        }

        sym.insert(it, s);
        cnt.insert(cnt.begin() + static_cast<std::ptrdiff_t>(i), 1 + inc);
    }

    /** @brief The table of k symbols for total tot; the symbol given the rounding rest */
    std::uint32_t table(std::uint32_t k, std::uint64_t tot) {
        std::uint64_t mx = 1;
        std::uint32_t b = 0;

        for (std::size_t i = 0; i < sym.size(); ++i) {   // the first of the largest counts (0 when all are 1)
            if (cnt[i] > mx) {
                mx = cnt[i];
                b = sym[i];
            }
        }

        const std::uint64_t dd = 1 + (kM - k) / tot;
        std::uint64_t sum = static_cast<std::uint64_t>(k - sym.size()) * dd;
        d = static_cast<std::uint32_t>(dd);
        tsym.clear();
        tfr.clear();

        if (mx == 1 && (sym.empty() || sym[0] != 0)) {
            tsym.push_back(0);              // symbol 0, uncounted, takes the rest: an entry of its own
            tfr.push_back(d);
        }

        for (std::size_t i = 0; i < sym.size(); ++i) {
            tsym.push_back(sym[i]);
            tfr.push_back(static_cast<std::uint32_t>(1 + cnt[i] * (kM - k) / tot));
            sum += tfr.back();
        }

        texc.resize(tsym.size());
        std::uint64_t exc = 0;

        for (std::size_t i = 0; i < tsym.size(); ++i) {
            if (tsym[i] == b) {
                tfr[i] += static_cast<std::uint32_t>(kM - sum);
            }

            texc[i] = exc;
            exc += tfr[i] - d;
        }

        return b;
    }

    /** @brief Symbol s's frequency and start */
    void fs(std::uint32_t s, std::uint32_t& f, std::uint32_t& st) const {
        const std::size_t i = static_cast<std::size_t>(std::lower_bound(tsym.begin(), tsym.end(), s) - tsym.begin());
        const std::uint64_t exc = i < tsym.size() ? texc[i] : (tsym.empty() ? 0 : texc.back() + tfr.back() - d);
        st = static_cast<std::uint32_t>(static_cast<std::uint64_t>(s) * d + exc);
        f = i < tsym.size() && tsym[i] == s ? tfr[i] : d;
    }

    /** @brief The symbol whose [start, start + f) holds slot (of k symbols) */
    std::uint32_t find(std::uint32_t k, std::uint32_t slot) const {
        std::size_t lo = 0, hi = tsym.size();

        while (lo < hi) {                   // the table entries starting at or before slot
            const std::size_t mid = (lo + hi) / 2;

            if (static_cast<std::uint64_t>(tsym[mid]) * d + texc[mid] <= slot) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        std::uint32_t b = 0;
        std::uint64_t base = 0;

        if (lo) {
            const std::uint64_t s0 = static_cast<std::uint64_t>(tsym[lo - 1]) * d + texc[lo - 1];

            if (slot < s0 + tfr[lo - 1]) {
                return tsym[lo - 1];
            }

            b = tsym[lo - 1] + 1;
            base = s0 + tfr[lo - 1];
        }

        b += static_cast<std::uint32_t>((slot - base) / d);
        return b < k ? b : k - 1;
    }
};

/** @brief The adaptive counts of the contexts met so far, and their quantized tables */
struct Model {
    std::uint32_t k;
    bool large;                              ///< k > kDenseSymbols: sparse counts
    std::vector<Row> rows;                   ///< (large) each context's sparse counts, else:
    std::vector<std::uint64_t> counts;       ///< k counts per context, in order of first use
    std::vector<std::uint64_t> total;        ///< each context's total count
    std::vector<std::uint32_t> freq, start;  ///< k quantized frequencies and starts per context
    std::vector<std::uint32_t> big;          ///< each context's most frequent symbol (in its table)
    std::vector<std::uint8_t> dirty;         ///< whether a context's counts changed since its table was made
    std::vector<std::uint64_t> mark;         ///< the plane (+1) that last touched each context
    /// context id -> its index + 1, 0 when not met yet (small alphabets); calloc'ed: a large
    /// table's pages come zeroed from the system as they are touched, not cleared up front
    std::unique_ptr<std::uint32_t, void (*)(void*)> dense;
    std::unordered_map<std::uint64_t, std::uint32_t> sparse;   ///< (large alphabets)
    std::vector<std::uint32_t> touched;      ///< the contexts the current plane touched, once each

    explicit Model(std::uint32_t symbols) : k(symbols), large(symbols > kDenseSymbols), dense(nullptr, std::free) {
        const std::uint64_t ids = static_cast<std::uint64_t>(k) * k * k;

        if (ids <= (1u << 22)) {
            dense.reset(static_cast<std::uint32_t*>(std::calloc(static_cast<std::size_t>(ids), sizeof(std::uint32_t))));

            if (!dense) {
                throw std::bad_alloc();
            }
        }
    }

    std::uint32_t context(std::uint32_t l, std::uint32_t u, std::uint32_t f) {
        const std::uint64_t id = (static_cast<std::uint64_t>(l) * k + u) * k + f;
        std::uint32_t* slot = nullptr;

        if (dense) {
            slot = dense.get() + id;

            if (*slot) {
                return *slot - 1;
            }
        } else {
            const std::unordered_map<std::uint64_t, std::uint32_t>::const_iterator it = sparse.find(id);

            if (it != sparse.end()) {
                return it->second;
            }
        }

        const std::uint32_t c = static_cast<std::uint32_t>(total.size());

        if (large) {
            rows.emplace_back();
            rows.back().add(l, kVote);
            rows.back().add(u, kVote);
            rows.back().add(f, kVote);
        } else {
            counts.resize(counts.size() + k, 1);
            std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];
            row[l] += kVote;
            row[u] += kVote;
            row[f] += kVote;
            freq.resize(freq.size() + k);
            start.resize(start.size() + k);
        }

        total.push_back(k + 3 * kVote);
        big.push_back(0);
        dirty.push_back(1);
        mark.push_back(0);

        if (slot) {
            *slot = c + 1;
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

        if (large) {
            big[c] = table_large(c);
            return;
        }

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

    /** @brief table() and add() of a large alphabet: out of line, so that the dense ones, run for
     *         almost every array, stay small enough to be inlined into the coding loops (with
     *         them inline, Emscripten stopped inlining table() and add(): labelac decoding was 32%
     *         slower in WebAssembly) */
    JDAI_LAC_NOINLINE std::uint32_t table_large(std::uint32_t c) {
        return rows[c].table(k, total[c]);
    }

    JDAI_LAC_NOINLINE void add_large(std::uint32_t c, std::uint32_t s) {
        rows[c].add(s, kInc);
    }

    JDAI_LAC_NOINLINE void settle_large(std::uint32_t c) {
        Row& r = rows[c];

        while (total[c] > kLimit && total[c] != k) {   // (k = 65536: until every count is 1)
            std::uint64_t tot = k - r.sym.size();

            for (std::size_t i = 0; i < r.cnt.size(); ++i) {
                r.cnt[i] = (r.cnt[i] + 1) >> 1;
                tot += r.cnt[i];
            }

            total[c] = tot;
        }
    }

    /** @brief Symbol s's frequency and start in context c's table */
    void fs(std::uint32_t c, std::uint32_t s, std::uint32_t& f, std::uint32_t& st) const {
        if (large) {
            rows[c].fs(s, f, st);
        } else {
            f = freq[static_cast<std::size_t>(c) * k + s];
            st = start[static_cast<std::size_t>(c) * k + s];
        }
    }

    void add(std::uint32_t c, std::uint32_t s, std::uint64_t plane) {
        if (large) {
            add_large(c, s);
        } else {
            counts[static_cast<std::size_t>(c) * k + s] += kInc;
        }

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
            dirty[c] = 1;

            if (large) {
                settle_large(c);
                continue;
            }

            std::uint64_t* row = &counts[static_cast<std::size_t>(c) * k];

            while (total[c] > kLimit && total[c] != k) {       // (k = 65536: until every count is 1)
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

namespace {

/** @brief The header both versions share: version, es, nx, ny, count, K and the values; the
 *  symbols of the n bytes p (the values' indices); nx, ny fixed up as the stream records them */
Bytes symbols(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t& nx, std::uint64_t& ny, std::uint8_t version,
              std::vector<std::uint32_t>& sym, std::uint32_t& K) {
    const char* name = version == 1 ? "labelac" : "slabelac";

    if (es != 1 && es != 2 && es != 4 && es != 8) {
        throw std::invalid_argument(std::string(name) + ": elements must be 1, 2, 4 or 8 bytes");
    }

    if (n % es != 0) {
        throw std::invalid_argument(std::string(name) + ": the data is not a whole number of elements");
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
    sym.assign(count, 0);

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
            throw std::invalid_argument(std::string(name) + ": more than 65536 distinct values (not a label array)");
        }

        for (std::size_t k = 0; k < count; ++k) {
            sym[k] = static_cast<std::uint32_t>(std::lower_bound(values.begin(), values.end(), value_at(p + k * es, es)) - values.begin());
        }
    }

    Bytes out;
    out.push_back(version);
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

    K = static_cast<std::uint32_t>(values.size());
    return out;
}

/**
 * @brief The model's pass over an nx x ny x nz array of K symbols: the frequency and start of every
 *        element that skip(i, x, y, z) keeps, plane by plane, appended to fq and st
 */
template <typename Skip>
void model_pass(const std::vector<std::uint32_t>& sym, const Shape& g, std::uint32_t K, Skip skip, std::vector<std::uint32_t>& fq,
                std::vector<std::uint32_t>& st) {
    Model m(K);
    std::vector<std::uint32_t> ctx;          // the plane's contexts and symbols, in coding order
    std::vector<std::uint32_t> syms;
    const std::size_t nx = static_cast<std::size_t>(g.nx), layer = static_cast<std::size_t>(g.layer);
    const std::uint32_t* const sy = sym.data();

    for (std::int64_t t = 0; t < g.planes; ++t) {
        ctx.clear();
        syms.clear();
        each_in_plane(t, g.nx, g.ny, g.nz, [&](std::uint64_t i, std::int64_t x, std::int64_t y, std::int64_t z) {
            if (skip(i, x, y, z)) {
                return;
            }

            const std::size_t e = static_cast<std::size_t>(i);
            const std::uint32_t c = m.context(x ? sy[e - 1] : 0, y ? sy[e - nx] : 0, z ? sy[e - layer] : 0);
            m.table(c);
            const std::uint32_t s = sy[e];
            std::uint32_t f, b;
            m.fs(c, s, f, b);
            fq.push_back(f);
            st.push_back(b);
            ctx.push_back(c);
            syms.push_back(s);
        });

        for (std::size_t q = 0; q < ctx.size(); ++q) {
            m.add(ctx[q], syms[q], static_cast<std::uint64_t>(t) + 1);
        }

        m.settle();
    }
}

/** @brief Interleaved rANS of the positions' frequencies and starts, appended to out: N, the
 *  lanes' states, the words */
void rans_write(const std::vector<std::uint32_t>& fq, const std::vector<std::uint32_t>& st, Bytes& out, unsigned lanebits) {
    const std::size_t count = fq.size();
    const std::size_t N = std::max<std::size_t>(1, std::min<std::size_t>(kLanes, count >> lanebits));
    std::vector<std::uint64_t> state(N, kLow);
    std::vector<std::uint16_t> words;
    words.reserve(count / 8);
    std::size_t lane = count ? (count - 1) % N : 0;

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
}

/** @brief A parsed header: the shape, the values, and where the coded part starts */
struct Header {
    std::uint64_t es, nx, ny, count, K;
    std::vector<std::uint64_t> values;
    std::size_t at;
};

Header read_header(const std::uint8_t* p, std::size_t n, std::size_t limit, std::uint8_t version) {
    const std::string name = version == 1 ? "labelac" : "slabelac";

    if (n < 1 || p[0] != version) {
        throw BadData(name + (version == 1 ? ": not a version-1 stream" : ": not a version-2 stream"));
    }

    Header h;
    h.at = 1;
    h.es = get_varint(p, n, h.at);
    h.nx = get_varint(p, n, h.at);
    h.ny = get_varint(p, n, h.at);
    h.count = get_varint(p, n, h.at);
    h.K = get_varint(p, n, h.at);

    if ((h.es != 1 && h.es != 2 && h.es != 4 && h.es != 8) || h.nx == 0 || h.ny == 0 || h.nx > (std::uint64_t(1) << 40) ||
            h.ny > (std::uint64_t(1) << 40) || (h.count && h.count % (h.nx * h.ny) != 0) || h.K > kMaxSymbols || (h.count && h.K == 0) ||
            h.count > (std::uint64_t(1) << 56) / h.es || (limit && h.count * h.es > limit)) {
        throw BadData(name + ": a malformed header");
    }

    if (n - h.at < h.K * h.es) {
        throw BadData(name + ": the value table ends early");
    }

    h.values.resize(static_cast<std::size_t>(h.K));

    for (std::size_t k = 0; k < h.values.size(); ++k) {
        std::uint64_t v = 0;

        for (std::size_t b = 0; b < h.es; ++b) {
            v |= static_cast<std::uint64_t>(p[h.at++]) << (8 * b);
        }

        h.values[k] = v;
    }

    return h;
}

/** @brief The rANS lanes being read: N states and the position in the words */
struct Reader {
    const std::uint8_t* p;
    std::size_t n, at;
    std::vector<std::uint64_t> state;
    std::size_t lane;
    const char* name;

    Reader(const std::uint8_t* data, std::size_t size, std::size_t from, std::uint64_t most, const char* codec)
        : p(data), n(size), at(from), lane(0), name(codec) {
        const std::uint64_t N = get_varint(p, n, at);

        if (N == 0 || N > most || (n - at) / 4 < N) {
            throw BadData(std::string(name) + ": a malformed lane count");
        }

        state.resize(static_cast<std::size_t>(N));

        for (std::size_t k = 0; k < state.size(); ++k) {
            std::uint64_t v = 0;

            for (int b = 0; b < 4; ++b) {
                v |= static_cast<std::uint64_t>(p[at++]) << (8 * b);
            }

            state[k] = v;
        }
    }

};

/** @brief The decoder's pass: the symbols of the elements that skip(i, x, y, z) keeps, into sym.
 *         Large: K > kDenseSymbols (Model::large), a template argument so that the dense loop
 *         carries no test of it per element */
template <bool Large, typename Skip>
void decode_pass_k(std::vector<std::uint32_t>& sym, const Shape& g, std::uint32_t K, Skip skip, Reader& r) {
    Model m(K);
    std::vector<std::uint32_t> ctx;          // the plane's contexts and elements, in coding order
    std::vector<std::size_t> where;
    const std::size_t nx = static_cast<std::size_t>(g.nx), layer = static_cast<std::size_t>(g.layer);
    // (the reader's state in locals: stores to the vectors above could alias its members)
    const std::uint8_t* const p = r.p;
    const std::size_t n = r.n, N = r.state.size();
    std::uint64_t* const state = r.state.data();
    std::size_t at = r.at, lane = r.lane;
    std::uint32_t* const sy = sym.data();

    for (std::int64_t t = 0; t < g.planes; ++t) {
        ctx.clear();
        where.clear();
        each_in_plane(t, g.nx, g.ny, g.nz, [&](std::uint64_t i, std::int64_t x, std::int64_t y, std::int64_t z) {
            if (skip(i, x, y, z)) {
                return;
            }

            const std::size_t e = static_cast<std::size_t>(i);
            const std::uint32_t c = m.context(x ? sy[e - 1] : 0, y ? sy[e - nx] : 0, z ? sy[e - layer] : 0);
            m.table(c);
            std::uint64_t& xs = state[lane];
            lane = lane + 1 == N ? 0 : lane + 1;
            const std::uint32_t slot = static_cast<std::uint32_t>(xs & 0xFFFF);
            std::uint32_t s = m.big[c];     // nearly always the one inside a region
            std::uint32_t fs, ss;

            if (Large) {
                const Row& row = m.rows[c];
                row.fs(s, fs, ss);

                if (slot < ss || slot - ss >= fs) {
                    s = row.find(K, slot);
                    row.fs(s, fs, ss);
                }
            } else {
                const std::uint32_t* fr = &m.freq[static_cast<std::size_t>(c) * K];
                const std::uint32_t* sr = &m.start[static_cast<std::size_t>(c) * K];

                if (slot < sr[s] || slot - sr[s] >= fr[s]) {
                    s = 0;

                    while (s + 1 < K && sr[s + 1] <= slot) {
                        ++s;
                    }
                }

                fs = fr[s];
                ss = sr[s];
            }

            xs = fs * (xs >> 16) + slot - ss;

            if (xs < kLow) {
                if (at + 2 > n) {
                    throw BadData(std::string(r.name) + ": the data ends early");
                }

                xs = (xs << 16) | p[at] | (static_cast<std::uint64_t>(p[at + 1]) << 8);
                at += 2;
            }

            sy[e] = s;
            ctx.push_back(c);
            where.push_back(e);
        });

        for (std::size_t q = 0; q < ctx.size(); ++q) {
            m.add(ctx[q], sy[where[q]], static_cast<std::uint64_t>(t) + 1);
        }

        m.settle();
    }

    r.at = at;
    r.lane = lane;
}

template <typename Skip>
void decode_pass(std::vector<std::uint32_t>& sym, const Shape& g, std::uint32_t K, Skip skip, Reader& r) {
    if (K > kDenseSymbols) {
        decode_pass_k<true>(sym, g, K, skip, r);
    } else {
        decode_pass_k<false>(sym, g, K, skip, r);
    }
}

/** @brief Each symbol's value, as T (es bytes; little-endian hosts) */
template <typename T>
void write_values(const std::uint32_t* sym, std::size_t count, const std::vector<std::uint64_t>& values, std::uint8_t* out) {
    std::vector<T> v(values.begin(), values.end());
    T* o = reinterpret_cast<T*>(out);

    for (std::size_t i = 0; i < count; ++i) {
        o[i] = v[sym[i]];
    }
}

/** @brief The output bytes: each symbol's value (all of them values[0] when sym is null) */
Bytes values_of(const std::uint32_t* sym, const Header& h) {
    const std::size_t es = static_cast<std::size_t>(h.es), count = static_cast<std::size_t>(h.count);
    Bytes out(count * es);

    if (!sym) {
        put_value(out.data(), h.values[0], es);

        for (std::size_t w = es; w < out.size(); w *= 2) {   // (doubling copies)
            std::memcpy(&out[w], out.data(), std::min(w, out.size() - w));
        }

        return out;
    }

    switch (es) {
        case 1:
            write_values<std::uint8_t>(sym, count, h.values, out.data());
            break;

        case 2:
            write_values<std::uint16_t>(sym, count, h.values, out.data());
            break;

        case 4:
            write_values<std::uint32_t>(sym, count, h.values, out.data());
            break;

        default:
            write_values<std::uint64_t>(sym, count, h.values, out.data());
            break;
    }

    return out;
}

struct Never {
    bool operator()(std::uint64_t, std::int64_t, std::int64_t, std::int64_t) const {
        return false;
    }
};

/** @brief slabelac's blocks: edge 2^b, and the grid of blocks over the array */
struct Blocks {
    unsigned b;
    Shape grid;

    Blocks(unsigned bits, const Shape& g)
        : b(bits), grid(static_cast<std::uint64_t>(((g.nx - 1) >> bits) + 1), static_cast<std::uint64_t>(((g.ny - 1) >> bits) + 1),
                        static_cast<std::uint64_t>(((g.nx - 1) >> bits) + 1) * static_cast<std::uint64_t>(((g.ny - 1) >> bits) + 1) *
                        static_cast<std::uint64_t>(((g.nz - 1) >> bits) + 1)) {}
};

/** @brief Calls fn(i) for every element of block (bx, by, bz) */
template <typename Fn>
void each_in_block(const Shape& g, unsigned b, std::int64_t bx, std::int64_t by, std::int64_t bz, Fn fn) {
    const std::int64_t x1 = std::min(g.nx, (bx + 1) << b), y1 = std::min(g.ny, (by + 1) << b), z1 = std::min(g.nz, (bz + 1) << b);

    for (std::int64_t z = bz << b; z < z1; ++z) {
        for (std::int64_t y = by << b; y < y1; ++y) {
            const std::uint64_t row = static_cast<std::uint64_t>((z * g.ny + y) * g.nx);

            for (std::int64_t x = bx << b; x < x1; ++x) {
                fn(row + static_cast<std::uint64_t>(x));
            }
        }
    }
}

/** @brief slabelac's element pass skips the elements of single-label blocks (symbol below K) */
struct Uniform {
    const Blocks& bl;
    const std::uint32_t* block;
    std::uint32_t K;

    Uniform(const Blocks& blocks, const std::vector<std::uint32_t>& b, std::uint32_t k) : bl(blocks), block(b.data()), K(k) {}

    bool operator()(std::uint64_t, std::int64_t x, std::int64_t y, std::int64_t z) const {
        const unsigned b = bl.b;
        return block[static_cast<std::size_t>((((z >> b) * bl.grid.ny) + (y >> b)) * bl.grid.nx + (x >> b))] != K;
    }
};

const unsigned kBlockBits = 2;               ///< slabelac's blocks: 4 x 4 x 4

} // namespace

Bytes labelac_compress(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t nx, std::uint64_t ny) {
    std::vector<std::uint32_t> sym;
    std::uint32_t K = 0;
    Bytes out = symbols(p, n, es, nx, ny, 1, sym, K);

    if (K <= 1 || sym.empty()) {
        return out;
    }

    std::vector<std::uint32_t> fq, st;
    fq.reserve(sym.size());
    st.reserve(sym.size());
    model_pass(sym, Shape(nx, ny, sym.size()), K, Never(), fq, st);
    rans_write(fq, st, out, kLaneBits);
    return out;
}

Bytes labelac_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    if (n >= 1 && p[0] == 2) {
        return slabelac_decompress(p, n, limit);
    }

    const Header h = read_header(p, n, limit, 1);

    if (h.count == 0) {
        return Bytes();
    }

    if (h.K == 1) {
        return values_of(nullptr, h);
    }

    Reader r(p, n, h.at, h.count, "labelac");
    std::vector<std::uint32_t> sym(static_cast<std::size_t>(h.count), 0);
    decode_pass(sym, Shape(h.nx, h.ny, h.count), static_cast<std::uint32_t>(h.K), Never(), r);
    return values_of(sym.data(), h);
}

Bytes slabelac_compress(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t nx, std::uint64_t ny) {
    std::vector<std::uint32_t> sym;
    std::uint32_t K = 0;
    Bytes out = symbols(p, n, es, nx, ny, 2, sym, K);

    if (K <= 1 || sym.empty()) {
        return out;
    }

    if (K > kSparseMaxSymbols) {
        throw std::invalid_argument("slabelac: 65536 distinct values do not fit its block pass (at most 65535; labelac takes 65536)");
    }

    const Shape g(nx, ny, sym.size());
    const unsigned b = kBlockBits;
    const Blocks bl(b, g);
    // every block's symbol: its elements' one symbol, or K when they differ
    std::vector<std::uint32_t> block(static_cast<std::size_t>(bl.grid.nx * bl.grid.ny * bl.grid.nz));

    for (std::int64_t bz = 0; bz < bl.grid.nz; ++bz) {
        for (std::int64_t by = 0; by < bl.grid.ny; ++by) {
            for (std::int64_t bx = 0; bx < bl.grid.nx; ++bx) {
                const std::size_t q = static_cast<std::size_t>((bz * bl.grid.ny + by) * bl.grid.nx + bx);
                std::uint32_t s = 0xFFFFFFFFu;
                each_in_block(g, b, bx, by, bz, [&](std::uint64_t i) {
                    s = s == 0xFFFFFFFFu ? sym[i] : s == sym[i] ? s : K;
                });
                block[q] = s;
            }
        }
    }

    std::vector<std::uint32_t> fq, st;
    model_pass(block, bl.grid, K + 1, Never(), fq, st);
    model_pass(sym, g, K, Uniform(bl, block, K), fq, st);
    put_varint(out, b);
    rans_write(fq, st, out, kSparseLaneBits);
    return out;
}

Bytes slabelac_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    const Header h = read_header(p, n, limit, 2);

    if (h.count == 0) {
        return Bytes();
    }

    if (h.K == 1) {
        return values_of(nullptr, h);
    }

    if (h.K > kSparseMaxSymbols) {
        // what jdai 0.2.1 wrote for 65536 labels cannot be decoded: an error, not an array of zeros
        throw BadData("slabelac: a stream of 65536 distinct values (its block pass cannot be decoded)");
    }

    std::size_t at = h.at;
    const std::uint64_t b = get_varint(p, n, at);

    if (b > 6) {
        throw BadData("slabelac: a malformed block size");
    }

    const std::uint32_t K = static_cast<std::uint32_t>(h.K);
    const Shape g(h.nx, h.ny, h.count);
    const Blocks bl(static_cast<unsigned>(b), g);
    const std::uint64_t blocks = static_cast<std::uint64_t>(bl.grid.nx * bl.grid.ny * bl.grid.nz);
    Reader r(p, n, at, h.count + blocks, "slabelac");
    std::vector<std::uint32_t> block(static_cast<std::size_t>(blocks), 0);
    decode_pass(block, bl.grid, K + 1, Never(), r);
    std::vector<std::uint32_t> sym(static_cast<std::size_t>(h.count), 0);

    for (std::int64_t bz = 0; bz < bl.grid.nz; ++bz) {
        for (std::int64_t by = 0; by < bl.grid.ny; ++by) {
            for (std::int64_t bx = 0; bx < bl.grid.nx; ++bx) {
                const std::uint32_t s = block[static_cast<std::size_t>((bz * bl.grid.ny + by) * bl.grid.nx + bx)];

                if (s != K) {
                    each_in_block(g, bl.b, bx, by, bz, [&](std::uint64_t i) {
                        sym[static_cast<std::size_t>(i)] = s;
                    });
                }
            }
        }
    }

    decode_pass(sym, g, K, Uniform(bl, block, K), r);
    return values_of(sym.data(), h);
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

Bytes slabelac_compress(const std::uint8_t*, std::size_t, std::size_t, std::uint64_t, std::uint64_t) {
    throw Error("slabelac is not in this build of jdai");
}

Bytes slabelac_decompress(const std::uint8_t*, std::size_t, std::size_t) {
    throw Error("slabelac is not in this build of jdai");
}

} // namespace codec
} // namespace jdai

#endif // JDAI_NO_LABELAC
