// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    zstd.cpp
 * @brief   Zstandard frames (RFC 8878), written for jdai
 *
 * Decoder: frames and skippable frames, raw/RLE/compressed blocks, literals
 * (raw, RLE, Huffman with one or four streams, tree reuse), sequences with
 * predefined, RLE, FSE-described and repeated tables, the repeat-offset
 * history, and the XXH64 content checksum. Dictionaries are not supported.
 *
 * Encoder: per 128 KiB block, LZ77 with a hash chain over a window of up to
 * 8 MiB, Huffman-coded literals (one or four streams) when they pay, and
 * sequences coded with FSE tables fitted to the block (predefined tables
 * when cheaper); a block falls back to raw when compression does not help.
 * FSE (tANS) follows the decoding rules of RFC 8878 section 4.1; the
 * encoder inverts the decoding table: for each symbol, every state of the
 * table falls in the range of exactly one of the symbol's states.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <exception>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "jdai/codec.hpp"
#include "bits.hpp"
#include "threads.hpp"

#ifndef JDAI_NO_ZSTD
namespace jdai {
namespace codec {

namespace {

/** @brief An allocator whose value-construction does nothing: a vector resized with it is not
 *  zero-filled first (the decoder writes every byte it adds, so filling them is wasted work) */
template <class T>
struct NoInit : std::allocator<T> {
    template <class U>
    struct rebind {
        typedef NoInit<U> other;
    };
    NoInit() {}
    template <class U>
    NoInit(const NoInit<U>&) {}
    template <class U>
    void construct(U* p) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&& ... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
};

/** @brief A frame's output while it is decoded (no zero-fill on growth) */
typedef std::vector<std::uint8_t, NoInit<std::uint8_t>> FrameBytes;

/** @brief What decode_frame may use beyond a frame's size: with room for it, the buffer never grows */
const std::size_t kFrameSlack = (std::size_t(128) << 10) + 32;

// Frame buffers kept for reuse (at most kPoolBytes in all): a large payload is decoded frame by
// frame into buffers of a few MiB, and memory freed back to the system and allocated again must be
// faulted in again, page by page (a third of the time of a shuffled payload's decode)
const std::size_t kPoolBytes = std::size_t(128) << 20;
std::mutex g_pool_mutex;
std::vector<FrameBytes> g_pool;
std::size_t g_pool_held = 0;

/** @brief An empty frame buffer with room for at least cap bytes, from the pool when it has one */
FrameBytes take_frame(std::size_t cap) {
    FrameBytes b;
    {
        std::lock_guard<std::mutex> lock(g_pool_mutex);

        for (std::size_t i = g_pool.size(); i-- > 0;) {
            if (g_pool[i].capacity() >= cap) {
                b.swap(g_pool[i]);
                g_pool_held -= b.capacity();
                g_pool[i].swap(g_pool.back());
                g_pool.pop_back();
                break;
            }
        }
    }
    b.clear();
    b.reserve(cap);
    return b;
}

/** @brief A frame buffer back to the pool (dropped when small or when the pool is full) */
void give_frame(FrameBytes& b) {
    const std::size_t cap = b.capacity();

    if (cap >= (std::size_t(256) << 10)) {
        std::lock_guard<std::mutex> lock(g_pool_mutex);

        if (g_pool_held + cap <= kPoolBytes) {
            g_pool_held += cap;
            g_pool.push_back(FrameBytes());
            g_pool.back().swap(b);
            return;
        }
    }

    FrameBytes().swap(b);
}

} // namespace

namespace {

[[noreturn]] void corrupt(const char* what) {
    throw BadData(std::string("zstd: ") + what);
}

int highbit(std::uint32_t v) {
    return bits::highbit32(v);
}

// ----------------------------------------------------------------------
// XXH64 (the published xxHash 64-bit algorithm)
// ----------------------------------------------------------------------

constexpr std::uint64_t P1 = 11400714785074694791ULL, P2 = 14029467366897019727ULL, P3 = 1609587929392839161ULL,
                        P4 = 9650029242287828579ULL, P5 = 2870177450012600261ULL;

std::uint64_t rotl(std::uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

std::uint64_t rd64(const std::uint8_t* p) {
    std::uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

std::uint32_t rd32(const std::uint8_t* p) {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

std::uint64_t xxh_round(std::uint64_t acc, std::uint64_t in) {
    acc += in * P2;
    acc = rotl(acc, 31);
    return acc * P1;
}

std::uint64_t xxh_merge(std::uint64_t acc, std::uint64_t v) {
    acc ^= xxh_round(0, v);
    return acc * P1 + P4;
}

std::uint64_t xxh64(const std::uint8_t* p, std::size_t n, std::uint64_t seed = 0) {
    std::size_t left = n;                   // counts, not pointers: p may be null when n is 0
    std::uint64_t h;

    if (left >= 32) {
        std::uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;

        for (; left >= 32; left -= 32, p += 32) {
            v1 = xxh_round(v1, rd64(p));
            v2 = xxh_round(v2, rd64(p + 8));
            v3 = xxh_round(v3, rd64(p + 16));
            v4 = xxh_round(v4, rd64(p + 24));
        }

        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        h = xxh_merge(h, v1);
        h = xxh_merge(h, v2);
        h = xxh_merge(h, v3);
        h = xxh_merge(h, v4);
    } else {
        h = seed + P5;
    }

    h += n;

    for (; left >= 8; left -= 8, p += 8) {
        h ^= xxh_round(0, rd64(p));
        h = rotl(h, 27) * P1 + P4;
    }

    if (left >= 4) {
        h ^= static_cast<std::uint64_t>(rd32(p)) * P1;
        h = rotl(h, 23) * P2 + P3;
        p += 4;
        left -= 4;
    }

    for (; left > 0; --left, ++p) {
        h ^= (*p) * P5;
        h = rotl(h, 11) * P1;
    }

    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

// ----------------------------------------------------------------------
// Bit streams
// ----------------------------------------------------------------------

/**
 * @brief A backward bit stream: written forward, read from its last byte down
 *
 * The reader keeps the 8 bytes at ptr in a 64-bit box and counts the bits used
 * from its top. Reading past the start of the stream gives zero bits and marks
 * the stream as overrun.
 */
struct BackReader {
    const std::uint8_t* start;
    const std::uint8_t* ptr;
    std::uint64_t box = 0;
    unsigned used = 0;

    BackReader(const std::uint8_t* p, std::size_t n) : start(p), ptr(p) {
        if (n == 0 || p[n - 1] == 0) {
            corrupt("a bit stream without its end mark");
        }

        const unsigned mark = 8 - static_cast<unsigned>(highbit(p[n - 1]));   // the padding and the mark

        if (n >= 8) {
            ptr = p + n - 8;
            box = rd64(ptr);
            used = mark;
        } else {
            std::memcpy(&box, p, n);
            used = static_cast<unsigned>(8 * (8 - n)) + mark;
        }
    }

    void reload() {
        if (used >= 8 && ptr > start) {
            const std::size_t step = std::min<std::size_t>(used >> 3, static_cast<std::size_t>(ptr - start));
            ptr -= step;
            used -= static_cast<unsigned>(8 * step);
            box = rd64(ptr);
        }
    }

    /** @brief The next n bits (n <= 32) */
    std::uint64_t peek(unsigned n) {
        if (used + n > 64) {
            reload();
        }

        if (n == 0) {
            return 0;
        }

        if (used + n <= 64) {
            return (box << used) >> (64 - n);
        }

        if (used >= 64) {
            return 0;
        }

        const unsigned have = 64 - used;    // the rest of the stream; the missing low bits are zero
        return ((box << used) >> (64 - have)) << (n - have);
    }

    std::uint64_t read(unsigned n) {
        const std::uint64_t v = peek(n);
        used += n;
        return v;
    }

    bool overrun() const {
        return ptr == start && used > 64;
    }

    bool done() const {
        return ptr == start && used == 64;
    }
};

/** @brief A forward bit stream that a BackReader reads in reverse */
struct BackWriter {
    Bytes& out;
    std::uint64_t buf = 0;
    int cnt = 0;

    explicit BackWriter(Bytes& o) : out(o) {}

    void put(std::uint64_t v, int n) {
        if (n == 0) {
            return;
        }

        buf |= (v & ((1ULL << n) - 1)) << cnt;   // n <= 32 and cnt < 32: fits
        cnt += n;

        if (cnt >= 32) {
            std::uint8_t b[4];
            const std::uint32_t lo = static_cast<std::uint32_t>(buf);

            for (int k = 0; k < 4; ++k) {
                b[k] = static_cast<std::uint8_t>(lo >> (8 * k));
            }

            out.insert(out.end(), b, b + 4);
            buf >>= 32;
            cnt -= 32;
        }
    }

    void finish() {
        put(1, 1);                          // the end mark
        flush();
    }

    /** @brief Write out the bits held, padding the last byte with zeros */
    void flush() {
        for (; cnt > 0; cnt -= 8) {
            out.push_back(static_cast<std::uint8_t>(buf));
            buf >>= 8;
        }

        buf = 0;
        cnt = 0;
    }
};

/** @brief A forward little-endian bit reader (FSE table descriptions) */
struct FwdReader {
    const std::uint8_t* p;
    std::size_t n;
    std::size_t bit = 0;

    FwdReader(const std::uint8_t* b, std::size_t len) : p(b), n(len) {}

    std::uint32_t peek(int k) const {
        std::uint64_t w = 0;
        const std::size_t byte = bit >> 3;

        for (int i = 0; i < 8 && byte + i < n; ++i) {
            w |= static_cast<std::uint64_t>(p[byte + i]) << (8 * i);
        }

        return static_cast<std::uint32_t>((w >> (bit & 7)) & ((1ULL << k) - 1));
    }

    void skip(int k) {
        bit += static_cast<std::size_t>(k);

        if (bit > n * 8) {
            corrupt("a table description runs past its data");
        }
    }
};

// ----------------------------------------------------------------------
// FSE tables
// ----------------------------------------------------------------------

struct FseEntry {
    std::uint16_t symbol;
    std::uint8_t nbits;
    std::uint16_t base;
};

struct FseTable {
    int log = 0;
    std::vector<FseEntry> e;
};

/** @brief The decoding table for normalized counts (RFC 8878 4.1.1); -1 is "less than one" */
FseTable build_fse(const std::vector<int>& norm, int log) {
    const int size = 1 << log;
    FseTable t;
    t.log = log;
    t.e.assign(static_cast<std::size_t>(size), FseEntry{});
    int high = size - 1;
    std::vector<int> next(norm.size());

    for (std::size_t s = 0; s < norm.size(); ++s) {
        if (norm[s] == -1) {
            t.e[static_cast<std::size_t>(high--)].symbol = static_cast<std::uint16_t>(s);
            next[s] = 1;
        } else {
            next[s] = norm[s];
        }
    }

    const int step = (size >> 1) + (size >> 3) + 3, mask = size - 1;
    int pos = 0;

    for (std::size_t s = 0; s < norm.size(); ++s) {
        for (int k = 0; k < norm[s]; ++k) {
            t.e[static_cast<std::size_t>(pos)].symbol = static_cast<std::uint16_t>(s);

            do {
                pos = (pos + step) & mask;
            } while (pos > high);
        }
    }

    if (pos != 0) {
        corrupt("an FSE distribution that does not fill its table");
    }

    for (int st = 0; st < size; ++st) {
        FseEntry& x = t.e[static_cast<std::size_t>(st)];
        const int c = next[x.symbol]++;
        x.nbits = static_cast<std::uint8_t>(log - highbit(static_cast<std::uint32_t>(c)));
        x.base = static_cast<std::uint16_t>((c << x.nbits) - size);
    }

    return t;
}

/** @brief Read an FSE table description; returns the bytes it used */
std::size_t read_fse(const std::uint8_t* p, std::size_t n, int max_log, int max_symbol, FseTable& t) {
    FwdReader r{p, n};
    const int log = static_cast<int>(r.peek(4)) + 5;
    r.skip(4);

    if (log > max_log) {
        corrupt("an FSE accuracy above the limit");
    }

    int remaining = (1 << log) + 1, threshold = 1 << log, bits = log + 1;
    std::vector<int> norm;

    while (remaining > 1 && static_cast<int>(norm.size()) <= max_symbol) {
        const int maxv = 2 * threshold - 1 - remaining;
        int v;

        if (static_cast<int>(r.peek(bits - 1)) < maxv) {
            v = static_cast<int>(r.peek(bits - 1));
            r.skip(bits - 1);
        } else {
            v = static_cast<int>(r.peek(bits));
            r.skip(bits);

            if (v >= threshold) {
                v -= maxv;
            }
        }

        const int prob = v - 1;
        remaining -= prob < 0 ? -prob : prob;
        norm.push_back(prob);

        if (prob == 0) {
            // a run of zero-probability symbols follows in 2-bit counts
            for (;;) {
                const int rep = static_cast<int>(r.peek(2));
                r.skip(2);

                for (int k = 0; k < rep; ++k) {
                    norm.push_back(0);
                }

                if (rep != 3) {
                    break;
                }
            }
        }

        while (remaining < threshold && threshold > 1) {
            threshold >>= 1;
            --bits;
        }
    }

    if (remaining != 1 || static_cast<int>(norm.size()) > max_symbol + 1) {
        corrupt("an invalid FSE table description");
    }

    t = build_fse(norm, log);
    return (r.bit + 7) / 8;
}

// default distributions (RFC 8878 3.1.1.3.2.2)
const std::vector<int> kLLDefault = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
                                     -1, -1, -1, -1
                                    };
const std::vector<int> kMLDefault = {1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1
                                    };
const std::vector<int> kOFDefault = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};

// literal and match length codes (RFC 8878 3.1.1.3.2.1)
const std::uint32_t kLLBase[36] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 28, 32, 40, 48, 64,
                                   128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536
                                  };
const std::uint8_t kLLBits[36] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12,
                                  13, 14, 15, 16
                                 };
const std::uint32_t kMLBase[53] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28,
                                   29, 30, 31, 32, 33, 34, 35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051,
                                   4099, 8195, 16387, 32771, 65539
                                  };
const std::uint8_t kMLBits[53] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                  1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16
                                 };

const FseTable& default_table(int which) {
    static const FseTable ll = build_fse(kLLDefault, 6), ml = build_fse(kMLDefault, 6), of = build_fse(kOFDefault, 5);
    return which == 0 ? ll : which == 1 ? of : ml;
}

// ----------------------------------------------------------------------
// Huffman (literals)
// ----------------------------------------------------------------------

struct HufTable {
    int maxbits = 0;
    std::vector<std::uint16_t> entry;          // bits | symbol << 8, indexed by the next maxbits bits
};

/** @brief The decoding table from weights (the last symbol's weight is implied) */
HufTable build_huf(std::vector<int> w) {
    std::uint32_t total = 0;

    for (int x : w) {
        if (x > 11) {
            corrupt("a Huffman weight above 11");
        }

        total += x ? (1u << (x - 1)) : 0;
    }

    if (total == 0) {
        corrupt("a Huffman tree without symbols");
    }

    const int maxbits = highbit(total) + 1;
    const std::uint32_t rest = (1u << maxbits) - total;

    if (rest & (rest - 1)) {
        corrupt("Huffman weights that do not complete a tree");
    }

    w.push_back(highbit(rest) + 1);

    if (maxbits > 11) {
        corrupt("Huffman codes longer than 11 bits");
    }

    HufTable h;
    h.maxbits = maxbits;
    h.entry.assign(std::size_t(1) << maxbits, 0);
    std::uint32_t pos = 0;

    for (int weight = 1; weight <= maxbits; ++weight) {
        for (std::size_t s = 0; s < w.size(); ++s) {
            if (w[s] != weight) {
                continue;
            }

            const std::uint32_t span = 1u << (weight - 1);

            for (std::uint32_t k = 0; k < span; ++k) {
                h.entry[pos + k] = static_cast<std::uint16_t>(static_cast<unsigned>(maxbits + 1 - weight) | s << 8);
            }

            pos += span;
        }
    }

    return h;
}

/** @brief The tree description (direct or FSE-coded weights); returns the bytes it used */
std::size_t read_huf(const std::uint8_t* p, std::size_t n, HufTable& h) {
    if (n < 1) {
        corrupt("a missing Huffman tree");
    }

    const int head = p[0];
    std::vector<int> w;

    if (head >= 128) {
        const int count = head - 127;
        const std::size_t bytes = static_cast<std::size_t>((count + 1) / 2);

        if (1 + bytes > n) {
            corrupt("a truncated Huffman tree");
        }

        for (int k = 0; k < count; ++k) {
            const std::uint8_t b = p[1 + k / 2];
            w.push_back(k % 2 ? b & 15 : b >> 4);
        }

        h = build_huf(w);
        return 1 + bytes;
    }

    if (static_cast<std::size_t>(1 + head) > n || head == 0) {
        corrupt("a truncated Huffman tree");
    }

    // FSE-coded weights: one table, two interleaved states
    FseTable t;
    const std::size_t used = read_fse(p + 1, static_cast<std::size_t>(head), 6, 255, t);

    if (used >= static_cast<std::size_t>(head)) {
        corrupt("Huffman weights without data");
    }

    BackReader br(p + 1 + used, static_cast<std::size_t>(head) - used);
    int s1 = static_cast<int>(br.read(t.log)), s2 = static_cast<int>(br.read(t.log));

    for (;;) {
        const FseEntry& a = t.e[static_cast<std::size_t>(s1)];
        w.push_back(a.symbol);
        s1 = a.base + static_cast<int>(br.read(a.nbits));

        if (br.overrun()) {
            w.push_back(t.e[static_cast<std::size_t>(s2)].symbol);
            break;
        }

        const FseEntry& b = t.e[static_cast<std::size_t>(s2)];
        w.push_back(b.symbol);
        s2 = b.base + static_cast<int>(br.read(b.nbits));

        if (br.overrun()) {
            w.push_back(t.e[static_cast<std::size_t>(s1)].symbol);
            break;
        }

        if (w.size() > 255) {
            corrupt("too many Huffman weights");
        }
    }

    h = build_huf(w);
    return 1 + static_cast<std::size_t>(head);
}

/** @brief One symbol from a Huffman stream */
inline std::uint8_t huf_symbol(const HufTable& h, BackReader& br) {
    const unsigned mb = static_cast<unsigned>(h.maxbits);
    std::uint64_t v;

    if (br.used + mb <= 64) {
        v = (br.box << br.used) >> (64 - mb);
    } else {
        v = br.peek(mb);
    }

    const std::uint16_t e = h.entry[static_cast<std::size_t>(v)];
    br.used += e & 255;
    return static_cast<std::uint8_t>(e >> 8);
}

void huf_check(const BackReader& br) {
    if (!br.done()) {
        corrupt("a Huffman stream with bits left over or missing");
    }
}

void huf_stream(const HufTable& h, const std::uint8_t* p, std::size_t n, std::uint8_t* out, std::size_t count) {
    BackReader br(p, n);

    for (std::size_t k = 0; k < count; ++k) {
        if (br.used > 64 - 11) {
            br.reload();
        }

        out[k] = huf_symbol(h, br);
    }

    huf_check(br);
}

/** @brief Four streams decoded in lock step (they are independent) */
void huf_four(const HufTable& h, const std::uint8_t* const p[4], const std::size_t n[4], std::uint8_t* out, std::size_t seg,
              std::size_t total) {
    BackReader r0(p[0], n[0]), r1(p[1], n[1]), r2(p[2], n[2]), r3(p[3], n[3]);
    std::uint8_t* o0 = out, *o1 = out + seg, *o2 = out + 2 * seg, *o3 = out + 3 * seg;
    const std::size_t last = total - 3 * seg, both = std::min(seg, last);
    std::size_t k = 0;

    // Fast loop: each stream is at least 8 bytes past its start, so a reload leaves
    // fewer than 8 bits used and five symbols of at most 11 bits fit in the box.
    const unsigned mb = static_cast<unsigned>(h.maxbits), sh = 64 - mb;
    const std::uint16_t* te = h.entry.data();
    // The boxes here are shifted as their bits are used; a 1 put in the lowest bit (never one of the 62 bits
    // looked at) moves along and tells at the next reload how many were used.
    const std::uint8_t* q0 = r0.ptr, *q1 = r1.ptr, *q2 = r2.ptr, *q3 = r3.ptr;
    unsigned u0 = r0.used, u1 = r1.used, u2 = r2.used, u3 = r3.used;

#define JDAI_HUF_OPEN(b, q, u)                         \
    q -= u >> 3;                                       \
    std::uint64_t b = (rd64(q) | 1) << (u & 7)
#define JDAI_HUF_SYMBOL(b, o)                          \
    do {                                               \
        const std::uint16_t e = te[b >> sh];           \
        b <<= e & 63;                                  \
        o = static_cast<std::uint8_t>(e >> 8);         \
    } while (0)
#define JDAI_HUF_FOUR(j)                               \
    JDAI_HUF_SYMBOL(b0, o0[k + j]);                    \
    JDAI_HUF_SYMBOL(b1, o1[k + j]);                    \
    JDAI_HUF_SYMBOL(b2, o2[k + j]);                    \
    JDAI_HUF_SYMBOL(b3, o3[k + j])

    for (; k + 5 <= both && q0 - r0.start >= 8 && q1 - r1.start >= 8 && q2 - r2.start >= 8 && q3 - r3.start >= 8; k += 5) {
        JDAI_HUF_OPEN(b0, q0, u0);
        JDAI_HUF_OPEN(b1, q1, u1);
        JDAI_HUF_OPEN(b2, q2, u2);
        JDAI_HUF_OPEN(b3, q3, u3);
        JDAI_HUF_FOUR(0);
        JDAI_HUF_FOUR(1);
        JDAI_HUF_FOUR(2);
        JDAI_HUF_FOUR(3);
        JDAI_HUF_FOUR(4);
        u0 = static_cast<unsigned>(bits::ctz64(b0));
        u1 = static_cast<unsigned>(bits::ctz64(b1));
        u2 = static_cast<unsigned>(bits::ctz64(b2));
        u3 = static_cast<unsigned>(bits::ctz64(b3));
    }

#undef JDAI_HUF_OPEN
#undef JDAI_HUF_SYMBOL
#undef JDAI_HUF_FOUR

    auto back = [](BackReader & r, const std::uint8_t* q, unsigned u) {
        r.ptr = q;
        r.used = u;
        r.box = rd64(q);
    };

    if (k > 0) {
        back(r0, q0, u0);
        back(r1, q1, u1);
        back(r2, q2, u2);
        back(r3, q3, u3);
    }

    for (; k < both; ++k) {
        r0.reload();
        r1.reload();
        r2.reload();
        r3.reload();
        o0[k] = huf_symbol(h, r0);
        o1[k] = huf_symbol(h, r1);
        o2[k] = huf_symbol(h, r2);
        o3[k] = huf_symbol(h, r3);
    }

    for (std::size_t j = k; j < seg; ++j) {
        r0.reload();
        r1.reload();
        r2.reload();
        o0[j] = huf_symbol(h, r0);
        o1[j] = huf_symbol(h, r1);
        o2[j] = huf_symbol(h, r2);
    }

    for (std::size_t j = k; j < last; ++j) {
        r3.reload();
        o3[j] = huf_symbol(h, r3);
    }

    huf_check(r0);
    huf_check(r1);
    huf_check(r2);
    huf_check(r3);
}

// ----------------------------------------------------------------------
// Decoding a frame
// ----------------------------------------------------------------------

/** @brief A decoding state for sequences: the code's value base and extra bits, and the next state */
struct SeqEntry {
    std::uint32_t value;
    std::uint16_t next;
    std::uint8_t nbits, extra;
};

struct FrameState {
    HufTable huf;
    bool have_huf = false;
    FseTable ll, of, ml;
    bool have[3] = {false, false, false};
    std::uint32_t rep[3] = {1, 4, 8};
    std::vector<SeqEntry> seq[3];           // the LL, OF and ML tables with their values
    std::vector<std::uint8_t> lit;          // the block's literals, plus slack for wide copies
    std::size_t nlit = 0;
};

constexpr std::size_t kSlack = 32;
constexpr std::size_t kBlockMax = std::size_t(128) << 10;

std::size_t literals(FrameState& fs, const std::uint8_t* p, std::size_t n) {
    std::vector<std::uint8_t>& lit = fs.lit;

    if (n < 1) {
        corrupt("a missing literals section");
    }

    const int type = p[0] & 3, sf = (p[0] >> 2) & 3;

    if (type < 2) {
        std::size_t size, hdr;

        if ((sf & 1) == 0) {
            size = p[0] >> 3;
            hdr = 1;
        } else if (sf == 1) {
            if (n < 2) {
                corrupt("a truncated literals header");
            }

            size = (p[0] >> 4) + (static_cast<std::size_t>(p[1]) << 4);
            hdr = 2;
        } else {
            if (n < 3) {
                corrupt("a truncated literals header");
            }

            size = (p[0] >> 4) + (static_cast<std::size_t>(p[1]) << 4) + (static_cast<std::size_t>(p[2]) << 12);
            hdr = 3;
        }

        if (type == 0) {
            if (hdr + size > n) {
                corrupt("truncated raw literals");
            }

            if (size > kBlockMax) {
                corrupt("literals larger than a block");
            }

            lit.resize(size + kSlack);
            std::memcpy(lit.data(), p + hdr, size);
            fs.nlit = size;
            return hdr + size;
        }

        if (hdr + 1 > n) {
            corrupt("truncated RLE literals");
        }

        if (size > kBlockMax) {
            corrupt("literals larger than a block");
        }

        lit.resize(size + kSlack);
        std::memset(lit.data(), p[hdr], size);
        fs.nlit = size;
        return hdr + 1;
    }

    const std::size_t hdr = sf < 2 ? 3 : sf == 2 ? 4 : 5;

    if (n < hdr) {
        corrupt("a truncated literals header");
    }

    std::uint64_t bits = 0;

    for (std::size_t k = 0; k < hdr; ++k) {
        bits |= static_cast<std::uint64_t>(p[k]) << (8 * k);
    }

    bits >>= 4;
    const int w = sf < 2 ? 10 : sf == 2 ? 14 : 18;
    const std::size_t regen = bits & ((1u << w) - 1), comp = (bits >> w) & ((1u << w) - 1);
    const bool four = sf != 0;

    if (regen > (std::size_t(128) << 10) || hdr + comp > n) {
        corrupt("literals larger than a block");
    }

    const std::uint8_t* q = p + hdr;
    std::size_t left = comp;

    if (type == 2) {
        const std::size_t used = read_huf(q, left, fs.huf);
        fs.have_huf = true;
        q += used;
        left -= used;
    } else if (!fs.have_huf) {
        corrupt("literals reuse a Huffman tree that does not exist");
    }

    lit.resize(regen + kSlack);
    fs.nlit = regen;

    if (!four) {
        huf_stream(fs.huf, q, left, lit.data(), regen);
    } else {
        if (left < 6) {
            corrupt("a truncated jump table");
        }

        const std::size_t s1 = q[0] | (q[1] << 8), s2 = q[2] | (q[3] << 8), s3 = q[4] | (q[5] << 8);

        if (6 + s1 + s2 + s3 > left) {
            corrupt("a jump table past its data");
        }

        const std::size_t s4 = left - 6 - s1 - s2 - s3, seg = (regen + 3) / 4;

        if (regen < 3 * seg) {
            corrupt("too few literals for four streams");
        }

        const std::uint8_t* d = q + 6;
        const std::uint8_t* const parts[4] = {d, d + s1, d + s1 + s2, d + s1 + s2 + s3};
        const std::size_t sizes[4] = {s1, s2, s3, s4};
        huf_four(fs.huf, parts, sizes, lit.data(), seg, regen);
    }

    return hdr + comp;
}

std::size_t table_read(FrameState& fs, int which, int mode, const std::uint8_t* p, std::size_t n) {
    FseTable& t = which == 0 ? fs.ll : which == 1 ? fs.of : fs.ml;
    const int max_symbol = which == 0 ? 35 : which == 1 ? 31 : 52;
    const int max_log = which == 1 ? 8 : 9;

    switch (mode) {
        case 0:
            t = default_table(which);
            fs.have[which] = true;
            return 0;

        case 1: {
            if (n < 1 || p[0] > max_symbol) {
                corrupt("a bad RLE sequence symbol");
            }

            t.log = 0;
            t.e.assign(1, FseEntry{p[0], 0, 0});
            fs.have[which] = true;
            return 1;
        }

        case 2: {
            const std::size_t used = read_fse(p, n, max_log, max_symbol, t);
            fs.have[which] = true;
            return used;
        }

        default:
            if (!fs.have[which]) {
                corrupt("a sequence table repeats one that does not exist");
            }

            return 0;
    }
}

/** @brief Read or reuse a table, then refresh its sequence entries */
std::size_t table_for(FrameState& fs, int which, int mode, const std::uint8_t* p, std::size_t n) {
    const std::size_t used = table_read(fs, which, mode, p, n);

    if (mode != 3) {
        const FseTable& t = which == 0 ? fs.ll : which == 1 ? fs.of : fs.ml;
        std::vector<SeqEntry>& q = fs.seq[which];
        q.resize(t.e.size());

        for (std::size_t k = 0; k < t.e.size(); ++k) {
            const FseEntry& e = t.e[k];
            const unsigned sym = e.symbol;
            SeqEntry& x = q[k];
            x.next = e.base;
            x.nbits = e.nbits;

            if (which == 0) {
                x.value = kLLBase[sym];
                x.extra = kLLBits[sym];
            } else if (which == 1) {
                x.value = 1u << sym;
                x.extra = static_cast<std::uint8_t>(sym);
            } else {
                x.value = kMLBase[sym];
                x.extra = kMLBits[sym];
            }
        }
    }

    return used;
}

/** @brief Copy n bytes 16 at a time; may write up to 16 bytes past d + n (the buffers have slack) */
inline void wide_copy(std::uint8_t* d, const std::uint8_t* src, std::size_t n) {
    std::memcpy(d, src, 16);                // most runs are this short: one branch, rarely taken

    for (std::size_t k = 16; k < n; k += 16) {
        std::memcpy(d + k, src + k, 16);
    }
}

/**
 * @brief Decode a compressed block into out[pos...]; returns the new end
 *
 * out has room for a whole block plus kSlack bytes; base is where the frame starts.
 */
std::size_t block(FrameState& fs, const std::uint8_t* p, std::size_t n, std::uint8_t* out, std::size_t base, std::size_t pos) {
    std::size_t at = literals(fs, p, n);

    if (at >= n) {
        corrupt("a missing sequences section");
    }

    std::size_t nseq = p[at];

    if (nseq < 128) {
        ++at;
    } else if (nseq < 255) {
        if (at + 2 > n) {
            corrupt("a truncated sequence count");
        }

        nseq = ((nseq - 128) << 8) + p[at + 1];
        at += 2;
    } else {
        if (at + 3 > n) {
            corrupt("a truncated sequence count");
        }

        nseq = p[at + 1] + (static_cast<std::size_t>(p[at + 2]) << 8) + 0x7F00;
        at += 3;
    }

    const std::uint8_t* lit = fs.lit.data();
    const std::uint8_t* const lit_end = lit + fs.nlit;
    std::uint8_t* d = out + pos;
    std::uint8_t* const d_end = out + pos + kBlockMax;

    if (nseq > 0) {
        if (at >= n) {
            corrupt("missing sequence modes");
        }

        const std::uint8_t modes = p[at++];

        if (modes & 3) {
            corrupt("reserved sequence mode bits are set");
        }

        at += table_for(fs, 0, modes >> 6, p + at, n - at);
        at += table_for(fs, 1, (modes >> 4) & 3, p + at, n - at);
        at += table_for(fs, 2, (modes >> 2) & 3, p + at, n - at);

        if (at > n) {
            corrupt("sequence tables run past the block");
        }

        BackReader br(p + at, n - at);
        const SeqEntry* tl = fs.seq[0].data();
        const SeqEntry* to = fs.seq[1].data();
        const SeqEntry* tm = fs.seq[2].data();
        unsigned sl = static_cast<unsigned>(br.read(static_cast<unsigned>(fs.ll.log))),
                 so = static_cast<unsigned>(br.read(static_cast<unsigned>(fs.of.log))),
                 sm = static_cast<unsigned>(br.read(static_cast<unsigned>(fs.ml.log)));
        std::uint32_t r0 = fs.rep[0], r1 = fs.rep[1], r2 = fs.rep[2];

        for (std::size_t k = 0; k < nseq; ++k) {
            const SeqEntry el = tl[sl], eo = to[so], em = tm[sm];
            std::uint32_t ofv, ml, ll;

            if (br.ptr - br.start >= 24) {
                // far from the start: three reloads of at most 7 bytes stay inside the stream,
                // and each group of reads fits the 64-bit box (unchecked reads)
                auto reload = [&br] {
                    br.ptr -= br.used >> 3;
                    br.used &= 7;
                    br.box = rd64(br.ptr);
                };
                auto get = [&br](unsigned nb) {
                    const std::uint64_t v = ((br.box << br.used) >> 1) >> (63 - nb);
                    br.used += nb;
                    return static_cast<std::uint32_t>(v);
                };
                reload();
                ofv = eo.value + get(eo.extra);
                const unsigned extra = static_cast<unsigned>(em.extra) + el.extra;

                if (eo.extra + extra > 56) {
                    reload();
                }

                ml = em.value + get(em.extra);
                ll = el.value + get(el.extra);

                if (k + 1 < nseq) {
                    if (eo.extra + extra > 30) {        // else 7 + 30 + 26 bits of states fit in the box
                        reload();
                    }

                    sl = el.next + get(el.nbits);
                    sm = em.next + get(em.nbits);
                    so = eo.next + get(eo.nbits);
                }
            } else {
                ofv = eo.value + static_cast<std::uint32_t>(br.read(eo.extra));
                ml = em.value + static_cast<std::uint32_t>(br.read(em.extra));
                ll = el.value + static_cast<std::uint32_t>(br.read(el.extra));

                if (k + 1 < nseq) {
                    sl = el.next + static_cast<unsigned>(br.read(el.nbits));
                    sm = em.next + static_cast<unsigned>(br.read(em.nbits));
                    so = eo.next + static_cast<unsigned>(br.read(eo.nbits));
                }
            }

            // offsets: real ones are 3 past their value; 1..3 name the repeat history
            std::uint32_t off;

            if (ofv > 3) {
                off = ofv - 3;
                r2 = r1;
                r1 = r0;
                r0 = off;
            } else {
                const std::uint32_t idx = ofv - (ll == 0 ? 0 : 1);   // ll == 0 shifts by one

                if (idx == 0) {
                    off = r0;
                } else {
                    off = idx == 1 ? r1 : idx == 2 ? r2 : r0 - 1;

                    if (off == 0) {
                        corrupt("a repeat offset of zero");
                    }

                    if (idx != 1) {
                        r2 = r1;
                    }

                    r1 = r0;
                    r0 = off;
                }
            }

            if (ll > static_cast<std::size_t>(lit_end - lit)) {
                corrupt("sequences use more literals than the block has");
            }

            if (ll + ml > static_cast<std::size_t>(d_end - d)) {
                corrupt("a block that decodes to more than 128 KiB");
            }

            wide_copy(d, lit, ll);
            lit += ll;
            d += ll;

            if (off > static_cast<std::size_t>(d - (out + base))) {
                corrupt("a match before the start of the frame");
            }

            const std::uint8_t* s = d - off;

            if (off >= 16) {
                wide_copy(d, s, ml);
            } else if (off >= 8) {
                for (std::uint32_t i = 0; i < ml; i += 8) {
                    std::memcpy(d + i, s + i, 8);
                }
            } else if (off == 1) {
                std::memset(d, s[0], ml);           // a run of one byte (common in shuffled planes)
            } else {
                // a short period: the first 8 bytes one by one, then 8 at a time from step back,
                // the smallest multiple of the period that is at least 8 (so a copy never reads
                // bytes it writes); step < 8 + off keeps the source at or after s. Like the
                // wider copies above, the last 8-byte copy may write past ml into the slack.
                const std::uint32_t head = ml < 8 ? ml : 8;

                for (std::uint32_t i = 0; i < head; ++i) {
                    d[i] = s[i];
                }

                const std::uint32_t step = (8 + off - 1) / off * off;

                for (std::uint32_t i = 8; i < ml; i += 8) {
                    std::memcpy(d + i, d + i - step, 8);
                }
            }

            d += ml;
        }

        fs.rep[0] = r0;
        fs.rep[1] = r1;
        fs.rep[2] = r2;

        if (!br.done()) {
            corrupt("a sequence stream with bits left over or missing");
        }
    } else if (at != n) {
        corrupt("bytes after a block without sequences");
    }

    const std::size_t rest = static_cast<std::size_t>(lit_end - lit);

    if (rest > static_cast<std::size_t>(d_end - d)) {
        corrupt("a block that decodes to more than 128 KiB");
    }

    std::memcpy(d, lit, rest);
    return static_cast<std::size_t>(d + rest - out);
}

} // namespace

namespace {

struct FrameHeader {
    std::size_t at = 0;                 // the first block header
    std::uint64_t fcs = ~0ULL;          // the content size (~0: not given)
    bool checksum = false;
};

/** @brief A frame's header at p + at (after the magic number) */
FrameHeader frame_header(const std::uint8_t* p, std::size_t n, std::size_t at) {
    FrameHeader h;

    if (at >= n) {
        corrupt("a truncated frame header");
    }

    const std::uint8_t fhd = p[at++];
    const int fcs_flag = fhd >> 6;
    const bool single = (fhd >> 5) & 1;
    h.checksum = (fhd >> 2) & 1;
    const int did_flag = fhd & 3;

    if (fhd & 8) {
        corrupt("a reserved frame header bit is set");
    }

    if (!single) {
        ++at;                               // the window descriptor (blocks are checked against data instead)
    }

    const int did_bytes = did_flag == 0 ? 0 : did_flag == 1 ? 1 : did_flag == 2 ? 2 : 4;
    const int fcs_bytes = fcs_flag == 0 ? (single ? 1 : 0) : fcs_flag == 1 ? 2 : fcs_flag == 2 ? 4 : 8;

    if (at + static_cast<std::size_t>(did_bytes + fcs_bytes) > n) {
        corrupt("a truncated frame header");
    }

    std::uint64_t did = 0;

    for (int k = 0; k < did_bytes; ++k) {
        did |= static_cast<std::uint64_t>(p[at + static_cast<std::size_t>(k)]) << (8 * k);
    }

    at += static_cast<std::size_t>(did_bytes);

    if (did) {
        corrupt("frames that need a dictionary are not supported");
    }

    if (fcs_bytes) {
        h.fcs = 0;

        for (int k = 0; k < fcs_bytes; ++k) {
            h.fcs |= static_cast<std::uint64_t>(p[at + static_cast<std::size_t>(k)]) << (8 * k);
        }

        if (fcs_bytes == 2) {
            h.fcs += 256;
        }

        at += static_cast<std::size_t>(fcs_bytes);
    }

    h.at = at;
    return h;
}

/** @brief One frame (p + at is after its magic number), appended to out; returns where the frame ends */
template <class Out>
std::size_t decode_frame(const std::uint8_t* p, std::size_t n, std::size_t at, std::size_t limit, Out& out) {
    const FrameHeader h = frame_header(p, n, at);
    const std::uint64_t fcs = h.fcs;
    const bool checksum = h.checksum;
    at = h.at;
    const std::size_t start = out.size();

    if (fcs != ~0ULL && fcs < (std::uint64_t(1) << 32) && (!limit || start + fcs <= limit)) {
        // at least doubled: frames decoded one after another into out (a large payload is 16 of
        // them) would otherwise each reallocate it and copy all the output before them
        const std::size_t need = start + static_cast<std::size_t>(fcs);

        if (need > out.capacity()) {
            std::size_t cap = std::max(need, 2 * out.capacity());

            if (limit) {
                cap = std::min(cap, std::max(need, limit));
            }

            out.reserve(cap);
        }
    }

    FrameState fs;

    for (bool last = false; !last;) {
        if (at + 3 > n) {
            corrupt("a truncated block header");
        }

        const std::uint32_t bh = p[at] | (p[at + 1] << 8) | (p[at + 2] << 16);
        at += 3;
        last = bh & 1;
        const int type = (bh >> 1) & 3;
        const std::size_t size = bh >> 3;

        if (type == 3) {
            corrupt("a reserved block type");
        }

        if (size > (std::size_t(128) << 10)) {
            corrupt("a block larger than 128 KiB");
        }

        if (type == 1) {
            if (at + 1 > n) {
                corrupt("a truncated RLE block");
            }

            if (limit && out.size() + size > limit) {
                throw BadData("the decompressed data exceed the size limit");
            }

            out.insert(out.end(), size, p[at]);
            at += 1;
            continue;
        }

        if (at + size > n) {
            corrupt("a truncated block");
        }

        if (type == 0) {
            if (limit && out.size() + size > limit) {
                throw BadData("the decompressed data exceed the size limit");
            }

            out.insert(out.end(), p + at, p + at + size);
        } else {
            // matches may reach back into earlier blocks of the frame only
            const std::size_t pos = out.size();
            out.resize(pos + kBlockMax + kSlack);
            const std::size_t end = block(fs, p + at, size, out.data(), start, pos);
            out.resize(end);

            if (limit && end > limit) {
                throw BadData("the decompressed data exceed the size limit");
            }
        }

        at += size;
    }

    if (fcs != ~0ULL && out.size() - start != fcs) {
        corrupt("the frame's content size does not match");
    }

    if (checksum) {
        if (at + 4 > n) {
            corrupt("a truncated content checksum");
        }

        if (static_cast<std::uint32_t>(xxh64(out.data() + start, out.size() - start)) != rd32(p + at)) {
            corrupt("the content checksum does not match");
        }

        at += 4;
    }

    return at;
}

/** @brief Where a frame (p + at after its magic number) ends, from its block headers alone */
std::size_t frame_end(const std::uint8_t* p, std::size_t n, std::size_t at, FrameHeader& h) {
    h = frame_header(p, n, at);
    at = h.at;

    for (bool last = false; !last;) {
        if (at + 3 > n) {
            corrupt("a truncated block header");
        }

        const std::uint32_t bh = p[at] | (p[at + 1] << 8) | (p[at + 2] << 16);
        at += 3;
        last = bh & 1;
        const int type = (bh >> 1) & 3;
        const std::size_t size = type == 1 ? 1 : bh >> 3;

        if (at + size > n) {
            corrupt("a truncated block");
        }

        at += size;
    }

    if (h.checksum) {
        if (at + 4 > n) {
            corrupt("a truncated content checksum");
        }

        at += 4;
    }

    return at;
}

/** @brief Several large frames with declared sizes: decoded on threads (the output is the same) */
bool decode_parallel(const std::uint8_t* p, std::size_t n, std::size_t limit, Bytes& out, std::uint8_t* dst = nullptr,
                     std::size_t dst_size = 0, std::size_t /*unused*/ = 0, std::vector<FrameBytes>* keep = nullptr,
                     std::vector<std::size_t>* keep_offset = nullptr) {
    struct Frame {
        std::size_t at, size;
    };

    std::vector<Frame> frames;
    std::uint64_t total = 0;
    std::size_t at = 0;

    try {
        while (at < n) {
            if (n - at < 8) {
                return false;
            }

            const std::uint32_t magic = rd32(p + at);

            if ((magic & 0xFFFFFFF0u) == 0x184D2A50u) {
                const std::size_t len = rd32(p + at + 4);

                if (len > n - at - 8) {
                    return false;
                }

                at += 8 + len;
                continue;
            }

            if (magic != 0xFD2FB528u) {
                return false;
            }

            FrameHeader h;
            const std::size_t end = frame_end(p, n, at + 4, h);

            if (h.fcs == ~0ULL || h.fcs > (std::uint64_t(1) << 40)) {
                return false;
            }

            frames.push_back({at + 4, static_cast<std::size_t>(h.fcs)});
            total += h.fcs;
            at = end;
        }
    } catch (const BadData&) {
        return false;                       // the serial decoder reports it
    }

    const unsigned ncpu = static_cast<unsigned>(jdai::threads());
    // into the caller's buffer (or its frames kept): frame by frame even on one thread, as each
    // frame's output is a small buffer reused from the heap, where the serial decoder would build
    // the whole payload in fresh memory first (slow to fault in when arrays decode side by side)
    const bool into = dst || keep;

    if (frames.empty() || (!into && (frames.size() < 2 || total < (std::uint64_t(1) << 20))) || (ncpu < 2 && !into) || (limit && total > limit) || total > (std::uint64_t(1) << 40)) {
        return false;
    }

    if (dst && total != dst_size) {
        return false;
    }

    if (keep && total != dst_size) {
        return true;                        // the wrong size (no frame kept says so): nothing is decoded
    }

    std::vector<std::size_t> offset(frames.size(), 0);

    for (std::size_t i = 1; i < frames.size(); ++i) {
        offset[i] = offset[i - 1] + frames[i - 1].size;
    }

    std::vector<FrameBytes> parts(frames.size());
    std::vector<std::exception_ptr> errors(frames.size());
    std::atomic<std::size_t> next{0};
    auto work = [&]() {
        for (std::size_t i; (i = next.fetch_add(1)) < frames.size();) {
            try {
                parts[i] = take_frame(frames[i].size + kFrameSlack);
                (void)decode_frame(p, n, frames[i].at, frames[i].size, parts[i]);

                if (dst) {
                    // into the caller's buffer on this thread: the copies run in parallel too
                    if (parts[i].size() != frames[i].size) {
                        throw BadData("a frame of the wrong size");
                    }

                    if (!parts[i].empty()) {
                        std::memcpy(dst + offset[i], parts[i].data(), parts[i].size());
                    }

                    give_frame(parts[i]);
                }
            } catch (...) {
                errors[i] = std::current_exception();
            }
        }
    };
    fork_join(static_cast<std::size_t>(std::min<std::size_t>(frames.size(), ncpu)), [&](std::size_t) {
        work();
    });

    for (const std::exception_ptr& e : errors) {
        if (e) {
            return false;                   // the serial decoder reports the error, in its own words
        }
    }

    if (dst) {
        return true;
    }

    if (keep) {
        // the frames' output as decoded, for the caller to assemble
        for (std::size_t i = 0; i < frames.size(); ++i) {
            if (parts[i].size() != frames[i].size) {
                return false;
            }
        }

        keep->swap(parts);
        keep_offset->swap(offset);
        return true;
    }

    out.resize(static_cast<std::size_t>(total));
    std::size_t pos = 0;

    for (FrameBytes& b : parts) {
        if (!b.empty()) {
            std::memcpy(out.data() + pos, b.data(), b.size());
        }

        pos += b.size();
        give_frame(b);
    }

    return true;
}

} // namespace

bool zstd_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size) {
    return zstd_decompress_into(p, n, dst, size, 0);
}

bool zstd_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size, std::size_t shuffle) {
    Bytes none;

    if (shuffle > 1 && size % shuffle) {
        shuffle = 0;                        // not whole elements: no shuffle was applied
    }

    std::vector<FrameBytes> parts;
    std::vector<std::size_t> offset;

    if (shuffle > 1 && size && decode_parallel(p, n, 0, none, nullptr, size, 0, &parts, &offset)) {
        // frames decoded on threads; then each thread transposes a range of elements straight from
        // the frames' byte planes into dst (no buffer of the whole shuffled payload, and the
        // vectorized transpose rather than byte-by-byte scattering)
        std::size_t total = 0;

        for (std::size_t i = 0; i < parts.size(); ++i) {
            total += parts[i].size();
        }

        if (total != size) {
            return false;
        }

        const std::size_t es = shuffle, count = size / es;
        const std::size_t range = std::size_t(1) << 16, ranges = (count + range - 1) / range;
        std::atomic<std::size_t> next{0};
        auto work = [&]() {
            std::vector<const std::uint8_t*> planes(es);

            for (std::size_t r; (r = next.fetch_add(1)) < ranges;) {
                std::size_t u = r * range;
                const std::size_t u1 = std::min(count, u + range);

                while (u < u1) {
                    // the longest run from u whose every plane lies inside one frame's output
                    std::size_t run = u1 - u;

                    for (std::size_t b = 0; b < es; ++b) {
                        const std::size_t pos = b * count + u;
                        const std::size_t k = static_cast<std::size_t>(std::upper_bound(offset.begin(), offset.end(), pos) - offset.begin()) - 1;
                        planes[b] = parts[k].data() + (pos - offset[k]);
                        run = std::min(run, offset[k] + parts[k].size() - pos);
                    }

                    unshuffle_planes(planes.data(), dst + u * es, run, es);
                    u += run;
                }
            }
        };
        const std::size_t nt = std::min<std::size_t>(ranges, static_cast<std::size_t>(jdai::threads()));
        fork_join(static_cast<std::size_t>(nt), [&](std::size_t) {
            work();
        });

        for (FrameBytes& b : parts) {
            give_frame(b);
        }

        return true;
    }

    if (shuffle <= 1 && decode_parallel(p, n, 0, none, dst, size)) {
        return true;
    }

    const Bytes all = zstd_decompress(p, n, size);

    if (all.size() != size) {
        return false;
    }

    if (!size) {
        return true;
    }

    if (shuffle > 1) {
        unshuffle_bytes(all.data(), dst, size / shuffle, shuffle);
    } else {
        std::memcpy(dst, all.data(), size);
    }

    return true;
}

Bytes zstd_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    Bytes out;

    if (decode_parallel(p, n, limit, out)) {
        return out;
    }

    std::size_t at = 0;

    while (at < n) {
        if (n - at < 4) {
            corrupt("a truncated frame");
        }

        const std::uint32_t magic = rd32(p + at);

        if ((magic & 0xFFFFFFF0u) == 0x184D2A50u) {
            // a skippable frame: skip its content
            if (n - at < 8) {
                corrupt("a truncated skippable frame");
            }

            const std::size_t len = rd32(p + at + 4);

            if (len > n - at - 8) {
                corrupt("a truncated skippable frame");
            }

            at += 8 + len;
            continue;
        }

        if (magic != 0xFD2FB528u) {
            corrupt("not a zstd frame");
        }

        at = decode_frame(p, n, at + 4, limit, out);
    }

    return out;
}

// ----------------------------------------------------------------------
// Encoder
// ----------------------------------------------------------------------

namespace {

/** @brief Bits written first to last into memory the caller has sized (8 bytes more than the bits need) */
struct BitOut {
    std::uint8_t* p;
    std::uint64_t buf = 0;
    int cnt = 0;

    explicit BitOut(std::uint8_t* to) : p(to) {}

    /** @brief Add n bits; v has no others set. At most 56 bits between two calls of flush() */
    void add(std::uint64_t v, int n) {
        buf |= v << cnt;
        cnt += n;
    }

    void flush() {
        std::memcpy(p, &buf, 8);            // little-endian hosts (the engine's targets)
        p += cnt >> 3;
        buf >>= cnt & ~7;
        cnt &= 7;
    }

    /** @brief The end mark and the last byte; returns where the stream ends */
    std::uint8_t* finish() {
        add(1, 1);
        flush();
        return p + (cnt > 0);
    }
};

/** @brief Literal-length code of a value (inverse of kLLBase/kLLBits) */
int ll_code(std::uint32_t v) {
    static const auto table = [] {
        std::array<std::uint8_t, 64> t{};

        for (int c = 0; c < 25; ++c) {
            for (std::uint32_t x = kLLBase[c]; x < kLLBase[c] + (1u << kLLBits[c]) && x < 64; ++x) {
                t[x] = static_cast<std::uint8_t>(c);
            }
        }

        return t;
    }();
    return v < 64 ? table[v] : highbit(v) + 19;
}

/** @brief Match-length code of a value (inverse of kMLBase/kMLBits) */
int ml_code(std::uint32_t v) {
    static const auto table = [] {
        std::array<std::uint8_t, 128> t{};

        for (int c = 0; c < 43; ++c) {
            for (std::uint32_t x = kMLBase[c] - 3; x < kMLBase[c] - 3 + (1u << kMLBits[c]) && x < 128; ++x) {
                t[x] = static_cast<std::uint8_t>(c);
            }
        }

        return t;
    }();
    const std::uint32_t b = v - 3;
    return b < 128 ? table[b] : highbit(b) + 36;
}

/** @brief Repeat-offset bookkeeping shared by the encoder (RFC 8878 3.1.2.5) */
std::uint32_t offset_value(std::uint32_t rep[3], std::uint32_t off, std::uint32_t ll) {
    std::uint32_t ofv;

    if (ll > 0) {
        ofv = off == rep[0] ? 1 : off == rep[1] ? 2 : off == rep[2] ? 3 : off + 3;
    } else {
        ofv = off == rep[1] ? 1 : off == rep[2] ? 2 : (rep[0] > 1 && off == rep[0] - 1) ? 3 : off + 3;
    }

    // the same history update the decoder makes
    if (ofv > 3) {
        rep[2] = rep[1];
        rep[1] = rep[0];
        rep[0] = off;
    } else {
        const int idx = static_cast<int>(ofv) - (ll == 0 ? 0 : 1);

        if (idx > 0) {
            if (idx != 1) {
                rep[2] = rep[1];
            }

            rep[1] = rep[0];
            rep[0] = off;
        }
    }

    return ofv;
}

/** @brief An FSE table seen from the encoder: the states of each symbol in counter order */
struct FseEnc {
    int log = 0;
    std::vector<int> norm;                  // effective counts (a "less than one" count is 1)
    std::vector<std::uint16_t> first;       // where each symbol's states start in `states`
    std::vector<std::uint16_t> states;
    std::vector<std::uint32_t> width;       // per symbol: (state + 2^log + width) >> 16 is the bits to write
    std::vector<std::int32_t> base;         // per symbol: where its states start, less its count

    FseEnc(const std::vector<int>& counts, int lg) : log(lg), norm(counts.size()), first(counts.size() + 1, 0) {
        const FseTable t = build_fse(counts, lg);

        for (std::size_t s = 0; s < counts.size(); ++s) {
            norm[s] = counts[s] < 0 ? 1 : counts[s];
            first[s + 1] = static_cast<std::uint16_t>(first[s] + norm[s]);
        }

        states.resize(t.e.size());
        std::vector<std::uint16_t> fill(first.begin(), first.end() - 1);

        for (std::size_t st = 0; st < t.e.size(); ++st) {
            states[fill[t.e[st].symbol]++] = static_cast<std::uint16_t>(st);
        }

        width.resize(counts.size());
        base.resize(counts.size());

        for (std::size_t s = 0; s < counts.size(); ++s) {
            if (norm[s] > 0) {
                // k bits for the states of norm << k and above, one fewer for those below
                const std::uint32_t c = static_cast<std::uint32_t>(norm[s]);
                const std::uint32_t k = static_cast<std::uint32_t>(c > 1 ? log - highbit(c - 1) : log);
                width[s] = (k << 16) - (c << k);
                base[s] = static_cast<std::int32_t>(first[s]) - norm[s];
            }
        }
    }

    /** @brief The state that encodes symbol s and moves to state t; the bits to write */
    std::uint16_t step(std::size_t s, std::uint32_t t, BitOut& bw) const {
        const std::uint32_t x = t + (1u << log);
        const std::uint32_t k = (x + width[s]) >> 16;
        bw.add(x & ((1u << k) - 1), static_cast<int>(k));
        return states[static_cast<std::size_t>(base[s] + static_cast<std::int32_t>(x >> k))];
    }

    /** @brief A first state for symbol s: its smallest counter (most bits on the next step) */
    std::uint16_t start(int s) const {
        return states[first[static_cast<std::size_t>(s)]];
    }

    /** @brief Approximate cost in bits of coding the histogram */
    double cost(const std::vector<std::uint32_t>& hist) const {
        double b = 0;

        for (std::size_t s = 0; s < hist.size(); ++s) {
            if (hist[s]) {
                if (s >= norm.size() || norm[s] == 0) {
                    return 1e300;
                }

                b += hist[s] * (log - std::log2(static_cast<double>(norm[s])));
            }
        }

        return b;
    }
};

/** @brief Normalized counts summing to 2^log (largest-remainder rounding, none below 1) */
std::vector<int> normalize(const std::vector<std::uint32_t>& hist, std::uint32_t total, int log) {
    const std::uint64_t size = 1u << log;
    std::vector<int> norm(hist.size(), 0);
    std::vector<std::pair<std::uint64_t, int>> frac;
    std::int64_t sum = 0;

    for (std::size_t s = 0; s < hist.size(); ++s) {
        if (hist[s]) {
            const std::uint64_t scaled = hist[s] * size;
            norm[s] = std::max<int>(1, static_cast<int>(scaled / total));
            sum += norm[s];
            frac.emplace_back(scaled % total, static_cast<int>(s));
        }
    }

    std::sort(frac.begin(), frac.end(), [](const std::pair<std::uint64_t, int>& a, const std::pair<std::uint64_t, int>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });

    for (std::size_t k = 0; sum < static_cast<std::int64_t>(size); k = (k + 1) % frac.size()) {
        ++norm[static_cast<std::size_t>(frac[k].second)];
        ++sum;
    }

    while (sum > static_cast<std::int64_t>(size)) {
        // take from the largest count (forced minimums overfilled the table)
        const auto big = std::max_element(norm.begin(), norm.end()) - norm.begin();
        --norm[static_cast<std::size_t>(big)];
        --sum;
    }

    return norm;
}

/** @brief Write an FSE table description (the inverse of read_fse) */
void write_fse(Bytes& out, const std::vector<int>& norm, int log) {
    BackWriter w{out};
    w.put(static_cast<std::uint64_t>(log - 5), 4);
    int remaining = (1 << log) + 1, threshold = 1 << log, bits = log + 1;
    std::size_t s = 0;

    while (remaining > 1) {
        const int prob = norm[s++], v = prob + 1, maxv = 2 * threshold - 1 - remaining;

        if (v < maxv) {
            w.put(static_cast<std::uint64_t>(v), bits - 1);
        } else {
            w.put(static_cast<std::uint64_t>(v < threshold ? v : v + maxv), bits);
        }

        remaining -= prob < 0 ? -prob : prob;

        if (prob == 0) {
            std::size_t z = 0;

            while (s + z < norm.size() && norm[s + z] == 0) {
                ++z;
            }

            s += z;

            for (; z >= 3; z -= 3) {
                w.put(3, 2);
            }

            w.put(z, 2);
        }

        while (remaining < threshold && threshold > 1) {
            threshold >>= 1;
            --bits;
        }
    }

    w.flush();
}

/** @brief Length-limited Huffman code lengths by package-merge (Larmore and Hirschberg, 1990) */
std::vector<int> package_merge(const std::vector<std::uint32_t>& freq, int limit);

/** @brief Huffman code lengths (two-queue construction); package-merge when they exceed the limit */
std::vector<int> code_lengths(const std::vector<std::uint32_t>& freq, int limit) {
    std::vector<std::uint64_t> leaf;        // the weight, then the symbol in the low 9 bits
    leaf.reserve(freq.size());

    for (std::size_t s = 0; s < freq.size(); ++s) {
        if (freq[s]) {
            leaf.push_back(static_cast<std::uint64_t>(freq[s]) << 9 | s);
        }
    }

    std::sort(leaf.begin(), leaf.end());
    const std::size_t m = leaf.size();
    // nodes 0..m-1 are the leaves in weight order, m.. the merged nodes (made in weight order)
    std::vector<std::uint64_t> w(2 * m - 1);
    std::vector<int> parent(2 * m - 1, -1);

    for (std::size_t k = 0; k < m; ++k) {
        w[k] = leaf[k] >> 9;
    }

    std::size_t li = 0, ni = m;

    for (std::size_t made = m; made < 2 * m - 1; ++made) {
        int pick[2];

        for (int& x : pick) {
            if (li < m && (ni >= made || w[li] <= w[ni])) {
                x = static_cast<int>(li++);
            } else {
                x = static_cast<int>(ni++);
            }
        }

        w[made] = w[static_cast<std::size_t>(pick[0])] + w[static_cast<std::size_t>(pick[1])];
        parent[static_cast<std::size_t>(pick[0])] = parent[static_cast<std::size_t>(pick[1])] = static_cast<int>(made);
    }

    std::vector<int> depth(2 * m - 1, 0), len(freq.size(), 0);

    for (std::size_t k = 2 * m - 1; k-- > 0;) {
        if (parent[k] >= 0) {
            depth[k] = depth[static_cast<std::size_t>(parent[k])] + 1;
        }
    }

    for (std::size_t k = 0; k < m; ++k) {
        if (depth[k] > limit) {
            return package_merge(freq, limit);
        }

        len[static_cast<std::size_t>(leaf[k] & 511)] = depth[k];
    }

    return len;
}

std::vector<int> package_merge(const std::vector<std::uint32_t>& freq, int limit) {
    struct Node {
        std::uint64_t w;
        int left, right, sym;
    };

    std::vector<Node> pool;
    std::vector<int> leaves;

    for (std::size_t s = 0; s < freq.size(); ++s) {
        if (freq[s]) {
            pool.push_back({freq[s], -1, -1, static_cast<int>(s)});
            leaves.push_back(static_cast<int>(pool.size()) - 1);
        }
    }

    std::stable_sort(leaves.begin(), leaves.end(), [&](int a, int b) {
        return pool[static_cast<std::size_t>(a)].w < pool[static_cast<std::size_t>(b)].w;
    });
    std::vector<int> cur = leaves;

    for (int level = 1; level < limit; ++level) {
        std::vector<int> pk;

        for (std::size_t j = 0; j + 1 < cur.size(); j += 2) {
            pool.push_back({pool[static_cast<std::size_t>(cur[j])].w + pool[static_cast<std::size_t>(cur[j + 1])].w, cur[j],
                            cur[j + 1], -1});
            pk.push_back(static_cast<int>(pool.size()) - 1);
        }

        std::vector<int> merged;
        merged.reserve(leaves.size() + pk.size());
        std::merge(leaves.begin(), leaves.end(), pk.begin(), pk.end(), std::back_inserter(merged), [&](int a, int b) {
            return pool[static_cast<std::size_t>(a)].w < pool[static_cast<std::size_t>(b)].w;
        });
        cur.swap(merged);
    }

    std::vector<int> len(freq.size(), 0), stack;

    for (std::size_t j = 0; j < 2 * leaves.size() - 2; ++j) {
        stack.push_back(cur[j]);

        while (!stack.empty()) {
            const Node& nd = pool[static_cast<std::size_t>(stack.back())];
            stack.pop_back();

            if (nd.sym >= 0) {
                ++len[static_cast<std::size_t>(nd.sym)];
            } else {
                stack.push_back(nd.left);
                stack.push_back(nd.right);
            }
        }
    }

    return len;
}

/** @brief Huffman-coded weights: two interleaved FSE states (fails if the tail cannot end the stream) */
bool write_weights_fse(Bytes& out, const std::vector<int>& w) {
    std::vector<std::uint32_t> hist(13, 0);

    for (int x : w) {
        ++hist[static_cast<std::size_t>(x)];
    }

    const int log = 6;
    const std::vector<int> norm = normalize(hist, static_cast<std::uint32_t>(w.size()), log);
    const FseEnc enc(norm, log);
    const std::size_t n = w.size();

    if (norm[static_cast<std::size_t>(w[n - 2])] == (1 << log)) {
        return false;                       // one symbol fills the table: no bits to end on
    }

    Bytes desc;
    write_fse(desc, norm, log);
    Bytes bits(n + 16);                     // (at most 6 bits for each weight)
    BitOut bw(bits.data());
    // the states of the last two symbols are free; walk each chain backward
    std::uint32_t st[2];
    st[(n - 1) & 1] = enc.start(w[n - 1]);
    st[(n - 2) & 1] = enc.start(w[n - 2]);

    for (std::size_t j = n - 2; j-- > 0;) {
        st[j & 1] = enc.step(static_cast<std::size_t>(w[j]), st[j & 1], bw);
        bw.flush();
    }

    bw.add(st[1], log);
    bw.add(st[0], log);
    bits.resize(static_cast<std::size_t>(bw.finish() - bits.data()));

    if (1 + desc.size() + bits.size() >= 128 || desc.size() + bits.size() > 127) {
        return false;
    }

    const std::size_t at = out.size();
    out.push_back(static_cast<std::uint8_t>(desc.size() + bits.size()));
    out.insert(out.end(), desc.begin(), desc.end());
    out.insert(out.end(), bits.begin(), bits.end());
    // the decoder must read back exactly these weights (ends are subtle)
    HufTable check;

    try {
        read_huf(out.data() + at, out.size() - at, check);
    } catch (const BadData&) {
        out.resize(at);
        return false;
    }

    return true;
}

using bits::put_le;

void raw_literals(Bytes& out, const std::uint8_t* lit, std::size_t n) {
    if (n < 32) {
        out.push_back(static_cast<std::uint8_t>(n << 3));
    } else if (n < 4096) {
        put_le(out, 1 << 2 | (n & 15) << 4 | (n >> 4) << 8, 2);
    } else {
        put_le(out, 3 << 2 | (n & 15) << 4 | (n >> 4) << 8, 3);
    }

    out.insert(out.end(), lit, lit + n);
}

/** @brief The literals section: Huffman-coded when it pays, else RLE or raw */
void encode_literals(Bytes& out, const std::uint8_t* lit, std::size_t n) {
    if (n < 64) {
        raw_literals(out, lit, n);
        return;
    }

    std::vector<std::uint32_t> freq(256, 0);
    {
        // four tables: equal bytes in a row do not wait for each other's count
        std::uint32_t f[4][256] = {};
        std::size_t k = 0;

        for (; k + 4 <= n; k += 4) {
            ++f[0][lit[k]];
            ++f[1][lit[k + 1]];
            ++f[2][lit[k + 2]];
            ++f[3][lit[k + 3]];
        }

        for (; k < n; ++k) {
            ++f[0][lit[k]];
        }

        for (std::size_t b = 0; b < 256; ++b) {
            freq[b] = f[0][b] + f[1][b] + f[2][b] + f[3][b];
        }
    }

    // near-random bytes: no code shorter than 8 bits worth having
    if (*std::max_element(freq.begin(), freq.end()) <= n / 128 + 4) {
        raw_literals(out, lit, n);
        return;
    }

    int distinct = 0, last = 0;

    for (int s = 0; s < 256; ++s) {
        if (freq[static_cast<std::size_t>(s)]) {
            ++distinct;
            last = s;
        }
    }

    if (distinct == 1) {
        if (n < 32) {
            out.push_back(static_cast<std::uint8_t>(1 | n << 3));
        } else if (n < 4096) {
            put_le(out, 1 | 1 << 2 | (n & 15) << 4 | (n >> 4) << 8, 2);
        } else {
            put_le(out, 1 | 3 << 2 | (n & 15) << 4 | (n >> 4) << 8, 3);
        }

        out.push_back(lit[0]);
        return;
    }

    const std::vector<int> len = code_lengths(freq, 11);
    int maxbits = 0;
    std::uint64_t bits = 0;

    for (int s = 0; s < 256; ++s) {
        maxbits = std::max(maxbits, len[static_cast<std::size_t>(s)]);
        bits += static_cast<std::uint64_t>(freq[static_cast<std::size_t>(s)]) * len[static_cast<std::size_t>(s)];
    }

    // Huffman codes when they save at least 1/64 of the bytes (zstd's own minimum gain)
    if (bits / 8 + 70 >= n - n / 64) {
        raw_literals(out, lit, n);
        return;
    }

    // the tree description: weights of symbols 0..last-1
    std::vector<int> w(static_cast<std::size_t>(last));

    for (int s = 0; s < last; ++s) {
        w[static_cast<std::size_t>(s)] = len[static_cast<std::size_t>(s)] ? maxbits + 1 - len[static_cast<std::size_t>(s)] : 0;
    }

    Bytes tree;

    if (!(last > 1 && write_weights_fse(tree, w))) {
        if (last > 128) {
            raw_literals(out, lit, n);
            return;
        }

        tree.clear();
        tree.push_back(static_cast<std::uint8_t>(127 + last));

        for (int k = 0; k < last; k += 2) {
            tree.push_back(static_cast<std::uint8_t>(w[static_cast<std::size_t>(k)] << 4 |
                           (k + 1 < last ? w[static_cast<std::size_t>(k + 1)] : 0)));
        }
    }

    // canonical codes in the decoder's table order: by weight, then by symbol
    std::uint16_t code[256] = {};
    std::uint32_t pos = 0;

    for (int weight = 1; weight <= maxbits; ++weight) {
        for (int s = 0; s <= last; ++s) {
            if (len[static_cast<std::size_t>(s)] && maxbits + 1 - len[static_cast<std::size_t>(s)] == weight) {
                code[s] = static_cast<std::uint16_t>(pos >> (weight - 1));
                pos += 1u << (weight - 1);
            }
        }
    }

    std::uint32_t both[256];                // a symbol's code, and its length in the top byte

    for (std::size_t k = 0; k < 256; ++k) {
        both[k] = code[k] | static_cast<std::uint32_t>(k < len.size() ? len[k] : 0) << 24;
    }

    auto stream = [&](std::uint8_t* to, const std::uint8_t* q, std::size_t m) {
        BitOut bw(to);
        std::size_t k = m;

        for (; k % 5; --k) {
            bw.add(both[q[k - 1]] & 0xFFFF, static_cast<int>(both[q[k - 1]] >> 24));
        }

        bw.flush();

        for (; k > 0; k -= 5) {             // 5 codes of at most 11 bits
            for (std::size_t j = 1; j <= 5; ++j) {
                const std::uint32_t c = both[q[k - j]];
                bw.add(c & 0xFFFF, static_cast<int>(c >> 24));
            }

            bw.flush();
        }

        return bw.finish();
    };

    Bytes& body = tree;
    const bool four = n >= 1024;
    const std::size_t at = body.size();
    body.resize(at + 6 + static_cast<std::size_t>(bits / 8) + 4 + 16);
    std::uint8_t* const start = body.data() + at;
    std::uint8_t* to = start;

    if (!four) {
        to = stream(to, lit, n);
    } else {
        const std::size_t seg = (n + 3) / 4;
        to += 6;

        for (std::size_t k = 0; k < 4; ++k) {
            std::uint8_t* const end = stream(to, lit + seg * k, std::min(seg, n - seg * k));

            if (k < 3) {
                start[2 * k] = static_cast<std::uint8_t>(end - to);
                start[2 * k + 1] = static_cast<std::uint8_t>((end - to) >> 8);
            }

            to = end;
        }
    }

    body.resize(at + static_cast<std::size_t>(to - start));

    if (body.size() + 5 >= n) {
        raw_literals(out, lit, n);
        return;
    }

    const std::size_t comp = body.size();
    const int sf = !four ? 0 : std::max(n, comp) < 1024 ? 1 : std::max(n, comp) < 16384 ? 2 : 3;
    const int wbits = sf < 2 ? 10 : sf == 2 ? 14 : 18, hdr = sf < 2 ? 3 : sf == 2 ? 4 : 5;
    put_le(out, 2 | static_cast<std::uint64_t>(sf) << 2 | static_cast<std::uint64_t>(n) << 4 |
           static_cast<std::uint64_t>(comp) << (4 + wbits), hdr);
    out.insert(out.end(), body.begin(), body.end());
}

struct Seq {
    std::uint32_t ll, ml, off;
};

/** @brief Choose RLE, predefined or a fitted FSE table for one code stream; returns the mode */
int choose_table(const std::vector<std::uint8_t>& codes, int which, int max_log, Bytes& desc, const FseEnc*& enc,
                 std::unique_ptr<FseEnc>& owned) {
    const int nsym = which == 0 ? 36 : which == 1 ? 32 : 53;
    std::vector<std::uint32_t> hist(static_cast<std::size_t>(nsym), 0);

    for (std::uint8_t c : codes) {
        ++hist[c];
    }

    int distinct = 0, only = 0;

    for (int s = 0; s < nsym; ++s) {
        if (hist[static_cast<std::size_t>(s)]) {
            ++distinct;
            only = s;
        }
    }

    if (distinct == 1 && codes.size() > 2) {
        desc.push_back(static_cast<std::uint8_t>(only));
        enc = nullptr;
        return 1;
    }

    static const FseEnc pre_ll(kLLDefault, 6), pre_of(kOFDefault, 5), pre_ml(kMLDefault, 6);
    const FseEnc* pre = which == 0 ? &pre_ll : which == 1 ? &pre_of : &pre_ml;
    const double pre_cost = pre->cost(hist);

    if (codes.size() > 16) {
        const std::uint32_t total = static_cast<std::uint32_t>(codes.size());
        int log = std::min(max_log, std::max(5, highbit(total) + 1));

        while ((1 << log) < distinct) {
            ++log;
        }

        std::vector<int> norm = normalize(hist, total, log);

        while (!norm.empty() && norm.back() == 0) {
            norm.pop_back();
        }

        std::unique_ptr<FseEnc> fit(new FseEnc(norm, log));
        Bytes d;
        write_fse(d, norm, log);

        if (fit->cost(hist) + 8.0 * static_cast<double>(d.size()) < pre_cost) {
            desc.insert(desc.end(), d.begin(), d.end());
            owned = std::move(fit);
            enc = owned.get();
            return 2;
        }
    }

    enc = pre;
    return 0;
}

/** @brief A compressed block's content: literals and sequences */
void encode_block(Bytes& out, const std::uint8_t* lit, std::size_t nlit, const std::vector<Seq>& seqs, std::uint32_t rep[3]) {
    encode_literals(out, lit, nlit);
    const std::size_t n = seqs.size();

    if (n < 128) {
        out.push_back(static_cast<std::uint8_t>(n));
    } else if (n < 0x7F00) {
        out.push_back(static_cast<std::uint8_t>((n >> 8) + 128));
        out.push_back(static_cast<std::uint8_t>(n));
    } else {
        out.push_back(255);
        put_le(out, n - 0x7F00, 2);
    }

    if (n == 0) {
        return;
    }

    std::vector<std::uint8_t> llc(n), ofc(n), mlc(n);
    std::vector<std::uint32_t> ofv(n);

    for (std::size_t k = 0; k < n; ++k) {
        llc[k] = static_cast<std::uint8_t>(ll_code(seqs[k].ll));
        mlc[k] = static_cast<std::uint8_t>(ml_code(seqs[k].ml));
        ofv[k] = offset_value(rep, seqs[k].off, seqs[k].ll);
        ofc[k] = static_cast<std::uint8_t>(highbit(ofv[k]));
    }

    Bytes desc;
    const FseEnc* tl, *to, *tm;
    std::unique_ptr<FseEnc> own[3];
    const int ll_mode = choose_table(llc, 0, 9, desc, tl, own[0]);
    const int of_mode = choose_table(ofc, 1, 8, desc, to, own[1]);
    const int m_mode = choose_table(mlc, 2, 9, desc, tm, own[2]);
    out.push_back(static_cast<std::uint8_t>(ll_mode << 6 | of_mode << 4 | m_mode << 2));
    out.insert(out.end(), desc.begin(), desc.end());

    std::size_t extra_bits = 0;

    for (std::size_t k = 0; k < n; ++k) {
        extra_bits += static_cast<std::size_t>(kLLBits[llc[k]] + kMLBits[mlc[k]] + ofc[k]);
    }

    const std::size_t at = out.size();
    out.resize(at + (extra_bits + n * 26 + 64) / 8 + 16);
    BitOut bw(out.data() + at);
    auto extras = [&](std::size_t k) {      // at most 16 + 16 + 31 bits, rarely more than 30
        const int a = kLLBits[llc[k]], b = kMLBits[mlc[k]], c = ofc[k];

        if (a + b + c > 30) {
            bw.flush();
        }

        bw.add(seqs[k].ll - kLLBase[llc[k]], a);
        bw.add(seqs[k].ml - kMLBase[mlc[k]], b);

        if (a + b + c > 30) {
            bw.flush();
        }

        bw.add(ofv[k] - (1u << c), c);
        bw.flush();
    };
    // an RLE table has one state and moves without bits
    std::uint32_t sl = tl ? tl->start(llc[n - 1]) : 0, so = to ? to->start(ofc[n - 1]) : 0,
                  sm = tm ? tm->start(mlc[n - 1]) : 0;
    extras(n - 1);

    for (std::size_t k = n - 1; k-- > 0;) {     // at most 8 + 9 + 9 bits of states
        if (to) {
            so = to->step(ofc[k], so, bw);
        }

        if (tm) {
            sm = tm->step(mlc[k], sm, bw);
        }

        if (tl) {
            sl = tl->step(llc[k], sl, bw);
        }

        extras(k);
    }

    if (tm) {
        bw.add(sm, tm->log);
    }

    if (to) {
        bw.add(so, to->log);
    }

    if (tl) {
        bw.add(sl, tl->log);
    }

    out.resize(static_cast<std::size_t>(bw.finish() - out.data()));
}

struct Params {
    int depth, lazy, wlog, hlog, nice;
    int minmatch;                           ///< shorter matches are coded as literals
};

Params params(int level) {
    static const Params table[20] = {
        {1, 0, 19, 16, 32, 0},  {1, 0, 19, 16, 32, 0},  {2, 0, 20, 17, 48, 0},  {4, 1, 21, 17, 64, 0},  {8, 1, 21, 18, 64, 0},
        {16, 1, 21, 18, 96, 0}, {32, 1, 22, 19, 128, 0}, {48, 1, 22, 19, 128, 0}, {64, 1, 22, 19, 192, 0}, {96, 1, 22, 20, 256, 0},
        {128, 1, 23, 20, 256, 0}, {192, 1, 23, 20, 384, 0}, {256, 1, 23, 20, 512, 0}, {384, 1, 23, 20, 1024, 0},
        {512, 1, 23, 20, 2048, 0}, {768, 1, 23, 20, 4096, 0}, {1024, 1, 23, 20, 8192, 0}, {1536, 1, 23, 20, 16384, 0},
        {2048, 1, 23, 20, 1 << 17, 0}, {4096, 1, 23, 20, 1 << 17, 0}
    };
    Params p = table[std::min(std::max(level, 1), 19)];
    // as zstd's own levels: 4-byte matches rarely pay for their offset, and taking them keeps the
    // matcher from striding over data without useful matches (random bytes, float mantissas)
    p.minmatch = level <= 15 ? 5 : 4;
    return p;
}

/** @brief Hash-chain LZ77 over one frame's data (levels 4 and up) */
struct Matcher {
    const std::uint8_t* src;
    std::size_t n;
    Params pr;
    std::uint32_t wmask, hshift;
    std::vector<std::uint32_t> head, prev;     // positions + 1; 0 is empty
    std::size_t next_insert = 0;

    Matcher(const std::uint8_t* s, std::size_t len, const Params& p) : src(s), n(len), pr(p) {
        wmask = (1u << pr.wlog) - 1;
        hshift = 32 - static_cast<std::uint32_t>(pr.hlog);
        head.assign(std::size_t(1) << pr.hlog, 0);
        prev.assign(std::size_t(1) << pr.wlog, 0);
    }

    std::uint32_t hash(std::size_t i) const {
        return (rd32(src + i) * 2654435761u) >> hshift;
    }

    void insert_upto(std::size_t end) {
        end = std::min(end, n >= 4 ? n - 3 : 0);

        for (; next_insert < end; ++next_insert) {
            const std::uint32_t h = hash(next_insert);
            prev[next_insert & wmask] = head[h];
            head[h] = static_cast<std::uint32_t>(next_insert + 1);
        }

        next_insert = std::max(next_insert, end);
    }

    static std::size_t common(const std::uint8_t* a, const std::uint8_t* b, std::size_t maxlen) {
        std::size_t l = 0;

        while (l + 8 <= maxlen) {
            const std::uint64_t x = rd64(a + l) ^ rd64(b + l);

            if (x) {
                return l + static_cast<std::size_t>(bits::ctz64(x) >> 3);
            }

            l += 8;
        }

        while (l < maxlen && a[l] == b[l]) {
            ++l;
        }

        return l;
    }

    /** @brief The longest match at i (ending by `end`); inserts i into the chains */
    std::size_t find(std::size_t i, std::size_t end, std::uint32_t rep0, std::uint32_t& off) {
        insert_upto(i);
        std::size_t best = 0;
        const std::size_t maxlen = end - i;

        if (rep0 && rep0 <= i && rd32(src + i - rep0) == rd32(src + i)) {
            best = common(src + i, src + i - rep0, maxlen);
            off = rep0;
        }

        if (best < static_cast<std::size_t>(pr.nice) && best < maxlen) {   // else nothing can be longer
            const std::size_t wsize = std::size_t(1) << pr.wlog;
            std::uint32_t cand = head[hash(i)];

            for (int d = 0; d < pr.depth && cand; ++d) {
                const std::size_t c = cand - 1;

                if (i - c > wsize || c >= i) {
                    break;
                }

                if (src[c + best] == src[i + best] && rd32(src + c) == rd32(src + i)) {
                    const std::size_t l = common(src + i, src + c, maxlen);

                    // a longer match, or as long and nearer
                    if (l > best) {
                        best = l;
                        off = static_cast<std::uint32_t>(i - c);

                        if (l >= static_cast<std::size_t>(pr.nice) || l == maxlen) {
                            break;
                        }
                    }
                }

                const std::uint32_t nx = prev[c & wmask];

                if (nx >= cand) {
                    break;                  // the ring slot was reused: older entries are gone
                }

                cand = nx;
            }
        }

        insert_upto(i + 1);
        return best >= static_cast<std::size_t>(pr.minmatch) ? best : 0;
    }
};

/** @brief Sequences for the block [bs, be) */
void parse_block(Matcher& m, std::size_t bs, std::size_t be, std::uint32_t rep0, std::vector<Seq>& seqs, Bytes& lit) {
    seqs.clear();
    lit.clear();
    std::size_t i = bs, anchor = bs;
    const std::size_t stop = be >= 8 ? be - 8 : 0;   // keep 4-byte reads inside the block and buffer

    while (i < stop && i + 4 <= be) {
        std::uint32_t off = 0;
        std::size_t len = m.find(i, be, rep0, off);

        if (!len) {
            // the longer the run without a match, the larger the step (data with no matches goes fast)
            i += 1 + ((i - anchor) >> 8);
            continue;
        }

        for (int step = 0; step < m.pr.lazy && i + 1 < stop && len < static_cast<std::size_t>(m.pr.nice); ++step) {
            std::uint32_t off2 = 0;
            const std::size_t len2 = m.find(i + 1, be, rep0, off2);

            // a longer match one byte later pays for the extra literal and a costlier offset
            if (len2 > len + (highbit(off2 + 1) > highbit(off + 1) + 3 ? 1 : 0)) {
                ++i;
                len = len2;
                off = off2;
            } else {
                break;
            }
        }

        lit.insert(lit.end(), m.src + anchor, m.src + i);
        seqs.push_back({static_cast<std::uint32_t>(i - anchor), static_cast<std::uint32_t>(len), off});
        rep0 = off;

        i += len;
        anchor = i;
        m.insert_upto(std::min(i, stop));
    }

    lit.insert(lit.end(), m.src + anchor, m.src + be);
}

/** @brief The finders of levels 1 to 3: hash tables of the newest positions only, no chains. Level 1 looks up
 *  6 bytes; levels 2 and 3 look up 8 bytes and 5, and take the longer match */
struct QuickMatcher {
    const std::uint8_t* src;
    std::size_t n, window;
    bool two;                                       ///< both tables (levels 2 and 3)
    int lbits, sbits;
    std::unique_ptr<std::uint32_t[]> longs, shorts; // positions; 0 is also an empty entry (checked like any other)
    std::uint32_t rep0 = 1, rep1 = 4;

    QuickMatcher(const std::uint8_t* s, std::size_t len, const Params& p, bool both) : src(s), n(len),
        window(std::size_t(1) << p.wlog), two(both), lbits(both ? bits_for(15, p.wlog) : 0), sbits(bits_for(14, p.wlog)) {
        shorts = empty(sbits);

        if (two) {
            longs = empty(lbits);
        }
    }

    /** @brief Small tables stay in the processor's nearest caches: bits for frames up to 256 KiB, up to 2 more above */
    static int bits_for(int bits, int wlog) {
        return std::min(wlog, bits + std::min(2, std::max(0, wlog - 18)));
    }

    static std::unique_ptr<std::uint32_t[]> empty(int bits) {
        std::unique_ptr<std::uint32_t[]> t(new std::uint32_t[std::size_t(1) << bits]);
        std::memset(t.get(), 0, sizeof(std::uint32_t) << bits);
        return t;
    }

    std::uint32_t& long_at(std::uint64_t v) {
        return longs[static_cast<std::size_t>((v * 0xCF1BBCDCB7A56463ull) >> (64 - lbits))];
    }

    /** @brief The entry of the first 6 bytes of v, or 5 with two tables */
    std::uint32_t& short_at(std::uint64_t v) {
        return shorts[static_cast<std::size_t>(((v << (two ? 24 : 16)) * 0x9FB21C651E98DF25ull) >> (64 - sbits))];
    }

    /** @brief Sequences for the block [bs, be) */
    template <bool Two>
    void parse(std::size_t bs, std::size_t be, std::vector<Seq>& seqs, Bytes& lits) {
        seqs.clear();
        lits.resize(be - bs + 32);
        std::uint8_t* lit = lits.data();
        std::size_t i = bs ? bs : 1, anchor = bs;
        const std::size_t stop = be >= 9 ? be - 9 : 0;      // 8 bytes are read at i + 1

        while (i < stop) {
            const std::uint64_t v = rd64(src + i), v1 = rd64(src + i + 1);
            const std::uint32_t pos = static_cast<std::uint32_t>(i);
            std::size_t at = i, from = 0, len = 0;
            std::uint32_t& s = short_at(v);
            const std::size_t cs = s;
            s = pos;

            if (Two) {
                std::uint32_t& l = long_at(v);
                const std::size_t cl = l;
                l = pos;

                if (rep0 <= i && static_cast<std::uint32_t>(v1) == rd32(src + i + 1 - rep0)) {
                    at = i + 1;
                    from = at - rep0;
                    len = 4;
                } else if (i - cl <= window && rd64(src + cl) == v) {
                    from = cl;
                    len = 8;
                } else if (i - cs <= window && ((rd64(src + cs) ^ v) << 24) == 0) {
                    std::uint32_t& l1 = long_at(v1);
                    const std::size_t c1 = l1;
                    l1 = pos + 1;

                    if (i + 1 - c1 <= window && rd64(src + c1) == v1) {
                        at = i + 1;
                        from = c1;
                        len = 8;
                    } else {
                        from = cs;
                        len = 5;
                    }
                }
            } else {
                if (rep0 <= i && static_cast<std::uint32_t>(v1) == rd32(src + i + 1 - rep0)) {
                    at = i + 1;
                    from = at - rep0;
                    len = 4;
                } else if (i - cs <= window && static_cast<std::uint32_t>(v) == rd32(src + cs)) {
                    from = cs;
                    len = 4;
                }
            }

            if (!len) {
                // the longer the run without a match, the larger the step
                i += 1 + ((i - anchor) >> (Two ? 8 : 7)) + (Two ? 0 : 1);
                continue;
            }

            len += Matcher::common(src + at + len, src + from + len, be - at - len);

            while (at > anchor && from > 0 && src[at - 1] == src[from - 1]) {
                --at;
                --from;
                ++len;
            }

            const std::size_t run = at - anchor;
            copy_literals(lit, src + anchor, run, be);
            lit += run;
            const std::uint32_t off = static_cast<std::uint32_t>(at - from);
            seqs.push_back({static_cast<std::uint32_t>(run), static_cast<std::uint32_t>(len), off});

            if (off != rep0) {
                rep1 = rep0;
                rep0 = off;
            }

            i = anchor = at + len;

            if (i >= stop) {
                break;
            }

            // two positions inside the match, for later ones
            index(pos + 2);
            index(static_cast<std::uint32_t>(i - 2));

            // the offset before, right after a match (two interleaved patterns): no literals between
            while (i < stop && rep1 <= i && rd32(src + i) == rd32(src + i - rep1)) {
                const std::size_t l2 = 4 + Matcher::common(src + i + 4, src + i + 4 - rep1, be - i - 4);
                seqs.push_back({0, static_cast<std::uint32_t>(l2), rep1});
                std::swap(rep0, rep1);
                index(static_cast<std::uint32_t>(i));
                i += l2;
                anchor = i;
            }
        }

        std::memcpy(lit, src + anchor, be - anchor);
        lits.resize(static_cast<std::size_t>(lit - lits.data()) + (be - anchor));
    }

    void index(std::uint32_t i) {
        const std::uint64_t v = rd64(src + i);
        short_at(v) = i;

        if (two) {
            long_at(v) = i;
        }
    }

    /** @brief Copy a run of literals, 16 bytes at a time where the block has that many more */
    void copy_literals(std::uint8_t* to, const std::uint8_t* from, std::size_t run, std::size_t be) const {
        if (static_cast<std::size_t>(src + be - from) >= run + 16) {
            for (std::size_t k = 0; k < run; k += 16) {
                std::memcpy(to + k, from + k, 16);
            }
        } else {
            std::memcpy(to, from, run);
        }
    }
};

/** @brief One frame for n <= 2 GiB. plane > 0: the first bytes, second bytes, ... of shuffled elements follow
 *  one another in runs of that many, the first of which ends at `first`. Runs differ much in their
 *  statistics, so blocks (which have one code table each) end where runs do. */
void compress_frame(Bytes& out, const std::uint8_t* src, std::size_t n, int level, std::size_t plane, std::size_t first) {
    Params pr = params(level);
    int need = 10;

    while (need < pr.wlog && (std::size_t(1) << need) < n) {
        ++need;
    }

    pr.wlog = need;
    pr.hlog = std::min(pr.hlog, need + 1);
    const bool single = n <= (std::size_t(1) << pr.wlog);
    put_le(out, 0xFD2FB528u, 4);
    int fcs_flag;

    if (single) {
        fcs_flag = n < 256 ? 0 : n < 65536 + 256 ? 1 : 2;
    } else {
        fcs_flag = 2;
    }

    out.push_back(static_cast<std::uint8_t>(fcs_flag << 6 | (single ? 1 : 0) << 5 | 1 << 2));

    if (!single) {
        out.push_back(static_cast<std::uint8_t>((pr.wlog - 10) << 3));
    }

    put_le(out, fcs_flag == 1 ? n - 256 : n, fcs_flag == 0 ? 1 : fcs_flag == 1 ? 2 : 4);

    std::unique_ptr<Matcher> chains;
    std::unique_ptr<QuickMatcher> quick;

    if (level <= 3) {
        quick.reset(new QuickMatcher(src, n, pr, level > 1));
    } else {
        chains.reset(new Matcher(src, n, pr));
    }

    std::uint32_t rep[3] = {1, 4, 8};
    std::vector<Seq> seqs;
    Bytes lit, body;
    const std::size_t bmax = std::size_t(128) << 10;
    std::size_t cut = plane ? first : n;            // where the next run begins

    for (std::size_t bs = 0, be = 0;; bs = be) {
        if (bs == cut) {
            cut += plane;
        }

        be = std::min(std::min(n, cut), bs + bmax);
        const std::size_t size = be - bs;
        const bool last = be == n;
        const std::uint8_t* b = src + bs;

        if (size > 0 && std::all_of(b, b + size, [&](std::uint8_t x) {
        return x == b[0];
        })) {
            put_le(out, (last ? 1 : 0) | 1 << 1 | size << 3, 3);
            out.push_back(b[0]);

            if (chains) {
                chains->insert_upto(be >= 8 ? be - 8 : 0);
            }
        } else {
            std::uint32_t saved[3] = {rep[0], rep[1], rep[2]};
            body.clear();

            if (size >= 16) {
                if (chains) {
                    parse_block(*chains, bs, be, rep[0], seqs, lit);
                } else if (level > 1) {
                    quick->parse<true>(bs, be, seqs, lit);
                } else {
                    quick->parse<false>(bs, be, seqs, lit);
                }

                encode_block(body, lit.data(), lit.size(), seqs, rep);
            }

            if (size >= 16 && body.size() < size) {
                put_le(out, (last ? 1 : 0) | 2 << 1 | body.size() << 3, 3);
                out.insert(out.end(), body.begin(), body.end());
            } else {
                std::copy(saved, saved + 3, rep);   // a raw block leaves the history alone
                put_le(out, (last ? 1 : 0) | size << 3, 3);
                out.insert(out.end(), b, b + size);
            }
        }

        if (last) {
            break;
        }
    }

    put_le(out, static_cast<std::uint32_t>(xxh64(src, n)), 4);
}

} // namespace

Bytes zstd_compress(const std::uint8_t* p, std::size_t n, int level, std::size_t plane) {
    plane = plane >= 4096 && plane < n ? plane : 0; // (shorter runs do not pay for a code table each)
    // large inputs: independent frames, compressed in parallel and concatenated (a zstd stream may
    // hold any number of frames), and decoded in parallel too. A frame is n/16 bytes, at least the
    // level's match window (and 1 MiB) and at most 4 MiB (or the window): frames cut no match the
    // level could have used. The split depends on the size and level only, so the bytes do not
    // depend on the number of threads.
    const std::size_t window = std::size_t(1) << params(level).wlog;
    const std::size_t lo = std::max(std::size_t(1) << 20, window), hi = std::max(std::size_t(4) << 20, window);
    const std::size_t chunk = n > 2 * lo ? std::min(hi, std::max(lo, n / 16)) : std::size_t(1) << 31;
    const std::size_t nchunks = n == 0 ? 1 : (n + chunk - 1) / chunk;
    std::vector<Bytes> parts(nchunks);
    std::atomic<std::size_t> next{0};
    auto work = [&] {
        for (std::size_t k = next++; k < nchunks; k = next++) {
            const std::size_t at = k * chunk;
            const std::size_t len = std::min(chunk, n - std::min(n, at));
            parts[k].reserve(len / 2 + 64);
            compress_frame(parts[k], p + at, len, level, plane, plane ? plane - at % plane : 0);
        }
    };
    const std::size_t nthreads = std::min<std::size_t>(nchunks, static_cast<std::size_t>(jdai::threads()));
    fork_join(static_cast<std::size_t>(nthreads), [&](std::size_t) {
        work();
    });

    Bytes out;
    std::size_t total = 0;

    for (const Bytes& b : parts) {
        total += b.size();
    }

    out.reserve(total);

    for (const Bytes& b : parts) {
        out.insert(out.end(), b.begin(), b.end());
    }

    return out;
}

} // namespace codec
} // namespace jdai

#else // JDAI_NO_ZSTD: the codec is left out (CMake JDAI_WITH_ZSTD off, or the single header's default)

#include "jdai/value.hpp"

namespace jdai {
namespace codec {

Bytes zstd_compress(const std::uint8_t*, std::size_t, int, std::size_t) {
    throw Error("zstd is not in this build of jdai");
}

Bytes zstd_decompress(const std::uint8_t*, std::size_t, std::size_t) {
    throw Error("zstd is not in this build of jdai");
}

bool zstd_decompress_into(const std::uint8_t*, std::size_t, std::uint8_t*, std::size_t) {
    throw Error("zstd is not in this build of jdai");
}

bool zstd_decompress_into(const std::uint8_t*, std::size_t, std::uint8_t*, std::size_t, std::size_t) {
    throw Error("zstd is not in this build of jdai");
}

} // namespace codec
} // namespace jdai

#endif // JDAI_NO_ZSTD
