// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    deflate.cpp
 * @brief   DEFLATE, zlib and gzip (RFC 1950, 1951, 1952); see jdai/codec.hpp
 *
 * Inflate: a 64-bit bit buffer, a 10-bit lookup table per Huffman code with
 * the canonical decode (RFC 1951 3.2.2) for longer codes. Deflate: hash
 * chains over the whole input (32 KiB window), lazy matching by level, and
 * per block the cheapest of stored, fixed and dynamic Huffman coding with
 * length-limited codes. The block-parallel layout follows the holder's zmat
 * (mycode/zmat/src/zmatlib.c) and pyjdata (mycode/pyjdata/jdata/zlibmt.py).
 */

#include "jdai/codec.hpp"
#include "bits.hpp"
#include "threads.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

// SSE2: always there on x86-64, where MSVC does not define __SSE2__
#if defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC))
    #define JDAI_SSE2 1
    #include <emmintrin.h>
#else
    #define JDAI_SSE2 0
#endif

// 64-bit ARM, little-endian: NEON is always there
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
    #define JDAI_NEON 1
    #include <arm_neon.h>
#else
    #define JDAI_NEON 0
#endif
#include <thread>

// AVX2 Adler-32 with per-function target attributes: GCC 6+ and clang on x86-64 (GCC 4.8's intrinsics
// need -mavx2 for the whole file; with GCC 4.9 and 5, __builtin_cpu_supports leaves a shared library
// with an undefined __cpu_model, and it cannot be loaded). Included here, at file scope: the intrinsic types
// declared inside a namespace are hidden from a later <intrin.h> (MinGW) by the include guard
#if defined(__x86_64__) && (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 6))
    #define JDAI_AVX2_ADLER 1
    #include <immintrin.h>
#else
    #define JDAI_AVX2_ADLER 0
#endif

namespace jdai {
namespace codec {

namespace {

// ----------------------------------------------------------------------
// Checksums
// ----------------------------------------------------------------------

struct CrcTables {
    std::uint32_t t[8][256];

    CrcTables() {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;

            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }

            t[0][i] = c;
        }

        for (std::uint32_t i = 0; i < 256; ++i) {
            for (int s = 1; s < 8; ++s) {
                t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFF];
            }
        }
    }
};

const CrcTables& crc_tables() {
    static const CrcTables tables;
    return tables;
}

// ----------------------------------------------------------------------
// Tables of RFC 1951 section 3.2.5
// ----------------------------------------------------------------------

const std::uint16_t kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
                                    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
                                   };
const std::uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const std::uint16_t kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
                                     1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577
                                    };
const std::uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                     12, 12, 13, 13
                                    };
// the order code-length code lengths are sent in
const std::uint8_t kClOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

// ----------------------------------------------------------------------
// Inflate
// ----------------------------------------------------------------------

struct BitReader {
    const std::uint8_t* p;
    const std::uint8_t* end;
    std::uint64_t buf = 0;
    int cnt = 0;
    std::size_t over = 0;                   // bytes read past the end (as zeros)

    BitReader(const std::uint8_t* b, const std::uint8_t* e) : p(b), end(e) {}

    void refill() {
        while (cnt <= 56) {
            std::uint64_t b = 0;

            if (p < end) {
                b = *p++;
            } else if (++over > 8) {
                // more than the lookahead past the end: the data are truncated or corrupt
                throw BadData("the compressed data ends too early");
            }

            buf |= b << cnt;
            cnt += 8;
        }
    }

    /** @brief At least 8 input bytes left: top the buffer up to 56 or more bits with one load */
    void refill_fast() {
        std::uint64_t w;
        std::memcpy(&w, p, 8);
        buf |= w << cnt;           // little-endian hosts (the engine's targets)
        p += (63 - cnt) >> 3;
        cnt |= 56;
    }

    /** @brief n bits that are already in the buffer */
    std::uint32_t take(int n) {
        const std::uint32_t v = static_cast<std::uint32_t>(buf & ((std::uint64_t(1) << n) - 1));
        buf >>= n;
        cnt -= n;
        return v;
    }

    std::uint32_t bits(int n) {
        if (cnt < n) {
            refill();
        }

        const std::uint32_t v = static_cast<std::uint32_t>(buf & ((std::uint64_t(1) << n) - 1));
        buf >>= n;
        cnt -= n;
        return v;
    }

    /** @brief Bytes really consumed (whole bytes still in the buffer are given back) */
    std::size_t consumed(const std::uint8_t* start) const {
        const std::size_t taken = static_cast<std::size_t>(p - start) + over;
        return taken - static_cast<std::size_t>(cnt / 8);
    }

    /** @brief Fail when bits past the end of the input (read as zeros) were used */
    void check() const {
        if (over > static_cast<std::size_t>(cnt / 8)) {
            throw BadData("the compressed data ends too early");
        }
    }
};

struct Huffman {
    static constexpr int kFast = 10;
    std::uint16_t fast[1 << kFast];         // (length << 9) | symbol; 0 when longer than kFast
    std::uint16_t count[16];
    std::uint16_t symbol[288];

    /** @brief Canonical codes from lengths; false when the lengths over-subscribe */
    bool build(const std::uint8_t* len, int n) {
        std::memset(count, 0, sizeof count);

        for (int s = 0; s < n; ++s) {
            ++count[len[s]];
        }

        count[0] = 0;
        int left = 1;

        for (int l = 1; l < 16; ++l) {
            left = (left << 1) - count[l];

            if (left < 0) {
                return false;
            }
        }

        std::uint16_t offs[16];
        offs[1] = 0;

        for (int l = 1; l < 15; ++l) {
            offs[l + 1] = static_cast<std::uint16_t>(offs[l] + count[l]);
        }

        for (int s = 0; s < n; ++s) {
            if (len[s]) {
                symbol[offs[len[s]]++] = static_cast<std::uint16_t>(s);
            }
        }

        std::memset(fast, 0, sizeof fast);
        unsigned code = 0;
        int k = 0;

        for (int l = 1; l <= kFast; ++l) {
            for (int i = 0; i < count[l]; ++i, ++code, ++k) {
                unsigned rev = 0;

                for (int b = 0; b < l; ++b) {
                    rev |= ((code >> b) & 1u) << (l - 1 - b);
                }

                const std::uint16_t e = static_cast<std::uint16_t>((l << 9) | symbol[k]);

                for (unsigned f = rev; f < (1u << kFast); f += 1u << l) {
                    fast[f] = e;
                }
            }

            code <<= 1;
        }

        return true;
    }

    int decode(BitReader& br) const {
        if (br.cnt < 15) {
            br.refill();
        }

        return decode_ready(br);
    }

    /** @brief Decode with at least 15 bits already in the buffer */
    int decode_ready(BitReader& br) const {
        const std::uint16_t e = fast[br.buf & ((1u << kFast) - 1)];

        if (e) {
            const int l = e >> 9;
            br.buf >>= l;
            br.cnt -= l;
            return e & 0x1FF;
        }

        // longer than the table: the canonical decode, one bit at a time
        int code = 0, first = 0, index = 0;

        for (int l = 1; l < 16; ++l) {
            code |= static_cast<int>(br.buf & 1);
            br.buf >>= 1;
            --br.cnt;
            const int c = count[l];

            if (code - c < first) {
                return symbol[index + (code - first)];
            }

            index += c;
            first += c;
            first <<= 1;
            code <<= 1;
        }

        throw BadData("an invalid Huffman code");
    }
};

const Huffman& fixed_lit() {
    static const Huffman h = [] {
        Huffman t;
        std::uint8_t len[288];

        for (int s = 0; s < 288; ++s) {
            len[s] = s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8;
        }

        t.build(len, 288);
        return t;
    }();
    return h;
}

const Huffman& fixed_dist() {
    static const Huffman h = [] {
        Huffman t;
        std::uint8_t len[30];
        std::fill(len, len + 30, std::uint8_t(5));
        t.build(len, 30);
        return t;
    }();
    return h;
}

/** @brief A byte buffer for inflate output: growth leaves new bytes uninitialized (the inflater
 *  writes every byte it keeps) and moves the old ones with realloc, which large blocks do by
 *  remapping pages instead of copying them */
class Buf {
  public:
    Buf() = default;
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;

    Buf(Buf&& o) noexcept : p_(o.p_), n_(o.n_), cap_(o.cap_) {
        o.p_ = nullptr;
        o.n_ = o.cap_ = 0;
    }

    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            std::free(p_);
            p_ = o.p_;
            n_ = o.n_;
            cap_ = o.cap_;
            o.p_ = nullptr;
            o.n_ = o.cap_ = 0;
        }

        return *this;
    }

    ~Buf() {
        std::free(p_);
    }

    void resize(std::size_t m) {
        if (m > cap_) {
            void* q = std::realloc(p_, m);

            if (!q) {
                throw std::bad_alloc();
            }

            p_ = static_cast<std::uint8_t*>(q);
            cap_ = m;
        }

        n_ = m;
    }

    /** @brief Put k bytes from q before the contents */
    void prepend(const std::uint8_t* q, std::size_t k) {
        const std::size_t old = n_;
        resize(old + k);
        std::memmove(p_ + k, p_, old);
        std::memcpy(p_, q, k);
    }

    /** @brief Drop the first k bytes */
    void drop_front(std::size_t k) {
        std::memmove(p_, p_ + k, n_ - k);
        n_ -= k;
    }

    void release() {
        std::free(p_);
        p_ = nullptr;
        n_ = cap_ = 0;
    }

    std::uint8_t* data() {
        return p_;
    }

    const std::uint8_t* data() const {
        return p_;
    }

    std::size_t size() const {
        return n_;
    }

    bool empty() const {
        return n_ == 0;
    }

    std::uint8_t& operator[](std::size_t i) {
        return p_[i];
    }

    const std::uint8_t* begin() const {
        return p_;
    }

    const std::uint8_t* end() const {
        return p_ + n_;
    }

  private:
    std::uint8_t* p_ = nullptr;
    std::size_t n_ = 0, cap_ = 0;
};

struct Inflater {
    BitReader br;
    Buf out;
    std::size_t pos = 0;
    std::size_t limit;
    // speculative segments (inflate_raw_parallel): stop at the first full-flush boundary (an
    // empty, non-final stored block) whose input offset from `origin` is at least `stop`
    const std::uint8_t* origin = nullptr;
    std::size_t stop = SIZE_MAX;
    std::size_t stopped_at = SIZE_MAX;      // that boundary's offset, when the run stopped there

    Inflater(const BitReader& b, Buf o, std::size_t at, std::size_t lim) : br(b), out(std::move(o)), pos(at), limit(lim) {}

    void room(std::size_t extra) {
        if (pos + extra > out.size()) {
            std::size_t want = std::max<std::size_t>(out.size() * 2, pos + extra + 4096);

            if (limit && want > limit + 258) {
                want = limit + 258;

                if (pos + extra > want) {
                    throw BadData("the decompressed data exceed the size limit");
                }
            }

            out.resize(want);
        }
    }

    void stored() {
        // drop to a byte boundary, then give back whole buffered bytes
        br.buf >>= br.cnt % 8;
        br.cnt -= br.cnt % 8;
        std::uint32_t len = br.bits(16);
        const std::uint32_t nlen = br.bits(16);

        if ((len ^ 0xFFFFu) != nlen) {
            throw BadData("a stored block's length check failed");
        }

        room(len);

        // bytes still in the bit buffer first, then straight from the input
        while (len > 0 && br.cnt >= 8) {
            out[pos++] = static_cast<std::uint8_t>(br.bits(8));
            --len;
        }

        br.check();

        if (len > static_cast<std::size_t>(br.end - br.p)) {
            throw BadData("the compressed data ends too early");
        }

        if (len > 0) {
            // the buffer is empty here, but a fast refill may have left the following input
            // bytes above its count; those are copied directly below, so they must go
            br.buf = 0;
        }

        std::memcpy(out.data() + pos, br.p, len);
        br.p += len;
        pos += len;
    }

    /** @brief Copy len bytes from dst back (the regions may overlap when dst < len) */
    static void copy_match(std::uint8_t* o, std::size_t dst, std::size_t len) {
        const std::uint8_t* from = o - dst;

        if (dst >= 8) {
            // whole 8-byte steps: the source never overlaps the part being written
            std::size_t k = 0;

            for (; k + 8 <= len; k += 8) {
                std::memcpy(o + k, from + k, 8);
            }

            for (; k < len; ++k) {
                o[k] = from[k];
            }
        } else if (dst == 1) {
            std::memset(o, from[0], len);   // a run of one byte (shuffled small integers make many)
        } else {
            // a period of 2..7 bytes: 8-byte stores of the repeated pattern, a whole number of
            // periods apart, then the rest byte by byte
            std::uint8_t pat[8];

            for (std::size_t i = 0; i < 8; ++i) {
                pat[i] = from[i % dst];
            }

            const std::size_t step = (8 / dst) * dst;
            std::size_t k = 0;

            for (; k + 8 <= len; k += step) {
                std::memcpy(o + k, pat, 8);
            }

            for (; k < len; ++k) {
                o[k] = from[k];
            }
        }
    }

    /** @brief copy_match for the fast loop, which has room for 320 bytes: whole 16- or 8-byte
     *  steps that may write up to 15 bytes past len (later output overwrites them) */
    static void copy_match_wide(std::uint8_t* o, std::size_t dst, std::size_t len) {
        const std::uint8_t* from = o - dst;
        std::size_t k = 0;

        if (dst >= 16) {
            for (; k < len; k += 16) {
                std::memcpy(o + k, from + k, 16);
            }
        } else if (dst >= 8) {
            for (; k < len; k += 8) {
                std::memcpy(o + k, from + k, 8);
            }
        } else {
            // a period of 1..7 bytes: the pattern repeated over 16 bytes, stored a whole number
            // of periods apart
            std::uint8_t pat[16];

            if (dst == 1) {
                std::memset(pat, from[0], 16);
            } else {
                for (std::size_t i = 0; i < 16; ++i) {
                    pat[i] = i < dst ? from[i] : pat[i - dst];
                }
            }

            const std::size_t step = dst == 1 ? 16 : (16 / dst) * dst;

            for (; k < len; k += step) {
                std::memcpy(o + k, pat, 16);
            }
        }
    }

    /**
     * @brief The fast loop: while 8 input bytes and 258 output bytes remain, one refill gives
     * the 48 bits a length/distance pair can need, so no symbol checks the buffers; false at
     * the end of the block, true when the slow loop must take over
     */
    bool codes_fast(const Huffman& lit, const Huffman& dist) {
        // one refill holds 56 bits: literals while 15 bits remain (at most 56 of them), then
        // at most one match of 258, so 320 bytes of room cover a pass
        // the bit state and position in locals: the output's byte stores could alias the
        // members, which would keep them in memory
        std::uint8_t* const o = out.data();
        BitReader b = br;
        const std::size_t osize = out.size();
        std::size_t ps = pos;

        while (b.end - b.p >= 8 && ps + 320 <= osize) {
            b.refill_fast();
            int s = lit.decode_ready(b);

            while (s < 256) {
                o[ps++] = static_cast<std::uint8_t>(s);

                if (b.cnt < 15) {
                    break;
                }

                s = lit.decode_ready(b);
            }

            if (s < 256) {
                continue;
            }

            if (s == 256) {
                br = b;
                pos = ps;
                return false;
            }

            if (s > 285) {
                throw BadData("an invalid length symbol");
            }

            // a length after literals may find fewer than the 48 bits a pair needs
            if (b.cnt < 48) {
                if (b.end - b.p >= 8) {
                    b.refill_fast();
                } else {
                    b.refill();
                }
            }

            const int li = s - 257;
            const std::size_t len = kLenBase[li] + b.take(kLenExtra[li]);
            const int d = dist.decode_ready(b);

            if (d > 29) {
                throw BadData("an invalid distance symbol");
            }

            const std::size_t dst = kDistBase[d] + b.take(kDistExtra[d]);

            if (dst > ps) {
                throw BadData("a distance before the start of the data");
            }

            copy_match_wide(o + ps, dst, len);
            ps += len;
        }

        br = b;
        pos = ps;
        return true;
    }

    void codes(const Huffman& lit, const Huffman& dist) {
        for (;;) {
            if (!codes_fast(lit, dist)) {
                return;
            }

            const int s = lit.decode(br);

            if (s < 256) {
                room(1);
                out[pos++] = static_cast<std::uint8_t>(s);
                continue;
            }

            if (s == 256) {
                return;
            }

            if (s > 285) {
                throw BadData("an invalid length symbol");
            }

            const int li = s - 257;
            const std::size_t len = kLenBase[li] + br.bits(kLenExtra[li]);
            const int d = dist.decode(br);

            if (d > 29) {
                throw BadData("an invalid distance symbol");
            }

            const std::size_t dst = kDistBase[d] + br.bits(kDistExtra[d]);

            if (dst > pos) {
                throw BadData("a distance before the start of the data");
            }

            room(len);
            copy_match(out.data() + pos, dst, len);
            pos += len;
        }
    }

    void dynamic() {
        const int nlit = static_cast<int>(br.bits(5)) + 257;
        const int ndist = static_cast<int>(br.bits(5)) + 1;
        const int ncl = static_cast<int>(br.bits(4)) + 4;

        if (nlit > 286 || ndist > 30) {
            throw BadData("too many Huffman codes");
        }

        std::uint8_t cl[19] = {};

        for (int k = 0; k < ncl; ++k) {
            cl[kClOrder[k]] = static_cast<std::uint8_t>(br.bits(3));
        }

        Huffman clh;

        if (!clh.build(cl, 19)) {
            throw BadData("an invalid code-length code");
        }

        std::uint8_t len[320] = {};
        int k = 0;

        while (k < nlit + ndist) {
            const int s = clh.decode(br);

            if (s < 16) {
                len[k++] = static_cast<std::uint8_t>(s);
                continue;
            }

            int rep;
            std::uint8_t v = 0;

            if (s == 16) {
                if (k == 0) {
                    throw BadData("a repeat with nothing before it");
                }

                v = len[k - 1];
                rep = 3 + static_cast<int>(br.bits(2));
            } else if (s == 17) {
                rep = 3 + static_cast<int>(br.bits(3));
            } else {
                rep = 11 + static_cast<int>(br.bits(7));
            }

            if (k + rep > nlit + ndist) {
                throw BadData("code lengths run past their count");
            }

            while (rep--) {
                len[k++] = v;
            }
        }

        if (len[256] == 0) {
            throw BadData("a block without an end code");
        }

        Huffman lit, dist;

        if (!lit.build(len, nlit) || !dist.build(len + nlit, ndist)) {
            throw BadData("invalid Huffman code lengths");
        }

        codes(lit, dist);
    }

    void run() {
        bool last = false;

        while (!last) {
            last = br.bits(1) != 0;
            const std::uint32_t type = br.bits(2);

            if (type == 0) {
                const std::size_t before = pos;
                stored();

                if (!last && pos == before && origin && br.consumed(origin) >= stop) {
                    br.check();
                    stopped_at = br.consumed(origin);
                    break;
                }
            } else if (type == 1) {
                codes(fixed_lit(), fixed_dist());
            } else if (type == 2) {
                dynamic();
            } else {
                throw BadData("an invalid block type");
            }

            br.check();
        }

        out.resize(pos);
    }
};

// ----------------------------------------------------------------------
// Deflate
// ----------------------------------------------------------------------

struct BitWriter {
    Bytes& out;
    std::uint64_t buf = 0;
    int cnt = 0;

    explicit BitWriter(Bytes& o) : out(o) {}

    void put(std::uint32_t v, int n) {
        buf |= static_cast<std::uint64_t>(v) << cnt;
        cnt += n;

        if (cnt >= 32) {
            // four whole bytes at once (fewer than 64 bits ever wait in the buffer)
            const std::size_t at = out.size();
            out.resize(at + 4);
            const std::uint32_t w = static_cast<std::uint32_t>(buf);
            std::memcpy(out.data() + at, &w, 4);
            buf >>= 32;
            cnt -= 32;
        }
    }

    /** @brief Whole bytes out of the buffer (before a byte-aligned write or at the end) */
    void drain() {
        while (cnt >= 8) {
            out.push_back(static_cast<std::uint8_t>(buf));
            buf >>= 8;
            cnt -= 8;
        }
    }

    void align() {
        drain();

        if (cnt > 0) {
            put(0, 8 - cnt);
            drain();
        }
    }
};

/** @brief Huffman code lengths (at most `limit` bits) for the frequencies */
void code_lengths(const std::uint32_t* freq, int n, int limit, std::uint8_t* len) {
    std::fill(len, len + n, std::uint8_t(0));
    std::vector<int> used;

    for (int s = 0; s < n; ++s) {
        if (freq[s]) {
            used.push_back(s);
        }
    }

    if (used.empty()) {
        return;
    }

    if (used.size() == 1) {
        len[used[0]] = 1;
        return;
    }

    // Huffman's algorithm with two queues over the sorted leaves
    std::sort(used.begin(), used.end(), [&](int a, int b) {
        return freq[a] < freq[b] || (freq[a] == freq[b] && a < b);
    });
    const int m = static_cast<int>(used.size());
    std::vector<std::uint64_t> weight(2 * m);
    std::vector<int> parent(2 * m, -1);

    for (int i = 0; i < m; ++i) {
        weight[i] = freq[used[i]];
    }

    int leaf = 0, node = m, next = m;

    auto take = [&]() {
        if (leaf < m && (node >= next || weight[leaf] <= weight[node])) {
            return leaf++;
        }

        return node++;
    };

    for (; next < 2 * m - 1; ++next) {
        const int a = take(), b = take();
        weight[next] = weight[a] + weight[b];
        parent[a] = parent[b] = next;
    }

    std::vector<int> depth(2 * m - 1, 0);

    for (int i = 2 * m - 3; i >= 0; --i) {
        depth[i] = depth[parent[i]] + 1;
    }

    // cap the lengths, then lengthen the least frequent codes until the Kraft sum fits
    std::int64_t kraft = 0;

    for (int i = 0; i < m; ++i) {
        const int d = std::min(depth[i], limit);
        len[used[i]] = static_cast<std::uint8_t>(d);
        kraft += std::int64_t(1) << (limit - d);
    }

    const std::int64_t cap = std::int64_t(1) << limit;

    while (kraft > cap) {
        // the least frequent symbol not yet at the limit
        for (int i = 0; i < m; ++i) {
            std::uint8_t& l = len[used[i]];

            if (l < limit) {
                kraft -= std::int64_t(1) << (limit - l - 1);
                ++l;
                break;
            }
        }
    }

    // spend any slack on the most frequent codes
    for (int i = m - 1; i >= 0 && kraft < cap; --i) {
        std::uint8_t& l = len[used[i]];

        while (l > 1 && kraft + (std::int64_t(1) << (limit - l)) <= cap) {
            kraft += std::int64_t(1) << (limit - l);
            --l;
        }
    }
}

/** @brief Canonical codes, bit-reversed for writing least significant bit first */
void canonical(const std::uint8_t* len, int n, std::uint16_t* code) {
    std::uint16_t count[16] = {}, nextc[16] = {};

    for (int s = 0; s < n; ++s) {
        ++count[len[s]];
    }

    count[0] = 0;
    std::uint16_t c = 0;

    for (int l = 1; l < 16; ++l) {
        c = static_cast<std::uint16_t>((c + count[l - 1]) << 1);
        nextc[l] = c;
    }

    for (int s = 0; s < n; ++s) {
        const int l = len[s];

        if (!l) {
            code[s] = 0;
            continue;
        }

        const std::uint16_t v = nextc[l]++;
        std::uint16_t rev = 0;

        for (int b = 0; b < l; ++b) {
            rev = static_cast<std::uint16_t>(rev | (((v >> b) & 1u) << (l - 1 - b)));
        }

        code[s] = rev;
    }
}

int len_code(int len) {
    int k = 0;

    while (k < 28 && kLenBase[k + 1] <= len) {
        ++k;
    }

    return k;
}

int dist_code(int dist) {
    int k = 0;

    while (k < 29 && kDistBase[k + 1] <= dist) {
        ++k;
    }

    return k;
}

struct LevelParams {
    int chain, lazy, nice, good;            // good: a match this long cuts the lazy search to a quarter
    int skip;                               // after 2^skip bytes without a match, search every 2nd byte, ...; 0: every byte
};

// skip: data without matches (noise, float mantissas, compressed bytes) is searched ever more
// sparsely, as LZ4 and zstd do; a match puts the search back on every byte, so data with matches
// compress as before. Levels 8 and 9 search every byte.
const LevelParams kLevels[10] = {{0, 0, 0, 0, 0}, {4, 0, 8, 4, 5}, {8, 0, 16, 4, 5}, {16, 0, 32, 4, 6}, {16, 4, 16, 4, 6}, {32, 16, 32, 8, 7},
    {128, 16, 128, 8, 7}, {256, 32, 128, 8, 8}, {1024, 128, 258, 32, 0}, {4096, 258, 258, 32, 0}
};

struct Symbol {
    std::uint16_t len;                      // 0: a literal
    std::uint16_t dist_or_lit;
};

struct Deflater {
    const std::uint8_t* in;
    std::size_t n;
    LevelParams lp;
    int min_match = 3;
    BitWriter bw;
    std::vector<std::int32_t> head, prev;
    std::vector<Symbol> syms;
    std::size_t block_start = 0;

    static constexpr int kHashBits = 16;
    static constexpr std::size_t kWindow = 32768;

    Deflater(const std::uint8_t* p, std::size_t len, int level, Bytes& out)
        : in(p), n(len), lp(kLevels[level < 1 ? 1 : (level > 9 ? 9 : level)]), bw{out}, head(1 << kHashBits, -1), prev(kWindow, -1) {
        syms.reserve(16384);
    }

    // four bytes hashed (three-byte matches are not looked for: far fewer false candidates)
    std::uint32_t hash(std::size_t i) const {
        std::uint32_t v;
        std::memcpy(&v, in + i, 4);
        return (v * 2654435761u) >> (32 - kHashBits);
    }

    void insert(std::size_t i) {
        if (i + 3 < n) {
            const std::uint32_t h = hash(i);
            prev[i & (kWindow - 1)] = head[h];
            head[h] = static_cast<std::int32_t>(i);
        }
    }

    /** @brief The longest match for position i (length 0 when below 3) */
    int longest(std::size_t i, int& dist, int min_len, int chain_limit = 0) const {
        if (i + 3 >= n) {
            return 0;
        }

        const int maxlen = static_cast<int>(std::min<std::size_t>(258, n - i));

        if (min_len >= maxlen) {
            return 0;                       // nothing longer fits before the end of the input
        }

        int best = min_len;
        int chain = chain_limit > 0 ? chain_limit : lp.chain;
        std::int32_t c = head[hash(i)];

        while (c >= 0 && chain-- > 0 && i - static_cast<std::size_t>(c) <= kWindow) {
            const std::uint8_t* a = in + c;
            const std::uint8_t* b = in + i;

            if (a[best] == b[best] && a[0] == b[0] && a[1] == b[1]) {
                int l = 2;

                while (l + 8 <= maxlen) {
                    std::uint64_t x, y;
                    std::memcpy(&x, a + l, 8);
                    std::memcpy(&y, b + l, 8);

                    if (x != y) {
                        l += bits::ctz64(x ^ y) / 8;
                        goto measured;
                    }

                    l += 8;
                }

                while (l < maxlen && a[l] == b[l]) {
                    ++l;
                }

measured:
                l = std::min(l, maxlen);

                if (l > best) {
                    best = l;
                    dist = static_cast<int>(i - static_cast<std::size_t>(c));

                    if (l >= lp.nice || l >= maxlen) {
                        break;              // good enough, or as long as the input allows
                    }
                }
            }

            const std::int32_t nx = prev[static_cast<std::size_t>(c) & (kWindow - 1)];

            if (nx >= c) {
                break;                      // the slot was reused by a newer position
            }

            c = nx;
        }

        return best > min_len ? best : 0;
    }

    void flush_block(std::size_t end, bool last) {
        std::uint32_t lf[286] = {}, df[30] = {};

        for (const Symbol& s : syms) {
            if (s.len == 0) {
                ++lf[s.dist_or_lit];
            } else {
                ++lf[257 + len_code(s.len)];
                ++df[dist_code(s.dist_or_lit)];
            }
        }

        lf[256] = 1;
        std::uint8_t ll[286], dl[30];
        code_lengths(lf, 286, 15, ll);
        code_lengths(df, 30, 15, dl);

        int nlit = 286, ndist = 30;

        while (nlit > 257 && ll[nlit - 1] == 0) {
            --nlit;
        }

        while (ndist > 1 && dl[ndist - 1] == 0) {
            --ndist;
        }

        // the code-length sequence, run-length coded
        std::vector<std::uint8_t> seq(ll, ll + nlit);
        seq.insert(seq.end(), dl, dl + ndist);
        std::vector<std::pair<std::uint8_t, std::uint8_t>> rl;   // symbol, extra value

        for (std::size_t i = 0; i < seq.size();) {
            std::size_t r = 1;

            while (i + r < seq.size() && seq[i + r] == seq[i]) {
                ++r;
            }

            if (seq[i] == 0 && r >= 3) {
                const std::size_t t = std::min<std::size_t>(r, 138);
                rl.emplace_back(t >= 11 ? 18 : 17, static_cast<std::uint8_t>(t >= 11 ? t - 11 : t - 3));
                i += t;
            } else if (seq[i] != 0 && r >= 4) {
                rl.emplace_back(seq[i], 0);
                const std::size_t t = std::min<std::size_t>(r - 1, 6);
                rl.emplace_back(16, static_cast<std::uint8_t>(t - 3));
                i += 1 + t;
            } else {
                rl.emplace_back(seq[i], 0);
                ++i;
            }
        }

        std::uint32_t cf[19] = {};

        for (const auto& e : rl) {
            ++cf[e.first];
        }

        std::uint8_t cl[19];
        code_lengths(cf, 19, 7, cl);
        int ncl = 19;

        while (ncl > 4 && cl[kClOrder[ncl - 1]] == 0) {
            --ncl;
        }

        // costs in bits of the three ways to send the block
        std::uint64_t dyn = 3 + 14 + 3 * static_cast<std::uint64_t>(ncl), fix = 3;

        for (const auto& e : rl) {
            dyn += cl[e.first] + (e.first == 16 ? 2 : e.first == 17 ? 3 : e.first == 18 ? 7 : 0);
        }

        for (int s = 0; s < 286; ++s) {
            const int extra = s > 256 ? kLenExtra[s - 257] : 0;
            dyn += static_cast<std::uint64_t>(lf[s]) * (ll[s] + extra);
            fix += static_cast<std::uint64_t>(lf[s]) * ((s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8) + extra);
        }

        for (int d = 0; d < 30; ++d) {
            dyn += static_cast<std::uint64_t>(df[d]) * (dl[d] + kDistExtra[d]);
            fix += static_cast<std::uint64_t>(df[d]) * (5 + kDistExtra[d]);
        }

        const std::size_t raw = end - block_start;
        const std::uint64_t stored = 3 + 7 + 32 + 8 * static_cast<std::uint64_t>(raw) + 40 * (raw / 65535);

        if (stored <= std::min(dyn, fix)) {
            write_stored(in + block_start, raw, last);
        } else if (fix <= dyn) {
            // all 288 fixed lengths: symbols 286 and 287 are never sent, but they count
            // among the 8-bit codes and so shift the 9-bit ones (RFC 1951 3.2.6)
            std::uint8_t fl[288], fd[30];

            for (int s = 0; s < 288; ++s) {
                fl[s] = static_cast<std::uint8_t>(s < 144 ? 8 : s < 256 ? 9 : s < 280 ? 7 : 8);
            }

            std::fill(fd, fd + 30, std::uint8_t(5));
            bw.put(last ? 1 : 0, 1);
            bw.put(1, 2);
            write_symbols(fl, fd, 288);
        } else {
            bw.put(last ? 1 : 0, 1);
            bw.put(2, 2);
            bw.put(static_cast<std::uint32_t>(nlit - 257), 5);
            bw.put(static_cast<std::uint32_t>(ndist - 1), 5);
            bw.put(static_cast<std::uint32_t>(ncl - 4), 4);

            for (int k = 0; k < ncl; ++k) {
                bw.put(cl[kClOrder[k]], 3);
            }

            std::uint16_t cc[19];
            canonical(cl, 19, cc);

            for (const auto& e : rl) {
                bw.put(cc[e.first], cl[e.first]);

                if (e.first == 16) {
                    bw.put(e.second, 2);
                } else if (e.first == 17) {
                    bw.put(e.second, 3);
                } else if (e.first == 18) {
                    bw.put(e.second, 7);
                }
            }

            write_symbols(ll, dl, 286);
        }

        syms.clear();
        block_start = end;
    }

    void write_symbols(const std::uint8_t* ll, const std::uint8_t* dl, int nlit) {
        std::uint16_t lc[288], dc[30];
        canonical(ll, nlit, lc);
        canonical(dl, 30, dc);

        for (const Symbol& s : syms) {
            if (s.len == 0) {
                bw.put(lc[s.dist_or_lit], ll[s.dist_or_lit]);
                continue;
            }

            const int li = len_code(s.len);
            bw.put(lc[257 + li], ll[257 + li]);
            bw.put(static_cast<std::uint32_t>(s.len - kLenBase[li]), kLenExtra[li]);
            const int di = dist_code(s.dist_or_lit);
            bw.put(dc[di], dl[di]);
            bw.put(static_cast<std::uint32_t>(s.dist_or_lit - kDistBase[di]), kDistExtra[di]);
        }

        bw.put(lc[256], ll[256]);
    }

    void write_stored(const std::uint8_t* p, std::size_t len, bool last) {
        do {
            const std::size_t k = std::min<std::size_t>(len, 65535);
            const bool fin = last && k == len;
            bw.put(fin ? 1 : 0, 1);
            bw.put(0, 2);
            bw.align();
            bw.put(static_cast<std::uint32_t>(k), 16);
            bw.put(static_cast<std::uint32_t>(k ^ 0xFFFF), 16);
            bw.drain();
            bw.out.insert(bw.out.end(), p, p + k);
            p += k;
            len -= k;
        } while (len > 0);
    }

    void run(bool final) {
        std::size_t i = 0, anchor = 0;     // anchor: where the last match ended
        bool closed = false;                // the final block is out

        while (i < n) {
            if (lp.skip && i - anchor >= (std::size_t(1) << lp.skip)) {
                // a long stretch without matches: these bytes go out as literals unsearched
                const std::size_t step = std::min<std::size_t>((i - anchor) >> lp.skip, 64);

                for (std::size_t k = 1; k < step && i + 1 < n; ++k) {
                    syms.push_back({0, in[i]});
                    ++i;
                }
            }

            int dist = 0;
            int len = longest(i, dist, 2);

            if (len < min_match) {
                len = 0;
            }

            // lazy matching: a longer match one byte later wins
            if (len >= 3 && len < lp.lazy && i + 1 < n) {
                insert(i);
                int d2 = 0;
                int l2 = longest(i + 1, d2, len, len >= lp.good ? std::max(1, lp.chain / 4) : 0);

                if (l2 < min_match) {
                    l2 = 0;
                }

                if (l2 > len) {
                    syms.push_back({0, in[i]});
                    ++i;
                    len = l2;
                    dist = d2;
                } else {
                    // position i is in the hash already
                    syms.push_back({static_cast<std::uint16_t>(len), static_cast<std::uint16_t>(dist)});

                    for (int k = 1; k < len; ++k) {
                        insert(i + k);
                    }

                    i += static_cast<std::size_t>(len);
                    anchor = i;
                    goto next;
                }
            }

            if (len >= 3) {
                syms.push_back({static_cast<std::uint16_t>(len), static_cast<std::uint16_t>(dist)});

                for (int k = 0; k < len; ++k) {
                    insert(i + k);
                }

                i += static_cast<std::size_t>(len);
                anchor = i;
            } else {
                syms.push_back({0, in[i]});
                insert(i);
                ++i;
            }

next:

            if (syms.size() >= 16000) {
                closed = final && i >= n;
                flush_block(i, closed);
            }
        }

        // the last block (unless a full buffer at the very end already was it: a second final
        // block after it would be read as the checksum)
        if (!closed) {
            if (!syms.empty() || block_start < n || n == 0) {
                flush_block(n, final);
            } else if (final) {
                write_stored(in + n, 0, true);
            }
        }

        if (!final) {
            write_stored(in + n, 0, false);   // a full flush: an empty stored block, byte-aligned
        }

        bw.align();
    }
};

void put_be32(Bytes& o, std::uint32_t v) {
    for (int s = 24; s >= 0; s -= 8) {
        o.push_back(static_cast<std::uint8_t>(v >> s));
    }
}

void put_le32(Bytes& o, std::uint32_t v) {
    for (int s = 0; s < 32; s += 8) {
        o.push_back(static_cast<std::uint8_t>(v >> s));
    }
}

/** @brief The deflated body: one block per thread-sized slice, full flushes between */
void parallel_body(const std::uint8_t* p, std::size_t n, const ParallelOptions& o, Bytes& out) {
    // blocks of payload/16, from 1 MiB to 4 MiB, unless set (as jdai's zstd frames): about one per
    // thread for large payloads, while each block's cold start (no 32 KiB history) stays a small
    // share of it; the split depends on the size alone, so the stream does not depend on the
    // number of threads
    const std::size_t bs = std::max<std::size_t>(o.blocksize ? o.blocksize : std::min<std::size_t>(std::size_t(4) << 20, std::max<std::size_t>(std::size_t(1) << 20, n / 16)), 65536);
    const std::size_t nblocks = n ? (n + bs - 1) / bs : 1;
    int nthread = o.nthread > 0 ? o.nthread : jdai::threads();
    nthread = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nthread), nblocks));

    if (nblocks == 1) {
        deflate_raw(p, n, o.level, true, out, o.filtered ? 6 : 3);
        return;
    }

    std::vector<Bytes> parts(nblocks);
    std::atomic<std::size_t> next{0};
    auto work = [&]() {
        for (std::size_t b; (b = next++) < nblocks;) {
            const std::size_t start = b * bs, len = std::min(bs, n - start);
            deflate_raw(p + start, len, o.level, b + 1 == nblocks, parts[b], o.filtered ? 6 : 3);
        }
    };
    fork_join(static_cast<std::size_t>(nthread), [&](std::size_t) {
        work();
    });

    for (const Bytes& b : parts) {
        out.insert(out.end(), b.begin(), b.end());
    }
}

} // namespace

std::uint32_t crc32(const std::uint8_t* p, std::size_t n, std::uint32_t crc) {
    const CrcTables& T = crc_tables();
    crc = ~crc;

    while (n >= 8) {
        std::uint32_t a, b;
        std::memcpy(&a, p, 4);
        std::memcpy(&b, p + 4, 4);
        a ^= crc;
        crc = T.t[7][a & 0xFF] ^ T.t[6][(a >> 8) & 0xFF] ^ T.t[5][(a >> 16) & 0xFF] ^ T.t[4][a >> 24] ^
              T.t[3][b & 0xFF] ^ T.t[2][(b >> 8) & 0xFF] ^ T.t[1][(b >> 16) & 0xFF] ^ T.t[0][b >> 24];
        p += 8;
        n -= 8;
    }

    while (n--) {
        crc = T.t[0][(crc ^ *p++) & 0xFF] ^ (crc >> 8);
    }

    return ~crc;
}

#if JDAI_AVX2_ADLER

__attribute__((target("avx2"))) static std::uint64_t hsum32_avx2(__m256i v) {
    __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
    x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
    return static_cast<std::uint64_t>(static_cast<std::uint32_t>(_mm_cvtsi128_si32(x)));
}

/**
 * @brief Adler-32 over whole 32-byte blocks with AVX2 (the bytes after the last block are left to
 * the caller): per block, A gains the byte sum, and B gains 32 times A as it was before the
 * block plus the bytes weighted 32..1. Over K blocks that is B += 32 A K + 32 S + W, where S
 * adds up, for each block, the byte sums of the blocks before it, and W the weighted sums.
 * Lanes are reduced modulo 65521 every 173 blocks (5536 bytes), before they can overflow.
 */
__attribute__((target("avx2"))) static std::uint32_t adler32_blocks_avx2(const std::uint8_t* p, std::size_t blocks, std::uint32_t adler) {
    std::uint64_t a = adler & 0xFFFF, b = adler >> 16;
    const __m256i weights = _mm256_setr_epi8(32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
                            9, 8, 7, 6, 5, 4, 3, 2, 1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i zero = _mm256_setzero_si256();

    while (blocks > 0) {
        const std::size_t k = std::min<std::size_t>(blocks, 173);
        blocks -= k;
        __m256i va = zero, vw = zero, vs = zero;

        for (std::size_t i = 0; i < k; ++i) {
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
            vs = _mm256_add_epi32(vs, va);
            va = _mm256_add_epi32(va, _mm256_sad_epu8(d, zero));
            vw = _mm256_add_epi32(vw, _mm256_madd_epi16(_mm256_maddubs_epi16(d, weights), ones16));
            p += 32;
        }

        const std::uint64_t sa = hsum32_avx2(va), sw = hsum32_avx2(vw), ss = hsum32_avx2(vs);
        b = (b + 32 * a * k + 32 * ss + sw) % 65521;
        a = (a + sa) % 65521;
    }

    return static_cast<std::uint32_t>((b << 16) | a);
}

static bool have_avx2() {
    static const bool yes = __builtin_cpu_supports("avx2");
    return yes;
}
#endif

static std::uint32_t adler32_scalar(const std::uint8_t* p, std::size_t n, std::uint32_t adler);

std::uint32_t adler32(const std::uint8_t* p, std::size_t n, std::uint32_t adler) {
#if JDAI_AVX2_ADLER

    if (n >= 64 && have_avx2()) {
        const std::size_t blocks = n / 32;
        adler = adler32_blocks_avx2(p, blocks, adler);
        p += blocks * 32;
        n -= blocks * 32;
    }

#endif

    return adler32_scalar(p, n, adler);
}

static std::uint32_t adler32_scalar(const std::uint8_t* p, std::size_t n, std::uint32_t adler) {
    std::uint32_t a = adler & 0xFFFF, b = adler >> 16;

    while (n > 0) {
        const std::size_t k = std::min<std::size_t>(n, 5552);   // sums stay below 2^32
        std::size_t i = 0;

        // 16 bytes at a time: b gains 16 a plus the bytes weighted by how many sums each
        // enters (16 for the first ... 1 for the last), a gains their sum; both loops vectorize
        for (; i + 16 <= k; i += 16) {
            std::uint32_t s = 0, w = 0;

            for (int j = 0; j < 16; ++j) {
                s += p[i + j];
                w += static_cast<std::uint32_t>(16 - j) * p[i + j];
            }

            b += 16 * a + w;
            a += s;
        }

        for (; i < k; ++i) {
            a += p[i];
            b += a;
        }

        a %= 65521;
        b %= 65521;
        p += k;
        n -= k;
    }

    return (b << 16) | a;
}

std::uint32_t adler32_combine(std::uint32_t a1, std::uint32_t a2, std::size_t len2) {
    // for data X then Y (Y of length L): A = A1 + A2 - 1, B = B1 + B2 + L (A1 - 1), modulo 65521
    const std::uint64_t m = 65521;
    const std::uint64_t A1 = a1 & 0xFFFF, B1 = a1 >> 16, A2 = a2 & 0xFFFF, B2 = a2 >> 16;
    const std::uint64_t A = (A1 + A2 + m - 1) % m;
    const std::uint64_t B = (B1 + B2 + (static_cast<std::uint64_t>(len2 % m) * ((A1 + m - 1) % m)) % m) % m;
    return static_cast<std::uint32_t>((B << 16) | A);
}

std::uint32_t adler32_parallel(const std::uint8_t* p, std::size_t n, int nthread) {
    const std::size_t piece = std::size_t(4) << 20;
    const std::size_t pieces = (n + piece - 1) / piece;

    if (pieces <= 1) {
        return adler32(p, n, 1);
    }

    std::vector<std::uint32_t> part(pieces);
    std::atomic<std::size_t> next{0};
    auto work = [&] {
        for (std::size_t k; (k = next++) < pieces;) {
            part[k] = adler32(p + k * piece, std::min(piece, n - k * piece), 1);
        }
    };
    const std::size_t nt = std::min<std::size_t>(pieces, nthread > 0 ? static_cast<std::size_t>(nthread) : static_cast<std::size_t>(jdai::threads()));
    fork_join(static_cast<std::size_t>(nt), [&](std::size_t) {
        work();
    });

    std::uint32_t a = part[0];

    for (std::size_t k = 1; k < pieces; ++k) {
        a = adler32_combine(a, part[k], std::min(piece, n - k * piece));
    }

    return a;
}

namespace {

template <typename F>
void on_threads(std::size_t items, F&& body, std::size_t bytes = 0) {
    std::atomic<std::size_t> next{0};
    auto work = [&] {
        for (std::size_t k; (k = next++) < items;) {
            body(k);
        }
    };
    // a thread per 1 MB of work at most: starting threads costs more than a small copy
    const std::size_t by_size = bytes ? std::max<std::size_t>(1, bytes >> 20) : items;
    const std::size_t nt = std::min<std::size_t>({items, by_size, static_cast<std::size_t>(jdai::threads())});
    fork_join(static_cast<std::size_t>(nt), [&](std::size_t) {
        work();
    });
}

/** @brief Serial inflate from input offset `at`, after the output already in `history` */
Buf inflate_from(const std::uint8_t* p, std::size_t n, std::size_t at, Buf history, std::size_t* consumed,
                 std::size_t limit) {
    Inflater f{BitReader{p + at, p + n}, std::move(history), 0, limit};
    f.pos = f.out.size();
    f.out.resize(std::min<std::size_t>(limit ? limit : SIZE_MAX, f.pos + std::max<std::size_t>((n - at) * 4, 4096)));
    f.run();

    if (consumed) {
        *consumed = at + f.br.consumed(p + at);
    }

    return std::move(f.out);
}

/**
 * @brief Inflate in parallel where block boundaries can be proven (the holder's zlibmt design:
 * streams deflated in independent blocks, each ended by a full flush, the empty stored block
 * 00 00 FF FF). Each share of the input is inflated speculatively from just after the first
 * such mark in it, with no history, up to the first boundary at or past the next start. A
 * start counts only when the proven inflate before it ends exactly there; the speculative
 * inflate refused any back-reference before its own start, so its output is what a serial
 * inflate would give. Anything not proven is inflated serially from the last proven point,
 * with its history, so every stream decodes correctly.
 */
std::atomic<std::size_t> g_parallel_min{std::size_t(4) << 20};

/** @brief The output of a stream inflated in proven parallel segments, then serially */
struct Pieces {
    std::vector<Buf> parts;               // in order; their concatenation is the output
    std::vector<std::uint32_t> sums;        // when filled: each part's adler32 (from 1)
    std::size_t consumed = 0;               // input bytes the deflate stream took
    std::size_t total = 0;
};

Pieces inflate_pieces(const std::uint8_t* p, std::size_t n, std::size_t limit, std::size_t expected) {
    Pieces r;
    const std::size_t threads = static_cast<std::size_t>(jdai::threads());
    const std::size_t share = std::max<std::size_t>(g_parallel_min / 4, 256);
    // split when the input is large, or when the output is known to be (2 MB decoded)
    const bool big = n >= g_parallel_min || (expected >= (std::size_t(2) << 20) && n >= 4 * 256);

    if (threads <= 1 || !big || n < 4 * std::min<std::size_t>(share, std::max<std::size_t>(n / 64, 256))) {
        r.parts.push_back(inflate_from(p, n, 0, Buf(), &r.consumed, limit));
        r.total = r.parts[0].size();
        return r;
    }

    // candidate starts: just after the first 00 00 FF FF in each share
    const std::size_t ns = std::max<std::size_t>(2, std::min(n / std::min<std::size_t>(share, std::max<std::size_t>(n / 64, 256)), threads * 4));
    // each share's first mark, found on threads (memchr is vectorized), then kept in order
    std::vector<std::size_t> found(ns, SIZE_MAX);
    on_threads(ns - 1, [&](std::size_t j1) {
        const std::size_t j = j1 + 1, from = j * (n / ns), to = std::min(n, (j + 1) * (n / ns));
        // (memmem is not in MSVC's C library)
        const std::uint8_t* q = p + from;
        const std::uint8_t* const end = p + to;

        while (end - q >= 4) {
            q = static_cast<const std::uint8_t*>(std::memchr(q, 0, static_cast<std::size_t>(end - q) - 3));

            if (!q) {
                break;
            }

            if (q[1] == 0 && q[2] == 0xFF && q[3] == 0xFF) {
                found[j] = static_cast<std::size_t>(q - p) + 4;
                break;
            }

            ++q;
        }
    });
    std::vector<std::size_t> starts{0};

    for (std::size_t j = 1; j < ns; ++j) {
        if (found[j] < n && found[j] > starts.back()) {
            starts.push_back(found[j]);
        }
    }

    struct Seg {
        Buf out;
        std::size_t end = 0;                // input offset where it stopped (or the stream ended)
        std::uint32_t sum = 1;              // adler32 of out, taken while it is in cache
        bool ok = false, final = false;
    };

    std::vector<Seg> segs(starts.size());

    std::atomic<std::size_t> next{0};

    const std::size_t guess = expected ? expected / starts.size() + 65536 : (n / starts.size()) * 4;

    auto work = [&]() {
        for (std::size_t j; (j = next++) < segs.size();) {
            Seg& g = segs[j];

            try {
                Inflater f{BitReader{p + starts[j], p + n}, Buf(), 0, limit};
                f.out.resize(std::max<std::size_t>(std::min<std::size_t>(limit ? limit : SIZE_MAX, guess), 4096));
                f.origin = p;
                f.stop = j + 1 < starts.size() ? starts[j + 1] : SIZE_MAX;
                f.run();
                g.final = f.stopped_at == SIZE_MAX;
                g.end = g.final ? starts[j] + f.br.consumed(p + starts[j]) : f.stopped_at;
                g.out = std::move(f.out);
                g.sum = adler32(g.out.data(), g.out.size(), 1);
                g.ok = true;
            } catch (const BadData&) {
                g.ok = false;     // a chance mark, or a back-reference into earlier data
            }
        }
    };

    fork_join(static_cast<std::size_t>(std::min(threads, segs.size())), [&](std::size_t) {
        work();
    });

    // chain the proven segments in order; where the chain breaks (a chance mark, a segment that
    // failed), inflate serially from there, with history, only up to the first block boundary at
    // or past the next segment that decoded, and go on chaining from there
    std::size_t at = 0;

    auto add = [&](Buf && b, std::uint32_t sum) {
        r.total += b.size();

        if (limit && r.total > limit) {
            throw BadData("the decompressed data exceed the size limit");
        }

        r.parts.push_back(std::move(b));
        r.sums.push_back(sum);
    };

    for (;;) {
        // a proven segment that starts where the output so far ends
        const std::size_t j = static_cast<std::size_t>(std::lower_bound(starts.begin(), starts.end(), at) - starts.begin());

        if (j < starts.size() && starts[j] == at && segs[j].ok) {
            Seg& g = segs[j];
            at = g.end;
            add(std::move(g.out), g.sum);

            if (g.final) {
                r.consumed = at;
                return r;
            }

            continue;
        }

        // serially to the first boundary at or past the next segment that decoded
        std::size_t next = j < starts.size() && starts[j] == at ? j + 1 : j;

        while (next < starts.size() && !segs[next].ok) {
            ++next;
        }

        const std::size_t target = next < starts.size() ? starts[next] : SIZE_MAX;
        Buf history;

        for (std::size_t k = r.parts.size(); k-- > 0 && history.size() < 32768;) {
            const Buf& b = r.parts[k];
            const std::size_t take = std::min(b.size(), 32768 - history.size());
            history.prepend(b.end() - take, take);
        }

        const std::size_t hlen = history.size();
        Inflater f{BitReader{p + at, p + n}, std::move(history), 0, limit ? limit - std::min(limit, r.total) + hlen : 0};
        f.pos = hlen;
        const std::size_t span = (target == SIZE_MAX ? n : target) - at;
        f.out.resize(std::min<std::size_t>(limit ? limit + hlen : SIZE_MAX, hlen + std::max<std::size_t>(span * 4, 4096)));
        f.origin = p;
        f.stop = target;
        f.run();
        const bool final = f.stopped_at == SIZE_MAX;
        const std::size_t end = final ? at + f.br.consumed(p + at) : f.stopped_at;
        Buf tail = std::move(f.out);
        tail.drop_front(hlen);
        const std::uint32_t sum = adler32(tail.data(), tail.size(), 1);
        add(std::move(tail), sum);
        at = end;

        if (final) {
            r.consumed = at;
            return r;
        }
    }
}

Bytes inflate_raw_parallel(const std::uint8_t* p, std::size_t n, std::size_t* consumed, std::size_t limit) {
    Pieces r = inflate_pieces(p, n, limit, 0);

    if (consumed) {
        *consumed = r.consumed;
    }

    Bytes all;
    all.reserve(r.total);

    for (const Buf& b : r.parts) {
        all.insert(all.end(), b.begin(), b.end());
    }

    return all;
}

} // namespace

Bytes inflate_raw(const std::uint8_t* p, std::size_t n, std::size_t* consumed, std::size_t limit) {
    return inflate_raw_parallel(p, n, consumed, limit);
}

std::size_t set_parallel_inflate_min(std::size_t bytes) {
    return g_parallel_min.exchange(bytes);
}

void deflate_raw(const std::uint8_t* p, std::size_t n, int level, bool final, Bytes& out, int min_match) {
    if (level <= 0) {
        Deflater d(p, n, 1, out);
        d.write_stored(p, n, final);

        if (!final) {
            d.write_stored(p + n, 0, false);
        }

        return;
    }

    Deflater d(p, n, level, out);
    d.min_match = std::max(3, min_match);
    d.run(final);
}

namespace {

#if JDAI_SSE2 || JDAI_NEON
#if JDAI_SSE2
typedef __m128i Bytes16;

inline Bytes16 load16(const std::uint8_t* p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

inline void store16(std::uint8_t* p, Bytes16 x) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), x);
}

/** @brief lo, hi: the bytes of a and b taken in turn, the first and the last 16 of them */
inline void zip16(Bytes16 a, Bytes16 b, Bytes16& lo, Bytes16& hi) {
    lo = _mm_unpacklo_epi8(a, b);
    hi = _mm_unpackhi_epi8(a, b);
}
#else
typedef uint8x16_t Bytes16;

inline Bytes16 load16(const std::uint8_t* p) {
    return vld1q_u8(p);
}

inline void store16(std::uint8_t* p, Bytes16 x) {
    vst1q_u8(p, x);
}

inline void zip16(Bytes16 a, Bytes16 b, Bytes16& lo, Bytes16& hi) {
    const uint8x16x2_t z = vzipq_u8(a, b);
    lo = z.val[0];
    hi = z.val[1];
}
#endif

/** @brief Shuffle the elements i to end of ES (2, 4 or 8) bytes, 16 at a time; returns the first
 *  element not done. Byte b of element u is at u * ES + b: taking the bytes of the two halves of the
 *  ES registers in turn moves the top bit of that address to the bottom, so that after four rounds
 *  the four bits of u are the low ones, b * 16 + u */
template <std::size_t ES>
std::size_t shuffle_run(const std::uint8_t* src, std::uint8_t* dst, std::size_t count, std::size_t i, std::size_t end) {
    const std::size_t half = ES / 2;

    for (; i + 16 <= end; i += 16) {
        Bytes16 x[ES], y[ES];

        for (std::size_t k = 0; k < ES; ++k) {
            x[k] = load16(src + i * ES + k * 16);
        }

        for (int round = 0; round < 2; ++round) {
            for (std::size_t k = 0; k < half; ++k) {
                zip16(x[k], x[k + half], y[2 * k], y[2 * k + 1]);
            }

            for (std::size_t k = 0; k < half; ++k) {
                zip16(y[k], y[k + half], x[2 * k], x[2 * k + 1]);
            }
        }

        for (std::size_t k = 0; k < ES; ++k) {
            store16(dst + k * count + i, x[k]);
        }
    }

    return i;
}
#endif

} // namespace

void shuffle_bytes(const std::uint8_t* src, std::uint8_t* dst, std::size_t count, std::size_t es) {
    // byte b of element i goes to b * count + i; elements in ranges, one range per task
    const std::size_t range = std::size_t(1) << 16, ranges = (count + range - 1) / range;
    on_threads(ranges, [&](std::size_t r) {
        const std::size_t i1 = std::min(count, r * range + range);
        std::size_t i0 = r * range;

#if JDAI_SSE2 || JDAI_NEON

        if (es == 8) {
            i0 = shuffle_run<8>(src, dst, count, i0, i1);
        } else if (es == 4) {
            i0 = shuffle_run<4>(src, dst, count, i0, i1);
        } else if (es == 2) {
            i0 = shuffle_run<2>(src, dst, count, i0, i1);
        }

#endif

        for (std::size_t b = 0; b < es; ++b) {
            std::uint8_t* d = dst + b * count;

            for (std::size_t i = i0; i < i1; ++i) {
                d[i] = src[i * es + b];
            }
        }
    }, count * es);
}

namespace {

/** @brief Unshuffle run elements of es bytes: byte b of element u comes from planes[b][u] (an
 *  8x16, 4x16 or 2x16 byte transpose per 16 elements for the common sizes) */
void unshuffle_run(const std::uint8_t* const* planes, std::uint8_t* d, std::size_t run, std::size_t es) {
    std::size_t u = 0;
#if JDAI_SSE2
    auto ld = [&](std::size_t b) {
        return _mm_loadu_si128(reinterpret_cast<const __m128i*>(planes[b] + u));
    };
    auto st = [&](std::size_t at, __m128i x) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(d + u * es + at * 16), x);
    };

    if (es == 8) {
        for (; u + 16 <= run; u += 16) {
            const __m128i a0 = ld(0), a1 = ld(1), a2 = ld(2), a3 = ld(3), a4 = ld(4), a5 = ld(5), a6 = ld(6), a7 = ld(7);
            const __m128i p01l = _mm_unpacklo_epi8(a0, a1), p01h = _mm_unpackhi_epi8(a0, a1);
            const __m128i p23l = _mm_unpacklo_epi8(a2, a3), p23h = _mm_unpackhi_epi8(a2, a3);
            const __m128i p45l = _mm_unpacklo_epi8(a4, a5), p45h = _mm_unpackhi_epi8(a4, a5);
            const __m128i p67l = _mm_unpacklo_epi8(a6, a7), p67h = _mm_unpackhi_epi8(a6, a7);
            // 4-byte halves of elements 0-3, 4-7, 8-11, 12-15
            const __m128i l0 = _mm_unpacklo_epi16(p01l, p23l), l1 = _mm_unpackhi_epi16(p01l, p23l);
            const __m128i l2 = _mm_unpacklo_epi16(p01h, p23h), l3 = _mm_unpackhi_epi16(p01h, p23h);
            const __m128i h0 = _mm_unpacklo_epi16(p45l, p67l), h1 = _mm_unpackhi_epi16(p45l, p67l);
            const __m128i h2 = _mm_unpacklo_epi16(p45h, p67h), h3 = _mm_unpackhi_epi16(p45h, p67h);
            st(0, _mm_unpacklo_epi32(l0, h0));
            st(1, _mm_unpackhi_epi32(l0, h0));
            st(2, _mm_unpacklo_epi32(l1, h1));
            st(3, _mm_unpackhi_epi32(l1, h1));
            st(4, _mm_unpacklo_epi32(l2, h2));
            st(5, _mm_unpackhi_epi32(l2, h2));
            st(6, _mm_unpacklo_epi32(l3, h3));
            st(7, _mm_unpackhi_epi32(l3, h3));
        }
    } else if (es == 4) {
        for (; u + 16 <= run; u += 16) {
            const __m128i a0 = ld(0), a1 = ld(1), a2 = ld(2), a3 = ld(3);
            const __m128i p01l = _mm_unpacklo_epi8(a0, a1), p01h = _mm_unpackhi_epi8(a0, a1);
            const __m128i p23l = _mm_unpacklo_epi8(a2, a3), p23h = _mm_unpackhi_epi8(a2, a3);
            st(0, _mm_unpacklo_epi16(p01l, p23l));
            st(1, _mm_unpackhi_epi16(p01l, p23l));
            st(2, _mm_unpacklo_epi16(p01h, p23h));
            st(3, _mm_unpackhi_epi16(p01h, p23h));
        }
    } else if (es == 2) {
        for (; u + 16 <= run; u += 16) {
            const __m128i a0 = ld(0), a1 = ld(1);
            st(0, _mm_unpacklo_epi8(a0, a1));
            st(1, _mm_unpackhi_epi8(a0, a1));
        }
    }

#endif

    for (; u < run; ++u) {
        for (std::size_t b = 0; b < es; ++b) {
            d[u * es + b] = planes[b][u];
        }
    }
}

} // namespace

void unshuffle_planes(const std::uint8_t* const* planes, std::uint8_t* dst, std::size_t run, std::size_t es) {
    unshuffle_run(planes, dst, run, es);
}

void unshuffle_bytes(const std::uint8_t* src, std::uint8_t* dst, std::size_t count, std::size_t es) {
    const std::size_t range = std::size_t(1) << 16, ranges = (count + range - 1) / range;
    on_threads(ranges, [&](std::size_t r) {
        const std::size_t i0 = r * range, i1 = std::min(count, i0 + range);

        std::vector<const std::uint8_t*> planes(es);

        for (std::size_t b = 0; b < es; ++b) {
            planes[b] = src + b * count + i0;
        }

        unshuffle_run(planes.data(), dst + i0 * es, i1 - i0, es);
    }, count * es);
}

std::size_t zlibmt_block_bytes(std::size_t payload) {
    // payload/16, at least 256 KiB and at most 4 MiB: set by the payload alone, so the stream is the
    // same on every machine and for any number of threads (docs/spec/pmat.md 4.2)
    return std::min<std::size_t>(std::size_t(4) << 20, std::max<std::size_t>(std::size_t(256) << 10, payload / 16));
}

Bytes zlib_compress(const std::uint8_t* p, std::size_t n, const ParallelOptions& o) {
    Bytes out;
    out.reserve(n / 2 + 64);
    const int lv = o.level;
    out.push_back(0x78);
    const std::uint8_t flevel = static_cast<std::uint8_t>(lv <= 1 ? 0 : lv <= 5 ? 1 : lv == 6 ? 2 : 3);
    std::uint8_t flg = static_cast<std::uint8_t>(flevel << 6);
    flg = static_cast<std::uint8_t>(flg + (31 - ((0x78 << 8) | flg) % 31) % 31);
    out.push_back(flg);
    parallel_body(p, n, o, out);
    put_be32(out, adler32_parallel(p, n, o.nthread));
    return out;
}

bool zlib_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size) {
    return zlib_decompress_into(p, n, dst, size, 0);
}

bool zlib_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size, std::size_t shuffle) {
    if (n < 6 || (p[0] & 0x0F) != 8 || (p[0] >> 4) > 7 || ((p[0] << 8) | p[1]) % 31 != 0) {
        throw BadData("not a zlib stream");
    }

    if (p[1] & 0x20) {
        throw BadData("zlib streams with a preset dictionary are not supported");
    }

    Pieces r = inflate_pieces(p + 2, n - 2, size, size);

    if (r.total != size) {
        return false;
    }

    if (2 + r.consumed + 4 > n) {
        throw BadData("the zlib stream has no checksum");
    }

    // each piece copied into place and summed on its own thread; the sums combined in order
    std::vector<std::size_t> offset(r.parts.size(), 0), len(r.parts.size(), 0);

    for (std::size_t k = 0; k < r.parts.size(); ++k) {
        len[k] = r.parts[k].size();
        offset[k] = k ? offset[k - 1] + len[k - 1] : 0;
    }

    std::vector<std::uint32_t> sums(r.parts.size());

    if (shuffle > 1) {
        // checksums per piece, then the unshuffle by element ranges: each task gathers its
        // elements' bytes from every plane (wherever the pieces hold them) and writes the range
        // once, while it is in cache
        on_threads(r.parts.size(), [&](std::size_t k) {
            sums[k] = r.sums.size() == r.parts.size() ? r.sums[k] : adler32(r.parts[k].data(), r.parts[k].size(), 1);
        }, r.sums.size() == r.parts.size() ? 1 : size);
        const std::size_t count = size / shuffle, range = std::size_t(1) << 16;
        on_threads((count + range - 1) / range, [&](std::size_t t) {
            const std::size_t i0 = t * range, i1 = std::min(count, i0 + range);

            // where each plane's bytes for elements [i, i + run) lie: piece k[b] from q[b]
            std::vector<std::size_t> q(shuffle), k(shuffle);
            std::vector<const std::uint8_t*> planes(shuffle);

            for (std::size_t b = 0; b < shuffle; ++b) {
                q[b] = b * count + i0;
                k[b] = static_cast<std::size_t>(std::upper_bound(offset.begin(), offset.end(), q[b]) - offset.begin()) - 1;
            }

            for (std::size_t i = i0; i < i1;) {
                std::size_t run = i1 - i;

                for (std::size_t b = 0; b < shuffle; ++b) {
                    while (q[b] - offset[k[b]] >= len[k[b]]) {
                        ++k[b];     // past this piece (or an empty one)
                    }

                    run = std::min(run, len[k[b]] - (q[b] - offset[k[b]]));
                    planes[b] = r.parts[k[b]].data() + (q[b] - offset[k[b]]);
                }

                unshuffle_run(planes.data(), dst + i * shuffle, run, shuffle);
                i += run;

                for (std::size_t b = 0; b < shuffle; ++b) {
                    q[b] += run;
                }
            }
        }, size);
    } else {
        std::atomic<std::size_t> next{0};
        auto work = [&] {
            for (std::size_t k; (k = next++) < r.parts.size();) {
                const Buf& b = r.parts[k];

                if (!b.empty()) {
                    std::memcpy(dst + offset[k], b.data(), b.size());
                }

                sums[k] = r.sums.size() == r.parts.size() ? r.sums[k] : adler32(b.data(), b.size(), 1);
                r.parts[k].release();
            }
        };
        const std::size_t nt = std::min<std::size_t>(r.parts.size(), static_cast<std::size_t>(jdai::threads()));
        fork_join(static_cast<std::size_t>(nt), [&](std::size_t) {
            work();
        });
    }

    std::uint32_t a = sums.empty() ? 1 : sums[0];

    for (std::size_t k = 1; k < sums.size(); ++k) {
        a = adler32_combine(a, sums[k], len[k]);
    }

    const std::uint8_t* t = p + 2 + r.consumed;
    const std::uint32_t want = (std::uint32_t(t[0]) << 24) | (t[1] << 16) | (t[2] << 8) | t[3];

    if (a != want) {
        throw BadData("the zlib checksum does not match");
    }

    return true;
}

Bytes zlib_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    if (n < 6 || (p[0] & 0x0F) != 8 || (p[0] >> 4) > 7 || ((p[0] << 8) | p[1]) % 31 != 0) {
        throw BadData("not a zlib stream");
    }

    if (p[1] & 0x20) {
        throw BadData("zlib streams with a preset dictionary are not supported");
    }

    std::size_t used = 0;
    Bytes out = inflate_raw(p + 2, n - 2, &used, limit);

    if (2 + used + 4 > n) {
        throw BadData("the zlib stream has no checksum");
    }

    const std::uint8_t* t = p + 2 + used;
    const std::uint32_t want = (std::uint32_t(t[0]) << 24) | (t[1] << 16) | (t[2] << 8) | t[3];

    if (adler32_parallel(out.data(), out.size(), 0) != want) {
        throw BadData("the zlib checksum does not match");
    }

    return out;
}

Bytes gzip_compress(const std::uint8_t* p, std::size_t n, const ParallelOptions& o) {
    Bytes out{0x1F, 0x8B, 8, 0, 0, 0, 0, 0, static_cast<std::uint8_t>(o.level >= 9 ? 2 : o.level <= 1 ? 4 : 0), 3};
    out.reserve(n / 2 + 64);
    parallel_body(p, n, o, out);
    put_le32(out, crc32(p, n));
    put_le32(out, static_cast<std::uint32_t>(n));
    return out;
}

Bytes gzip_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    Bytes all;
    std::size_t at = 0;

    do {
        if (n - at < 18 || p[at] != 0x1F || p[at + 1] != 0x8B || p[at + 2] != 8) {
            throw BadData("not a gzip stream");
        }

        const std::uint8_t flg = p[at + 3];
        std::size_t q = at + 10;
        auto need = [&](std::size_t k) {
            if (q + k > n) {
                throw BadData("the gzip header is truncated");
            }
        };

        if (flg & 4) {
            need(2);
            q += 2 + (p[q] | (p[q + 1] << 8));
        }

        for (int f : {
                    8, 16
                }) {
            if (flg & f) {
                while (need(1), p[q++] != 0) {
                }
            }
        }

        if (flg & 2) {
            q += 2;
        }

        need(0);
        std::size_t used = 0;
        Bytes part = inflate_raw(p + q, n - q, &used, limit ? limit - std::min(limit, all.size()) : 0);
        q += used;
        need(8);
        const std::uint32_t crc = p[q] | (p[q + 1] << 8) | (p[q + 2] << 16) | (std::uint32_t(p[q + 3]) << 24);
        const std::uint32_t size = p[q + 4] | (p[q + 5] << 8) | (p[q + 6] << 16) | (std::uint32_t(p[q + 7]) << 24);

        if (crc32(part.data(), part.size()) != crc || static_cast<std::uint32_t>(part.size()) != size) {
            throw BadData("the gzip checksum or size does not match");
        }

        all.insert(all.end(), part.begin(), part.end());
        at = q + 8;
    } while (at < n);

    return all;
}

} // namespace codec
} // namespace jdai
