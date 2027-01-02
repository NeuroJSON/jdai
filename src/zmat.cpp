// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    zmat.cpp
 * @brief   base64 and the zmat method table: one entry point per direction, by method name
 *
 * The method names, defaults and empty-input rule follow the holder's zmat toolbox, so that
 * compressed JData payloads (_ArrayZipType_) written by jsonlab, pyjdata and jdai agree.
 */

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "jdai/codec.hpp"

namespace jdai {
namespace codec {

namespace {

const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/** @brief Each byte's 6-bit value, -1 outside the alphabet ('=' included) */
struct B64Values {
    signed char v[256];

    B64Values() {
        std::memset(v, -1, sizeof(v));

        for (int k = 0; k < 64; ++k) {
            v[static_cast<unsigned char>(kB64[k])] = static_cast<signed char>(k);
        }
    }
};

const signed char* b64val() {
    static const B64Values t;
    return t.v;
}

/** @brief Encode whole triples of p[0..3*ntri) into d (4*ntri characters): mima_native's loop */
inline void encode_triples(const std::uint8_t* p, std::size_t ntri, char* d) {
    for (std::size_t t = 0; t < ntri; ++t, p += 3) {
        const std::uint32_t v = (static_cast<std::uint32_t>(p[0]) << 16) | (static_cast<std::uint32_t>(p[1]) << 8) | p[2];
        *d++ = kB64[v >> 18];
        *d++ = kB64[(v >> 12) & 63];
        *d++ = kB64[(v >> 6) & 63];
        *d++ = kB64[v & 63];
    }
}

enum DecodeStatus { kOk = 0, kOther = 1, kPadding = 2, kLength = 3 };

/** @brief Decode base64 of the alphabet and '=' only (length a multiple of 4) into out:
 *  mima_native's loop, in one pass; kOther at the first byte outside the alphabet */
int decode_clean(const unsigned char* s, std::size_t n, Bytes& out) {
    if (n == 0 || n % 4) {
        return kLength;
    }

    const signed char* table = b64val();
    const std::size_t pad = s[n - 1] == '=' ? (s[n - 2] == '=' ? 2 : 1) : 0;
    out.resize(n / 4 * 3 - pad);
    std::uint8_t* d = out.data();
    const std::size_t body = n - 4;

    for (std::size_t i = 0; i < body; i += 4) {
        const int q0 = table[s[i]], q1 = table[s[i + 1]], q2 = table[s[i + 2]], q3 = table[s[i + 3]];

        if ((q0 | q1 | q2 | q3) < 0) {
            return s[i] == '=' || s[i + 1] == '=' || s[i + 2] == '=' || s[i + 3] == '=' ? kPadding : kOther;
        }

        const std::uint32_t v = (static_cast<std::uint32_t>(q0) << 18) | (static_cast<std::uint32_t>(q1) << 12) |
                                (static_cast<std::uint32_t>(q2) << 6) | static_cast<std::uint32_t>(q3);
        d[0] = static_cast<std::uint8_t>(v >> 16);
        d[1] = static_cast<std::uint8_t>(v >> 8);
        d[2] = static_cast<std::uint8_t>(v);
        d += 3;
    }

    int q[4];

    for (int k = 0; k < 4; ++k) {
        const unsigned char c = s[body + k];
        q[k] = c == '=' && k >= 4 - static_cast<int>(pad) ? 0 : table[c];

        if (q[k] < 0) {
            return c == '=' ? kPadding : kOther;
        }
    }

    const std::uint32_t v = (static_cast<std::uint32_t>(q[0]) << 18) | (static_cast<std::uint32_t>(q[1]) << 12) |
                            (static_cast<std::uint32_t>(q[2]) << 6) | static_cast<std::uint32_t>(q[3]);
    const std::uint8_t bytes[3] = {static_cast<std::uint8_t>(v >> 16), static_cast<std::uint8_t>(v >> 8), static_cast<std::uint8_t>(v)};

    for (std::size_t k = 0; k < 3 - pad; ++k) {
        d[k] = bytes[k];
    }

    return kOk;
}

[[noreturn]] void decode_error(int st) {
    throw BadData(st == kPadding ? "base64: padding before the end" : "base64: the encoded length is not a multiple of 4");
}

const char* const kKnown[] = {"zlib", "gzip", "base64", "identity", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd", "labelac", "slabelac"};

int pick(int level, int def, int maxlevel) {
    return level > 0 ? std::min(level, maxlevel) : def;
}

/** @brief Whether a known method's code is in this build (JDAI_NO_LZMA, JDAI_NO_LZ4, JDAI_NO_LABELAC, JDAI_NO_ZSTD) */
bool built_in(const char* m) {
#ifdef JDAI_NO_LZMA

    if (!std::strcmp(m, "lzma") || !std::strcmp(m, "lzip") || !std::strcmp(m, "xz")) {
        return false;
    }

#endif
#ifdef JDAI_NO_LZ4

    if (!std::strcmp(m, "lz4") || !std::strcmp(m, "lz4hc")) {
        return false;
    }

#endif
#ifdef JDAI_NO_LABELAC

    if (!std::strcmp(m, "labelac") || !std::strcmp(m, "slabelac")) {
        return false;
    }

#endif
#ifdef JDAI_NO_ZSTD

    if (!std::strcmp(m, "zstd")) {
        return false;
    }

#endif
    (void)m;
    return true;
}

bool known(const char* m) {
    for (std::size_t k = 0; k < sizeof(kKnown) / sizeof(kKnown[0]); ++k) {
        if (std::strcmp(m, kKnown[k]) == 0) {
            return true;
        }
    }

    return false;
}

void check(const std::string& m) {
    if (has_method(m.c_str())) {
        return;
    }

    if (known(m.c_str())) {
        throw std::invalid_argument("the " + m + " codec is not in this build of jdai");
    }

    if (m.compare(0, 6, "blosc2") == 0) {
        throw std::invalid_argument("the " + m + " codec is not supported");
    }

    throw std::invalid_argument("unknown compression method '" + m + "'");
}

} // namespace

std::size_t base64_encode_bound(std::size_t n, int mode) {
    const std::size_t nchar = (n + 2) / 3 * 4;
    return nchar + (mode > 1 ? nchar / 72 + 1 : 0);
}

std::size_t base64_encode_into(const std::uint8_t* in, std::size_t n, char* dst, int mode) {
    const std::size_t ntri = n / 3, tail = n % 3;
    const std::size_t nchar = (n + 2) / 3 * 4;
    char* d = dst;

    // mode 2 and 3: a newline after every 72 characters (18 triples); mode 3 also ends with one
    if (mode > 1) {
        std::size_t t = 0;

        for (; t + 18 <= ntri; t += 18) {
            encode_triples(in + 3 * t, 18, d);
            d += 72;
            *d++ = '\n';
        }

        encode_triples(in + 3 * t, ntri - t, d);
        d += 4 * (ntri - t);
    } else {
        encode_triples(in, ntri, d);
        d += 4 * ntri;
    }

    if (tail) {
        const std::uint8_t* p = in + 3 * ntri;
        const std::uint32_t v = (static_cast<std::uint32_t>(p[0]) << 16) | (tail > 1 ? static_cast<std::uint32_t>(p[1]) << 8 : 0);
        *d++ = kB64[(v >> 18) & 63];
        *d++ = kB64[(v >> 12) & 63];
        *d++ = tail > 1 ? kB64[(v >> 6) & 63] : '=';
        *d++ = '=';

        // zmat ends a line the tail completes with a newline only in mode 3
        if (mode > 2 && nchar % 72 == 0) {
            *d++ = '\n';
        }
    }

    if (mode > 2 && nchar % 72) {
        *d++ = '\n';
    }

    return static_cast<std::size_t>(d - dst);
}

Bytes base64_encode(const std::uint8_t* in, std::size_t n, int mode) {
    Bytes o(base64_encode_bound(n, mode));
    o.resize(base64_encode_into(in, n, reinterpret_cast<char*>(o.data()), mode));
    return o;
}

void base64_decode_into(const std::uint8_t* in, std::size_t n, Bytes& out) {
    int st = decode_clean(in, n, out);

    if (st == kOk) {
        return;
    }

    if (st == kPadding) {
        decode_error(st);
    }

    // characters outside the alphabet (line breaks, spaces, ...) are skipped, as zmat does
    const signed char* val = b64val();
    Bytes q;
    q.reserve(n);

    for (std::size_t k = 0; k < n; ++k) {
        if (val[in[k]] >= 0 || in[k] == '=') {
            q.push_back(in[k]);
        }
    }

    st = decode_clean(q.data(), q.size(), out);

    if (st != kOk) {
        decode_error(st == kOther ? kPadding : st);
    }
}

Bytes base64_decode(const std::uint8_t* in, std::size_t n) {
    Bytes out;
    base64_decode_into(in, n, out);
    return out;
}

bool has_method(const char* method) {
    return known(method) && built_in(method);
}

int lz4_level(const std::string& method, int level) {
    return method == "lz4" ? std::min(level, 0) : level > 0 ? level : 8;
}

Bytes compress(const char* method, const std::uint8_t* p, std::size_t n, int level, const CodecOptions& o) {
    const std::string m(method);
    check(m);

    // empty data stays empty, in both directions and for every method (as the zmat toolbox does)
    if (n == 0) {
        return Bytes();
    }

    if (m == "zlib" || m == "gzip") {
        ParallelOptions po;
        po.level = pick(level, 6, 9);
        po.nthread = o.nthread;
        po.blocksize = o.blocksize;
        return m == "zlib" ? zlib_compress(p, n, po) : gzip_compress(p, n, po);
    }

    if (m == "base64") {
        return base64_encode(p, n, level > 0 ? level : 1);
    }

    if (m == "identity") {
        return Bytes(p, p + n);             // the bytes as they are (JData: no compression)
    }

    if (m == "lz4" || m == "lz4hc") {
        return lz4_compress(p, n, lz4_level(m, level));
    }

    if (m == "lzma") {
        return lzma_compress(p, n, pick(level, 5, 9));
    }

    if (m == "lzip") {
        return lzip_compress(p, n, pick(level, 5, 9));
    }

    if (m == "xz") {
        return xz_compress(p, n, pick(level, 5, 9), o.nthread > 0 ? o.nthread : 1);
    }

    if (m == "labelac") {
        return labelac_compress(p, n, 1, n, 1);   // (no shape: bytes as one row; JData passes the shape)
    }

    if (m == "slabelac") {
        return slabelac_compress(p, n, 1, n, 1);
    }

    return zstd_compress(p, n, pick(level, 3, 19), o.plane);
}

Bytes decompress(const char* method, const std::uint8_t* p, std::size_t n, const CodecOptions& o) {
    const std::string m(method);
    check(m);

    if (n == 0) {
        return Bytes();
    }

    if (m == "zlib") {
        return zlib_decompress(p, n);
    }

    if (m == "gzip") {
        return gzip_decompress(p, n);
    }

    if (m == "base64") {
        return base64_decode(p, n);
    }

    if (m == "identity") {
        return Bytes(p, p + n);
    }

    if (m == "lz4" || m == "lz4hc") {
        return lz4_decompress(p, n, o.expected);
    }

    if (m == "lzma") {
        return lzma_decompress(p, n);
    }

    if (m == "lzip") {
        return lzip_decompress(p, n);
    }

    if (m == "xz") {
        return xz_decompress(p, n);
    }

    if (m == "labelac") {
        return labelac_decompress(p, n);
    }

    if (m == "slabelac") {
        return slabelac_decompress(p, n);
    }

    return zstd_decompress(p, n);
}

} // namespace codec
} // namespace jdai
