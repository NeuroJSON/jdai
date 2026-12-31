// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    lzcodecs.cpp
 * @brief   LZ4 blocks and the LZMA family (.lzma, .lzip, .xz) over the bundled
 *          LZ4 1.10.0 and LZMA SDK 26.00 (third_party; licensing.json)
 *
 * The .lzma ("LZMA alone") container is a 13-byte header (properties byte,
 * 32-bit dictionary size, 64-bit size or all ones when unknown) before the
 * LZMA data. The .lzip container (lzip's published format, version 1) is
 * "LZIP", a version byte and a coded dictionary size, LZMA data with
 * lc=3 lp=0 pb=2 and an end marker, then the CRC-32 of the data, the data
 * size and the member size, all little-endian; members may follow one
 * another. Both containers are written here; the codecs are the SDK's.
 *
 * Built with JDAI_NO_LZMA (or JDAI_NO_LZ4), the LZMA family (or LZ4) is left out, and so may its
 * third_party sources be: those codecs then throw "not in this build" (the small WebAssembly
 * builds use this)
 */

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>

#include "jdai/codec.hpp"
#include "jdai/value.hpp"
#include "bits.hpp"

extern "C" {
#ifndef JDAI_NO_LZMA
#include "7zCrc.h"
#include "Alloc.h"
#include "LzmaDec.h"
#include "LzmaEnc.h"
#include "Sha256.h"
#include "Xz.h"
#include "XzCrc64.h"
#include "XzEnc.h"
#endif
#ifndef JDAI_NO_LZ4
#include "lz4.h"
#include "lz4hc.h"
#endif
}

namespace jdai {
namespace codec {

namespace {

#if defined(JDAI_NO_LZMA) || defined(JDAI_NO_LZ4)
[[noreturn]] void absent(const char* m) {
    throw Error(std::string(m) + " is not in this build of jdai");
}
#endif

#ifndef JDAI_NO_LZMA
inline int clamp_level(int v) {
    return v < 0 ? 0 : (v > 9 ? 9 : v);
}

void sdk_tables() {
    static std::once_flag once;
    std::call_once(once, [] {
        CrcGenerateTable();
        Crc64GenerateTable();
        Sha256Prepare();
    });
}

using bits::put_le;

std::uint64_t get_le(const std::uint8_t* p, int n) {
    std::uint64_t v = 0;

    for (int k = n - 1; k >= 0; --k) {
        v = (v << 8) | p[k];
    }

    return v;
}

#endif // JDAI_NO_LZMA

#if !defined(JDAI_NO_LZMA) || !defined(JDAI_NO_LZ4)
/** @brief The largest output a decoder may make: the caller's limit, else 1 GiB */
std::size_t cap_of(std::size_t limit) {
    return limit ? limit : (std::size_t(1) << 30);
}
#endif

#ifndef JDAI_NO_LZMA
/** @brief Raw LZMA data with known properties; size known (exact) or not (until the end marker) */
Bytes lzma_body(const std::uint8_t* props5, const std::uint8_t* src, std::size_t n, std::uint64_t size,
                std::size_t limit, std::size_t* used) {
    const bool known = size != ~std::uint64_t(0);

    if (known && size > cap_of(limit)) {
        throw BadData("the decompressed data exceed the size limit");
    }

    std::size_t room = known ? static_cast<std::size_t>(size) : std::max<std::size_t>(n * 4, 4096);

    for (;;) {
        Bytes out(room);
        SizeT dlen = room, slen = n;
        ELzmaStatus st;
        const SRes r = LzmaDecode(out.data(), &dlen, src, &slen, props5, LZMA_PROPS_SIZE,
                                  known ? LZMA_FINISH_END : LZMA_FINISH_ANY, &st, &g_Alloc);

        if (r != SZ_OK) {
            if (r == SZ_ERROR_INPUT_EOF || r == SZ_ERROR_DATA || r == SZ_ERROR_UNSUPPORTED) {
                throw BadData("corrupt or truncated LZMA data");
            }

            throw BadData("the LZMA decoder failed");
        }

        if (st == LZMA_STATUS_FINISHED_WITH_MARK || (known && dlen == size)) {
            out.resize(dlen);

            if (used) {
                *used = slen;
            }

            return out;
        }

        if (known || st == LZMA_STATUS_NEEDS_MORE_INPUT) {
            throw BadData("truncated LZMA data");
        }

        if (room >= cap_of(limit)) {
            throw BadData("the decompressed data exceed the size limit");
        }

        room = std::min(room * 2, cap_of(limit));   // ran out of room: start again with more
    }
}

struct MemIn {
    ISeqInStream vt;
    const std::uint8_t* p;
    std::size_t left;
};

struct MemOut {
    ISeqOutStream vt;
    Bytes* out;
};

SRes mem_read(ISeqInStreamPtr pp, void* buf, size_t* size) {
    MemIn* m = reinterpret_cast<MemIn*>(const_cast<ISeqInStream*>(pp));
    const std::size_t k = std::min(*size, m->left);

    if (k) {
        std::memcpy(buf, m->p, k);           // an empty input may have no buffer at all
    }

    m->p += k;
    m->left -= k;
    *size = k;
    return SZ_OK;
}

size_t mem_write(ISeqOutStreamPtr pp, const void* buf, size_t size) {
    MemOut* m = reinterpret_cast<MemOut*>(const_cast<ISeqOutStream*>(pp));
    const std::uint8_t* b = static_cast<const std::uint8_t*>(buf);
    m->out->insert(m->out->end(), b, b + size);
    return size;
}

#endif // JDAI_NO_LZMA

} // namespace

// ----------------------------------------------------------------------
// LZ4 blocks
// ----------------------------------------------------------------------

#ifndef JDAI_NO_LZ4
std::size_t lz4_bound(std::size_t n) {
    if (n > static_cast<std::size_t>(LZ4_MAX_INPUT_SIZE)) {
        throw BadData("the input is too large for an LZ4 block");
    }

    return static_cast<std::size_t>(LZ4_compressBound(static_cast<int>(n)));
}

std::size_t lz4_compress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t room, int hc_level) {
    const char* in = reinterpret_cast<const char*>(p);
    char* out = reinterpret_cast<char*>(dst);
    const int size = static_cast<int>(n), cap = static_cast<int>(std::min(room, lz4_bound(n)));
    const int k = hc_level > 0
                  ? LZ4_compress_HC(in, out, size, cap, hc_level)
                  : LZ4_compress_fast(in, out, size, cap, hc_level < 0 ? -std::max(hc_level, -65537) : 1);

    if (k <= 0 && n > 0) {
        throw BadData("LZ4 compression failed");
    }

    return static_cast<std::size_t>(std::max(k, 0));
}

Bytes lz4_compress(const std::uint8_t* p, std::size_t n, int hc_level) {
    Bytes out(lz4_bound(n));
    out.resize(lz4_compress_into(p, n, out.data(), out.size(), hc_level));
    return out;
}

Bytes lz4_decompress(const std::uint8_t* p, std::size_t n, std::size_t expected, std::size_t limit) {
    if (n > static_cast<std::size_t>(LZ4_MAX_INPUT_SIZE)) {
        throw BadData("the input is too large for an LZ4 block");
    }

    // a raw block does not record its size: try the expected size, else grow
    std::size_t room = expected ? expected : std::max<std::size_t>(n * 4, 256);
    const std::size_t most = std::min(cap_of(limit), n * 255 + 16);

    for (;;) {
        room = std::min(room, most);
        Bytes out(room);
        const int k = LZ4_decompress_safe(reinterpret_cast<const char*>(p), reinterpret_cast<char*>(out.data()),
                                          static_cast<int>(n), static_cast<int>(room));

        if (k >= 0) {
            out.resize(static_cast<std::size_t>(k));
            return out;
        }

        if (room >= most) {
            throw BadData("corrupt or truncated LZ4 data");
        }

        room *= 2;
    }
}

bool lz4_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size) {
    if (n > static_cast<std::size_t>(LZ4_MAX_INPUT_SIZE) || size > static_cast<std::size_t>(0x7FFFFFFF)) {
        return false;
    }

    const int k = LZ4_decompress_safe(reinterpret_cast<const char*>(p), reinterpret_cast<char*>(dst), static_cast<int>(n),
                                      static_cast<int>(size));
    return k >= 0 && static_cast<std::size_t>(k) == size;
}
#else
std::size_t lz4_bound(std::size_t) {
    absent("lz4");
}

std::size_t lz4_compress_into(const std::uint8_t*, std::size_t, std::uint8_t*, std::size_t, int) {
    absent("lz4");
}

Bytes lz4_compress(const std::uint8_t*, std::size_t, int) {
    absent("lz4");
}

Bytes lz4_decompress(const std::uint8_t*, std::size_t, std::size_t, std::size_t) {
    absent("lz4");
}

bool lz4_decompress_into(const std::uint8_t*, std::size_t, std::uint8_t*, std::size_t) {
    absent("lz4");
}
#endif // JDAI_NO_LZ4

// ----------------------------------------------------------------------
// .lzma
// ----------------------------------------------------------------------

#ifndef JDAI_NO_LZMA

Bytes lzma_compress(const std::uint8_t* p, std::size_t n, int level) {
    sdk_tables();
    CLzmaEncProps props;
    LzmaEncProps_Init(&props);
    props.level = clamp_level(level);
    props.reduceSize = n;
    Bytes out(n + n / 3 + 128 + LZMA_PROPS_SIZE + 8);
    SizeT plen = LZMA_PROPS_SIZE, dlen = out.size() - LZMA_PROPS_SIZE - 8;
    const SRes r = LzmaEncode(out.data() + LZMA_PROPS_SIZE + 8, &dlen, p, n, &props, out.data(), &plen, 0, nullptr,
                              &g_Alloc, &g_Alloc);

    if (r != SZ_OK) {
        throw BadData("LZMA compression failed");
    }

    for (int k = 0; k < 8; ++k) {
        out[LZMA_PROPS_SIZE + k] = static_cast<std::uint8_t>(static_cast<std::uint64_t>(n) >> (8 * k));
    }

    out.resize(LZMA_PROPS_SIZE + 8 + dlen);
    return out;
}

Bytes lzma_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    sdk_tables();

    if (n < LZMA_PROPS_SIZE + 8) {
        throw BadData("not an .lzma stream");
    }

    return lzma_body(p, p + 13, n - 13, get_le(p + 5, 8), limit, nullptr);
}

// ----------------------------------------------------------------------
// .lzip
// ----------------------------------------------------------------------

Bytes lzip_compress(const std::uint8_t* p, std::size_t n, int level) {
    sdk_tables();
    // the smallest power of two dictionary that holds the data (4 KiB .. 512 MiB)
    int bits = 12;

    while (bits < 29 && (std::size_t(1) << bits) < n) {
        ++bits;
    }

    CLzmaEncProps props;
    LzmaEncProps_Init(&props);
    props.level = clamp_level(level);
    props.lc = 3;
    props.lp = 0;
    props.pb = 2;
    props.dictSize = std::uint32_t(1) << bits;
    Bytes out{'L', 'Z', 'I', 'P', 1, static_cast<std::uint8_t>(bits)};
    out.resize(6 + n + n / 3 + 128);
    std::uint8_t pe[LZMA_PROPS_SIZE];
    SizeT plen = LZMA_PROPS_SIZE, dlen = out.size() - 6;
    const SRes r = LzmaEncode(out.data() + 6, &dlen, p, n, &props, pe, &plen, 1, nullptr, &g_Alloc, &g_Alloc);

    if (r != SZ_OK) {
        throw BadData("lzip compression failed");
    }

    out.resize(6 + dlen);
    put_le(out, crc32(p, n), 4);
    put_le(out, n, 8);
    put_le(out, out.size() + 8, 8);
    return out;
}

Bytes lzip_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    sdk_tables();
    Bytes all;
    std::size_t at = 0;

    do {
        // version 1 (the standard) ends members with a 20-byte trailer; the old
        // version 0, which easylzma (and so zmat) writes, with 12 bytes and no member size
        const int version = n - at >= 6 ? p[at + 4] : -1;
        const std::size_t trailer = version == 0 ? 12 : 20;

        if (n - at < 6 + trailer || std::memcmp(p + at, "LZIP", 4) != 0 || (version != 0 && version != 1)) {
            throw BadData("not an .lzip stream");
        }

        const std::uint8_t ds = p[at + 5];
        std::uint32_t dict = std::uint32_t(1) << (ds & 0x1F);
        dict -= (dict / 16) * (ds >> 5);
        const std::uint8_t props[LZMA_PROPS_SIZE] = {93, static_cast<std::uint8_t>(dict), static_cast<std::uint8_t>(dict >> 8),
                                                     static_cast<std::uint8_t>(dict >> 16), static_cast<std::uint8_t>(dict >> 24)
                                                    };
        std::size_t used = 0;
        Bytes part = lzma_body(props, p + at + 6, n - at - 6 - trailer, ~std::uint64_t(0),
                               limit ? limit - std::min(limit, all.size()) : 0, &used);
        const std::uint8_t* t = p + at + 6 + used;

        if (static_cast<std::size_t>(t - p) + trailer > n || get_le(t, 4) != crc32(part.data(), part.size()) ||
                get_le(t + 4, 8) != part.size() || (version == 1 && get_le(t + 12, 8) != 6 + used + 20)) {
            throw BadData("the lzip trailer does not match");
        }

        all.insert(all.end(), part.begin(), part.end());
        at = static_cast<std::size_t>(t - p) + trailer;
    } while (at < n);

    return all;
}

// ----------------------------------------------------------------------
// .xz
// ----------------------------------------------------------------------

Bytes xz_compress(const std::uint8_t* p, std::size_t n, int level, int nthread) {
    sdk_tables();
    CXzProps props;
    XzProps_Init(&props);
    props.lzma2Props.lzmaProps.level = clamp_level(level);
    props.numTotalThreads = nthread > 0 ? nthread : 1;
    props.checkId = XZ_CHECK_CRC32;
    props.reduceSize = n;
    Bytes out;
    MemIn in{{mem_read}, p, n};
    MemOut o{{mem_write}, &out};
    const SRes r = Xz_Encode(&o.vt, &in.vt, &props, nullptr);

    if (r != SZ_OK) {
        throw BadData("xz compression failed");
    }

    return out;
}

Bytes xz_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit) {
    sdk_tables();
    CXzUnpacker u;
    XzUnpacker_Construct(&u, &g_Alloc);
    XzUnpacker_Init(&u);
    Bytes out;
    std::size_t at = 0;
    std::uint8_t buf[1 << 16];

    struct Free {
        CXzUnpacker& u;
        ~Free() {
            XzUnpacker_Free(&u);
        }
    } guard{u};

    for (;;) {
        SizeT dlen = sizeof buf, slen = n - at;
        ECoderStatus st;
        const SRes r = XzUnpacker_Code(&u, buf, &dlen, p + at, &slen, 1, CODER_FINISH_ANY, &st);
        at += slen;
        out.insert(out.end(), buf, buf + dlen);

        if (out.size() > cap_of(limit)) {
            throw BadData("the decompressed data exceed the size limit");
        }

        if (r != SZ_OK) {
            throw BadData("corrupt or truncated xz data");
        }

        if (XzUnpacker_IsStreamWasFinished(&u) && at >= n) {
            return out;
        }

        if (dlen == 0 && slen == 0) {
            throw BadData("truncated xz data");
        }
    }
}

#else
Bytes lzma_compress(const std::uint8_t*, std::size_t, int) {
    absent("lzma");
}

Bytes lzma_decompress(const std::uint8_t*, std::size_t, std::size_t) {
    absent("lzma");
}

Bytes lzip_compress(const std::uint8_t*, std::size_t, int) {
    absent("lzip");
}

Bytes lzip_decompress(const std::uint8_t*, std::size_t, std::size_t) {
    absent("lzip");
}

Bytes xz_compress(const std::uint8_t*, std::size_t, int, int) {
    absent("xz");
}

Bytes xz_decompress(const std::uint8_t*, std::size_t, std::size_t) {
    absent("xz");
}
#endif // JDAI_NO_LZMA

} // namespace codec
} // namespace jdai
