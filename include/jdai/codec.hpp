// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdai/codec.hpp
 * @brief   DEFLATE, zlib and gzip streams (RFC 1950, 1951, 1952), written for jdai
 *
 * A table-driven inflater and an LZ77 + Huffman deflater with zlib-style
 * levels, plus the block-parallel "zlibmt" layout of the holder's zmat and
 * pyjdata: the input is cut into blocks deflated independently on several
 * threads, each ending in a full flush, so the concatenation is one standard
 * zlib or gzip stream. Checksums: CRC-32 (slicing by 8) and Adler-32.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace jdai {

/** @brief Threads jdai's parallel work uses (compression, decompression, transposes, large copies
 *  and record filling): set_threads(n) for n > 0, else 8 (or the machine's hardware threads
 *  when fewer). Per-call options that name a thread count override it. Thread-safe. */
int threads();
/** @brief Set the thread count for later calls (0: back to the default; 1: no extra threads) */
void set_threads(int n);

namespace codec {

using Bytes = std::vector<std::uint8_t>;

/** \brief A malformed or truncated compressed stream */
struct BadData : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::uint32_t crc32(const std::uint8_t* p, std::size_t n, std::uint32_t crc = 0);
std::uint32_t adler32(const std::uint8_t* p, std::size_t n, std::uint32_t adler = 1);

/** @brief Raw DEFLATE data; `limit` caps the output size (0: no cap) */
Bytes inflate_raw(const std::uint8_t* p, std::size_t n, std::size_t* consumed = nullptr, std::size_t limit = 0);

/** @brief Raw DEFLATE at level 0 (stored) to 9; `final` ends the stream, else a full flush ends it */
void deflate_raw(const std::uint8_t* p, std::size_t n, int level, bool final, Bytes& out, int min_match = 3);

struct ParallelOptions {
    int level = 6;
    /// Filtered data (PNG scanlines, deltas): matches shorter than 6 bytes are coded as literals,
    /// which suits small differences better (the zlib manual's Z_FILTERED strategy)
    bool filtered = false;
    int nthread = 0;                        ///< 0: the machine's cores (at most 8)
    std::size_t blocksize = 0;              ///< 0: payload/16, from 1 MiB to 4 MiB
};

/**
 * @brief Compressed inputs at least this large are inflated in parallel where full-flush
 * block boundaries can be proven (default 4 MiB; smaller values are for tests); returns the
 * previous value
 */
std::size_t set_parallel_inflate_min(std::size_t bytes);

/** @brief A zlib stream (RFC 1950), deflated in parallel blocks */
Bytes zlib_compress(const std::uint8_t* p, std::size_t n, const ParallelOptions& o = {});
Bytes zlib_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);

/** @brief Inflate a zlib stream into dst (size bytes, uninitialized is fine): true when it decodes to
 *  exactly that size; damaged data, or more than size bytes, throw BadData. Proven full-flush
 *  segments decode on threads (from 4 MB of input or 2 MB of output), are copied into place and
 *  checksummed on threads. */
bool zlib_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size);
/** @brief The same for a byte-shuffled payload (elements of `shuffle` bytes): the bytes are put
 *  back in element order as they are copied into dst (no separate buffer or pass) */
bool zlib_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size, std::size_t shuffle);

/** @brief Byte shuffle of count elements of es bytes: byte b of element i goes to b * count + i
 *  (on threads); unshuffle_bytes reverses it. src and dst must not overlap. */
void shuffle_bytes(const std::uint8_t* src, std::uint8_t* dst, std::size_t count, std::size_t es);
void unshuffle_bytes(const std::uint8_t* src, std::uint8_t* dst, std::size_t count, std::size_t es);

/** @brief run elements of es bytes from their byte planes: byte b of element u comes from
 *  planes[b][u] (a vectorized transpose for the common sizes; the building block of unshuffle_bytes) */
void unshuffle_planes(const std::uint8_t* const* planes, std::uint8_t* dst, std::size_t run, std::size_t es);

/** @brief The zlibmt block size for a payload: payload/16 clamped to [256 KiB, 4 MiB] */
std::size_t zlibmt_block_bytes(std::size_t payload);

/** @brief The Adler-32 of X then Y from the sums of X and Y (len2 = the length of Y) */
std::uint32_t adler32_combine(std::uint32_t a1, std::uint32_t a2, std::size_t len2);

/** @brief Adler-32 (initial value 1) over 4 MiB pieces on threads, combined (nthread 0: all cores) */
std::uint32_t adler32_parallel(const std::uint8_t* p, std::size_t n, int nthread);

/** @brief A gzip stream (RFC 1952), deflated in parallel blocks; decompression reads every member */
Bytes gzip_compress(const std::uint8_t* p, std::size_t n, const ParallelOptions& o = {});
Bytes gzip_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);

// ----------------------------------------------------------------------
// The bundled codecs (lzcodecs.cpp): LZ4 blocks, .lzma, .lzip, .xz
// ----------------------------------------------------------------------

/** @brief A raw LZ4 block; hc_level > 0 uses the high-compression coder, hc_level < 0 the fast one with
 *  an acceleration of -hc_level (LZ4_compress_fast: faster on data that compress little, a larger block) */
Bytes lz4_compress(const std::uint8_t* p, std::size_t n, int hc_level = 0);

/** @brief The most bytes an LZ4 block of n bytes takes; throws BadData when n is too large for one */
std::size_t lz4_bound(std::size_t n);

/** @brief lz4_compress into the room bytes at dst (lz4_bound(n) are always enough); returns the block's size */
std::size_t lz4_compress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t room, int hc_level = 0);

/** @brief A raw LZ4 block; `expected` is the decompressed size when known (0: found by growing) */
Bytes lz4_decompress(const std::uint8_t* p, std::size_t n, std::size_t expected = 0, std::size_t limit = 0);

/** @brief A raw LZ4 block of exactly size bytes, decoded straight into dst; false if it is not */
bool lz4_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size);

Bytes lzma_compress(const std::uint8_t* p, std::size_t n, int level = 5);
Bytes lzma_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);
Bytes lzip_compress(const std::uint8_t* p, std::size_t n, int level = 5);
Bytes lzip_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);
Bytes xz_compress(const std::uint8_t* p, std::size_t n, int level = 5, int nthread = 1);
Bytes xz_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);

/** @brief Zstandard frames (RFC 8878); level 1-19, no dictionaries. Inputs above twice the
 *  level's window (at least 2 MiB) are cut into frames of n/16 bytes (from the window, at least
 *  1 MiB, to 4 MiB) compressed on threads; they also decode on threads. plane: for byte-shuffled data,
 *  the number of elements (bytes i * plane on are the i-th bytes of all): smaller output, as fast */
Bytes zstd_compress(const std::uint8_t* p, std::size_t n, int level = 3, std::size_t plane = 0);
/** @brief Decode one or more zstd frames (skippable frames are skipped) */
Bytes zstd_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);
/** @brief Decode zstd frames into dst (size bytes): true when they decode to exactly that size, false
 *  when to fewer bytes; data that are damaged or decode to more bytes throw BadData. Large
 *  multi-frame data decode on threads straight into dst. */
bool zstd_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size);
/** @brief The same for a byte-shuffled payload (elements of `shuffle` bytes): frames decoded on
 *  threads put their bytes back in element order as they copy them into dst */
bool zstd_decompress_into(const std::uint8_t* p, std::size_t n, std::uint8_t* dst, std::size_t size, std::size_t shuffle);

// ----------------------------------------------------------------------
// base64 and the zmat method table (zmat.cpp)
// ----------------------------------------------------------------------

/** @brief base64 (RFC 4648); mode 1: one line, 2: a newline after every 72 characters, 3: and a final newline */
Bytes base64_encode(const std::uint8_t* p, std::size_t n, int mode = 1);
/** @brief The most characters base64_encode_into writes for n bytes in a mode */
std::size_t base64_encode_bound(std::size_t n, int mode = 1);
/** @brief base64 into dst (base64_encode_bound(n, mode) characters of room); returns the count written */
std::size_t base64_encode_into(const std::uint8_t* p, std::size_t n, char* dst, int mode = 1);
/** @brief base64 decoding; characters outside the alphabet are skipped, the rest must come in fours */
Bytes base64_decode(const std::uint8_t* p, std::size_t n);
/** @brief base64_decode into out (resized; its capacity is reused) */
void base64_decode_into(const std::uint8_t* p, std::size_t n, Bytes& out);

/** @brief Settings shared by compress()/decompress() */
struct CodecOptions {
    int nthread = 0;                        ///< zlib/gzip/xz threads (0: all cores, at most 8)
    std::size_t blocksize = 0;              ///< zlibmt block size (0: payload/16, from 1 MiB to 4 MiB)
    std::size_t expected = 0;               ///< decompressed size when known (needed for lz4 speed)
    std::size_t plane = 0;                  ///< zstd: the elements of byte-shuffled data (see zstd_compress)
};

/**
 * @brief labelac (experimental): label arrays (segmentations, parcellations, masks) coded with 3-D
 * neighbour contexts, adaptive counts and interleaved rANS; lossless and bit-exact. n bytes of
 * es-byte elements (1, 2, 4 or 8; at most 65536 distinct values), nx the fastest-varying dimension
 * and ny the next (1 for 1-D/2-D); the stream records them, so labelac_decompress needs nothing
 * else. About half the size of xz on segmentations. compress("labelac", ...) codes bytes as one row.
 * The format is in src/labelac.cpp.
 */
Bytes labelac_compress(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t nx, std::uint64_t ny);
Bytes labelac_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);

/**
 * @brief slabelac (experimental): labelac for sparse labels. The array's 4 x 4 x 4 blocks of one
 * label are coded first, as a coarse label array of their own; only the elements of the other
 * blocks are then coded, as labelac codes them (in wavefront planes). About 1.5 times faster to
 * decode than labelac where most blocks hold one label, and about as small. The same arguments as labelac, but at most
 * 65535 distinct values (std::invalid_argument for 65536; labelac takes them); its streams are labelac's version 2,
 * which labelac_decompress also reads.
 */
Bytes slabelac_compress(const std::uint8_t* p, std::size_t n, std::size_t es, std::uint64_t nx, std::uint64_t ny);
Bytes slabelac_decompress(const std::uint8_t* p, std::size_t n, std::size_t limit = 0);

/** @brief Whether a zmat method name is supported: zlib, gzip, base64, lz4, lz4hc, lzma, lzip, xz, zstd,
 *  labelac and slabelac (experimental); false for those this build leaves out (CMake JDAI_WITH_LZMA,
 *  JDAI_WITH_LZ4, JDAI_WITH_LABELAC off), whose functions throw */
bool has_method(const char* method);

/** @brief The hc_level lz4_compress takes for "lz4" (0, or below 0 its acceleration) or "lz4hc" (default 8) at a level */
int lz4_level(const std::string& method, int level);

/**
 * @brief Compress by zmat method name; level 0 means the method's default (zlib/gzip 6, lz4hc 8,
 * lzma/lzip/xz 5, zstd 3; lz4 below 0: its acceleration, -level; for base64 the line mode, default 1). Unknown or unsupported methods
 * (blosc2*) throw std::invalid_argument; empty input gives empty output.
 */
Bytes compress(const char* method, const std::uint8_t* p, std::size_t n, int level = 0, const CodecOptions& o = CodecOptions());

/** @brief Decompress by zmat method name; damaged data throw BadData */
Bytes decompress(const char* method, const std::uint8_t* p, std::size_t n, const CodecOptions& o = CodecOptions());

} // namespace codec
} // namespace jdai
