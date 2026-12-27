// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdata.hpp
 * @brief   JData annotations (the JData specification, Draft 3/4): encoding and decoding
 *
 * jdata_decode turns annotated nodes back into native values:
 *  - N-D arrays (_ArrayType_, _ArraySize_, _ArrayOrder_, _ArrayData_), compressed ones
 *    (_ArrayZipType_, _ArrayZipSize_, _ArrayZipData_, _ArrayZipEndian_, _ArrayShuffle_, chunked
 *    with _ArrayChunks_), complex ones (_ArrayIsComplex_) into complex NDArrays, logical into Bool;
 *    compressed payloads are decoded straight into the result's memory
 *  - sparse arrays (_ArrayIsSparse_) into their normal form: the annotation with _ArrayData_ as
 *    an R x nnz row-major double NDArray (1-based row and column indices, then the values, then
 *    the imaginary parts), whatever form the file used (see SparseView)
 *  - char arrays (_ArrayType_ "char": 8-bit, the UTF-8 bytes of the text, as the spec has it) into
 *    strings, a matrix into a list of its rows; data that are not valid UTF-8 (earlier jsonlab in
 *    MATLAB wrote UTF-16 code units) are read as one code point per element
 *  - byte streams (_ByteStream_) into Byte NDArrays, and "_NaN_", "_Inf_", "-_Inf_" into numbers
 * Keywords may also carry jsonlab's encodevarname prefixes (x0x5F_ArrayType_, x_ArrayType_).
 *
 * jdata_encode writes NDArrays as annotations where they need one (complex, compressed, more
 * than two dimensions, or on request), following jsonlab's savejson/savebj choices.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "jdai/value.hpp"

namespace jdai {

/** @brief How annotations are decoded */
struct DecodeOptions {
    /// the memory order of decoded arrays: as stored (Keep), or converted
    enum OrderMode { Keep, RowMajor, ColMajor };
    OrderMode order = Keep;
    /// "_NaN_", "_Inf_" and "-_Inf_" strings become numbers
    bool special_strings = true;
    /// enumerations ({"_EnumKey_": [...], "_EnumValue_": codes}) become the lists they encode: the
    /// key of each 1-based code (0: null), nested as the codes are when they are N-D
    bool enums = true;
    /// where the decoded arrays' memory comes from (nullptr: default)
    Allocator* allocator = nullptr;
};

/** @brief Decode the annotations in a value tree (other values pass through unchanged) */
Value jdata_decode(const Value& v, const DecodeOptions& o = DecodeOptions());

/** @brief Whether v is a node jdata_decode_array would try (an object with _ArrayType_ or
 *  _ArraySize_ and _ArrayData_ or _ArrayZipData_, or a lone _ByteStream_) */
bool jdata_is_annotated(const Value& v);

/** @brief Decode several annotated nodes side by side (jdai::threads()): out[k] is the decoded
 *  value of *nodes[k] when ok[k], else untouched; the first error is rethrown */
void jdata_decode_many(const std::vector<const Value*>& nodes, std::vector<Value>& out, std::vector<bool>& ok,
                       const DecodeOptions& o = DecodeOptions());

/** @brief Decode one annotated array node; false when v is not one */
bool jdata_decode_array(const Value& v, Value& out, const DecodeOptions& o = DecodeOptions());

/** @brief How NDArrays are annotated */
struct EncodeOptions {
    /// compression method for array payloads: "" (none) or a zmat method (zlib, gzip, lz4, lz4hc,
    /// lzma, lzip, xz, zstd, base64, identity, labelac, slabelac); several, separated by commas
    /// ("base64,zlib"), are applied from the last to the first and stored as an _ArrayZipType_ list
    std::string compression;
    int level = 0;                          ///< compression level (0: the method's default)
    std::uint64_t compress_min = 300;       ///< compress arrays of more elements than this (CompressArraySize)
    bool annotate = false;                  ///< annotate every numeric array (jsonlab's ArrayToStruct)
    bool annotate_nd = true;                ///< annotate arrays of more than 2 dimensions (as jsonlab does)
    /// annotate boolean arrays (BJData has no typed boolean arrays; jsonlab writes them as uint8)
    bool annotate_bool = true;
    bool base64 = false;                    ///< compressed payloads as base64 text (for JSON)
    /// byte-shuffle payloads before compressing: 0 never, -1 by the element size, N > 0 N bytes
    /// (_ArrayShuffle_; improves compression of numbers, not read by older jsonlab releases)
    int shuffle = 0;
    /// column-major arrays keep their memory and record _ArrayOrder_ "c" instead of being
    /// transposed to the default row-major order
    bool keep_order = false;
    /// chunk shape of compressed payloads (_ArrayChunks_; empty: blocks, below, or one payload)
    std::vector<std::uint64_t> chunks;
    /// a tile shape for each compressed array chosen by auto_chunks() (chunks is then not used)
    bool chunk_auto = false;
    /// chunks whose elements are all one value are stored as that number (a JData special chunk;
    /// readers older than chunk extension 4.3 cannot read them)
    bool chunk_constants = false;
    /// an _ArrayChunkIndex_ (byte offsets of the chunks, written by the BJData writer) in chunked
    /// arrays, for direct access to single chunks and in-place updates (BJData only); 4 bytes an
    /// offset when all fit, else 8
    bool chunk_index = false;
    int threads = 0;                        ///< compression threads (0: all cores, at most 8)
    /// shuffled payloads without a chunk shape are stored in blocks of about this many bytes (of the
    /// real and of the imaginary parts each, for complex arrays: a block is twice as large)
    /// (_ArrayChunks_, as block_chunks() cuts them), each shuffled and compressed within the CPU's
    /// cache: faster to save and load than one payload, a few percent larger. For arrays of at least 4
    /// blocks, the zstd (up to level 9), lz4, lz4hc, zlib and gzip methods, and binary formats;
    /// every reader of _ArrayShuffle_ reads chunks. 0: one payload
    std::size_t block_bytes = std::size_t(256) << 10;
    /// lists of strings (nulls allowed) with few distinct values become enumerations (JData
    /// _EnumKey_ / _EnumValue_): the distinct strings in first-seen order, and 1-based codes in the
    /// smallest unsigned type (0 for null); for lists of at least enum_min items with at most
    /// enum_ratio times as many distinct strings as items. The codes are an array as any other
    /// (compressed by the settings above)
    bool enums = true;
    double enum_ratio = 0.5;
    std::uint64_t enum_min = 16;
};

/**
 * @brief The N-D tile shape chunks="auto" gives an array of these dimensions (in _ArraySize_
 *        order) and element size (both planes of a complex array): empty, one payload, for arrays
 *        of fewer than 2 dimensions or under 2 MiB; else tiles of about 256 KiB (arrays up to
 *        64 MiB) or 1 MiB (larger ones). Dimensions shorter than an even share are taken whole and
 *        the rest shared out among the others, each edge a power of two (nearest by its logarithm)
 */
std::vector<std::uint64_t> auto_chunks(const std::vector<std::uint64_t>& dims, std::size_t elem_bytes);

/**
 * @brief Tiles of at most block_bytes that are each one run of the array's memory: the fastest
 *        dimensions whole (the last ones; the first ones when colmajor), the next one cut in even
 *        pieces, the others 1. elem_bytes: one plane's, for a complex array to have block_bytes of each
 */
std::vector<std::uint64_t> block_chunks(const std::vector<std::uint64_t>& dims, std::size_t elem_bytes, std::size_t block_bytes, bool colmajor = false);

/** @brief Annotate the NDArrays in a value tree (and encode NaN/Inf as nothing: the writers do) */
Value jdata_encode(const Value& v, const EncodeOptions& o = EncodeOptions());

/** @brief The region [lo, hi) (0-based, in _ArraySize_ coordinates) of an annotated array stored in
 *  N-D tiles (_ArrayChunks_ of 2 or more entries), decoding only the tiles the region meets; false
 *  when v is not such an array (decode it whole instead). fetch: chunk element c of _ArrayZipData_
 *  (called on several threads), for an annotation read without its chunks; empty: from v */
bool jdata_decode_region(const Value& v, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi, Value& out,
                         const DecodeOptions& o = DecodeOptions(), const std::function<Value(std::uint64_t)>& fetch = nullptr);

/** @brief A decoded sparse array: its size and nonzeros (0-based indices) */
struct SparseView {
    std::uint64_t rows = 0, cols = 0;
    DType dtype = DType::Double;            ///< _ArrayType_ (logical, double, ...)
    bool complex = false;
    std::vector<std::uint64_t> i, j;        ///< 0-based row and column of each nonzero
    std::vector<double> re, im;
};

/** @brief Read a sparse array in its normal form (as jdata_decode leaves it); false otherwise */
bool sparse_view(const Value& v, SparseView& s);

/** @brief The keyword's value in an object, with or without jsonlab's name prefixes */
const Value* jdata_field(const Value& obj, const char* keyword);

} // namespace jdai
