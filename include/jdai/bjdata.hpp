// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    bjdata.hpp
 * @brief   Binary JData (BJData Draft 4), UBJSON (Draft 12) and MessagePack reading and writing
 *
 * These are the syntax layers: a document becomes a Value tree and back. N-D typed arrays keep
 * their memory order (BJData `#[...]` is row-major, `#[[...]]` column-major); structure-of-arrays
 * records become an array of objects (or columns, on request); extensions stay opaque. The JData
 * annotations (_ArrayType_, _ArrayZipData_, ...) are interpreted by jdata.hpp, not here.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "jdai/value.hpp"

namespace jdai {

struct MmapTable;

/** @brief How binary documents are read */
struct ReadOptions {
    bool ubjson = false;                    ///< UBJSON Draft 12: big-endian numbers
    int max_depth = 1024;                   ///< deeper nesting is an error
    /// structure-of-arrays records as an object of columns (an NDArray per numeric field,
    /// shaped by the record count) instead of an array of objects
    bool soa_columns = false;
    /// with soa_columns: the object of columns starts with a member named "\x01SoA" holding the
    /// record dims (a UInt64 NDArray) and the layout (`soa_row`: 1 interleaved, 0 columnar), so a
    /// consumer can tell it from an ordinary object (bindings building struct arrays use this)
    bool soa_marker = false;
    /// typed arrays whose bytes can be used as they lie reference the input instead of copying
    /// (only when input_owner keeps the input alive; little-endian data only)
    bool zero_copy = false;
    std::shared_ptr<void> input_owner;
    /// (internal) byte arrays that are _ArrayZipData_, or items of it, reference the input with a
    /// copy of this owner, which does not keep the input alive: for a caller that decodes them, and
    /// copies those left, before the input goes
    const std::shared_ptr<void>* payloads = nullptr;
    Allocator* allocator = nullptr;         ///< where NDArray memory comes from (nullptr: default)
    /// filled with a JSON-Mmap locator of every root, member and untyped-array item (mmap.hpp);
    /// positions from the start of the bytes
    MmapTable* mmap = nullptr;
};

/** @brief Parse one value at p[at]; at moves past it. Malformed or truncated input throws Error
 *  with the byte offset. */
Value parse_bjdata(const std::uint8_t* p, std::size_t n, std::size_t& at, const ReadOptions& o = ReadOptions());

/** @brief Parse a whole buffer: one value, or an array of them when it holds several documents
 *  (concatenated, as jsonlab writes multiple roots); trailing no-op bytes are ignored */
Value parse_bjdata(const std::uint8_t* p, std::size_t n, const ReadOptions& o = ReadOptions());

/** @brief Skip one value at p[at] without building it (false when malformed) */
bool skip_bjdata(const std::uint8_t* p, std::size_t n, std::size_t& at, bool ubjson = false);

/** @brief Read a file (memory-mapped where possible) and parse it as parse_bjdata(p, n, o) does */
Value load_bjdata(const std::string& path, const ReadOptions& o = ReadOptions());

/** @brief How binary documents are written */
struct WriteOptions {
    /// chunked arrays with an _ArrayChunkIndex_: no-op slack after each chunk, 1/chunk_slack of its
    /// size (at least 64 bytes), so an updated chunk can grow in place (0: none)
    std::size_t chunk_slack = 0;
    /// uncompressed typed arrays: no-op bytes before the array (before its key in an object) so
    /// that its elements start at a multiple of this many bytes from the start of the output (and
    /// of the file: a JSON-Mmap table is padded to a multiple too), for zero-copy views of a
    /// mapped file (DLPack, numpy, SIMD loads). 0 or 1: none; 64 is a cache line. Not with compact
    std::size_t align = 0;
    bool ubjson = false;                   ///< UBJSON Draft 12: big-endian, no u/m/M/h/B/E markers
    /// N-D arrays: write column-major arrays as #[[...]] (true), or convert them to row-major
    /// (false, the most portable)
    bool keep_order = true;
    /// arrays of at least this many numbers of one element type are written as typed arrays
    /// [$t#n (0: never collapse lists)
    std::size_t typed_list_min = 2;
    /// write an object whose member values are all one fixed-size type as {$t#n
    bool typed_objects = false;
    /// integer-valued numbers and arrays (integer types, and doubles/singles that hold whole
    /// numbers) in the smallest integer type, booleans arrays as uint8, as jsonlab's savebj does
    /// without KeepType (smaller files; the element type is not kept)
    bool compact = false;
    /// arrays of 2 or more objects with the same keys and fixed-size fields (numbers, booleans,
    /// text, fixed-length numeric vectors, nested objects of these), and rectangular nested lists
    /// of them, as structure-of-arrays: columnar ({$, jsonlab's default), interleaved ([$) or not
    enum SoA { SoAOff, SoAColumn, SoARow };
    SoA soa = SoAColumn;
    /// only lists marked as records (Value::set_records) are tried as structure-of-arrays
    bool soa_records_only = false;
    /// text fields: a dictionary when distinct/total <= this; else fixed-length up to 255 bytes,
    /// else an offset table (0: always an offset table), as jsonlab's SoAThreshold
    double soa_threshold = 0.5;
    /// filled with JSON-Mmap locators (1-based, from the start of the written value) of the value,
    /// each member of a top-level object, and each large payload of a top-level annotated array
    MmapTable* locate = nullptr;
    std::size_t member_room = 0;            ///< no-op bytes before the end of a top-level object
};

/** @brief Whether the writer would store this list as a structure-of-arrays with these options */
bool bjdata_soa_eligible(const Value& list, const WriteOptions& o = WriteOptions());

/** @brief Write a value; returns the bytes */
std::string dump_bjdata(const Value& v, const WriteOptions& o = WriteOptions());

/** @brief Append a value to out */
void dump_bjdata(const Value& v, std::string& out, const WriteOptions& o = WriteOptions());

/** @brief Write a value to a file (array payloads written in place, without an encode buffer) */
void save_bjdata(const std::string& path, const Value& v, const WriteOptions& o = WriteOptions());

/** @brief MessagePack: read one value (arrays of numbers stay lists; bin becomes a Byte NDArray,
 *  ext an Extension) and write one */
Value parse_msgpack(const std::uint8_t* p, std::size_t n, std::size_t& at, const ReadOptions& o = ReadOptions());
Value parse_msgpack(const std::uint8_t* p, std::size_t n, const ReadOptions& o = ReadOptions());
/// doubles_as_int: integer-valued doubles (up to 2^53) as integers, as jsonlab's savemsgpack does;
/// packed: N-D arrays as typed N-D arrays (0xc1 [type] [D] [dims] [values], msgpack PR 267), which
/// parse_msgpack reads, as it reads 0xc1 containers of unknown length
std::string dump_msgpack(const Value& v, bool doubles_as_int = false, bool packed = false);

/** @brief The bytes of a file */
std::string read_file(const std::string& path);
/** @brief Write bytes to a file */
void write_file(const std::string& path, const std::string& bytes);

} // namespace jdai
