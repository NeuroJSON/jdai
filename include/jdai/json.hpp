// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    json.hpp
 * @brief   JSON text (RFC 8259) reading and writing over jdai values
 *
 * The syntax layer, as bjdata.hpp is for the binary forms: JSON numbers become doubles (whole
 * numbers beyond 2^53 int64/uint64 when they fit), strings stay UTF-8, and N-D arrays are written
 * as nested lists in row-major order. JData annotations are interpreted by jdata.hpp.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "jdai/value.hpp"

namespace jdai {

struct MmapTable;

/** @brief How JSON text is read */
struct JsonReadOptions {
    int max_depth = 1024;
    /// rectangular nested lists holding only numbers become one row-major NDArray of doubles
    /// (as jsonlab's fast array parser does); off: lists of numbers
    bool numeric_arrays = false;
    /// accept NaN, Infinity and -Infinity literals (not JSON, but written by many tools)
    bool allow_nan = true;
    /// whole numbers beyond 2^53 as int64/uint64 (else doubles, losing precision)
    bool big_integers = true;
    /// whole-number literals (no fraction or exponent) as int64 (uint64 above its range), and as
    /// a bignum (its text) beyond 64 bits, as Python's json module reads them; off: doubles
    bool integers = false;
    Allocator* allocator = nullptr;
    /// filled with a JSON-Mmap locator of every root, member and array item (mmap.hpp; before:
    /// the white space after the ':', '[' or ','); positions from the start of the text
    MmapTable* mmap = nullptr;
};

/** @brief Parse JSON text: one value, or an array of them when the text holds several
 *  (concatenated or newline-delimited); errors throw Error with the byte offset */
Value parse_json(const char* p, std::size_t n, const JsonReadOptions& o = JsonReadOptions());
Value parse_json(const std::string& text, const JsonReadOptions& o = JsonReadOptions());
/** @brief Parse one value at p[at]; at moves past it (and the white space after it) */
Value parse_json(const char* p, std::size_t n, std::size_t& at, const JsonReadOptions& o = JsonReadOptions());

/** @brief Read a JSON file */
Value load_json(const std::string& path, const JsonReadOptions& o = JsonReadOptions());

/** @brief How JSON text is written */
struct JsonWriteOptions {
    /// indentation per level ("" for compact output on one line; "\t" as jsonlab's savejson)
    std::string indent;
    /// digits of doubles: 0 writes the shortest text that reads back exactly; N uses %.Ng (N at most 17)
    int float_digits = 0;
    /// NaN and infinities: null (JSON), JData strings ("_NaN_", "_Inf_", "-_Inf_"), or bare
    /// literals (NaN, Infinity, -Infinity; not JSON). NonFiniteAuto (the default): JData strings
    /// when save()/dumps() JData-encode the value (SaveOptions::encode), so that they read back as
    /// numbers, else null
    enum NonFinite { NonFiniteNull, NonFiniteJData, NonFiniteLiteral, NonFiniteAuto };
    NonFinite nonfinite = NonFiniteAuto;
    /// escape '/' as "\/"
    bool escape_slash = false;
    /// a newline at the end of the text
    bool final_newline = false;
    /// floating-point numbers always read as such: whole ones get ".0" (1.0, -0.0), as Python's
    /// json module writes them (off: 1, -0)
    bool float_point = false;
    /// filled with JSON-Mmap locators as WriteOptions::locate (bjdata.hpp) describes; before and after
    /// count the white space around each value
    MmapTable* locate = nullptr;
    std::size_t member_room = 0;            ///< spaces before the end of a top-level object
};

std::string dump_json(const Value& v, const JsonWriteOptions& o = JsonWriteOptions());
void dump_json(const Value& v, std::string& out, const JsonWriteOptions& o = JsonWriteOptions());
void save_json(const std::string& path, const Value& v, const JsonWriteOptions& o = JsonWriteOptions());

/** @brief A JSON string literal (with its quotes) for UTF-8 text */
std::string json_quote(const std::string& s, bool escape_slash = false);

} // namespace jdai
