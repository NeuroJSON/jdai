// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    yaml.hpp
 * @brief   YAML text reading and writing over jdai values (experimental)
 *
 * The YAML that configuration and data files use, read and written as jsonlab's loadyaml and
 * saveyaml do (so the files go both ways):
 *
 * Reading: block mappings and sequences (also "- key: value" items and "- - x" nesting), flow
 * collections ([...] and {...}, also over several lines), single- and double-quoted strings,
 * plain scalars with jsonlab's (YAML 1.1) types (true/yes/on, false/no/off, null/~, integers
 * with 0x and 0o, floats, .inf, -.inf, .nan), comments, block scalars (| and >, with their
 * chomping and indentation indicators), anchors (&a), aliases (*a) and merge keys (<<: *a),
 * the tags !!str, !!int, !!float, !!bool and !!null (other tags are ignored), "%" directives,
 * and several documents ("---", "..."): one document gives its value, several a list of them.
 * Not read: complex keys ("? "), tabs as indentation inside a nested node, multi-line keys.
 * A document whose aliases repeat nodes to more than 2^20 nodes in all (or 16 per byte of the
 * text, if more) is an error ("billion laughs").
 *
 * Writing: mappings as blocks ("key: value"), lists as blocks ("- item"), 1-D numeric arrays as
 * flow lists ([1, 2, 3]), N-D arrays as blocks of flow rows (row-major), strings plain when they
 * read back as the same string and double-quoted otherwise, numbers as the JSON writer writes
 * them (the shortest text that reads back exactly), NaN and infinities as .nan, .inf and -.inf.
 * JData annotations are written and read as in JSON (jdai::save/jdai::load add and interpret
 * them, as for JSON: Format::YAML, or a .yaml/.yml file).
 */

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "jdai/json.hpp"
#include "jdai/value.hpp"

namespace jdai {

/** @brief Parse YAML text: one document's value, or a list of them when it holds several;
 *  JsonReadOptions as for JSON text (numeric_arrays packs rectangular lists of numbers into one
 *  NDArray; integers reads whole numbers as int64; max_depth; allocator). Errors throw Error
 *  with the line number */
Value parse_yaml(const char* p, std::size_t n, const JsonReadOptions& o = JsonReadOptions());
Value parse_yaml(const std::string& text, const JsonReadOptions& o = JsonReadOptions());

/** @brief The documents of YAML text one by one (parse_yaml makes a list of them when there are
 *  several, which reads the same as one document that is a list) */
std::vector<Value> parse_yaml_documents(const char* p, std::size_t n, const JsonReadOptions& o = JsonReadOptions());

/** @brief Read a YAML file */
Value load_yaml(const std::string& path, const JsonReadOptions& o = JsonReadOptions());

/** @brief How YAML text is written */
struct YamlWriteOptions {
    /// spaces per nesting level (at least 1)
    int indent = 2;
    /// digits of doubles: 0 writes the shortest text that reads back exactly; N uses %.Ng
    int float_digits = 0;
    /// whole floating-point numbers get ".0" (so they read back as floats)
    bool float_point = false;
};

std::string dump_yaml(const Value& v, const YamlWriteOptions& o = YamlWriteOptions());
void save_yaml(const std::string& path, const Value& v, const YamlWriteOptions& o = YamlWriteOptions());

} // namespace jdai
