// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    mmap.hpp
 * @brief   JSON-Mmap (https://neurojson.org/jsonmmap/draft1, version 0.5): byte locators of the
 *          values in a JSON or BJData document, for reading and updating one value in place
 *
 * A table is an array of [name, value] records: metadata (["MmapVersion","0.5"],
 * ["ReferenceFileBytes",N], ...) and locators [path, [start, length, before, after]]:
 *  - path: "$" the document, "$k" the root k after it, ".key" or "['key']" a member, "[i]" an item
 *  - start: 1-based position of the value's first significant byte, counted from the byte after
 *    the table (inline table) or from the start of the data (standalone table)
 *  - length: bytes from the first to the last significant byte
 *  - before, after: insignificant bytes around it (white space in JSON, the no-op N in BJData),
 *    room an in-place update may use
 *
 * Files written by jdai with a table (SaveOptions::mmap; the default for .pmat, .jmat, .bmmap and
 * .jmmap files) carry it inline, first: [table]{document}. Their locators cover the document, each
 * top-level member and the payload (_ArrayZipData_ or _ArrayData_) of each top-level annotated
 * array of 4 KiB or more; every locator number has a fixed width (BJData int64 L, JSON padded with
 * spaces), so updates rewrite the table without moving the document.
 */

#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "jdai/value.hpp"

namespace jdai {

/** @brief One locator */
struct MmapEntry {
    std::string path;
    std::uint64_t start = 0;                ///< 1-based
    std::uint64_t length = 0;
    std::uint64_t before = 0, after = 0;
    int fields = 2;                         ///< locator numbers present in the table (2 to 4)
};

/** @brief A JSON-Mmap table */
struct MmapTable {
    std::vector<std::pair<std::string, Value> > meta;   ///< records whose name is not a path
    std::vector<MmapEntry> entries;

    /** @brief The locator of a path, nullptr when absent */
    const MmapEntry* find(const std::string& path) const;
    MmapEntry* find_mut(const std::string& path);
    /** @brief A metadata value, nullptr when absent */
    const Value* meta_value(const std::string& name) const;

    /** @brief The table as a value: [[name, value], ..., [path, [start, length, ...]], ...] */
    Value to_value() const;
    /** @brief Read a table from a value; false when v is not one (an array of [string, value]
     *  records with at least one path or "MmapVersion") */
    static bool from_value(const Value& v, MmapTable& t);
};

/** @brief The path of a member: base.key, or base['key'] when key holds '.', '[', ']', '\'' or is
 *  empty (a '\'' or '\\' in it escaped by a backslash) */
std::string mmap_member(const std::string& base, const std::string& key);
/** @brief The path of an array item: base[i] */
std::string mmap_item(const std::string& base, std::uint64_t i);

/** @brief One step of a path: a member name, or an item index */
struct MmapStep {
    bool index = false;
    std::string name;
    std::uint64_t i = 0;
};

/** @brief The steps of a path ("$", "$0" or "$k" first; then .name, ['name'], [i]); false when it is
 *  not a path. root: the root number (0 for "$" and "$0") */
bool mmap_steps(const std::string& path, std::vector<MmapStep>& steps, std::uint64_t* root = nullptr);

/** @brief The value at a path in a document (root 0 only), nullptr when there is none */
const Value* mmap_lookup(const Value& doc, const std::string& path);

/** @brief The table of a file written with one inline (jdai, mimagen .pmat/.jmat, jsonlab), or a
 *  standalone table file (.jmmap/.bmmap); false when there is none. docbase: the 0-based offset
 *  in the file that locator positions count from */
bool read_mmap(const std::string& path, MmapTable& t, std::size_t* docbase = nullptr);

/** @brief A table of every value of a document (as jsonlab's loadbj/loadjson MmapOnly give it): each
 *  root ("$", "$1", ...), each object member and each item of an untyped array; positions from the
 *  start of the bytes. json: the bytes are JSON text, else BJData (ubjson: UBJSON) */
MmapTable scan_mmap(const std::uint8_t* p, std::size_t n, bool json, bool ubjson = false);

} // namespace jdai
