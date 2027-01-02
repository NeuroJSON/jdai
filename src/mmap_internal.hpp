// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    mmap_internal.hpp
 * @brief   JSON-Mmap internals shared by the writers and the file layer (api.cpp)
 */

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "jdai/bjdata.hpp"
#include "jdai/mmap.hpp"

namespace jdai {
namespace mmapi {

/** @brief Payloads of top-level annotated arrays at least this large get their own locator */
const std::uint64_t kPayloadLocatorMin = 4096;

/** @brief A table's bytes, every locator number (and integer metadata) of fixed width: BJData int64
 *  L, or JSON numbers padded with spaces to 20 characters; one record per line in JSON */
std::string table_bytes(const MmapTable& t, bool json);

/** @brief The inline table at the start of p: the first root itself (direct form), or a member of
 *  it up to two levels down when it is an object (embedded form: jsonlab's jsave puts it at
 *  WorkspaceHeader._MMap_); its table, and docbase, the offset of the byte after that first root
 *  (where locator positions count from). embedded (optional): set to whether it was embedded */
bool inline_table(const std::uint8_t* p, std::size_t n, bool json, MmapTable& t, std::size_t& docbase, bool* embedded = nullptr);

/** @brief A direct table at p[at] read straight into t, no Value built: records [name, value] with
 *  string or integer metadata and locators of 1 to 4 integers (as jdai and jsonlab write them). at:
 *  past the table. False (t and at as they were) for anything else; the general parser decides then */
bool fast_table(const std::uint8_t* p, std::size_t n, bool json, std::size_t& at, MmapTable& t,
                const std::vector<std::string>* want = nullptr);
/** want (optional): keep only the locators of "$", of these paths and of the paths holding them */

/** @brief The table bytes before a BJData document of docsize bytes with these locators (as save()
 *  writes it: "$" first, ReferenceFileBytes the file's size) */
std::string table_for_document(const MmapTable& loc, std::uint64_t docsize, std::size_t align = 0, std::size_t room = 0);

/** @brief A table's bytes brought to size with blanks before its end; false when they are more */
bool fit_table(std::string& b, std::size_t size, bool json);

/** @brief A table among the members of an object (the embedded form), up to depth levels down */
bool embedded_table(const Value& v, int depth, MmapTable& t);

/** @brief Whether a member name is a payload key worth a locator */
inline bool payload_key(const std::string& k) {
    return k == "_ArrayZipData_" || k == "_ArrayData_";
}

} // namespace mmapi

/** @brief save_bjdata with bytes before the document: prefix(document size) gives them, called after
 *  the document is laid out (its locators in o.locate) and before anything is written */
void save_bjdata_prefixed(const std::string& path, const Value& v, const WriteOptions& o,
                          const std::function<std::string(std::uint64_t)>& prefix);

} // namespace jdai
