// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    stream.hpp
 * @brief   Writing BJData piece by piece: a binding writes its own objects (dicts, lists, strings,
 *          numbers) straight into the output, with no jdai::Value tree in between, and hands the rest
 *          (N-D arrays, and anything whose form the writer decides) over as Values
 *
 * The structural bytes go into out(); value() writes a Value as save() would (JData-encoded, large
 * array payloads referenced, not copied). With a JSON-Mmap table, the caller records the locators of
 * the document's top-level members (or of a top-level list's items) with locate(), and passes their
 * path to value() so the payload locators inside are recorded too; save() then writes the table
 * first, as save() does. Positions count from the start of the document.
 */

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "jdai/value.hpp"

namespace jdai {

struct SaveOptions;

class BjdataStream {
  public:
    /** @brief o: as for save() (BJData); table: write a JSON-Mmap table */
    BjdataStream(const SaveOptions& o, bool table);
    ~BjdataStream();
    BjdataStream(const BjdataStream&) = delete;
    BjdataStream& operator=(const BjdataStream&) = delete;

    /** @brief Where structural bytes are appended */
    std::string& out();

    /** @brief n structural bytes appended, as to out(); a long document is kept in pieces, which
     *  save() and bytes() take as they are, so that growing it copies nothing */
    void append(const char* p, std::size_t n);

    /** @brief Bytes of the document so far */
    std::size_t pos() const;

    /** @brief v written as save() writes it (with the align option, the payloads in it, and v's
     *  own when it is the root, are aligned; a member's key written to out() is not padded). member:
     *  the path of the top-level member (or item) it is the value of ("$.name", "$[3]"), empty when
     *  it is deeper; for the locators inside it */
    void value(const Value& v, const std::string& member = std::string());

    /** @brief v as value() writes it, already JData-encoded (by jdata_encode with these options) */
    void encoded_value(const Value& v, const std::string& member = std::string());

    /** @brief Several values JData-encoded together, as save() encodes a document: their arrays
     *  annotated (and compressed) side by side on jdai's threads */
    Value encode_all(const std::vector<Value>& vs) const;

    /** @brief The locator of path: the document bytes [a, b) (with a table) */
    void locate(const std::string& path, std::size_t a, std::size_t b);

    /** @brief The file: its table first (when asked), then the document */
    void save(const std::string& path);

    /** @brief All the bytes (the table first when asked) */
    std::string bytes();

    /** @brief All the bytes, written to the memory alloc(size) returns */
    void bytes(const std::function<char* (std::size_t)>& alloc);

    struct Impl;

  private:
    std::unique_ptr<Impl> d_;
};

} // namespace jdai
