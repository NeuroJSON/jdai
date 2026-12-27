// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    builder.hpp
 * @brief   Parsing into objects of one's own: the parsers call a Builder for each value as they
 *          read it, instead of building a jdai::Value tree
 *
 * A binding builds its own objects directly (Python dicts, lists, strings, numpy arrays) with no
 * tree in between. Strings arrive as a pointer and a length, valid during the call only (BJData:
 * the input's own bytes; JSON: the input's bytes, or a scratch buffer for text with escapes).
 * Typed N-D arrays arrive whole; the rare constructs that are values of their own (structure-of-
 * arrays records, typed objects, extensions) arrive as a jdai::Value.
 *
 * The roots of a document arrive one after another at the top level (most documents have one).
 *
 * DecodingBuilder puts JData annotations back into values on the way: an object whose first member
 * is a JData keyword (_Array..._, _ByteStream_, _Enum..._, with or without jsonlab's prefixes;
 * JData writers put the keywords first), or whose first member is the _DataInfo_ metadata node
 * the specification puts first and whose second is such a keyword, is gathered as a Value, decoded with jdata_decode, and
 * given to the target as the value it stands for; everything else goes straight through. This is
 * the one difference from jdata_decode, which also takes keywords after an ordinary first member
 * ({"name": .., "_ArrayType_": ..}) as an annotation (and drops the other members); a builder keeps
 * such an object as it is.
 *
 * With a target that takes placeholders (Builder::fills), the annotations of a root are decoded
 * together once the root has ended, side by side on jdai's threads (as jdata_decode does for a tree),
 * instead of one by one as they are read.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "jdai/bjdata.hpp"
#include "jdai/jdata.hpp"
#include "jdai/json.hpp"
#include "jdai/value.hpp"

namespace jdai {

/** @brief What the parsers call for each value they read */
class Builder {
  public:
    virtual ~Builder() {}

    virtual void null() = 0;
    virtual void boolean(bool b) = 0;
    /** @brief A signed integer of element type t (Int8 ... Int64) */
    virtual void integer(std::int64_t v, DType t) = 0;
    /** @brief An unsigned integer of element type t (UInt8 ... UInt64, Byte) */
    virtual void uinteger(std::uint64_t v, DType t) = 0;
    /** @brief A floating-point number of element type t (Half, Single, Double) */
    virtual void real(double v, DType t) = 0;
    /** @brief UTF-8 text; p is valid during the call only */
    virtual void string(const char* p, std::size_t n) = 0;
    /** @brief A high-precision number (BJData 'H') as its text */
    virtual void bignum(const char* p, std::size_t n) = 0;
    /** @brief A list begins; hint: its item count when the format says it (else 0) */
    virtual void begin_array(std::size_t hint) = 0;
    virtual void end_array() = 0;
    virtual void begin_object(std::size_t hint) = 0;
    /** @brief The name of the member whose value comes next */
    virtual void key(const char* p, std::size_t n) = 0;
    virtual void end_object() = 0;
    /** @brief A typed N-D array */
    virtual void ndarray(NDArray&& a) = 0;
    /** @brief A value of its own (records, typed objects, extensions, decoded annotations) */
    virtual void value(Value&& v) = 0;

    /** @brief Runs long work that does not call the builder (decoding, decompression): a binding may
     *  release its interpreter lock around it */
    virtual void heavy(const std::function<void()>& work) {
        work();
    }

    /** @brief Whether this builder takes placeholders: a DecodingBuilder then holds a root's
     *  annotations back, decodes them together (side by side, on the threads) once the root has
     *  ended, and gives each to fill(). Without them, each is decoded where it stands */
    virtual bool fills() const {
        return false;
    }

    /** @brief A value given later by fill(id, ..), in the place this call stands (ids count from 0
     *  in each root) */
    virtual void placeholder(std::size_t id) {
        (void)id;
        null();
    }

    /** @brief The value of placeholder id; comes after its root has ended */
    virtual void fill(std::size_t id, Value&& v) {
        (void)id;
        (void)v;
    }
};

/** @brief Parse BJData (UBJSON with o.ubjson) into a builder: each root, in turn, at the top level.
 *  o.mmap is not filled on this path */
void parse_bjdata(const std::uint8_t* p, std::size_t n, Builder& b, const ReadOptions& o = ReadOptions());
/** @brief Parse MessagePack into a builder: each root, in turn, at the top level */
void parse_msgpack(const std::uint8_t* p, std::size_t n, Builder& b, const ReadOptions& o = ReadOptions());
/** @brief Parse JSON text into a builder: each root, in turn, at the top level (o.numeric_arrays and
 *  o.mmap do not apply) */
void parse_json(const char* p, std::size_t n, Builder& b, const JsonReadOptions& o = JsonReadOptions());

/** @brief Builds jdai::Value trees from the events (each root kept, in order) */
class ValueBuilder : public Builder {
  public:
    void null();
    void boolean(bool b);
    void integer(std::int64_t v, DType t);
    void uinteger(std::uint64_t v, DType t);
    void real(double v, DType t);
    void string(const char* p, std::size_t n);
    void bignum(const char* p, std::size_t n);
    void begin_array(std::size_t hint);
    void end_array();
    void begin_object(std::size_t hint);
    void key(const char* p, std::size_t n);
    void end_object();
    void ndarray(NDArray&& a);
    void value(Value&& v);

    /** @brief The roots read so far */
    std::vector<Value>& roots() {
        return roots_;
    }

    /** @brief Whether every container begun has ended */
    bool complete() const {
        return stack_.empty();
    }

  private:
    struct Frame {
        Value v;
        std::string key;
    };

    std::vector<Frame> stack_;
    std::vector<Value> roots_;
    void put(Value&& v);
};

/** @brief Replays a value as builder events (typed arrays as ndarray, the rest by kind) */
void emit(const Value& v, Builder& b);

/** @brief Decodes JData annotations on the way to a target builder (see the file comment) */
class DecodingBuilder : public Builder {
  public:
    DecodingBuilder(Builder& target, const DecodeOptions& o = DecodeOptions()) : t_(target), o_(o) {}

    void null();
    void boolean(bool b);
    void integer(std::int64_t v, DType t);
    void uinteger(std::uint64_t v, DType t);
    void real(double v, DType t);
    void string(const char* p, std::size_t n);
    void bignum(const char* p, std::size_t n);
    void begin_array(std::size_t hint);
    void end_array();
    void begin_object(std::size_t hint);
    void key(const char* p, std::size_t n);
    void end_object();
    void ndarray(NDArray&& a);
    void value(Value&& v);

    /** @brief The owner of arrays that reference the input (ReadOptions::payloads): none of them is
     *  given to the target, those left after decoding are copied */
    void payloads(const std::shared_ptr<void>* owner) {
        payloads_ = owner;
    }

  private:
    void own(Value& v) const;               ///< copy what references the input

    const std::shared_ptr<void>* payloads_ = nullptr;
    Builder& t_;
    DecodeOptions o_;
    ValueBuilder cap_;                      ///< an annotation being gathered
    int capdepth_ = 0;                      ///< its open containers (0: not gathering)
    int depth_ = 0;                         ///< the target's open containers
    std::vector<Value> deferred_;           ///< annotations held back for decoding together
    std::size_t pending_hint_ = 0;          ///< an object begun whose first member is not read yet
    bool open_pending_ = false;
    bool inforoot_ = false;                 ///< reading the value of a first _DataInfo_ member
    bool infowait_ = false;                 ///< read: the next member tells what the object is
    std::string infokey_;                   ///< that member's name, as written
    Value infoval_;                         ///< and its value

    bool gathering() const {
        return capdepth_ > 0 || inforoot_;
    }

    void flush_pending();                   ///< an object begun but not yet given to the target
    void finish_capture();
    void closed();                          ///< a container of the target has ended
    void flush_deferred();
    void info_done();                       ///< the _DataInfo_ value is read
    void info_out();                        ///< ... and given to the target, as an ordinary member
};

/** @brief Whether a member name is a JData keyword (with or without jsonlab's prefixes) */
bool jdata_keyword(const char* p, std::size_t n);

} // namespace jdai
