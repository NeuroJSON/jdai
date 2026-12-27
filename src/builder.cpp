// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    builder.cpp
 * @brief   ValueBuilder (events to jdai::Value trees), emit (a tree as events), and DecodingBuilder
 *          (JData annotations decoded on the way to another builder)
 */

#include <cmath>
#include <cstring>
#include <limits>

#include "jdai/builder.hpp"

#include "threads.hpp"

namespace jdai {

// ----------------------------------------------------------------------
// ValueBuilder
// ----------------------------------------------------------------------

void ValueBuilder::put(Value&& v) {
    if (stack_.empty()) {
        roots_.push_back(std::move(v));
        return;
    }

    Frame& f = stack_.back();

    if (f.v.is_array()) {
        f.v.array_items_mut().push_back(std::move(v));
    } else {
        f.v.append(f.key, std::move(v));
    }
}

void ValueBuilder::null() {
    put(Value());
}

void ValueBuilder::boolean(bool b) {
    put(Value(b));
}

void ValueBuilder::integer(std::int64_t v, DType t) {
    put(Value::integer(v, t));
}

void ValueBuilder::uinteger(std::uint64_t v, DType t) {
    put(Value::uinteger(v, t));
}

void ValueBuilder::real(double v, DType t) {
    put(Value::number(t, v));
}

void ValueBuilder::string(const char* p, std::size_t n) {
    put(Value(std::string(p, n)));
}

void ValueBuilder::bignum(const char* p, std::size_t n) {
    put(Value::bignum(std::string(p, n)));
}

void ValueBuilder::begin_array(std::size_t hint) {
    Frame f;
    f.v = Value::array();

    if (hint) {
        f.v.array_items_mut().reserve(std::min<std::size_t>(hint, std::size_t(1) << 20));
    }

    stack_.push_back(std::move(f));
}

void ValueBuilder::end_array() {
    Value v = std::move(stack_.back().v);
    stack_.pop_back();
    put(std::move(v));
}

void ValueBuilder::begin_object(std::size_t hint) {
    Frame f;
    f.v = Value::object();

    if (hint) {
        f.v.members_mut().reserve(std::min<std::size_t>(hint, std::size_t(1) << 20));
    }

    stack_.push_back(std::move(f));
}

void ValueBuilder::key(const char* p, std::size_t n) {
    stack_.back().key.assign(p, n);
}

void ValueBuilder::end_object() {
    end_array();
}

void ValueBuilder::ndarray(NDArray&& a) {
    put(Value(std::move(a)));
}

void ValueBuilder::value(Value&& v) {
    put(std::move(v));
}

// ----------------------------------------------------------------------
// emit
// ----------------------------------------------------------------------

void emit_here(const Value& v, Builder& b);

void emit(const Value& v, Builder& b) {
    stack_guard([&]() {
        emit_here(v, b);
    });
}

void emit_here(const Value& v, Builder& b) {
    switch (v.kind()) {
        case Value::Null:
            b.null();
            return;

        case Value::Bool:
            b.boolean(v.as_bool());
            return;

        case Value::Number: {
            const DType t = v.dtype();

            if (dtype_is_signed(t)) {
                b.integer(v.as_int64(), t);
            } else if (dtype_is_integer(t) || t == DType::Byte) {
                b.uinteger(v.as_uint64(), t);
            } else {
                b.real(v.as_double(), t);
            }

            return;
        }

        case Value::String:
            b.string(v.str().data(), v.str().size());
            return;

        case Value::BigNum:
            b.bignum(v.str().data(), v.str().size());
            return;

        case Value::Array: {
            const std::vector<Value>& items = v.array_items();
            b.begin_array(items.size());

            for (std::size_t k = 0; k < items.size(); ++k) {
                emit(items[k], b);
            }

            b.end_array();
            return;
        }

        case Value::Object: {
            const Members& m = v.members();
            b.begin_object(m.size());

            for (std::size_t k = 0; k < m.size(); ++k) {
                b.key(m[k].first.data(), m[k].first.size());
                emit(m[k].second, b);
            }

            b.end_object();
            return;
        }

        case Value::ND: {
            NDArray a = v.nd();                 // shares the buffer
            b.ndarray(std::move(a));
            return;
        }

        case Value::Ext:
            b.value(Value(v));
            return;
    }
}

// ----------------------------------------------------------------------
// DecodingBuilder
// ----------------------------------------------------------------------

bool jdata_keyword(const char* p, std::size_t n) {
    // _Name_, x0x5F_Name_ (MATLAB's encodevarname), x_Name_ (jdataencode's prefix)
    if (n >= 6 && std::memcmp(p, "x0x5F_", 6) == 0) {
        p += 5;
        n -= 5;
    } else if (n >= 2 && p[0] == 'x' && p[1] == '_') {
        p += 1;
        n -= 1;
    }

    if (n < 3 || p[0] != '_' || p[n - 1] != '_') {
        return false;
    }

    static const char* const words[] = {"_Array", "_ByteStream_", "_Enum"};

    for (const char* w : words) {
        const std::size_t k = std::strlen(w);

        if (n >= k && std::memcmp(p, w, k) == 0) {
            return true;
        }
    }

    return false;
}

/** @brief Whether a member name is _DataInfo_ (with or without jsonlab's prefixes) */
static bool jdata_infokey(const char* p, std::size_t n) {
    return (n == 10 && std::memcmp(p, "_DataInfo_", 10) == 0) || (n == 11 && std::memcmp(p, "x_DataInfo_", 11) == 0) ||
           (n == 15 && std::memcmp(p, "x0x5F_DataInfo_", 15) == 0);
}

/** @brief v with the arrays held by owner copied; v itself when it has none */
static Value owned(const Value& v, const std::shared_ptr<void>& owner, Allocator* alloc) {
    if (JDAI_UNLIKELY(stack_low())) {       // on a new stack when this one runs low
        return stack_hop([&]() {
            return owned(v, owner, alloc);
        });
    }

    if (v.is_ndarray()) {
        const NDArray& a = v.nd();

        if (a.buf.owner.owner_before(owner) || owner.owner_before(a.buf.owner)) {
            return v;
        }

        NDArray r = NDArray::make(a.dtype, a.dims, a.order, a.complex, alloc);

        if (a.nbytes()) {
            std::memcpy(r.buf.data, a.bytes(), a.nbytes());
        }

        return Value(std::move(r));
    }

    if (v.is_array()) {
        std::vector<Value> r;
        r.reserve(v.size());

        for (std::size_t k = 0; k < v.size(); ++k) {
            r.push_back(owned(v.array_items()[k], owner, alloc));
        }

        return Value::array(std::move(r));
    }

    if (v.is_object()) {
        std::vector<std::pair<std::string, Value>> r;
        r.reserve(v.size());

        for (std::size_t k = 0; k < v.size(); ++k) {
            r.push_back(std::make_pair(v.members()[k].first, owned(v.members()[k].second, owner, alloc)));
        }

        return Value::object(std::move(r));
    }

    return v;
}

void DecodingBuilder::own(Value& v) const {
    if (payloads_ && payloads_->use_count() > 1) {  // (1: the caller's own; every array was decoded)
        v = owned(v, *payloads_, o_.allocator);
    }
}

void DecodingBuilder::info_done() {
    inforoot_ = false;
    infowait_ = true;
    infoval_ = std::move(cap_.roots().back());
    cap_.roots().clear();
}

void DecodingBuilder::info_out() {
    flush_pending();
    t_.key(infokey_.data(), infokey_.size());
    Value d;
    t_.heavy([&]() {
        d = jdata_decode(infoval_, o_);
        own(d);
    });
    infoval_ = Value();
    emit(d, t_);
}

void DecodingBuilder::flush_pending() {
    if (open_pending_) {
        open_pending_ = false;
        ++depth_;
        t_.begin_object(pending_hint_);
    }
}

void DecodingBuilder::closed() {
    if (--depth_ == 0) {
        flush_deferred();
    }
}

void DecodingBuilder::flush_deferred() {
    if (deferred_.empty()) {
        return;
    }

    std::vector<Value> done(deferred_.size());
    t_.heavy([&]() {
        parallel_jobs(deferred_.size(), [&](std::size_t k) {
            done[k] = jdata_decode(deferred_[k], o_);
            deferred_[k] = Value();
        });

        for (Value& v : done) {
            own(v);
        }
    });
    deferred_.clear();

    for (std::size_t k = 0; k < done.size(); ++k) {
        t_.fill(k, std::move(done[k]));
    }
}

void DecodingBuilder::finish_capture() {
    Value v = std::move(cap_.roots().back());
    cap_.roots().clear();

    if (depth_ > 0 && t_.fills()) {         // inside a root: decoded with the root's others
        deferred_.push_back(std::move(v));
        t_.placeholder(deferred_.size() - 1);
        return;
    }

    Value d;
    t_.heavy([&]() {
        d = jdata_decode(v, o_);
        v = Value();
        own(d);
    });
    emit(d, t_);
}

#define JDAI_GATHER(call)                \
    if (gathering()) {                  \
        cap_.call;                      \
        if (inforoot_ && capdepth_ == 0) { \
            info_done();                \
        }                               \
        return;                         \
    }                                   \
    flush_pending();

void DecodingBuilder::null() {
    JDAI_GATHER(null())
    t_.null();
}

void DecodingBuilder::boolean(bool b) {
    JDAI_GATHER(boolean(b))
    t_.boolean(b);
}

void DecodingBuilder::integer(std::int64_t v, DType t) {
    JDAI_GATHER(integer(v, t))
    t_.integer(v, t);
}

void DecodingBuilder::uinteger(std::uint64_t v, DType t) {
    JDAI_GATHER(uinteger(v, t))
    t_.uinteger(v, t);
}

void DecodingBuilder::real(double v, DType t) {
    JDAI_GATHER(real(v, t))
    t_.real(v, t);
}

void DecodingBuilder::string(const char* p, std::size_t n) {
    JDAI_GATHER(string(p, n))

    // "_NaN_", "_Inf_", "-_Inf_", "+_Inf_" are numbers (as jdata_decode reads them)
    if (o_.special_strings && (n == 5 || n == 6)) {
        if (n == 5 && std::memcmp(p, "_NaN_", 5) == 0) {
            t_.real(std::numeric_limits<double>::quiet_NaN(), DType::Double);
            return;
        }

        if (n == 5 && std::memcmp(p, "_Inf_", 5) == 0) {
            t_.real(std::numeric_limits<double>::infinity(), DType::Double);
            return;
        }

        if (n == 6 && std::memcmp(p, "-_Inf_", 6) == 0) {
            t_.real(-std::numeric_limits<double>::infinity(), DType::Double);
            return;
        }

        if (n == 6 && std::memcmp(p, "+_Inf_", 6) == 0) {
            t_.real(std::numeric_limits<double>::infinity(), DType::Double);
            return;
        }
    }

    t_.string(p, n);
}

void DecodingBuilder::bignum(const char* p, std::size_t n) {
    JDAI_GATHER(bignum(p, n))
    t_.bignum(p, n);
}

void DecodingBuilder::begin_array(std::size_t hint) {
    if (gathering()) {
        ++capdepth_;
        cap_.begin_array(hint);
        return;
    }

    flush_pending();
    ++depth_;
    t_.begin_array(hint);
}

void DecodingBuilder::end_array() {
    if (gathering()) {
        cap_.end_array();

        if (--capdepth_ == 0) {
            if (inforoot_) {
                info_done();
            } else {
                finish_capture();
            }
        }

        return;
    }

    t_.end_array();
    closed();
}

void DecodingBuilder::begin_object(std::size_t hint) {
    if (gathering()) {
        ++capdepth_;
        cap_.begin_object(hint);
        return;
    }

    // whether it is an annotation is known at its first member
    flush_pending();
    open_pending_ = true;
    pending_hint_ = hint;
}

void DecodingBuilder::key(const char* p, std::size_t n) {
    if (gathering()) {
        cap_.key(p, n);
        return;
    }

    if (infowait_) {
        infowait_ = false;

        if (jdata_keyword(p, n)) {
            // {"_DataInfo_": .., "_ArrayType_": ..}: an annotation with its metadata
            open_pending_ = false;
            capdepth_ = 1;
            cap_.begin_object(pending_hint_);
            cap_.key(infokey_.data(), infokey_.size());
            cap_.value(std::move(infoval_));
            infoval_ = Value();
            cap_.key(p, n);
            return;
        }

        info_out();
        t_.key(p, n);
        return;
    }

    if (open_pending_ && jdata_keyword(p, n)) {
        open_pending_ = false;
        capdepth_ = 1;
        cap_.begin_object(pending_hint_);
        cap_.key(p, n);
        return;
    }

    if (open_pending_ && jdata_infokey(p, n)) {
        // its value is read aside; the next member tells whether this is an annotation
        infokey_.assign(p, n);
        inforoot_ = true;
        return;
    }

    flush_pending();
    t_.key(p, n);
}

void DecodingBuilder::end_object() {
    if (gathering()) {
        cap_.end_object();

        if (--capdepth_ == 0) {
            if (inforoot_) {
                info_done();
            } else {
                finish_capture();
            }
        }

        return;
    }

    if (infowait_) {                        // {"_DataInfo_": ..} alone
        infowait_ = false;
        info_out();
    }

    flush_pending();                        // {}: begun and ended
    t_.end_object();
    closed();
}

void DecodingBuilder::ndarray(NDArray&& a) {
    JDAI_GATHER(ndarray(std::move(a)))

    if (payloads_ && payloads_->use_count() > 1) {  // (_ArrayZipData_ of an object that is no annotation)
        Value v(std::move(a));
        own(v);
        a = v.nd();
    }

    if (o_.order != DecodeOptions::Keep) {
        const Order want = o_.order == DecodeOptions::RowMajor ? Order::RowMajor : Order::ColMajor;

        if (a.order_free()) {
            a.order = want;
        } else if (a.order != want) {
            NDArray r = a.to_order(want, o_.allocator);
            t_.ndarray(std::move(r));
            return;
        }
    }

    t_.ndarray(std::move(a));
}

void DecodingBuilder::value(Value&& v) {
    JDAI_GATHER(value(std::move(v)))
    Value d;
    t_.heavy([&]() {
        d = jdata_decode(v, o_);
        own(d);
    });
    emit(d, t_);
}

#undef JDAI_GATHER

} // namespace jdai
