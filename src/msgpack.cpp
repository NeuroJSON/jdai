// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    msgpack.cpp
 * @brief   MessagePack reading and writing (https://github.com/msgpack/msgpack/blob/master/spec.md)
 *
 * Ported from mimagen's MpReader/MpWriter (mima_bjdata.cpp) onto jdai values. Integers keep the
 * type their encoding names (positive fixints as uint8, negative ones as int8, as jsonlab's
 * loadmsgpack gives them); bin becomes a Byte NDArray and ext an Extension (its signed type id
 * stored as uint64); non-text map keys become their text. The writer uses the smallest encoding
 * of each value, as msgpack's own packers do; doubles stay float64 unless asked otherwise.
 *
 * Also read (and, with packed, written): the typed N-D arrays and containers of unknown length
 * proposed for MessagePack in https://github.com/msgpack/msgpack/pull/267 and issue #268:
 *   0xc1 [type 0xca-0xd3] [D] [N1..ND, big-endian uint32] [values, big-endian, row-major]
 *   0xc1 0xc3 ... 0xc1 0xc2 (an array of unknown length), 0xc1 0x01 ... 0xc1 0x00 (a map)
 * 0xc1 before an array or map marker (records with a template) is not read.
 */

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#include "bits.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/builder.hpp"
#include "threads.hpp"

namespace jdai {

namespace {

struct MpReader {
    const std::uint8_t* s;
    std::size_t n;
    const ReadOptions& o;
    int depth = 0;

    MpReader(const std::uint8_t* b, std::size_t len, const ReadOptions& opt) : s(b), n(len), o(opt) {}

    void need(std::size_t p, std::uint64_t k) const {
        if (p > n || k > n - p) {
            throw Error("msgpack: unexpected end of data", n);
        }
    }

    std::uint64_t be(std::size_t& p, int nb) const {
        need(p, static_cast<std::uint64_t>(nb));
        std::uint64_t v = 0;

        for (int k = 0; k < nb; ++k) {
            v = (v << 8) | s[p + static_cast<std::size_t>(k)];
        }

        p += static_cast<std::size_t>(nb);
        return v;
    }

    Value list(std::size_t& p, std::uint64_t len) {
        if (len > n - p) {
            throw Error("msgpack: an array longer than the data", p);
        }

        std::vector<Value> items;
        items.reserve(static_cast<std::size_t>(len));

        for (std::uint64_t k = 0; k < len; ++k) {
            items.push_back(value(p));
        }

        return Value::array(std::move(items));
    }

    /** @brief Whether 0xc1 and the given byte (the end of a container of unknown length) come at p */
    bool end_marker(std::size_t p, std::uint8_t b) const {
        need(p, 2);
        return s[p] == 0xC1 && s[p + 1] == b;
    }

    /** @brief An array of unknown length (0xc1 0xc3 read): its values up to 0xc1 0xc2 */
    Value open_list(std::size_t& p) {
        std::vector<Value> items;

        while (!end_marker(p, 0xC2)) {
            items.push_back(value(p));
        }

        p += 2;
        return Value::array(std::move(items));
    }

    /** @brief A map of unknown length (0xc1 0x01 read): its keys and values up to 0xc1 0x00 */
    Value open_map(std::size_t& p) {
        Members m;

        while (!end_marker(p, 0x00)) {
            std::string key = map_key(p);
            m.push_back(std::make_pair(std::move(key), value(p)));
        }

        p += 2;
        return Value::object(std::move(m));
    }

    /** @brief A typed N-D array (0xc1 and its type read): D, the dimensions, the values */
    Value typed_array(std::size_t& p, std::uint8_t type) {
        static const DType types[] = {DType::Single, DType::Double, DType::UInt8, DType::UInt16, DType::UInt32,
                                      DType::UInt64, DType::Int8, DType::Int16, DType::Int32, DType::Int64
                                     };
        const DType t = types[type - 0xCA];
        const std::size_t es = dtype_size(t);
        const std::size_t at = p;
        const int nd = static_cast<int>(be(p, 1));
        std::vector<std::uint64_t> dims;
        std::uint64_t count = 1;

        for (int k = 0; k < nd; ++k) {
            const std::uint64_t d = be(p, 4);

            if (d && count > (std::numeric_limits<std::uint64_t>::max() / es) / d) {
                throw Error("msgpack: a typed array too large", at);
            }

            dims.push_back(d);
            count *= d;
        }

        need(p, count * es);
        const std::uint8_t* q = s + p;
        p += static_cast<std::size_t>(count * es);

        if (nd == 0) {
            // no dimensions: one value
            std::uint64_t u = 0;

            for (std::size_t b = 0; b < es; ++b) {
                u = (u << 8) | q[b];
            }

            return scalar(t, u);
        }

        NDArray a = NDArray::make(t, dims, Order::RowMajor, false, o.allocator);
        std::uint8_t* d = a.buf.data;

        // big-endian values: in the host's order
        const std::uint16_t one = 1;

        if (*reinterpret_cast<const std::uint8_t*>(&one) == 0 || es == 1) {
            std::memcpy(d, q, static_cast<std::size_t>(count * es));
        } else {
            for (std::uint64_t k = 0; k < count; ++k) {
                for (std::size_t b = 0; b < es; ++b) {
                    d[k * es + b] = q[k * es + es - 1 - b];
                }
            }
        }

        return Value(std::move(a));
    }

    /** @brief A number of type t from its big-endian bits */
    static Value scalar(DType t, std::uint64_t u) {
        switch (t) {
            case DType::Single: {
                const std::uint32_t w = static_cast<std::uint32_t>(u);
                float f;
                std::memcpy(&f, &w, 4);
                return Value::number(DType::Single, f);
            }

            case DType::Double: {
                double d;
                std::memcpy(&d, &u, 8);
                return Value(d);
            }

            case DType::Int8:
                return Value::integer(static_cast<std::int8_t>(u), t);

            case DType::Int16:
                return Value::integer(static_cast<std::int16_t>(u), t);

            case DType::Int32:
                return Value::integer(static_cast<std::int32_t>(u), t);

            case DType::Int64:
                return Value::integer(static_cast<std::int64_t>(u), t);

            default:
                return Value::uinteger(u, t);
        }
    }

    /** @brief After 0xc1: a typed N-D array or a container of unknown length */
    Value extended(std::size_t& p) {
        need(p, 1);
        const std::size_t at = p - 1;
        const std::uint8_t t = s[p++];

        if (t >= 0xCA && t <= 0xD3) {
            return typed_array(p, t);
        }

        if (t == 0xC3) {
            return open_list(p);
        }

        if (t == 0x01) {
            return open_map(p);
        }

        if (t == 0xC2 || t == 0x00) {
            throw Error("msgpack: the end of a container of unknown length (0xc1) where none is open", at);
        }

        if ((t >= 0x80 && t <= 0x9F) || (t >= 0xDC && t <= 0xDF)) {
            throw Error("msgpack: records with a template (0xc1 before an array or map) are not read", at);
        }

        throw Error("msgpack: an unknown 0xc1 form", at);
    }

    /** @brief A map key: text, or a number, boolean or nil as text */
    std::string map_key(std::size_t& p) {
        const std::size_t at = p;
        const Value kv = value(p);
        std::string key;

        if (kv.is_string()) {
            key = kv.str();
        } else if (kv.is_number()) {
            if (dtype_is_integer(kv.dtype())) {
                key = dtype_is_signed(kv.dtype()) ? std::to_string(kv.as_int64()) : std::to_string(kv.as_uint64());
            } else {
                char buf[40];
                std::snprintf(buf, sizeof buf, "%.17g", kv.as_double());
                key = buf;
            }
        } else if (kv.is_bool()) {
            key = kv.as_bool() ? "true" : "false";
        } else if (kv.is_null()) {
            key = "null";
        } else {
            throw Error("msgpack: a map key must be text, a number, a boolean or nil", at);
        }

        return key;
    }

    Value map(std::size_t& p, std::uint64_t len) {
        if (len > n - p) {
            throw Error("msgpack: a map longer than the data", p);
        }

        Members m;
        m.reserve(static_cast<std::size_t>(len));

        for (std::uint64_t k = 0; k < len; ++k) {
            std::string key = map_key(p);
            m.push_back(std::make_pair(std::move(key), value(p)));
        }

        return Value::object(std::move(m));
    }

    Value text(std::size_t& p, std::uint64_t len) {
        need(p, len);
        std::string t(reinterpret_cast<const char*>(s + p), static_cast<std::size_t>(len));
        p += static_cast<std::size_t>(len);
        return Value(std::move(t));
    }

    Value bin(std::size_t& p, std::uint64_t len) {
        need(p, len);
        NDArray a = NDArray::make(DType::Byte, std::vector<std::uint64_t>(1, len), Order::RowMajor, false, o.allocator);

        if (len) {
            std::memcpy(a.buf.data, s + p, static_cast<std::size_t>(len));
        }

        p += static_cast<std::size_t>(len);
        return Value(std::move(a));
    }

    Value ext(std::size_t& p, std::uint64_t len) {
        need(p, 1);
        const std::int64_t type = static_cast<std::int8_t>(s[p++]);
        need(p, len);
        std::vector<std::uint8_t> b(s + p, s + p + static_cast<std::size_t>(len));
        p += static_cast<std::size_t>(len);
        return Value::extension(static_cast<std::uint64_t>(type), std::move(b));
    }

    Value value(std::size_t& p) {
        return stack_guard([&]() {
            return value_here(p);
        });
    }

    Value value_here(std::size_t& p) {
        need(p, 1);

        if (++depth > o.max_depth) {
            throw Error("msgpack: the data are nested too deeply", p);
        }

        Value v = value_inner(p);
        --depth;
        return v;
    }

    Value value_inner(std::size_t& p) {
        const std::uint8_t c = s[p++];

        if (c <= 0x7F) {
            return Value::uinteger(c, DType::UInt8);
        }

        if (c >= 0xE0) {
            return Value::integer(static_cast<std::int8_t>(c), DType::Int8);
        }

        if ((c & 0xF0) == 0x80) {
            return map(p, c & 0x0F);
        }

        if ((c & 0xF0) == 0x90) {
            return list(p, c & 0x0F);
        }

        if ((c & 0xE0) == 0xA0) {
            return text(p, c & 0x1F);
        }

        switch (c) {
            case 0xC0:
                return Value();

            case 0xC1:
                return extended(p);

            case 0xC2:
                return Value(false);

            case 0xC3:
                return Value(true);

            case 0xC4:
            case 0xC5:
            case 0xC6:
                return bin(p, be(p, c == 0xC4 ? 1 : c == 0xC5 ? 2 : 4));

            case 0xC7:
            case 0xC8:
            case 0xC9:
                return ext(p, be(p, c == 0xC7 ? 1 : c == 0xC8 ? 2 : 4));

            case 0xCA: {
                const std::uint32_t u = static_cast<std::uint32_t>(be(p, 4));
                float f;
                std::memcpy(&f, &u, 4);
                return Value::number(DType::Single, f);
            }

            case 0xCB: {
                const std::uint64_t u = be(p, 8);
                double d;
                std::memcpy(&d, &u, 8);
                return Value(d);
            }

            case 0xCC:
                return Value::uinteger(be(p, 1), DType::UInt8);

            case 0xCD:
                return Value::uinteger(be(p, 2), DType::UInt16);

            case 0xCE:
                return Value::uinteger(be(p, 4), DType::UInt32);

            case 0xCF:
                return Value::uinteger(be(p, 8), DType::UInt64);

            case 0xD0:
                return Value::integer(static_cast<std::int8_t>(be(p, 1)), DType::Int8);

            case 0xD1:
                return Value::integer(static_cast<std::int16_t>(be(p, 2)), DType::Int16);

            case 0xD2:
                return Value::integer(static_cast<std::int32_t>(be(p, 4)), DType::Int32);

            case 0xD3:
                return Value::integer(static_cast<std::int64_t>(be(p, 8)), DType::Int64);

            case 0xD4:
            case 0xD5:
            case 0xD6:
            case 0xD7:
            case 0xD8:
                return ext(p, std::uint64_t(1) << (c - 0xD4));

            case 0xD9:
            case 0xDA:
            case 0xDB:
                return text(p, be(p, c == 0xD9 ? 1 : c == 0xDA ? 2 : 4));

            case 0xDC:
            case 0xDD:
                return list(p, be(p, c == 0xDC ? 2 : 4));

            case 0xDE:
            case 0xDF:
                return map(p, be(p, c == 0xDE ? 2 : 4));

            default:
                throw Error("msgpack: an unknown type byte", p - 1);
        }
    }

    // ---- into a builder: containers, text and numbers here, the rest through the Value readers ----

    void emit(std::size_t& p, Builder& b) {
        need(p, 1);
        const std::uint8_t c = s[p];

        // what holds no other value needs no check of the stack
        if (depth < o.max_depth && (c <= 0x7F || c >= 0xE0 || c == 0xCB || (c & 0xE0) == 0xA0)) {
            ++p;
            plain(c, p, b);
            return;
        }

        stack_guard([&]() {
            emit_here(p, b);
        });
    }

    void emit_here(std::size_t& p, Builder& b) {
        if (++depth > o.max_depth) {
            throw Error("msgpack: the data are nested too deeply", p);
        }

        const std::uint8_t c = s[p++];

        if ((c & 0xF0) == 0x80) {
            map_to(p, c & 0x0F, b);
        } else if ((c & 0xF0) == 0x90) {
            list_to(p, c & 0x0F, b);
        } else if (c == 0xDC || c == 0xDD) {
            list_to(p, be(p, c == 0xDC ? 2 : 4), b);
        } else if (c == 0xDE || c == 0xDF) {
            map_to(p, be(p, c == 0xDE ? 2 : 4), b);
        } else if (c == 0xC1) {
            extended_to(p, b);
        } else {
            plain(c, p, b);
        }

        --depth;
    }

    /** @brief A value that is no container, its type byte c read */
    void plain(std::uint8_t c, std::size_t& p, Builder& b) {
        if (c <= 0x7F) {
            b.uinteger(c, DType::UInt8);
        } else if (c >= 0xE0) {
            b.integer(static_cast<std::int8_t>(c), DType::Int8);
        } else if ((c & 0xE0) == 0xA0) {
            text_to(p, c & 0x1F, b);
        } else if (c == 0xCB) {
            const std::uint64_t u = be(p, 8);
            double d;
            std::memcpy(&d, &u, 8);
            b.real(d, DType::Double);
        } else if (c >= 0xD9 && c <= 0xDB) {
            text_to(p, be(p, c == 0xD9 ? 1 : c == 0xDA ? 2 : 4), b);
        } else {
            --p;
            jdai::emit(value_inner(p), b);  // the other numbers, booleans, nil, bin and ext
        }
    }

    void text_to(std::size_t& p, std::uint64_t len, Builder& b) {
        need(p, len);
        const char* t = reinterpret_cast<const char*>(s + p);
        p += static_cast<std::size_t>(len);
        b.string(t, static_cast<std::size_t>(len));
    }

    void key_to(std::size_t& p, Builder& b) {
        need(p, 1);
        const std::uint8_t c = s[p];

        if ((c & 0xE0) == 0xA0 || c == 0xD9) {
            ++p;
            const std::uint64_t len = c == 0xD9 ? be(p, 1) : c & 0x1F;
            need(p, len);
            const char* t = reinterpret_cast<const char*>(s + p);
            p += static_cast<std::size_t>(len);
            b.key(t, static_cast<std::size_t>(len));
        } else {
            const std::string k = map_key(p);
            b.key(k.data(), k.size());
        }
    }

    void list_to(std::size_t& p, std::uint64_t len, Builder& b) {
        if (len > n - p) {
            throw Error("msgpack: an array longer than the data", p);
        }

        b.begin_array(static_cast<std::size_t>(len));

        for (std::uint64_t k = 0; k < len; ++k) {
            emit(p, b);
        }

        b.end_array();
    }

    void map_to(std::size_t& p, std::uint64_t len, Builder& b) {
        if (len > n - p) {
            throw Error("msgpack: a map longer than the data", p);
        }

        b.begin_object(static_cast<std::size_t>(len));

        for (std::uint64_t k = 0; k < len; ++k) {
            key_to(p, b);
            emit(p, b);
        }

        b.end_object();
    }

    /** @brief After 0xc1: a container of unknown length, or what extended() reads */
    void extended_to(std::size_t& p, Builder& b) {
        need(p, 1);

        if (s[p] == 0xC3) {
            ++p;
            b.begin_array(0);

            while (!end_marker(p, 0xC2)) {
                emit(p, b);
            }

            p += 2;
            b.end_array();
        } else if (s[p] == 0x01) {
            ++p;
            b.begin_object(0);

            while (!end_marker(p, 0x00)) {
                key_to(p, b);
                emit(p, b);
            }

            p += 2;
            b.end_object();
        } else {
            jdai::emit(extended(p), b);
        }
    }
};

struct MpWriter {
    std::string& out;
    bool doubles_as_int;
    bool packed;                            ///< N-D arrays as 0xc1 typed arrays (msgpack PR 267)

    MpWriter(std::string& o, bool d, bool pk) : out(o), doubles_as_int(d), packed(pk) {}

    void be(std::uint64_t v, int nb) {
        for (int k = nb - 1; k >= 0; --k) {
            out.push_back(static_cast<char>((v >> (8 * k)) & 0xFF));
        }
    }

    void head(std::uint64_t len, unsigned fix, unsigned fixmax, unsigned c16, unsigned c32, unsigned c8 = 0) {
        if (len <= fixmax) {
            out.push_back(static_cast<char>(fix | len));
        } else if (c8 && len <= 255) {
            out.push_back(static_cast<char>(c8));
            be(len, 1);
        } else if (len <= 65535) {
            out.push_back(static_cast<char>(c16));
            be(len, 2);
        } else {
            out.push_back(static_cast<char>(c32));
            be(len, 4);
        }
    }

    void str(const std::string& s) {
        head(s.size(), 0xA0, 31, 0xDA, 0xDB, 0xD9);
        out += s;
    }

    void uint(std::uint64_t u) {
        if (u <= 127) {
            out.push_back(static_cast<char>(u));
        } else if (u <= 0xFF) {
            out.push_back('\xCC');
            be(u, 1);
        } else if (u <= 0xFFFF) {
            out.push_back('\xCD');
            be(u, 2);
        } else if (u <= 0xFFFFFFFFULL) {
            out.push_back('\xCE');
            be(u, 4);
        } else {
            out.push_back('\xCF');
            be(u, 8);
        }
    }

    void sint(std::int64_t i) {
        if (i >= 0) {
            uint(static_cast<std::uint64_t>(i));
            return;
        }

        const std::uint64_t bits = static_cast<std::uint64_t>(i);

        if (i >= -32) {
            out.push_back(static_cast<char>(bits & 0xFF));
        } else if (i >= -128) {
            out.push_back('\xD0');
            be(bits, 1);
        } else if (i >= -32768) {
            out.push_back('\xD1');
            be(bits, 2);
        } else if (i >= -2147483648LL) {
            out.push_back('\xD2');
            be(bits, 4);
        } else {
            out.push_back('\xD3');
            be(bits, 8);
        }
    }

    void f64(double d) {
        if (doubles_as_int && std::isfinite(d) && d == std::floor(d) && std::fabs(d) <= 9007199254740992.0) {
            sint(static_cast<std::int64_t>(d));
            return;
        }

        std::uint64_t u;
        std::memcpy(&u, &d, 8);
        out.push_back('\xCB');
        be(u, 8);
    }

    void f32(float f) {
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        out.push_back('\xCA');
        be(u, 4);
    }

    void number(const Value& v) {
        const DType t = v.dtype();

        if (dtype_is_signed(t)) {
            sint(v.as_int64());
        } else if (dtype_is_integer(t) || t == DType::Byte) {
            uint(v.as_uint64());
        } else if (t == DType::Double) {
            f64(v.as_double());
        } else {
            f32(static_cast<float>(v.as_double()));   // half and single
        }
    }

    void element(const NDArray& a, std::uint64_t k) {
        const std::uint8_t* q = a.bytes() + static_cast<std::size_t>(k) * a.elem_size();

        switch (a.dtype) {
            case DType::Bool:
                out.push_back(*q ? '\xC3' : '\xC2');
                return;

            case DType::Int8:
            case DType::Int16:
            case DType::Int32:
            case DType::Int64: {
                std::uint64_t u = 0;
                const std::size_t es = dtype_size(a.dtype);
                std::memcpy(&u, q, es);

                if (es < 8 && ((u >> (8 * es - 1)) & 1)) {
                    u |= ~std::uint64_t(0) << (8 * es);
                }

                sint(static_cast<std::int64_t>(u));
                return;
            }

            case DType::UInt8:
            case DType::UInt16:
            case DType::UInt32:
            case DType::UInt64:
            case DType::Byte:
            case DType::Char: {
                std::uint64_t u = 0;
                std::memcpy(&u, q, dtype_size(a.dtype));
                uint(u);
                return;
            }

            case DType::Double:
                f64(a.get(k));
                return;

            default:
                f32(static_cast<float>(a.get(k)));
        }
    }

    void nested(const NDArray& a, std::size_t level, std::uint64_t& k) {
        head(a.dims[level], 0x90, 15, 0xDC, 0xDD);

        for (std::uint64_t i = 0; i < a.dims[level]; ++i) {
            if (level + 1 < a.dims.size()) {
                nested(a, level + 1, k);
            } else {
                element(a, k++);
            }
        }
    }

    void ndarray(const NDArray& a0) {
        if (a0.complex) {
            throw Error("msgpack: complex arrays have no MessagePack form; encode them as JData first");
        }

        if (a0.dtype == DType::Byte && a0.dims.size() == 1) {
            head(a0.numel(), 0, 0, 0xC5, 0xC6, 0xC4);
            out.append(reinterpret_cast<const char*>(a0.bytes()), a0.nbytes());
            return;
        }

        const NDArray a = a0.order == Order::RowMajor || a0.order_free() ? a0 : a0.to_order(Order::RowMajor);

        if (packed) {
            typed(a);
            return;
        }

        if (bits::too_many_empty_rows(a.dims)) {
            throw Error("msgpack: an array without elements has too many empty rows for lists");
        }

        std::uint64_t k = 0;
        nested(a, 0, k);
    }

    /** @brief A row-major array as a typed N-D array: 0xc1, its type marker, D, the dimensions
     *  (big-endian uint32), the values (big-endian); bool, char and byte as uint8, half as float32 */
    void typed(const NDArray& a) {
        DType t = a.dtype;
        unsigned mk;

        switch (t) {
            case DType::Single:
                mk = 0xCA;
                break;

            case DType::Double:
                mk = 0xCB;
                break;

            case DType::UInt16:
                mk = 0xCD;
                break;

            case DType::UInt32:
                mk = 0xCE;
                break;

            case DType::UInt64:
                mk = 0xCF;
                break;

            case DType::Int8:
                mk = 0xD0;
                break;

            case DType::Int16:
                mk = 0xD1;
                break;

            case DType::Int32:
                mk = 0xD2;
                break;

            case DType::Int64:
                mk = 0xD3;
                break;

            case DType::Half:
                mk = 0xCA;
                t = DType::Single;
                break;

            default:
                mk = 0xCC;
                t = DType::UInt8;
                break;
        }

        if (a.dims.size() > 255) {
            throw Error("msgpack: a typed array has at most 255 dimensions");
        }

        out.push_back('\xC1');
        out.push_back(static_cast<char>(mk));
        out.push_back(static_cast<char>(a.dims.size()));

        for (std::size_t k = 0; k < a.dims.size(); ++k) {
            if (a.dims[k] > 0xFFFFFFFFULL) {
                throw Error("msgpack: a typed array's dimension is above 2^32 - 1");
            }

            be(a.dims[k], 4);
        }

        const std::uint64_t n = a.numel();
        const std::size_t es = dtype_size(t);

        for (std::uint64_t k = 0; k < n; ++k) {
            std::uint64_t u = 0;

            if (t == a.dtype) {
                std::memcpy(&u, a.bytes() + static_cast<std::size_t>(k) * es, es);
            } else if (t == DType::Single) {
                const float f = static_cast<float>(a.get(k));
                std::uint32_t w;
                std::memcpy(&w, &f, 4);
                u = w;
            } else {
                u = a.bytes()[static_cast<std::size_t>(k)];   // bool, char, byte: one byte each
            }

            be(u, static_cast<int>(es));
        }
    }

    void any(const Value& v) {
        stack_guard([&]() {
            any_here(v);
        });
    }

    void any_here(const Value& v) {
        switch (v.kind()) {
            case Value::Null:
                out.push_back('\xC0');
                return;

            case Value::Bool:
                out.push_back(v.as_bool() ? '\xC3' : '\xC2');
                return;

            case Value::Number:
                number(v);
                return;

            case Value::String:
            case Value::BigNum:
                str(v.str());
                return;

            case Value::Array:
                head(v.size(), 0x90, 15, 0xDC, 0xDD);

                for (std::size_t k = 0; k < v.size(); ++k) {
                    any(v.array_items()[k]);
                }

                return;

            case Value::Object:
                head(v.size(), 0x80, 15, 0xDE, 0xDF);

                for (std::size_t k = 0; k < v.size(); ++k) {
                    str(v.members()[k].first);
                    any(v.members()[k].second);
                }

                return;

            case Value::ND:
                ndarray(v.nd());
                return;

            case Value::Ext: {
                const Extension& e = v.ext();
                const std::size_t len = e.bytes.size();

                if (len == 1 || len == 2 || len == 4 || len == 8 || len == 16) {
                    const int lg = len == 1 ? 0 : len == 2 ? 1 : len == 4 ? 2 : len == 8 ? 3 : 4;
                    out.push_back(static_cast<char>(0xD4 + lg));
                } else {
                    head(len, 0, 0, 0xC8, 0xC9, 0xC7);
                }

                out.push_back(static_cast<char>(static_cast<std::int8_t>(static_cast<std::int64_t>(e.type))));
                out.append(reinterpret_cast<const char*>(e.bytes.data()), len);
                return;
            }
        }
    }
};

} // namespace

Value parse_msgpack(const std::uint8_t* p, std::size_t n, std::size_t& at, const ReadOptions& o) {
    MpReader r(p, n, o);
    return r.value(at);
}

Value parse_msgpack(const std::uint8_t* p, std::size_t n, const ReadOptions& o) {
    std::size_t at = 0;
    std::vector<Value> docs;

    while (at < n) {
        docs.push_back(parse_msgpack(p, n, at, o));
    }

    if (docs.empty()) {
        throw Error("msgpack: no data");
    }

    return docs.size() == 1 ? docs[0] : Value::array(std::move(docs));
}

void parse_msgpack(const std::uint8_t* p, std::size_t n, Builder& b, const ReadOptions& o) {
    MpReader r(p, n, o);
    std::size_t at = 0;

    if (!n) {
        throw Error("msgpack: no data");
    }

    while (at < n) {
        r.emit(at, b);
    }
}

std::string dump_msgpack(const Value& v, bool doubles_as_int, bool packed) {
    std::string out;
    MpWriter w(out, doubles_as_int, packed);
    w.any(v);
    return out;
}

} // namespace jdai
