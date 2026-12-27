// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    bjdata_read.cpp
 * @brief   The BJData (Draft 4) and UBJSON (Draft 12) reader
 *
 * Ported from the reader of mimagen's native data files (mima_native.cpp), without its
 * interpreter values: typed arrays are copied in one block (on threads when large) or referenced
 * in place, keeping their memory order; structure-of-arrays fields are filled on threads, and
 * dictionary strings are shared between records. The rest of the specification is covered too:
 * optimized objects, high-precision fields, extensions, and UBJSON's big-endian numbers.
 */

#include <algorithm>
#include <cstring>
#include <exception>
#include <thread>

#include "jdai/bjdata.hpp"
#include "jdai/builder.hpp"
#include "jdai/mmap.hpp"
#include "bits.hpp"
#include "jdai/codec.hpp"
#include "ndops.hpp"
#include "threads.hpp"

namespace jdai {

namespace {

bool host_little() {
    const std::uint16_t one = 1;
    unsigned char b;
    std::memcpy(&b, &one, 1);
    return b == 1;
}

void swap_bytes(std::uint8_t* p, std::size_t count, std::size_t es) {
    for (std::size_t k = 0; k < count; ++k, p += es) {
        std::reverse(p, p + es);
    }
}

/** @brief Copy n bytes, on threads when large (the page faults of the new memory are taken in parallel) */
void bulk_copy(std::uint8_t* dst, const std::uint8_t* src, std::size_t bytes) {
    const std::size_t nt = static_cast<std::size_t>(jdai::threads());

    if (bytes < (std::size_t(64) << 20) || nt <= 1) {
        std::memcpy(dst, src, bytes);
        return;
    }

    const std::size_t chunk = ((bytes / nt) + 4095) & ~std::size_t(4095);
    fork_join((bytes + chunk - 1) / chunk, [dst, src, chunk, bytes](std::size_t part) {
        const std::size_t off = part * chunk, len = std::min(chunk, bytes - off);
        std::memcpy(dst + off, src + off, len);
    });
}

/** @brief One field of a structure-of-arrays schema (or one element of an array field) */
struct Field {
    std::string name;
    char kind = 0;                          ///< 'f' fixed number, 'T', 'Z', 'S'/'H' fixed text, 'd' dictionary, 'O' offsets, '{', '['
    DType dt = DType::Double;               ///< for 'f'
    std::size_t width = 0;                  ///< payload bytes per record
    std::vector<Field> sub;                 ///< '{' members, '[' elements
    std::vector<Value> dict;                ///< 'd': the strings (or bignums)
    std::size_t oslot = 0;                  ///< 'O': index into the reader's offset-field list
    // where record e's bytes are: col + e * stride (set per payload; not for '{' or '[')
    const std::uint8_t* col = nullptr;
    std::size_t stride = 0;

    Field() {}
    Field(const Field&) = default;
    Field(Field&&) = default;
    Field& operator=(const Field&) = default;
    Field& operator=(Field&&) = default;

    /** @brief A nested schema freed on a new stack when this one runs low */
    ~Field() {
        if (JDAI_UNLIKELY(!sub.empty() && stack_low())) {
            stack_hop([&]() {
                std::vector<Field>().swap(sub);
            });
        }
    }
};

struct BjReader {
    const std::uint8_t* p;
    std::size_t n, at;
    const ReadOptions& o;
    const bool big;                         ///< numbers are big-endian (UBJSON)
    const bool swap;                        ///< multi-byte numbers need their bytes reversed
    int depth = 0;
    std::string path = "$";                 ///< the JSON-Mmap path of the value being read (o.mmap)

    BjReader(const std::uint8_t* b, std::size_t len, std::size_t start, const ReadOptions& opt)
        : p(b), n(len), at(start), o(opt), big(opt.ubjson), swap(opt.ubjson == host_little()) {}

    [[noreturn]] void bad(const std::string& what) const {
        throw Error("bjdata: " + what, at);
    }

    void need(std::uint64_t k) const {
        if (k > n - at) {
            throw Error("bjdata: unexpected end of data", n);
        }
    }

    std::uint8_t peek() const {
        if (at >= n) {
            throw Error("bjdata: unexpected end of data", n);
        }

        return p[at];
    }

    std::uint8_t next() {
        const std::uint8_t c = peek();
        ++at;
        return c;
    }

    void skip_noop() {
        while (at < n && p[at] == 'N') {
            ++at;
        }
    }

    /** @brief A no-op may take the place of a key, never of the value after one (spec, No-Op);
     *  checked only when the value has a marker (an untyped object) */
    void value_after_key() const {
        if (at < n && p[at] == 'N') {
            bad("a no-op between a key and its value");
        }
    }

    /** @brief An object member's key, no-ops before it skipped; typed: the object's value type */
    std::string member_key(char typed) {
        skip_noop();
        std::string key = text();
        zip = o.payloads && payload_key(key.data(), key.size());

        if (!typed) {
            value_after_key();
        }

        return key;
    }

    /** @brief A locator for the value at path that starts at at (after `pre` no-op bytes) */
    std::size_t open_loc(std::size_t pre) {
        MmapEntry e;
        e.path = path;
        e.start = at + 1;
        e.before = pre;
        e.fields = pre ? 3 : 2;
        o.mmap->entries.push_back(e);
        return o.mmap->entries.size() - 1;
    }

    void close_loc(std::size_t row) {
        MmapEntry& e = o.mmap->entries[row];
        e.length = at - (e.start - 1);
    }

    /** @brief An array item or member value (located when asked); sub: its path */
    Value located(const std::string& sub, char typed) {
        if (!o.mmap) {
            return typed ? value_of(typed) : value();
        }

        const std::size_t before = at;

        if (!typed) {
            skip_noop();
        }

        std::string base;
        base.swap(path);
        path = sub;
        const std::size_t row = open_loc(at - before);
        Value v = typed ? value_of(typed) : value();
        close_loc(row);
        path.swap(base);
        return v;
    }

    /** @brief nb bytes at q as an unsigned integer in the file's byte order */
    std::uint64_t word(const std::uint8_t* q, int nb) const {
        std::uint64_t v = 0;

        for (int b = 0; b < nb; ++b) {
            v |= static_cast<std::uint64_t>(q[big ? nb - 1 - b : b]) << (8 * b);
        }

        return v;
    }

    static int int_width(char t, bool& sign) {
        sign = t == 'i' || t == 'I' || t == 'l' || t == 'L';
        return t == 'i' || t == 'U' ? 1 : t == 'I' || t == 'u' ? 2 : t == 'l' || t == 'm' ? 4 : t == 'L' || t == 'M' ? 8 : 0;
    }

    /** @brief An integer of marker t (as int64; uint64 values above INT64_MAX wrap and are
     *  rejected where they are counts) */
    std::int64_t integer_of(char t) {
        bool sign;
        const int nb = int_width(t, sign);

        if (!nb) {
            bad(std::string("expected an integer marker, found '") + t + "'");
        }

        need(static_cast<std::uint64_t>(nb));
        std::uint64_t v = word(p + at, nb);
        at += static_cast<std::size_t>(nb);

        if (sign && nb < 8 && ((v >> (8 * nb - 1)) & 1)) {
            v |= ~std::uint64_t(0) << (8 * nb);
        }

        return static_cast<std::int64_t>(v);
    }

    std::uint64_t count() {
        const std::int64_t c = integer_of(static_cast<char>(next()));

        if (c < 0) {
            bad("a negative length or count");
        }

        return static_cast<std::uint64_t>(c);
    }

    std::string text() {
        const std::uint64_t len = count();
        need(len);
        std::string t(reinterpret_cast<const char*>(p + at), static_cast<std::size_t>(len));
        at += static_cast<std::size_t>(len);
        return t;
    }

    // ---- scalars ----

    /** @brief A number of fixed-size marker m at q (no bounds check) */
    Value number_at(char m, const std::uint8_t* q) const {
        switch (m) {
            case 'i':
                return Value::integer(static_cast<std::int8_t>(q[0]), DType::Int8);

            case 'U':
                return Value::uinteger(q[0], DType::UInt8);

            case 'B':
                return Value::uinteger(q[0], DType::Byte);

            case 'C':
                return Value(std::string(1, static_cast<char>(q[0])));

            case 'I':
                return Value::integer(static_cast<std::int16_t>(word(q, 2)), DType::Int16);

            case 'u':
                return Value::uinteger(word(q, 2), DType::UInt16);

            case 'l':
                return Value::integer(static_cast<std::int32_t>(word(q, 4)), DType::Int32);

            case 'm':
                return Value::uinteger(word(q, 4), DType::UInt32);

            case 'L':
                return Value::integer(static_cast<std::int64_t>(word(q, 8)), DType::Int64);

            case 'M':
                return Value::uinteger(word(q, 8), DType::UInt64);

            case 'h':
                return Value::number(DType::Half, half_to_float(static_cast<std::uint16_t>(word(q, 2))));

            case 'd': {
                const std::uint32_t w = static_cast<std::uint32_t>(word(q, 4));
                float f;
                std::memcpy(&f, &w, 4);
                return Value::number(DType::Single, f);
            }

            case 'D': {
                const std::uint64_t w = word(q, 8);
                double d;
                std::memcpy(&d, &w, 8);
                return Value(d);
            }

            default:
                return Value();
        }
    }

    static std::size_t fixed_size(char m) {
        switch (m) {
            case 'i':
            case 'U':
            case 'C':
            case 'B':
                return 1;

            case 'I':
            case 'u':
            case 'h':
                return 2;

            case 'l':
            case 'm':
            case 'd':
                return 4;

            case 'L':
            case 'M':
            case 'D':
                return 8;

            default:
                return 0;
        }
    }

    /** @brief A value whose marker m was just read */
    Value value_of(char m) {
        const std::size_t fs = fixed_size(m);

        if (fs) {
            need(fs);
            Value v = number_at(m, p + at);
            at += fs;
            return v;
        }

        switch (m) {
            case 'Z':
                return Value();

            case 'T':
                return Value(true);

            case 'F':
                return Value(false);

            case 'S':
                return Value(text());

            case 'H':
                return Value::bignum(text());

            case '[':
                return array();

            case '{':
                return object();

            case 'E': {
                const std::uint64_t type = count();
                const std::uint64_t len = count();
                need(len);
                std::vector<std::uint8_t> b(p + at, p + at + static_cast<std::size_t>(len));
                at += static_cast<std::size_t>(len);
                return Value::extension(type, std::move(b));
            }

            default:
                --at;
                bad(std::string("an unknown marker 0x") + "0123456789ABCDEF"[(m >> 4) & 15] + "0123456789ABCDEF"[m & 15]);
        }
    }

    Value value() {
        return stack_guard([&]() {
            return value_here();
        });
    }

    Value value_here() {
        skip_noop();

        if (++depth > o.max_depth) {
            bad("the data are nested too deeply");
        }

        const char m = static_cast<char>(next());
        Value v = value_of(m);
        --depth;
        return v;
    }

    // ---- into a builder: the containers and strings here, the rest through the Value readers ----

    /** @brief The number number_at would read, as its builder event */
    void number_to(char m, const std::uint8_t* q, Builder& b) const {
        switch (m) {
            case 'i':
                b.integer(static_cast<std::int8_t>(q[0]), DType::Int8);
                return;

            case 'U':
                b.uinteger(q[0], DType::UInt8);
                return;

            case 'B':
                b.uinteger(q[0], DType::Byte);
                return;

            case 'I':
                b.integer(static_cast<std::int16_t>(word(q, 2)), DType::Int16);
                return;

            case 'u':
                b.uinteger(word(q, 2), DType::UInt16);
                return;

            case 'l':
                b.integer(static_cast<std::int32_t>(word(q, 4)), DType::Int32);
                return;

            case 'm':
                b.uinteger(word(q, 4), DType::UInt32);
                return;

            case 'L':
                b.integer(static_cast<std::int64_t>(word(q, 8)), DType::Int64);
                return;

            case 'M':
                b.uinteger(word(q, 8), DType::UInt64);
                return;

            case 'h':
                b.real(half_to_float(static_cast<std::uint16_t>(word(q, 2))), DType::Half);
                return;

            case 'd': {
                const std::uint32_t w = static_cast<std::uint32_t>(word(q, 4));
                float f;
                std::memcpy(&f, &w, 4);
                b.real(f, DType::Single);
                return;
            }

            default: {                      // 'D'
                const std::uint64_t w = word(q, 8);
                double d;
                std::memcpy(&d, &w, 8);
                b.real(d, DType::Double);
            }
        }
    }

    /** @brief A list's item: a number at once, the rest by emit */
    void item(Builder& b) {
        const char m = at < n ? static_cast<char>(p[at]) : 'N';

        if (depth < o.max_depth && m != 'C' && fixed_size(m)) {
            ++at;
            emit_of(m, b);
        } else {
            emit(b);
        }
    }

    void emit(Builder& b) {
        stack_guard([&]() {
            emit_here(b);
        });
    }

    void emit_here(Builder& b) {
        skip_noop();

        if (++depth > o.max_depth) {
            bad("the data are nested too deeply");
        }

        emit_of(static_cast<char>(next()), b);
        --depth;
    }

    void emit_of(char m, Builder& b) {
        if (m == 'C') {
            need(1);
            b.string(reinterpret_cast<const char*>(p + at), 1);
            ++at;
            return;
        }

        const std::size_t fs = fixed_size(m);

        if (fs) {
            need(fs);
            const std::uint8_t* q = p + at;
            at += fs;
            number_to(m, q, b);
            return;
        }

        switch (m) {
            case 'Z':
                b.null();
                return;

            case 'T':
                b.boolean(true);
                return;

            case 'F':
                b.boolean(false);
                return;

            case 'S':
            case 'H': {
                const std::uint64_t len = count();
                need(len);
                const char* q = reinterpret_cast<const char*>(p + at);
                at += static_cast<std::size_t>(len);

                if (m == 'S') {
                    b.string(q, static_cast<std::size_t>(len));
                } else {
                    b.bignum(q, static_cast<std::size_t>(len));
                }

                return;
            }

            case '[':
                emit_array(b);
                return;

            case '{':
                emit_object(b);
                return;

            default:
                b.value(value_of(m));       // extensions (and the error for an unknown marker)
        }
    }

    void emit_array(Builder& b) {
        if (peek() == '$') {
            Value v = array();              // a typed (N-D) array, or structure-of-arrays records

            if (v.is_ndarray()) {
                NDArray a = v.nd();
                b.ndarray(std::move(a));
            } else {
                b.value(std::move(v));
            }

            return;
        }

        if (peek() == '#') {
            ++at;
            const std::uint64_t k = count();

            if (k > n - at) {
                bad("a count larger than the data");
            }

            b.begin_array(static_cast<std::size_t>(k));

            for (std::uint64_t i = 0; i < k; ++i) {
                item(b);
            }

            b.end_array();
            return;
        }

        b.begin_array(0);

        for (;;) {
            skip_noop();

            if (peek() == ']') {
                ++at;
                break;
            }

            item(b);
        }

        b.end_array();
    }

    void key_to(Builder& b) {
        skip_noop();
        const std::uint64_t len = count();
        need(len);
        b.key(reinterpret_cast<const char*>(p + at), static_cast<std::size_t>(len));
        zip = o.payloads && payload_key(reinterpret_cast<const char*>(p + at), static_cast<std::size_t>(len));
        at += static_cast<std::size_t>(len);
        value_after_key();
    }

    void emit_object(Builder& b) {
        if (peek() == '$') {
            b.value(object());              // a typed object, or columnar structure-of-arrays
            return;
        }

        if (peek() == '#') {
            ++at;
            const std::uint64_t k = count();

            if (k > n - at) {
                bad("a count larger than the data");
            }

            b.begin_object(static_cast<std::size_t>(k));

            for (std::uint64_t i = 0; i < k; ++i) {
                key_to(b);
                emit(b);
            }

            b.end_object();
            return;
        }

        b.begin_object(0);

        for (;;) {
            skip_noop();

            if (peek() == '}') {
                ++at;
                break;
            }

            key_to(b);
            emit(b);
        }

        b.end_object();
    }

    // ---- N-D dimensions ----

    /** @brief A list of nonnegative integers in array syntax (at '[' already consumed); nested
     *  is set when its first element is itself an array (the column-major wrapper) */
    std::vector<std::uint64_t> dims_list(bool allow_nested, bool& nested) {
        nested = false;
        std::vector<std::uint64_t> d;
        char t = 0;
        std::uint64_t k = 0;
        bool counted = false;

        if (peek() == '$') {
            ++at;
            t = static_cast<char>(next());

            if (next() != '#') {
                bad("a typed dimension list without a count");
            }

            k = count();
            counted = true;
        } else if (peek() == '#') {
            ++at;
            k = count();
            counted = true;
        }

        if (!t && allow_nested && peek() == '[') {
            // [[dims]]: column-major; the outer list holds exactly the inner one
            ++at;
            bool inner_nested;
            d = dims_list(false, inner_nested);
            nested = true;

            if (counted ? k != 1 : next() != ']') {
                bad("a column-major dimension list must wrap exactly one list");
            }

            return d;
        }

        if (counted) {
            if (k > n - at) {
                bad("a dimension list longer than the data");
            }

            for (std::uint64_t i = 0; i < k; ++i) {
                const std::int64_t x = integer_of(t ? t : static_cast<char>(next()));

                if (x < 0) {
                    bad("a negative dimension");
                }

                d.push_back(static_cast<std::uint64_t>(x));
            }

            return d;
        }

        while (peek() != ']') {
            const std::int64_t x = integer_of(static_cast<char>(next()));

            if (x < 0) {
                bad("a negative dimension");
            }

            d.push_back(static_cast<std::uint64_t>(x));
        }

        ++at;
        return d;
    }

    /** @brief What follows '#': a count (1-D) or an N-D list, with its memory order */
    std::vector<std::uint64_t> dims_after_hash(Order& order) {
        order = Order::RowMajor;

        if (peek() != '[') {
            return std::vector<std::uint64_t>(1, count());
        }

        ++at;
        bool nested;
        std::vector<std::uint64_t> d = dims_list(!big, nested);

        if (nested) {
            order = Order::ColMajor;
        }

        return d;
    }

    static std::uint64_t product(const std::vector<std::uint64_t>& d, const BjReader& r) {
        std::uint64_t total = 0;

        if (!bits::dims_product(d, total)) {
            r.bad("array dimensions are too large");
        }

        return total;
    }

    // ---- containers ----

    bool zip = false;                       ///< the last key read was _ArrayZipData_ (o.payloads)

    static bool payload_key(const char* k, std::size_t len) {
        return len >= 14 && std::memcmp(k + len - 14, "_ArrayZipData_", 14) == 0;
    }

    /** @brief A typed array of fixed-size elements: one NDArray (1-D char arrays become strings) */
    Value typed_array(char t, const std::vector<std::uint64_t>& dims, Order order) {
        DType dt;

        if (!dtype_from_marker(t, dt) || dt == DType::Bool) {
            bad(std::string("a typed array of '") + t + "'");
        }

        const std::uint64_t total = product(dims, *this);
        const std::size_t es = dtype_size(dt);

        if (total > (n - at) / es) {
            throw Error("bjdata: unexpected end of data", n);
        }

        const std::size_t bytes = static_cast<std::size_t>(total) * es;

        if (dt == DType::Char && dims.size() == 1) {
            std::string s(reinterpret_cast<const char*>(p + at), bytes);
            at += bytes;
            return Value(std::move(s));
        }

        NDArray a;

        const bool payload = zip && o.payloads && es == 1;

        if (payload || (o.zero_copy && o.input_owner && !swap && !o.allocator)) {
            a.dtype = dt;
            a.dims = dims.empty() ? std::vector<std::uint64_t>(1, 1) : dims;
            a.order = order;
            a.buf.data = const_cast<std::uint8_t*>(p + at);
            a.buf.size = bytes;
            a.buf.owner = payload ? *o.payloads : o.input_owner;
        } else {
            a = NDArray::make(dt, dims, order, false, o.allocator);

            if (bytes) {
                bulk_copy(a.buf.data, p + at, bytes);

                if (swap && es > 1) {
                    swap_bytes(a.buf.data, static_cast<std::size_t>(total), es);
                }
            }
        }

        at += bytes;
        return Value(std::move(a));
    }

    Value array() {
        std::vector<Value> items;

        if (peek() == '$') {
            ++at;
            const char t = static_cast<char>(next());

            if (t == '{' && !big) {
                --at;
                return soa(false);
            }

            if (next() != '#') {
                bad("a typed array without a count");
            }

            Order order;
            const std::vector<std::uint64_t> dims = dims_after_hash(order);

            if (fixed_size(t)) {
                return typed_array(t, dims, order);
            }

            if (!big) {
                bad(std::string("'") + t + "' is not allowed as an array type");
            }

            // UBJSON: any type, each element without its marker
            const std::uint64_t k = product(dims, *this);

            if (t != 'Z' && t != 'T' && t != 'F' && t != 'N' && k > n - at) {
                bad("a count larger than the data");
            }

            if (k > n - at && k > MAX_EMPTY_ROWS) {     // (Z, T, F and N have no data to bound their count)
                bad("a count of zero-length elements that is too large");
            }

            items.reserve(static_cast<std::size_t>(k));

            for (std::uint64_t i = 0; i < k; ++i) {
                items.push_back(value_of(t));
            }

            return Value::array(std::move(items));
        }

        if (peek() == '#') {
            ++at;
            const std::uint64_t k = count();

            if (k > n - at) {
                bad("a count larger than the data");
            }

            items.reserve(static_cast<std::size_t>(k));

            for (std::uint64_t i = 0; i < k; ++i) {
                items.push_back(o.mmap ? located(mmap_item(path, i), 0) : value());
            }

            return Value::array(std::move(items));
        }

        for (;;) {
            if (!o.mmap) {
                skip_noop();
            } else {
                std::size_t q = at;

                while (q < n && p[q] == 'N') {
                    ++q;
                }

                if (q < n && p[q] == ']') {
                    at = q;
                }
            }

            if (peek() == ']') {
                ++at;
                break;
            }

            items.push_back(o.mmap ? located(mmap_item(path, items.size()), 0) : value());
        }

        return Value::array(std::move(items));
    }

    Value object() {
        Members m;
        char t = 0;

        if (peek() == '$') {
            ++at;
            t = static_cast<char>(next());

            if (t == '{' && !big) {
                --at;
                return soa(true);
            }

            if (!fixed_size(t) && !big) {
                bad(std::string("'") + t + "' is not allowed as an object type");
            }

            if (peek() != '#') {
                bad("a typed object without a count");
            }
        }

        if (peek() == '#') {
            ++at;
            const std::uint64_t k = count();

            if (k > n - at) {
                bad("a count larger than the data");
            }

            m.reserve(static_cast<std::size_t>(k));

            for (std::uint64_t i = 0; i < k; ++i) {
                std::string key = member_key(t);

                if (o.mmap) {
                    Value v = located(mmap_member(path, key), t);
                    m.push_back(std::make_pair(std::move(key), std::move(v)));
                } else {
                    m.push_back(std::make_pair(std::move(key), t ? value_of(t) : value()));
                }
            }

            return Value::object(std::move(m));
        }

        for (;;) {
            skip_noop();

            if (peek() == '}') {
                ++at;
                break;
            }

            std::string key = member_key(0);

            if (o.mmap) {
                Value v = located(mmap_member(path, key), 0);
                m.push_back(std::make_pair(std::move(key), std::move(v)));
            } else {
                m.push_back(std::make_pair(std::move(key), value()));
            }
        }

        return Value::object(std::move(m));
    }

    // ---- structure-of-arrays ----

    std::vector<Field*> offset_fields;      ///< 'O' fields in schema order (depth first)

    static std::size_t dict_width(std::size_t k) {
        return k <= 255 ? 1 : k <= 65535 ? 2 : k <= 4294967295ULL ? 4 : 8;
    }

    /** @brief One type-spec of a schema (after its name, if any); nested object and array
     *  fields count toward max_depth as nested containers do */
    void type_spec(Field& f) {
        stack_guard([&]() {
            type_spec_here(f);
        });
    }

    void type_spec_here(Field& f) {
        if (++depth > o.max_depth) {
            bad("the schema is nested too deeply");
        }

        type_spec_of(f);
        --depth;
    }

    void type_spec_of(Field& f) {
        const char m = static_cast<char>(next());
        DType dt;

        if (fixed_size(m) && dtype_from_marker(m, dt)) {
            f.kind = 'f';
            f.dt = dt;
            f.width = fixed_size(m);
        } else if (m == 'T') {
            f.kind = 'T';
            f.width = 1;
        } else if (m == 'Z') {
            f.kind = 'Z';
            f.width = 0;
        } else if (m == 'S' || m == 'H') {
            f.kind = m;
            f.width = static_cast<std::size_t>(count());
        } else if (m == '{') {
            --at;
            f.kind = '{';
            f.sub = schema();

            for (std::size_t k = 0; k < f.sub.size(); ++k) {
                f.width += f.sub[k].width;
            }
        } else if (m == '[') {
            if (peek() == '$') {
                ++at;
                const char t = static_cast<char>(next());

                if (t == 'S' || t == 'H') {
                    if (next() != '#') {
                        bad("a dictionary without a count");
                    }

                    const std::uint64_t k = count();

                    if (k > n - at) {
                        bad("a dictionary larger than the data");
                    }

                    f.kind = 'd';

                    for (std::uint64_t i = 0; i < k; ++i) {
                        f.dict.push_back(t == 'S' ? Value(text()) : Value::bignum(text()));
                    }

                    f.width = dict_width(f.dict.size());
                } else {
                    bool sign;

                    if (!int_width(t, sign) || next() != ']') {
                        bad("a malformed offset-table field");
                    }

                    f.kind = 'O';
                    f.width = fixed_size(t);    // the slot is assigned once the schema is complete
                }
            } else {
                f.kind = '[';

                while (peek() != ']') {
                    Field e;
                    type_spec(e);
                    f.width += e.width;
                    f.sub.push_back(std::move(e));
                }

                ++at;

                if (f.sub.empty()) {
                    bad("an empty array field");
                }
            }
        } else {
            --at;
            bad(std::string("'") + m + "' is not allowed in a schema");
        }
    }

    std::vector<Field> schema() {
        if (next() != '{') {
            bad("a structure-of-arrays without a schema");
        }

        std::vector<Field> fs;

        while (peek() != '}') {
            Field f;
            f.name = text();
            type_spec(f);
            fs.push_back(std::move(f));
        }

        ++at;

        if (fs.empty()) {
            bad("an empty schema");
        }

        return fs;
    }

    void collect_offsets(std::vector<Field>& fs) {
        stack_guard([&]() {
            collect_offsets_here(fs);
        });
    }

    void collect_offsets_here(std::vector<Field>& fs) {
        for (std::size_t k = 0; k < fs.size(); ++k) {
            if (fs[k].kind == 'O') {
                offset_fields.push_back(&fs[k]);
            } else if (fs[k].kind == '{' || fs[k].kind == '[') {
                collect_offsets(fs[k].sub);
            }
        }
    }

    /** @brief The offset tables and text buffers after a payload, in field order */
    struct TextTable {
        std::vector<std::uint64_t> off;
        const std::uint8_t* text = nullptr;
    };

    std::uint64_t uint_at(const std::uint8_t* q, std::size_t w) const {
        return word(q, static_cast<int>(w));
    }

    /** @brief The value of field f for the record whose field bytes start at q */
    Value field_value(const Field& f, const std::uint8_t* q, const std::vector<TextTable>& tables, std::uint64_t count) const {
        return stack_guard([&]() {
            return field_value_here(f, q, tables, count);
        });
    }

    Value field_value_here(const Field& f, const std::uint8_t* q, const std::vector<TextTable>& tables, std::uint64_t count) const {
        switch (f.kind) {
            case 'f':
                return number_at(dtype_marker(f.dt), q);

            case 'T':
                return Value(*q == 'T');

            case 'Z':
                return Value();

            case 'S':
            case 'H': {
                const char* b = reinterpret_cast<const char*>(q);
                const std::string t(b, static_cast<std::size_t>(std::find(b, b + f.width, '\0') - b));
                return f.kind == 'S' ? Value(t) : Value::bignum(t);
            }

            case 'd': {
                const std::uint64_t k = uint_at(q, f.width);

                if (k >= f.dict.size()) {
                    throw Error("bjdata: a dictionary index out of range");
                }

                return f.dict[static_cast<std::size_t>(k)];   // shares the text
            }

            case 'O': {
                const std::uint64_t k = uint_at(q, f.width);
                const TextTable& tt = tables[f.oslot];

                if (k >= count) {
                    throw Error("bjdata: a string index out of range");
                }

                return Value(std::string(reinterpret_cast<const char*>(tt.text + tt.off[k]), static_cast<std::size_t>(tt.off[k + 1] - tt.off[k])));
            }

            default:
                break;
        }

        return Value();
    }

    /** @brief An array field of one element type throughout, in a rectangular shape: its leaf
     *  elements (row-major) and its dims; false for a ragged or mixed-type one */
    static bool uniform(const Field& f, DType& dt, bool& bools, std::vector<std::uint64_t>& shape, std::vector<const Field*>& leaves) {
        return stack_guard([&]() {
            return uniform_here(f, dt, bools, shape, leaves);
        });
    }

    static bool uniform_here(const Field& f, DType& dt, bool& bools, std::vector<std::uint64_t>& shape, std::vector<const Field*>& leaves) {
        shape.assign(1, f.sub.size());
        leaves.clear();
        std::vector<std::uint64_t> inner;

        for (std::size_t k = 0; k < f.sub.size(); ++k) {
            const Field& s = f.sub[k];
            std::vector<std::uint64_t> sh;

            if (s.kind == '[') {
                DType sd;
                bool sb;
                std::vector<const Field*> sl;

                if (!uniform(s, sd, sb, sh, sl)) {
                    return false;
                }

                if (k == 0) {
                    dt = sd;
                    bools = sb;
                } else if (sb != bools || (!sb && sd != dt)) {
                    return false;
                }

                leaves.insert(leaves.end(), sl.begin(), sl.end());
            } else if ((s.kind == 'f' && s.dt != DType::Char) || s.kind == 'T') {
                if (k == 0) {
                    dt = s.dt;
                    bools = s.kind == 'T';
                } else if ((s.kind == 'T') != bools || (!bools && s.dt != dt)) {
                    return false;
                }

                leaves.push_back(&s);
            } else {
                return false;
            }

            if (k == 0) {
                inner = sh;
            } else if (sh != inner) {
                return false;
            }
        }

        if (bools) {
            dt = DType::Bool;
        }

        shape.insert(shape.end(), inner.begin(), inner.end());
        return true;
    }

    /** @brief Field f of record e: a leaf from its column; a nested object or array from the
     *  columns of its members or elements (spec: every leaf is a column of its own) */
    Value record_value(const Field& f, std::uint64_t e, const std::vector<TextTable>& tables, std::uint64_t count) const {
        return stack_guard([&]() {
            return record_value_here(f, e, tables, count);
        });
    }

    Value record_value_here(const Field& f, std::uint64_t e, const std::vector<TextTable>& tables, std::uint64_t count) const {
        if (f.kind == '{') {
            Members m;
            m.reserve(f.sub.size());

            for (std::size_t k = 0; k < f.sub.size(); ++k) {
                m.push_back(std::make_pair(f.sub[k].name, record_value(f.sub[k], e, tables, count)));
            }

            return Value::object(std::move(m));
        }

        if (f.kind != '[') {
            return field_value(f, f.col + e * f.stride, tables, count);
        }

        // one numeric type in a rectangular shape: a typed (N-D) array; otherwise a list
        DType dt = DType::Double;
        bool bools = false;
        std::vector<std::uint64_t> shape;
        std::vector<const Field*> leaves;

        if (uniform(f, dt, bools, shape, leaves)) {
            NDArray a = NDArray::make(dt, shape, Order::RowMajor, false, o.allocator);
            const std::size_t es = dtype_size(dt);

            for (std::size_t k = 0; k < leaves.size(); ++k) {
                const std::uint8_t* q = leaves[k]->col + e * leaves[k]->stride;

                if (bools) {
                    a.buf.data[k] = *q == 'T' ? 1 : 0;
                } else {
                    std::memcpy(a.buf.data + k * es, q, es);
                }
            }

            if (swap && !bools && es > 1) {
                swap_bytes(a.buf.data, leaves.size(), es);
            }

            return Value(std::move(a));
        }

        std::vector<Value> items;
        items.reserve(f.sub.size());

        for (std::size_t k = 0; k < f.sub.size(); ++k) {
            items.push_back(record_value(f.sub[k], e, tables, count));
        }

        return Value::array(std::move(items));
    }

    /** @brief Where each field's bytes lie: interleaved records (rec bytes apart) or columns, one
     *  one per leaf (a member of a nested object, an element of an array field), in schema order */
    static void place(std::vector<Field>& fs, const std::uint8_t* base, std::size_t rec, bool columnar, std::uint64_t count, std::size_t& inrec, std::size_t& colstart) {
        stack_guard([&]() {
            place_here(fs, base, rec, columnar, count, inrec, colstart);
        });
    }

    static void place_here(std::vector<Field>& fs, const std::uint8_t* base, std::size_t rec, bool columnar, std::uint64_t count,
                           std::size_t& inrec, std::size_t& colstart) {
        for (std::size_t k = 0; k < fs.size(); ++k) {
            Field& f = fs[k];

            if (f.kind == '{' || f.kind == '[') {
                place(f.sub, base, rec, columnar, count, inrec, colstart);
            } else if (columnar) {
                f.col = base + colstart;
                f.stride = f.width;
                colstart += static_cast<std::size_t>(count * f.width);
            } else {
                f.col = base + inrec;
                f.stride = rec;
                inrec += f.width;
            }
        }
    }

    /** @brief A column (soa_columns): the field's values for all records */
    Value field_column(const Field& f, std::uint64_t count, const std::vector<std::uint64_t>& dims, Order order, const std::vector<TextTable>& tables) const {
        return stack_guard([&]() {
            return field_column_here(f, count, dims, order, tables);
        });
    }

    Value field_column_here(const Field& f, std::uint64_t count, const std::vector<std::uint64_t>& dims, Order order,
                            const std::vector<TextTable>& tables) const {
        if (f.kind == '{') {
            Members m;

            for (std::size_t k = 0; k < f.sub.size(); ++k) {
                m.push_back(std::make_pair(f.sub[k].name, field_column(f.sub[k], count, dims, order, tables)));
            }

            return Value::object(std::move(m));
        }

        // a number or bool leaf: one value per record; a uniform array field: dims + its shape,
        // one leaf column per element
        DType dt = f.kind == 'T' ? DType::Bool : f.dt;
        bool bools = f.kind == 'T';
        std::vector<std::uint64_t> shape;
        std::vector<const Field*> leaves;
        const bool scalar = (f.kind == 'f' && f.dt != DType::Char) || f.kind == 'T';

        if (scalar) {
            leaves.push_back(&f);
        }

        if (scalar || (f.kind == '[' && uniform(f, dt, bools, shape, leaves))) {
            std::vector<std::uint64_t> cd(dims);
            cd.insert(cd.end(), shape.begin(), shape.end());
            NDArray a = NDArray::make(dt, cd, order, false, o.allocator);
            std::uint8_t* d = a.buf.data;
            const std::size_t es = dtype_size(dt);
            const std::size_t L = leaves.size();

            for (std::size_t l = 0; l < L; ++l) {
                // where element l (row-major within the field) of record e goes
                std::uint64_t first = l, step = L;

                if (order == Order::ColMajor) {
                    // column-major dims + shape: record e varies fastest
                    std::uint64_t c = 0, s = 1, rest = l;

                    std::vector<std::uint64_t> idx(shape.size());

                    for (std::size_t k = shape.size(); k-- > 0;) {
                        idx[k] = rest % shape[k];
                        rest /= shape[k];
                    }

                    for (std::size_t k = 0; k < shape.size(); ++k) {
                        c += idx[k] * s;
                        s *= shape[k];
                    }

                    first = c * count;
                    step = 1;
                }

                const Field& lf = *leaves[l];

                if (lf.stride == es && step == 1 && !bools) {
                    std::memcpy(d + first * es, lf.col, static_cast<std::size_t>(count) * es);
                    continue;
                }

                for (std::uint64_t e = 0; e < count; ++e) {
                    const std::uint8_t* q = lf.col + e * lf.stride;
                    std::uint8_t* t = d + (first + e * step) * es;

                    if (bools) {
                        *t = *q == 'T' ? 1 : 0;
                    } else {
                        std::memcpy(t, q, es);
                    }
                }
            }

            if (swap && !bools && es > 1) {
                swap_bytes(d, static_cast<std::size_t>(a.numel()), es);
            }

            return Value(std::move(a));
        }

        std::vector<Value> items(static_cast<std::size_t>(count));

        for (std::uint64_t e = 0; e < count; ++e) {
            items[static_cast<std::size_t>(e)] = record_value(f, e, tables, count);
        }

        return Value::array(std::move(items));
    }

    /** @brief The most empty rows a structure-of-arrays may have, and the most zero-length elements a
     *  counted UBJSON array may have beyond the bytes left */
    static constexpr std::uint64_t MAX_EMPTY_ROWS = std::uint64_t(1) << 20;

    /** @brief Records as nested arrays for N-D counts: row-major nesting of the flat list (a
     *  column-major count reorders it first) */
    static Value nest(std::vector<Value>& flat, const std::vector<std::uint64_t>& dims, Order order) {
        if (dims.size() <= 1) {
            return Value::array(std::move(flat));
        }

        std::vector<Value> rm;

        if (order == Order::ColMajor) {
            // element with multi-index (i0..ik) is at column-major offset; build the row-major list
            rm.resize(flat.size());
            const std::size_t nd = dims.size();
            std::vector<std::uint64_t> idx(nd, 0);

            for (std::size_t r = 0; r < flat.size(); ++r) {
                std::uint64_t c = 0, s = 1;

                for (std::size_t k = 0; k < nd; ++k) {
                    c += idx[k] * s;
                    s *= dims[k];
                }

                rm[r] = flat[static_cast<std::size_t>(c)];

                for (std::size_t k = nd; k-- > 0;) {
                    if (++idx[k] < dims[k]) {
                        break;
                    }

                    idx[k] = 0;
                }
            }
        } else {
            rm.swap(flat);
        }

        // group the innermost dimension first
        std::vector<Value> level(rm);

        for (std::size_t k = dims.size(); k-- > 1;) {
            const std::size_t g = static_cast<std::size_t>(dims[k]);
            std::vector<Value> up;
            up.reserve(g ? level.size() / g : 0);

            for (std::size_t s = 0; s + g <= level.size() && g; s += g) {
                up.push_back(Value::array(std::vector<Value>(level.begin() + static_cast<std::ptrdiff_t>(s),
                                          level.begin() + static_cast<std::ptrdiff_t>(s + g))));
            }

            if (!g) {
                // a zero extent: the outer dimensions hold empty lists
                std::uint64_t outer = 1;

                for (std::size_t j = 0; j < k; ++j) {
                    outer *= dims[j];
                }

                up.assign(static_cast<std::size_t>(outer), Value::array());
            }

            level.swap(up);
        }

        return Value::array(std::move(level));
    }

    Value soa(bool columnar) {
        std::vector<Field> fs = schema();

        if (next() != '#') {
            bad("a structure-of-arrays without a count");
        }

        Order order;
        const std::vector<std::uint64_t> dims = dims_after_hash(order);
        const std::uint64_t count = product(dims, *this);
        std::size_t rec = 0;

        for (std::size_t k = 0; k < fs.size(); ++k) {
            rec += fs[k].width;
        }

        // a record of no bytes leaves the count unbounded by the data (spec, SoA schema rule 8)
        if (rec == 0) {
            bad("a structure-of-arrays schema whose records take no bytes");
        }

        if (count > (n - at) / rec) {
            throw Error("bjdata: unexpected end of data", n);
        }

        // no records, as in dimensions [N, 0]: N empty rows are made (see nest()), which no data
        // bounds, and a few bytes could ask for any amount of memory
        if (count == 0) {
            std::uint64_t rows = 1;

            for (std::size_t k = 0; k < dims.size() && dims[k] != 0; ++k) {
                rows *= dims[k];            // (no overflow: product() has checked)
            }

            if (rows > MAX_EMPTY_ROWS) {
                bad("too many empty rows of records");
            }
        }

        const std::uint8_t* base = p + at;
        at += static_cast<std::size_t>(count * rec);

        // offset tables and text buffers follow the payload, in field order
        offset_fields.clear();
        collect_offsets(fs);
        std::vector<TextTable> tables(offset_fields.size());

        for (std::size_t s = 0; s < offset_fields.size(); ++s) {
            Field& f = *offset_fields[s];
            const std::size_t w = f.width;
            f.oslot = s;

            if (count + 1 > (n - at) / w) {
                throw Error("bjdata: unexpected end of data", n);
            }

            TextTable& tt = tables[s];
            tt.off.resize(static_cast<std::size_t>(count + 1));

            for (std::uint64_t k = 0; k <= count; ++k) {
                tt.off[static_cast<std::size_t>(k)] = uint_at(p + at + k * w, w);
            }

            at += static_cast<std::size_t>((count + 1) * w);
            const std::uint64_t total = tt.off[static_cast<std::size_t>(count)];

            for (std::uint64_t k = 0; k < count; ++k) {
                if (tt.off[static_cast<std::size_t>(k)] > tt.off[static_cast<std::size_t>(k + 1)]) {
                    bad("a decreasing string offset");
                }
            }

            need(total);
            tt.text = p + at;
            at += static_cast<std::size_t>(total);
        }

        std::size_t inrec = 0, colstart = 0;
        place(fs, base, rec, columnar, count, inrec, colstart);

        if (o.soa_columns) {
            Members m;

            if (o.soa_marker) {
                NDArray d = NDArray::make(DType::UInt64, std::vector<std::uint64_t>(1, dims.size()));

                for (std::size_t k = 0; k < dims.size(); ++k) {
                    d.mutable_data<std::uint64_t>()[k] = dims[k];
                }

                Value tag;
                tag["dims"] = Value(d);
                tag["order"] = Value(order == Order::ColMajor);
                tag["soa_row"] = Value(!columnar);
                m.push_back(std::make_pair(std::string("\x01SoA"), tag));
            }

            for (std::size_t k = 0; k < fs.size(); ++k) {
                m.push_back(std::make_pair(fs[k].name, field_column(fs[k], count, dims, order, tables)));
            }

            return Value::object(std::move(m));
        }

        std::vector<Value> records(static_cast<std::size_t>(count));
        auto fill = [&](std::uint64_t e0, std::uint64_t e1) {
            for (std::uint64_t e = e0; e < e1; ++e) {
                Members m;
                m.reserve(fs.size());

                for (std::size_t k = 0; k < fs.size(); ++k) {
                    m.push_back(std::make_pair(fs[k].name, record_value(fs[k], e, tables, count)));
                }

                records[static_cast<std::size_t>(e)] = Value::object(std::move(m));
            }
        };

        if (count >= 65536 && jdai::threads() > 1) {
            const std::size_t nt = static_cast<std::size_t>(jdai::threads());
            fork_join(nt, [&fill, count, nt](std::size_t t) {
                fill(count * t / nt, count * (t + 1) / nt);
            });
        } else {
            fill(0, count);
        }

        return nest(records, dims, order);
    }
};

} // namespace

Value parse_bjdata(const std::uint8_t* p, std::size_t n, std::size_t& at, const ReadOptions& o) {
    BjReader r(p, n, at, o);
    Value v = r.value();
    at = r.at;
    return v;
}

Value parse_bjdata(const std::uint8_t* p, std::size_t n, const ReadOptions& o) {
    BjReader r(p, n, 0, o);
    std::vector<Value> docs;
    std::size_t docstart = 0;

    for (;;) {
        r.skip_noop();

        if (r.at >= n) {
            break;
        }

        if (o.mmap) {
            r.path = docs.empty() ? std::string("$") : "$" + std::to_string(docs.size());
            const std::size_t row = r.open_loc(r.at - docstart);
            docs.push_back(r.value());
            r.close_loc(row);
            docstart = r.at;
        } else {
            docs.push_back(r.value());
        }
    }

    if (docs.empty()) {
        throw Error("bjdata: no data");
    }

    return docs.size() == 1 ? docs[0] : Value::array(std::move(docs));
}

void parse_bjdata(const std::uint8_t* p, std::size_t n, Builder& b, const ReadOptions& o) {
    BjReader r(p, n, 0, o);
    std::size_t roots = 0;

    for (;;) {
        r.skip_noop();

        if (r.at >= n) {
            break;
        }

        r.emit(b);
        ++roots;
    }

    if (!roots) {
        throw Error("bjdata: no data");
    }
}

bool skip_bjdata(const std::uint8_t* p, std::size_t n, std::size_t& at, bool ubjson) {
    // a full parse with the arrays referenced in place: no payload is copied
    try {
        ReadOptions o;
        o.ubjson = ubjson;
        o.zero_copy = true;
        o.input_owner = std::shared_ptr<void>(static_cast<void*>(nullptr), [](void*) {});
        std::size_t k = at;
        parse_bjdata(p, n, k, o);
        at = k;
        return true;
    } catch (const Error&) {
        return false;
    }
}

} // namespace jdai
