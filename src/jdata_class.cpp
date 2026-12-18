// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file jdata_class.cpp  @brief jdata's parsing, writing, paths and streams (value.hpp) */

#include <algorithm>
#include <cstring>
#include <istream>
#include <iterator>
#include <ostream>

#include "jdai/jdai.hpp"
#include "jdai/mmap.hpp"
#include "threads.hpp"

namespace jdai {

namespace {

/** @brief Element k (memory order) of an array as a number of its type */
Value nd_item(const NDArray& a, std::uint64_t k) {
    const std::uint8_t* p = a.bytes() + k * dtype_size(a.dtype);

    switch (a.dtype) {
#define JDAI_ITEM(D, C, MAKE) \
case DType::D: { \
    C x; \
    std::memcpy(&x, p, sizeof(C)); \
    return MAKE; \
}
        JDAI_ITEM(Int8, std::int8_t, Value::integer(x, DType::Int8))
        JDAI_ITEM(Int16, std::int16_t, Value::integer(x, DType::Int16))
        JDAI_ITEM(Int32, std::int32_t, Value::integer(x, DType::Int32))
        JDAI_ITEM(Int64, std::int64_t, Value::integer(x, DType::Int64))
        JDAI_ITEM(UInt8, std::uint8_t, Value::uinteger(x, DType::UInt8))
        JDAI_ITEM(UInt16, std::uint16_t, Value::uinteger(x, DType::UInt16))
        JDAI_ITEM(UInt32, std::uint32_t, Value::uinteger(x, DType::UInt32))
        JDAI_ITEM(UInt64, std::uint64_t, Value::uinteger(x, DType::UInt64))
        JDAI_ITEM(Byte, std::uint8_t, Value::uinteger(x, DType::UInt8))
        JDAI_ITEM(Half, std::uint16_t, Value::number(DType::Half, half_to_float(x)))
        JDAI_ITEM(Single, float, Value::number(DType::Single, x))
        JDAI_ITEM(Double, double, Value::number(DType::Double, x))
#undef JDAI_ITEM

        case DType::Bool:
            return Value(*p != 0);

        case DType::Char:
            break;
    }

    return Value::uinteger(*p, DType::UInt8);
}

/** @brief An array dump() writes as plain lists: real numbers or booleans, 1 or 2 dimensions */
bool plain_array(const NDArray& a) {
    return !a.complex && a.dtype != DType::Char && a.dims.size() <= 2;
}

/** @brief Whether v holds an N-D array that dump() writes as plain lists */
bool has_plain_array_here(const Value& v);

bool has_plain_array(const Value& v) {
    return stack_guard([&]() {
        return has_plain_array_here(v);
    });
}

bool has_plain_array_here(const Value& v) {
    if (v.is_ndarray()) {
        return plain_array(v.nd());
    }

    if (v.is_array()) {
        for (const Value& x : v.array_items()) {
            if (has_plain_array(x)) {
                return true;
            }
        }
    } else if (v.is_object()) {
        for (const std::pair<std::string, Value>& m : v.members()) {
            if (has_plain_array(m.second)) {
                return true;
            }
        }
    }

    return false;
}

/** @brief v with the arrays dump() writes as plain lists turned into lists of numbers */
Value plain_lists_here(const Value& v);

Value plain_lists(const Value& v) {
    return stack_guard([&]() {
        return plain_lists_here(v);
    });
}

Value plain_lists_here(const Value& v) {
    if (v.is_ndarray()) {
        const NDArray& a = v.nd();

        if (!plain_array(a)) {
            return v;
        }

        NDArray rm = a.to_order(Order::RowMajor);

        if (a.dims.size() == 1) {
            std::vector<Value> items;
            items.reserve(static_cast<std::size_t>(a.dims[0]));

            for (std::uint64_t k = 0; k < a.dims[0]; ++k) {
                items.push_back(nd_item(rm, k));
            }

            return Value::array(std::move(items));
        }

        std::vector<Value> rows;
        rows.reserve(static_cast<std::size_t>(a.dims[0]));

        for (std::uint64_t r = 0; r < a.dims[0]; ++r) {
            std::vector<Value> row;
            row.reserve(static_cast<std::size_t>(a.dims[1]));

            for (std::uint64_t c = 0; c < a.dims[1]; ++c) {
                row.push_back(nd_item(rm, r * a.dims[1] + c));
            }

            rows.push_back(Value::array(std::move(row)));
        }

        return Value::array(std::move(rows));
    }

    if (v.is_array()) {
        const std::vector<Value>& items = v.array_items();
        std::vector<Value> out;
        out.reserve(items.size());
        bool same = true;

        for (std::size_t k = 0; k < items.size(); ++k) {
            out.push_back(plain_lists(items[k]));
            same = same && out.back().same(items[k]);
        }

        if (same) {
            return v;                       // nothing changed: the shared original
        }

        Value a = Value::array(std::move(out));
        a.set_records(v.records());
        return a;
    }

    if (v.is_object()) {
        const Members& ms = v.members();
        Members out;
        out.reserve(ms.size());
        bool same = true;

        for (std::size_t k = 0; k < ms.size(); ++k) {
            out.push_back(std::make_pair(ms[k].first, plain_lists(ms[k].second)));
            same = same && out.back().second.same(ms[k].second);
        }

        return same ? v : Value::object(std::move(out));
    }

    return v;
}

/** @brief Options for writing a jdata: lists stay lists (the BJData and UBJSON writers would
 *  otherwise store a list of numbers of one type as a typed array, which reads back as an N-D
 *  array: j["v"][0] would then fail); typed arrays come from matrix(), std::vector, ... */
SaveOptions jdata_options(SaveOptions o) {
    o.binary.typed_list_min = 0;
    return o;
}

std::vector<std::uint8_t> to_format(const Value& v, Format f, SaveOptions o) {
    o = jdata_options(o);
    o.format = f;
    const std::string s = save_bytes(v, o);
    return std::vector<std::uint8_t>(s.begin(), s.end());
}

Value from_format(const std::vector<std::uint8_t>& bytes, Format f) {
    LoadOptions o;
    o.format = f;
    return load_bytes(bytes.data(), bytes.size(), o);
}

/** @brief The steps of a JSON Pointer ("/a/0"; ~1 for '/', ~0 for '~') */
std::vector<std::string> pointer_tokens(const std::string& p) {
    std::vector<std::string> t;

    if (p.empty()) {
        return t;
    }

    if (p[0] != '/') {
        throw Error("a JSON Pointer starts with '/': \"" + p + "\"");
    }

    std::string cur;

    for (std::size_t k = 1; k <= p.size(); ++k) {
        if (k == p.size() || p[k] == '/') {
            t.push_back(cur);
            cur.clear();
        } else if (p[k] == '~' && k + 1 < p.size() && (p[k + 1] == '0' || p[k + 1] == '1')) {
            cur += p[k + 1] == '0' ? '~' : '/';
            ++k;
        } else if (p[k] == '~') {
            throw Error("a '~' in a JSON Pointer must be ~0 or ~1: \"" + p + "\"");
        } else {
            cur += p[k];
        }
    }

    return t;
}

bool array_index(const std::string& t, std::size_t& i) {
    if (t.empty() || (t.size() > 1 && t[0] == '0')) {
        return false;
    }

    i = 0;

    for (std::size_t k = 0; k < t.size(); ++k) {
        if (t[k] < '0' || t[k] > '9') {
            return false;
        }

        i = i * 10 + static_cast<std::size_t>(t[k] - '0');
    }

    return true;
}

template <typename V>
V& pointer_walk(V& root, const std::string& p) {
    V* cur = &root;
    const std::vector<std::string> t = pointer_tokens(p);

    for (std::size_t k = 0; k < t.size(); ++k) {
        std::size_t i = 0;

        if (cur->is_array()) {
            if (!array_index(t[k], i)) {
                throw out_of_range("\"" + t[k] + "\" is not an index of the array at \"" + p + "\"");
            }

            cur = &cur->at(i);
        } else {
            cur = &cur->at(t[k]);
        }
    }

    return *cur;
}

template <typename V>
V& path_walk(V& root, const std::string& path) {
    if (path.empty() || path[0] == '/') {
        return pointer_walk(root, path);
    }

    std::vector<MmapStep> steps;
    std::uint64_t r = 0;

    if (!mmap_steps(path, steps, &r)) {
        throw Error("not a JSON-Mmap path: \"" + path + "\"");
    }

    if (r != 0) {
        throw out_of_range("a value holds one root: \"" + path + "\" names root " + std::to_string(static_cast<unsigned long long>(r)));
    }

    V* cur = &root;

    for (std::size_t k = 0; k < steps.size(); ++k) {
        cur = steps[k].index ? &cur->at(static_cast<std::size_t>(steps[k].i)) : &cur->at(steps[k].name);
    }

    return *cur;
}

/** @brief What nested braces hold: their shape, their numbers, and the kinds of those */
struct BraceScan {
    std::vector<std::uint64_t> dims;
    std::vector<const Value*> leaves;
    bool boolean = false, single = false, dbl = false, sgn = false, uns = false;
    std::size_t sbytes = 0, ubytes = 0;
};

[[noreturn]] void ragged() {
    throw Error("ndarray(): the braces are ragged (rows of different lengths, or numbers and lists at one level)");
}

void scan_braces(const detail::nd_elem& e, std::size_t depth, BraceScan& s) {
    if (!e.is_list()) {
        if (depth != s.dims.size()) {
            ragged();
        }

        const Value& v = e.number();
        s.leaves.push_back(&v);

        if (v.is_bool()) {
            s.boolean = true;
        } else if (v.dtype() == DType::Double) {
            s.dbl = true;
        } else if (dtype_is_float(v.dtype())) {
            s.single = true;
        } else if (dtype_is_signed(v.dtype())) {
            s.sgn = true;
            s.sbytes = std::max(s.sbytes, dtype_size(v.dtype()));
        } else {
            s.uns = true;
            s.ubytes = std::max(s.ubytes, dtype_size(v.dtype()));
        }

        return;
    }

    const std::size_t n = e.items().size();

    if (depth == s.dims.size()) {
        if (!s.leaves.empty()) {
            ragged();                       // a list where numbers were
        }

        s.dims.push_back(n);
    } else if (depth > s.dims.size() || s.dims[depth] != n) {
        ragged();
    }

    for (std::size_t k = 0; k < n; ++k) {
        scan_braces(e.items()[k], depth + 1, s);
    }
}

DType signed_of(std::size_t bytes) {
    return bytes <= 1 ? DType::Int8 : bytes <= 2 ? DType::Int16 : bytes <= 4 ? DType::Int32 : DType::Int64;
}

DType unsigned_of(std::size_t bytes) {
    return bytes <= 1 ? DType::UInt8 : bytes <= 2 ? DType::UInt16 : bytes <= 4 ? DType::UInt32 : DType::UInt64;
}

/** @brief The common type of the numbers, as numpy promotes them */
DType promote(const BraceScan& s) {
    const bool ints = s.sgn || s.uns;

    if (s.leaves.empty()) {
        return DType::Double;
    }

    if (s.dbl || (s.single && ints)) {
        return DType::Double;
    }

    if (s.single) {
        return DType::Single;               // floats (and booleans)
    }

    if (!ints) {
        return DType::Bool;
    }

    const std::size_t ub = s.uns ? s.ubytes : (s.boolean ? 1 : 0);   // booleans count as uint8 among integers

    if (!s.sgn) {
        return unsigned_of(ub);
    }

    if (ub < s.sbytes) {
        return signed_of(s.sbytes);
    }

    return ub >= 8 ? DType::Double : signed_of(2 * ub);   // a signed type that holds the unsigned ones too
}

template <typename C>
void put_as(std::uint8_t* p, const Value& v) {
    const C x = v.get<C>();                 // range-checked (out_of_range)
    std::memcpy(p, &x, sizeof(C));
}

void put_number(std::uint8_t* p, DType t, const Value& v) {
    switch (t) {
        case DType::Bool:
            *p = (v.is_bool() ? v.as_bool() : v.as_double() != 0) ? 1 : 0;
            break;

        case DType::Int8:
            put_as<std::int8_t>(p, v);
            break;

        case DType::UInt8:
        case DType::Byte:
        case DType::Char:
            put_as<std::uint8_t>(p, v);
            break;

        case DType::Int16:
            put_as<std::int16_t>(p, v);
            break;

        case DType::UInt16:
            put_as<std::uint16_t>(p, v);
            break;

        case DType::Int32:
            put_as<std::int32_t>(p, v);
            break;

        case DType::UInt32:
            put_as<std::uint32_t>(p, v);
            break;

        case DType::Int64:
            put_as<std::int64_t>(p, v);
            break;

        case DType::UInt64:
            put_as<std::uint64_t>(p, v);
            break;

        case DType::Half: {
            const std::uint16_t h = float_to_half(static_cast<float>(v.as_double()));
            std::memcpy(p, &h, 2);
            break;
        }

        case DType::Single:
            put_as<float>(p, v);
            break;

        case DType::Double:
            put_as<double>(p, v);
            break;
    }
}

} // namespace

namespace detail {

Value nd_from_braces(const nd_elem& root, bool typed, DType t, Order order) {
    BraceScan s;
    scan_braces(root, 0, s);
    const DType d = typed ? t : promote(s);
    NDArray a = NDArray::make(d, s.dims, Order::RowMajor, false);
    const std::size_t es = dtype_size(d);

    for (std::size_t k = 0; k < s.leaves.size(); ++k) {
        put_number(a.mutable_bytes() + k * es, d, *s.leaves[k]);
    }

    return Value(order == Order::RowMajor ? a : a.to_order(order));
}

} // namespace detail

std::string Value::dump(int indent, bool annotate) const {
    SaveOptions o;
    o.format = Format::JSON;
    o.json.float_point = true;              // 1.0, not 1: a double reads back as a double (as nlohmann/json)

    if (indent > 0) {
        o.json.indent = std::string(static_cast<std::size_t>(indent), ' ');
    }

    return save_bytes(annotate || !has_plain_array(*this) ? *this : plain_lists(*this), o);
}

Value Value::parse(const std::string& text) {
    LoadOptions o;
    o.format = Format::JSON;
    o.json.integers = true;                 // 1 is an integer, 1.0 a double (as nlohmann/json)
    return parse(text, o);
}

Value Value::parse(const std::string& text, const LoadOptions& o) {
    return load_bytes(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), o);
}

Value Value::from_bjdata(const std::vector<std::uint8_t>& bytes) {
    return from_format(bytes, Format::BJData);
}

Value Value::from_msgpack(const std::vector<std::uint8_t>& bytes) {
    return from_format(bytes, Format::MessagePack);
}

Value Value::from_ubjson(const std::vector<std::uint8_t>& bytes) {
    return from_format(bytes, Format::UBJSON);
}

std::vector<std::uint8_t> Value::to_bjdata(const Value& v) {
    return to_format(v, Format::BJData, SaveOptions());
}

std::vector<std::uint8_t> Value::to_bjdata(const Value& v, const SaveOptions& o) {
    return to_format(v, Format::BJData, o);
}

std::vector<std::uint8_t> Value::to_msgpack(const Value& v) {
    return to_format(v, Format::MessagePack, SaveOptions());
}

std::vector<std::uint8_t> Value::to_ubjson(const Value& v) {
    return to_format(v, Format::UBJSON, SaveOptions());
}

Value Value::load(const std::string& path) {
    return jdai::load(path);
}

Value Value::load(const std::string& path, const LoadOptions& o) {
    return jdai::load(path, o);
}

void Value::save(const std::string& path) const {
    jdai::save(path, *this, jdata_options(SaveOptions()));
}

void Value::save(const std::string& path, const SaveOptions& o) const {
    jdai::save(path, *this, jdata_options(o));
}

const Value& Value::at_path(const std::string& path) const {
    return path_walk(*this, path);
}

Value& Value::at_path(const std::string& path) {
    return path_walk(*this, path);
}

const Value& Value::at_pointer(const std::string& pointer) const {
    return pointer_walk(*this, pointer);
}

Value& Value::at_pointer(const std::string& pointer) {
    return pointer_walk(*this, pointer);
}

std::ostream& operator<<(std::ostream& os, const Value& v) {
    const std::streamsize w = os.width();
    os.width(0);
    return os << v.dump(w > 0 ? static_cast<int>(w) : -1);
}

std::istream& operator>>(std::istream& is, Value& v) {
    const std::string text((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
    v = Value::parse(text);
    return is;
}

inline namespace literals {

Value operator"" _jdata(const char* s, std::size_t n) {
    return Value::parse(std::string(s, n));
}

} // namespace literals

} // namespace jdai
