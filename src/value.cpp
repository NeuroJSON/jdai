// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file value.cpp  @brief jdi::Value, NDArray and the element-type tables */

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>

#include "jdi/value.hpp"
#include "ndops.hpp"

namespace jdi {

// ----------------------------------------------------------------------
// Element types
// ----------------------------------------------------------------------

namespace {

struct TypeInfo {
    DType t;
    std::size_t size;
    const char* name;
    char marker;
};

const TypeInfo kTypes[] = {
    {DType::Int8, 1, "int8", 'i'},     {DType::UInt8, 1, "uint8", 'U'},   {DType::Int16, 2, "int16", 'I'},
    {DType::UInt16, 2, "uint16", 'u'}, {DType::Int32, 4, "int32", 'l'},   {DType::UInt32, 4, "uint32", 'm'},
    {DType::Int64, 8, "int64", 'L'},   {DType::UInt64, 8, "uint64", 'M'}, {DType::Half, 2, "half", 'h'},
    {DType::Single, 4, "single", 'd'}, {DType::Double, 8, "double", 'D'}, {DType::Bool, 1, "logical", 'T'},
    {DType::Char, 1, "char", 'C'},     {DType::Byte, 1, "uint8", 'B'},
};

const TypeInfo& info(DType t) {
    return kTypes[static_cast<int>(t)];
}

} // namespace

std::size_t dtype_size(DType t) {
    return info(t).size;
}

const char* dtype_name(DType t) {
    return info(t).name;
}

char dtype_marker(DType t) {
    return info(t).marker;
}

bool dtype_from_name(const std::string& n, DType& t) {
    for (const TypeInfo& x : kTypes) {
        if (x.t != DType::Byte && n == x.name) {
            t = x.t;
            return true;
        }
    }

    if (n == "float64") {
        t = DType::Double;
    } else if (n == "float32") {
        t = DType::Single;
    } else if (n == "float16") {
        t = DType::Half;
    } else if (n == "bool") {
        t = DType::Bool;
    } else {
        return false;
    }

    return true;
}

bool dtype_from_marker(char m, DType& t) {
    for (const TypeInfo& x : kTypes) {
        if (x.marker == m) {
            t = x.t;
            return true;
        }
    }

    return false;
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sgn = (h >> 15) & 1, ex = (h >> 10) & 31, fr = h & 1023;
    float f;

    if (ex == 0) {
        f = std::ldexp(static_cast<float>(fr), -24);
    } else if (ex == 31) {
        f = fr ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    } else {
        f = std::ldexp(static_cast<float>(fr | 1024), static_cast<int>(ex) - 25);
    }

    return sgn ? -f : f;
}

std::uint16_t float_to_half(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = (x >> 16) & 0x8000;
    const std::uint32_t ax = x & 0x7FFFFFFF;

    if (ax >= 0x7F800000) {                 // inf or nan
        return static_cast<std::uint16_t>(sign | 0x7C00 | (ax > 0x7F800000 ? 0x200 : 0));
    }

    if (ax >= 0x477FF000) {                 // rounds to at least 65520: overflow
        return static_cast<std::uint16_t>(sign | 0x7C00);
    }

    if (ax < 0x38800000) {                  // below the smallest normal half: subnormal or zero
        if (ax < 0x33000000) {
            return static_cast<std::uint16_t>(sign);
        }

        const int e = static_cast<int>(ax >> 23);
        const std::uint32_t m = (ax & 0x7FFFFF) | 0x800000;
        const int shift = 126 - e;          // 14 .. 24 bits off
        std::uint32_t r = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);

        if (rem > half || (rem == half && (r & 1))) {
            ++r;
        }

        return static_cast<std::uint16_t>(sign | r);
    }

    std::uint32_t r = ((ax >> 13) - (112u << 10));
    const std::uint32_t rem = ax & 0x1FFF;

    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) {
        ++r;                                // a carry into the exponent is still right
    }

    return static_cast<std::uint16_t>(sign | r);
}

// ----------------------------------------------------------------------
// Buffers and NDArray
// ----------------------------------------------------------------------

Buffer allocate_bytes(std::size_t n) {
    Buffer b;
    // one allocation, 64-byte aligned inside; the owner frees the original pointer
    std::uint8_t* raw = static_cast<std::uint8_t*>(std::malloc(n + 64));

    if (!raw) {
        throw std::bad_alloc();
    }

    b.owner = std::shared_ptr<void>(raw, std::free);
    b.data = raw + (64 - (reinterpret_cast<std::uintptr_t>(raw) & 63));
    b.size = n;
    return b;
}

namespace {

class DefaultAllocator : public Allocator {
public:
    Buffer allocate(DType, const std::vector<std::uint64_t>&, Order, bool, std::size_t nbytes) {
        return allocate_bytes(nbytes);
    }
};

} // namespace

Allocator& default_allocator() {
    static DefaultAllocator a;
    return a;
}

std::uint64_t NDArray::numel() const {
    std::uint64_t n = 1;

    for (std::size_t k = 0; k < dims.size(); ++k) {
        n *= dims[k];
    }

    return n;
}

bool NDArray::order_free() const {
    int longer = 0;

    for (std::size_t k = 0; k < dims.size(); ++k) {
        longer += dims[k] > 1 ? 1 : 0;
    }

    return longer <= 1;
}

NDArray NDArray::make(DType t, const std::vector<std::uint64_t>& dims, Order o, bool complex, Allocator* a) {
    NDArray r;
    r.dtype = t;
    r.dims = dims.empty() ? std::vector<std::uint64_t>(1, 1) : dims;
    r.order = o;
    r.complex = complex;
    std::uint64_t n = 1;
    const std::uint64_t limit = std::numeric_limits<std::size_t>::max() / 16;

    for (std::size_t k = 0; k < r.dims.size(); ++k) {
        if (r.dims[k] && n > limit / r.dims[k]) {
            throw Error("array dimensions are too large");
        }

        n *= r.dims[k];
    }

    const std::size_t nbytes = static_cast<std::size_t>(n) * r.elem_size();
    r.buf = (a ? *a : default_allocator()).allocate(t, r.dims, o, complex, nbytes);
    return r;
}

NDArray NDArray::to_order(Order o, Allocator* a) const {
    if (order == o || order_free()) {
        if (!a) {
            NDArray r(*this);
            r.order = o;
            return r;
        }

        NDArray r = make(dtype, dims, o, complex, a);

        if (nbytes()) {
            std::memcpy(r.buf.data, buf.data, nbytes());
        }

        return r;
    }

    NDArray r = make(dtype, dims, o, complex, a);

    if (order == Order::RowMajor) {
        nd::rowmajor_to_colmajor(buf.data, r.buf.data, dims, elem_size());
    } else {
        nd::colmajor_to_rowmajor(buf.data, r.buf.data, dims, elem_size());
    }

    return r;
}

double NDArray::get(std::uint64_t k) const {
    const std::size_t es = dtype_size(dtype);
    const std::uint8_t* q = buf.data + static_cast<std::size_t>(k) * elem_size();

    switch (dtype) {
        case DType::Int8: {
            std::int8_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::UInt8:
        case DType::Bool:
        case DType::Char:
        case DType::Byte:
            return *q;

        case DType::Int16: {
            std::int16_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::UInt16: {
            std::uint16_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::Int32: {
            std::int32_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::UInt32: {
            std::uint32_t v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::Int64: {
            std::int64_t v;
            std::memcpy(&v, q, es);
            return static_cast<double>(v);
        }

        case DType::UInt64: {
            std::uint64_t v;
            std::memcpy(&v, q, es);
            return static_cast<double>(v);
        }

        case DType::Half: {
            std::uint16_t v;
            std::memcpy(&v, q, es);
            return half_to_float(v);
        }

        case DType::Single: {
            float v;
            std::memcpy(&v, q, es);
            return v;
        }

        case DType::Double: {
            double v;
            std::memcpy(&v, q, es);
            return v;
        }
    }

    return 0;
}

// ----------------------------------------------------------------------
// Value
// ----------------------------------------------------------------------

// one small payload type per kind: a node allocates and frees only what its kind holds
namespace {

struct StrP {
    std::string s;
};

struct ArrP {
    std::vector<Value> a;
};

/** @brief An object's members, and for one of kIndexMin or more members an index of their names:
 *  built by the first lookup, extended to members appended since (a later duplicate name keeps
 *  pointing at the first, as a linear search finds it), dropped by members_mut() (whose caller
 *  may change anything) and not copied. Lookups of a shared object may come from several
 *  threads (jdi decodes on threads), so the index is built and read under a lock */
struct ObjP {
    static const std::size_t kIndexMin = 12;
    static const std::size_t npos = static_cast<std::size_t>(-1);

    Members m;
    mutable std::unordered_map<std::string, std::size_t> idx;
    mutable std::size_t nidx = 0;           ///< the first nidx members are indexed
    mutable std::mutex lock;

    ObjP() {}
    ObjP(const ObjP& o) : m(o.m) {}

    void drop() {
        std::lock_guard<std::mutex> g(lock);
        idx.clear();
        nidx = 0;
    }

    /** @brief The position of a member, npos when absent */
    std::size_t locate(const std::string& key) const {
        if (m.size() < kIndexMin) {
            for (std::size_t k = 0; k < m.size(); ++k) {
                if (m[k].first == key) {
                    return k;
                }
            }

            return npos;
        }

        std::lock_guard<std::mutex> g(lock);

        for (int pass = 0; pass < 2; ++pass) {
            if (nidx > m.size()) {          // members removed: start again
                idx.clear();
                nidx = 0;
            }

            for (; nidx < m.size(); ++nidx) {
                idx.insert(std::make_pair(m[nidx].first, nidx));
            }

            std::unordered_map<std::string, std::size_t>::const_iterator it = idx.find(key);

            if (it == idx.end()) {
                return npos;
            }

            if (it->second < m.size() && m[it->second].first == key) {
                return it->second;
            }

            idx.clear();                    // stale (members changed in place): rebuild once
            nidx = 0;
        }

        return npos;
    }
};

struct NdP {
    NDArray nd;
};

struct ExtP {
    Extension ext;
};

} // namespace

#define PS(v) (static_cast<StrP*>((v).get())->s)
#define PA(v) (static_cast<ArrP*>((v).get())->a)
#define PM(v) (static_cast<ObjP*>((v).get())->m)
#define PO(v) (*static_cast<ObjP*>((v).get()))
#define PN(v) (static_cast<NdP*>((v).get())->nd)
#define PE(v) (static_cast<ExtP*>((v).get())->ext)

Value::Value(const char* s) : kind_(String), dtype_(DType::Char), p_(std::make_shared<StrP>()) {
    u_.u = 0;
    PS(p_) = s;
}

Value::Value(const std::string& s) : kind_(String), dtype_(DType::Char), p_(std::make_shared<StrP>()) {
    u_.u = 0;
    PS(p_) = s;
}

Value::Value(std::string&& s) : kind_(String), dtype_(DType::Char), p_(std::make_shared<StrP>()) {
    u_.u = 0;
    PS(p_) = std::move(s);
}

Value::Value(const NDArray& a) : kind_(ND), dtype_(a.dtype), p_(std::make_shared<NdP>()) {
    u_.u = 0;
    PN(p_) = a;
}

Value::Value(NDArray&& a) : kind_(ND), dtype_(a.dtype), p_(std::make_shared<NdP>()) {
    u_.u = 0;
    PN(p_) = std::move(a);
}

Value Value::number(DType t, double d) {
    Value v;
    v.kind_ = Number;
    v.dtype_ = t;

    if (dtype_is_signed(t)) {
        v.u_.i = static_cast<std::int64_t>(d);
    } else if (dtype_is_integer(t)) {
        v.u_.u = static_cast<std::uint64_t>(d);
    } else {
        v.u_.d = d;
    }

    return v;
}

Value Value::integer(std::int64_t i, DType t) {
    Value v;
    v.kind_ = Number;
    v.dtype_ = t;

    if (dtype_is_signed(t)) {
        v.u_.i = i;
    } else if (dtype_is_integer(t)) {
        v.u_.u = static_cast<std::uint64_t>(i);
    } else {
        v.u_.d = static_cast<double>(i);
    }

    return v;
}

Value Value::uinteger(std::uint64_t u, DType t) {
    Value v;
    v.kind_ = Number;
    v.dtype_ = t;

    if (dtype_is_signed(t)) {
        v.u_.i = static_cast<std::int64_t>(u);
    } else if (dtype_is_integer(t)) {
        v.u_.u = u;
    } else {
        v.u_.d = static_cast<double>(u);
    }

    return v;
}

Value Value::array() {
    Value v;
    v.kind_ = Array;
    v.p_ = std::make_shared<ArrP>();
    return v;
}

Value Value::array(std::vector<Value>&& items) {
    Value v = array();
    PA(v.p_) = std::move(items);
    return v;
}

Value Value::object() {
    Value v;
    v.kind_ = Object;
    v.p_ = std::make_shared<ObjP>();
    return v;
}

Value Value::object(Members&& m) {
    Value v = object();
    PM(v.p_) = std::move(m);
    return v;
}

Value Value::extension(std::uint64_t type, std::vector<std::uint8_t>&& bytes) {
    Value v;
    v.kind_ = Ext;
    v.p_ = std::make_shared<ExtP>();
    PE(v.p_).type = type;
    PE(v.p_).bytes = std::move(bytes);
    return v;
}

Value Value::bignum(const std::string& text) {
    Value v(text);
    v.kind_ = BigNum;
    return v;
}

void Value::need(Kind k, const char* what) const {
    if (kind_ != k) {
        throw Error(std::string("the value is not ") + what);
    }
}

void Value::detach() {
    if (!p_ || p_.use_count() <= 1) {
        return;
    }

    switch (kind_) {
        case String:
        case BigNum:
            p_ = std::make_shared<StrP>(*static_cast<StrP*>(p_.get()));
            break;

        case Array:
            p_ = std::make_shared<ArrP>(*static_cast<ArrP*>(p_.get()));
            break;

        case Object:
            p_ = std::make_shared<ObjP>(*static_cast<ObjP*>(p_.get()));
            break;

        case ND:
            p_ = std::make_shared<NdP>(*static_cast<NdP*>(p_.get()));
            break;

        case Ext:
            p_ = std::make_shared<ExtP>(*static_cast<ExtP*>(p_.get()));
            break;

        default:
            break;
    }
}

bool Value::as_bool() const {
    if (kind_ == Bool) {
        return u_.u != 0;
    }

    return as_double() != 0;
}

double Value::as_double() const {
    if (kind_ == Bool) {
        return u_.u ? 1.0 : 0.0;
    }

    if (kind_ != Number) {
        throw Error("the value is not a number");
    }

    return dtype_is_signed(dtype_) ? static_cast<double>(u_.i) : dtype_is_integer(dtype_) ? static_cast<double>(u_.u) : u_.d;
}

std::int64_t Value::as_int64() const {
    if (kind_ == Number && dtype_is_integer(dtype_)) {
        return dtype_is_signed(dtype_) ? u_.i : static_cast<std::int64_t>(u_.u);
    }

    return static_cast<std::int64_t>(as_double());
}

std::uint64_t Value::as_uint64() const {
    if (kind_ == Number && dtype_is_integer(dtype_)) {
        return dtype_is_signed(dtype_) ? static_cast<std::uint64_t>(u_.i) : u_.u;
    }

    return static_cast<std::uint64_t>(as_double());
}

const std::string& Value::str() const {
    if (kind_ != String && kind_ != BigNum) {
        throw Error("the value is not a string");
    }

    return PS(p_);
}

std::string& Value::str_mut() {
    if (kind_ != String && kind_ != BigNum) {
        throw Error("the value is not a string");
    }

    detach();
    return PS(p_);
}

const std::vector<Value>& Value::array_items() const {
    need(Array, "an array");
    return PA(p_);
}

std::vector<Value>& Value::array_items_mut() {
    need(Array, "an array");
    detach();
    return PA(p_);
}

void Value::push_back(const Value& v) {
    array_items_mut().push_back(v);
}

void Value::push_back(Value&& v) {
    array_items_mut().push_back(std::move(v));
}

const Members& Value::members() const {
    need(Object, "an object");
    return PM(p_);
}

Members& Value::members_mut() {
    need(Object, "an object");
    detach();
    PO(p_).drop();                          // the caller may change anything
    return PM(p_);
}

const Value* Value::find(const std::string& key) const {
    if (kind_ != Object) {
        return nullptr;
    }

    const std::size_t k = PO(p_).locate(key);
    return k == ObjP::npos ? nullptr : &PM(p_)[k].second;
}

Value* Value::find_mut(const std::string& key) {
    if (kind_ != Object) {
        return nullptr;
    }

    detach();
    const std::size_t k = PO(p_).locate(key);
    return k == ObjP::npos ? nullptr : &PM(p_)[k].second;
}

Value& Value::operator[](const std::string& key) {
    if (kind_ == Null) {
        *this = object();
    }

    need(Object, "an object");
    Value* v = find_mut(key);

    if (v) {
        return *v;
    }

    Members& m = PM(p_);                    // appended: the index takes it in at the next lookup
    m.push_back(std::make_pair(key, Value()));
    return m.back().second;
}

void Value::append(const std::string& key, Value&& v) {
    need(Object, "an object");
    detach();
    PM(p_).push_back(std::make_pair(key, std::move(v)));
}

std::size_t Value::size() const {
    switch (kind_) {
        case Null:
            return 0;

        case Array:
            return PA(p_).size();

        case Object:
            return PM(p_).size();

        case ND:
            return static_cast<std::size_t>(PN(p_).numel());

        default:
            return 1;
    }
}

const NDArray& Value::nd() const {
    need(ND, "an N-D array");
    return PN(p_);
}

NDArray& Value::nd_mut() {
    need(ND, "an N-D array");

    if (p_.use_count() > 1) {
        // copy the payload and the array's bytes: the copy must not write into shared memory
        p_ = std::make_shared<NdP>(*static_cast<NdP*>(p_.get()));
        NDArray& a = PN(p_);
        Buffer b = allocate_bytes(a.buf.size);

        if (a.buf.size) {
            std::memcpy(b.data, a.buf.data, a.buf.size);
        }

        a.buf = b;
    }

    return PN(p_);
}

const Extension& Value::ext() const {
    need(Ext, "an extension");
    return PE(p_);
}

bool Value::operator==(const Value& o) const {
    if (kind_ != o.kind_) {
        return false;
    }

    switch (kind_) {
        case Null:
            return true;

        case Bool:
            return u_.u == o.u_.u;

        case Number:
            if (dtype_ != o.dtype_) {
                return false;
            }

            if (dtype_is_integer(dtype_)) {
                return u_.u == o.u_.u;
            }

            return u_.d == o.u_.d || (u_.d != u_.d && o.u_.d != o.u_.d);

        case String:
        case BigNum:
            return PS(p_) == PS(o.p_);

        case Array:
            return PA(p_) == PA(o.p_);

        case Object:
            return PM(p_) == PM(o.p_);

        case Ext:
            return PE(p_).type == PE(o.p_).type && PE(p_).bytes == PE(o.p_).bytes;

        case ND: {
            const NDArray& a = PN(p_);
            const NDArray& b = PN(o.p_);

            if (a.dtype != b.dtype || a.complex != b.complex || a.dims != b.dims) {
                return false;
            }

            if (a.order == b.order || a.order_free()) {
                return a.nbytes() == 0 || std::memcmp(a.buf.data, b.buf.data, a.nbytes()) == 0;
            }

            const NDArray c = b.to_order(a.order);
            return a.nbytes() == 0 || std::memcmp(a.buf.data, c.buf.data, a.nbytes()) == 0;
        }
    }

    return false;
}

} // namespace jdi
