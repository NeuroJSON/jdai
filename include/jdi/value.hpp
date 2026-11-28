// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    value.hpp
 * @brief   jdi's data model: a JSON/BJData value tree whose numeric arrays are typed N-D buffers
 *
 * Kinds: null, bool, number (with its element type), string (UTF-8), array (a heterogeneous
 * list), object (insertion-ordered keys), ndarray (typed N-D data), extension (a BJData 'E'
 * value: type id and bytes) and bignum (a high-precision number 'H', kept as its text).
 *
 * An NDArray lists its dims in logical order (numpy's shape and MATLAB's size agree) and records
 * separately whether its memory is row-major (C, the BJData default) or column-major (Fortran,
 * MATLAB). A file's bytes can be kept as they are; the transpose happens only when a consumer
 * asks for the other order. Buffers come from an Allocator, so a binding can have data decoded
 * straight into its own arrays (mxArray, numpy).
 *
 * Copies of a Value share their payload; the mutating accessors copy it first when it is shared
 * (copy on write), so values behave as independent copies.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace jdi {

/** @brief Errors from jdi: malformed input (with its byte offset when known), bad arguments */
class Error : public std::runtime_error {
public:
    explicit Error(const std::string& what, std::size_t pos = static_cast<std::size_t>(-1))
        : std::runtime_error(pos == static_cast<std::size_t>(-1) ? what : what + " at byte " + std::to_string(pos + 1)), pos_(pos) {}

    /** @brief The 0-based byte offset of the problem, or SIZE_MAX when not tied to the input */
    std::size_t pos() const {
        return pos_;
    }

private:
    std::size_t pos_;
};

/** @brief Element types: the BJData numeric markers plus logical, char and byte */
enum class DType : std::uint8_t {
    Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64,
    Half, Single, Double,
    Bool,                                   ///< one byte per element, 0 or 1
    Char,                                   ///< one byte per element: BJData 'C' (text bytes)
    Byte                                    ///< one byte per element: BJData 'B' (binary)
};

/** @brief Bytes per element (a complex element is twice this) */
std::size_t dtype_size(DType t);
/** @brief The JData name: "int8" ... "uint64", "half", "single", "double", "logical", "char", "uint8" for Byte */
const char* dtype_name(DType t);
/** @brief The type of a JData name (also "float32"/"float64"/"float16"/"bool"); false when unknown */
bool dtype_from_name(const std::string& name, DType& t);
/** @brief The BJData marker ('i' 'U' 'I' 'u' 'l' 'm' 'L' 'M' 'h' 'd' 'D' 'T' 'C' 'B') */
char dtype_marker(DType t);
/** @brief The type of a BJData marker; false for markers that are not elements */
bool dtype_from_marker(char m, DType& t);
inline bool dtype_is_integer(DType t) {
    return t <= DType::UInt64;
}
inline bool dtype_is_signed(DType t) {
    return t == DType::Int8 || t == DType::Int16 || t == DType::Int32 || t == DType::Int64;
}
inline bool dtype_is_float(DType t) {
    return t == DType::Half || t == DType::Single || t == DType::Double;
}

/** @brief IEEE half precision, both ways (round to nearest even) */
float half_to_float(std::uint16_t h);
std::uint16_t float_to_half(float f);

/** @brief Memory order of an N-D array */
enum class Order : std::uint8_t {
    RowMajor,                               ///< the last index varies fastest (C, numpy, BJData default)
    ColMajor                                ///< the first index varies fastest (Fortran, MATLAB)
};

/** @brief A block of bytes and what keeps it alive */
struct Buffer {
    std::uint8_t* data = nullptr;
    std::size_t size = 0;
    std::shared_ptr<void> owner;
};

/** @brief Uninitialized memory, 64-byte aligned, owned by the buffer */
Buffer allocate_bytes(std::size_t n);

/** @brief Where NDArray buffers come from: a binding can return memory of its own arrays */
class Allocator {
public:
    virtual ~Allocator() {}
    /** @brief nbytes of memory for an array of this type, logical dims, order and complexity */
    virtual Buffer allocate(DType type, const std::vector<std::uint64_t>& dims, Order order, bool complex, std::size_t nbytes) = 0;
};

/** @brief The default allocator (allocate_bytes) */
Allocator& default_allocator();

/** @brief A typed N-D array; complex arrays hold interleaved (real, imaginary) pairs */
struct NDArray {
    DType dtype = DType::Double;
    std::vector<std::uint64_t> dims;        ///< logical dims, first index first, at least one
    Order order = Order::RowMajor;
    bool complex = false;
    Buffer buf;

    std::uint64_t numel() const;
    /** @brief Bytes per element, twice dtype_size for complex */
    std::size_t elem_size() const {
        return dtype_size(dtype) * (complex ? 2 : 1);
    }
    std::size_t nbytes() const {
        return static_cast<std::size_t>(numel()) * elem_size();
    }
    const std::uint8_t* bytes() const {
        return buf.data;
    }
    std::uint8_t* mutable_bytes() {
        return buf.data;
    }
    template <typename T>
    const T* data() const {
        return reinterpret_cast<const T*>(buf.data);
    }
    template <typename T>
    T* mutable_data() {
        return reinterpret_cast<T*>(buf.data);
    }

    /** @brief Whether the memory is the same in both orders (at most one extent above 1) */
    bool order_free() const;

    /** @brief An uninitialized array (dims must not overflow; throws Error) */
    static NDArray make(DType t, const std::vector<std::uint64_t>& dims, Order o = Order::RowMajor, bool complex = false,
                        Allocator* a = nullptr);

    /** @brief This array in order o: shared when already so (or order-free), else a transposed copy */
    NDArray to_order(Order o, Allocator* a = nullptr) const;

    /** @brief Element k (in memory order) as a double; the real part when complex */
    double get(std::uint64_t k) const;
};

class Value;

/** @brief An object's members in insertion order */
typedef std::vector<std::pair<std::string, Value> > Members;

/** @brief A BJData extension value ('E'): its type id and payload */
struct Extension {
    std::uint64_t type = 0;
    std::vector<std::uint8_t> bytes;
};

class Value {
public:
    enum Kind : std::uint8_t { Null, Bool, Number, String, Array, Object, ND, Ext, BigNum };

    Value() : kind_(Null), dtype_(DType::Double) {
        u_.u = 0;
    }
    Value(bool b) : kind_(Bool), dtype_(DType::Bool) {
        u_.u = b ? 1 : 0;
    }
    Value(double d) : kind_(Number), dtype_(DType::Double) {
        u_.d = d;
    }
    Value(int i) : kind_(Number), dtype_(DType::Int32) {
        u_.i = i;
    }
    Value(const char* s);
    Value(const std::string& s);
    Value(std::string&& s);
    Value(const NDArray& a);
    Value(NDArray&& a);

    /** @brief A number of a given element type (integer types take i or u, floats d) */
    static Value number(DType t, double d);
    static Value integer(std::int64_t i, DType t = DType::Int64);
    static Value uinteger(std::uint64_t u, DType t = DType::UInt64);
    static Value array();
    static Value array(std::vector<Value>&& items);

    /** @brief Mark a list as records (from a struct array): writers may then store it as a
     *  structure-of-arrays even when they otherwise would not (WriteOptions::soa_records_only) */
    void set_records(bool r) {
        if (kind_ == Array) {
            u_.u = r ? 1 : 0;
        }
    }
    bool records() const {
        return kind_ == Array && u_.u == 1;
    }

    /** @brief Whether o is this very value: the same payload (shared, not copied), or the same
     *  scalar bits (a cheap test that a transformation left it alone) */
    bool same(const Value& o) const {
        return kind_ == o.kind_ && dtype_ == o.dtype_ && p_ == o.p_ && (p_ || u_.u == o.u_.u);
    }
    static Value object();
    static Value object(Members&& m);
    static Value extension(std::uint64_t type, std::vector<std::uint8_t>&& bytes);
    static Value bignum(const std::string& text);

    Kind kind() const {
        return kind_;
    }
    bool is_null() const {
        return kind_ == Null;
    }
    bool is_bool() const {
        return kind_ == Bool;
    }
    bool is_number() const {
        return kind_ == Number;
    }
    bool is_string() const {
        return kind_ == String;
    }
    bool is_array() const {
        return kind_ == Array;
    }
    bool is_object() const {
        return kind_ == Object;
    }
    bool is_ndarray() const {
        return kind_ == ND;
    }

    /** @brief A number's element type (Bool for booleans) */
    DType dtype() const {
        return dtype_;
    }

    bool as_bool() const;
    /** @brief A number or boolean as double (throws Error for other kinds) */
    double as_double() const;
    std::int64_t as_int64() const;
    std::uint64_t as_uint64() const;

    /** @brief The text of a string or bignum */
    const std::string& str() const;
    std::string& str_mut();

    /** @brief An array's items (type_error for other kinds) */
    const std::vector<Value>& array_items() const;
    std::vector<Value>& array_items_mut();
    void push_back(const Value& v);
    void push_back(Value&& v);

    const Members& members() const;
    /** @brief The members to change: drops the lookup index of a large object (the next lookup
     *  builds it again), so do not keep the reference across lookups that are followed by changes */
    Members& members_mut();
    /** @brief A member's value, nullptr when absent (or not an object) */
    const Value* find(const std::string& key) const;
    Value* find_mut(const std::string& key);
    /** @brief A member, added (null) when absent; makes a null value an object */
    Value& operator[](const std::string& key);
    /** @brief Add a member without looking for an existing one (for parsers) */
    void append(const std::string& key, Value&& v);

    /** @brief Number of items (array), members (object), elements (ndarray); 1 for scalars, 0 for null */
    std::size_t size() const;

    const NDArray& nd() const;
    NDArray& nd_mut();
    const Extension& ext() const;

    /** @brief Deep equality: kinds, element types, shapes, orders and contents */
    bool operator==(const Value& o) const;
    bool operator!=(const Value& o) const {
        return !(*this == o);
    }

private:
    Kind kind_;
    DType dtype_;
    union {
        std::int64_t i;
        std::uint64_t u;
        double d;
    } u_;
    std::shared_ptr<void> p_;               ///< the kind's payload (string, items, members, array, extension)

    void detach();
    void need(Kind k, const char* what) const;
};

} // namespace jdi
