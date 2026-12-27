// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    value.hpp
 * @brief   jdai's data model: a JSON/BJData value tree whose numeric arrays are typed N-D buffers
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
 *
 * Its nlohmann/json-style interface is used as neurojson::jdata (jdai.hpp): values built from
 * initializer lists, numbers, strings and containers, indexed with [] and at(), converted with
 * get<T>() (and implicitly, unless JDAI_NO_IMPLICIT_CONVERSIONS is defined), iterated, and
 * parsed and written with parse() / dump() / from_bjdata() / to_bjdata(). The conversions of
 * standard containers and user types, and the typed views of N-D arrays, are in convert.hpp.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iosfwd>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace jdai {

/** @brief Errors from jdai: malformed input (with its byte offset when known), bad arguments */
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

/** @brief A value of the wrong kind or type for an operation (get<int>() of a string, ...) */
class type_error : public Error {
  public:
    explicit type_error(const std::string& what) : Error(what) {}
};

/** @brief A member or item that is not there (at()), or a number out of the range of a type */
class out_of_range : public Error {
  public:
    explicit out_of_range(const std::string& what) : Error(what) {}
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
/** @brief The type of a JData name (also "float32"/"float64"/"float16"/"bool", and "byte" for Byte);
 *  false when unknown */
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

/** @brief The most memory, in bytes, that freed large arrays may keep for the next ones (default 256
 *  MiB, 0 on 32-bit systems): reusing it is much faster than having the system map and clear new
 *  memory for every array. Memory held beyond the new limit is freed; 0 frees all and keeps none. */
void set_buffer_cache(std::size_t bytes);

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

struct LoadOptions;
struct SaveOptions;

template <bool Const>
class value_iterator;
template <bool Const>
class value_items;
template <typename T>
class ndview;

/** @brief How a type becomes a value and back: to_jdata(Value&, const T&) and from_jdata(const
 *  Value&, T&), found by argument-dependent lookup (define them in the type's namespace, or with
 *  JDAI_DEFINE_TYPE); specialize this for types whose namespace cannot be extended */
template <typename T, typename Enable = void>
struct serializer;

namespace detail {

/** @brief The element type of a C++ arithmetic type (bool excluded) */
template <typename T, typename Enable = void>
struct dtype_of;
template <typename T>
struct dtype_of < T, typename std::enable_if < std::is_integral<T>::value&& !std::is_same<T, bool>::value >::type > {
    static const DType value = sizeof(T) == 1 ? (std::is_signed<T>::value ? DType::Int8 : DType::UInt8)
                               : sizeof(T) == 2 ? (std::is_signed<T>::value ? DType::Int16 : DType::UInt16)
                               : sizeof(T) == 4 ? (std::is_signed<T>::value ? DType::Int32 : DType::UInt32)
                               : (std::is_signed<T>::value ? DType::Int64 : DType::UInt64);
};
template <typename T>
struct dtype_of<T, typename std::enable_if<std::is_floating_point<T>::value>::type> {
    static const DType value = sizeof(T) == 4 ? DType::Single : DType::Double;
};

/** @brief An arithmetic type other than bool: a number */
template <typename T>
struct is_number : std::integral_constant < bool, std::is_arithmetic<T>::value&& !std::is_same<T, bool>::value > {};

} // namespace detail

/** @brief The conversions of numbers, booleans, strings and values (declared before the traits
 *  below, so that they see them wherever they are first used; containers: convert.hpp) */
void from_jdata(const Value& j, bool& b);
void from_jdata(const Value& j, std::string& s);
void from_jdata(const Value& j, Value& v);
void from_jdata(const Value& j, NDArray& a);
template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type = 0>
void from_jdata(const Value& j, T& x);

namespace detail {

template <bool B, typename T, typename F>
struct lazy_and : std::false_type {};
template <typename T, typename F>
struct lazy_and<true, T, F> : std::integral_constant<bool, T::value> {};

/** @brief Types the Value constructors take themselves (not through to_jdata) */
template <typename T>
struct is_native : std::integral_constant < bool, std::is_same<T, Value>::value || std::is_arithmetic<T>::value ||
    std::is_same<T, std::string>::value || std::is_same<T, std::nullptr_t>::value ||
    std::is_pointer<T>::value || std::is_array<T>::value > {};

/** @brief A to_jdata(Value&, const T&) that argument-dependent lookup finds */
template <typename T>
struct has_to_jdata {
    template <typename U>
    static auto test(int) -> decltype(to_jdata(std::declval<Value&>(), std::declval<const U&>()), std::true_type());
    template <typename>
    static std::false_type test(...);
    static const bool value = decltype(test<T>(0))::value;
};

/** @brief A from_jdata(const Value&, T&) that argument-dependent lookup finds */
template <typename T>
struct has_from_jdata {
    template <typename U>
    static auto test(int) -> decltype(from_jdata(std::declval<const Value&>(), std::declval<U&>()), std::true_type());
    template <typename>
    static std::false_type test(...);
    static const bool value = decltype(test<T>(0))::value;
};

/** @brief T is built with to_jdata (a container, a user type) */
template <typename T>
struct is_convertible_in : lazy_and < !is_native<T>::value&& !std::is_same<T, NDArray>::value, has_to_jdata<T>, void > {};

/** @brief T may be the target of an implicit conversion (nlohmann/json's rules: not a pointer, not
 *  the value itself, not an initializer list) */
template <typename T>
struct is_implicit_target
    : lazy_and < !std::is_pointer<T>::value&& !std::is_same<T, Value>::value&& !std::is_same<T, std::nullptr_t>::value&&
      !std::is_same<T, std::initializer_list<char>>::value&& !std::is_reference<T>::value,
      has_from_jdata<T>, void > {};

} // namespace detail

/** @brief An object's members in insertion order */
typedef std::vector<std::pair<std::string, Value>> Members;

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
    /** @brief A number of the C++ type's element type (int: int32, float: single, ...) */
    template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type = 0>
    Value(T x) : kind_(Number), dtype_(detail::dtype_of<T>::value) {
        if (std::is_floating_point<T>::value) {
            u_.d = static_cast<double>(x);
        } else if (std::is_signed<T>::value) {
            u_.i = static_cast<std::int64_t>(x);
        } else {
            u_.u = static_cast<std::uint64_t>(x);
        }
    }
    Value(std::nullptr_t) : Value() {}
    /**
     * @brief A list, or an object when every item is a two-item list whose first item is a string
     *        (nlohmann/json's rule): jdata j = {{"a", 1}, {"b", {1, 2}}} is {"a":1,"b":[1,2]};
     *        array({...}) and object({...}) say which
     */
    Value(std::initializer_list<Value> items);
    /** @brief A container or a user type, through to_jdata (convert.hpp) */
    template <typename T, typename D = typename std::decay<T>::type,
              typename std::enable_if<detail::is_convertible_in<D>::value, int>::type = 0>
    Value(T && v) : Value() {
        serializer<D>::to(*this, std::forward<T>(v));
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
    /** @brief A list of these items, also when they look like the members of an object */
    static Value array(std::initializer_list<Value> items);
    /** @brief A list of the items of a container, each a value of its own (not a typed array) */
    template <typename C>
    static Value list(const C& c) {
        Value a = array();

        for (typename C::const_iterator it = c.begin(); it != c.end(); ++it) {
            a.push_back(Value(*it));
        }

        return a;
    }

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
    /** @brief An object of these [key, value] pairs (type_error when an item is not one) */
    static Value object(std::initializer_list<Value> pairs);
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
    bool is_boolean() const {
        return kind_ == Bool;
    }
    /** @brief A number of an integer type */
    bool is_integer() const {
        return kind_ == Number && dtype_is_integer(dtype_);
    }
    bool is_unsigned() const {
        return kind_ == Number && dtype_is_integer(dtype_) && !dtype_is_signed(dtype_);
    }
    /** @brief A number of a floating-point type */
    bool is_float() const {
        return kind_ == Number && dtype_is_float(dtype_);
    }
    /** @brief null, a boolean, a number or a string */
    bool is_primitive() const {
        return kind_ == Null || kind_ == Bool || kind_ == Number || kind_ == String || kind_ == BigNum;
    }
    /** @brief An array, an object or an N-D array */
    bool is_structured() const {
        return kind_ == Array || kind_ == Object || kind_ == ND;
    }
    /** @brief "null", "boolean", "number", "string", "array", "object", "ndarray", "extension", "bignum" */
    const char* type_name() const;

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
    /** @brief A member (out_of_range when absent) */
    const Value& operator[](const std::string& key) const;
    /** @brief j["key"]: an exact match for string literals, which would otherwise be ambiguous with
     *  the built-in "key"[n] once a value converts to integers (as in nlohmann/json) */
    template <typename T>
    Value& operator[](T* key) {
        return (*this)[std::string(key)];
    }
    template <typename T>
    const Value& operator[](T* key) const {
        return (*this)[std::string(key)];
    }
    /** @brief An item; a null value becomes an array, and an array grows (with nulls) to reach i */
    Value& operator[](std::size_t i);
    /** @brief An item (out_of_range past the end) */
    const Value& operator[](std::size_t i) const;
    /** @brief A member or an item, out_of_range when it is not there (type_error for other kinds) */
    Value& at(const std::string& key);
    const Value& at(const std::string& key) const;
    Value& at(std::size_t i);
    const Value& at(std::size_t i) const;
    /** @brief Whether an object has the member */
    bool contains(const std::string& key) const;
    /** @brief A member converted to T, or def when absent */
    template <typename T>
    T value(const std::string& key, const T& def) const;
    std::string value(const std::string& key, const char* def) const;
    /** @brief Remove a member (returns how many were removed: 0 or 1), or an item */
    std::size_t erase(const std::string& key);
    void erase(std::size_t i);
    /** @brief Add a member without looking for an existing one (for parsers) */
    void append(const std::string& key, Value&& v);

    /** @brief Number of items (array), members (object), elements (ndarray); 1 for scalars, 0 for null */
    std::size_t size() const;
    /** @brief No items, members or elements (true for null, false for other scalars) */
    bool empty() const;
    /** @brief An empty value of the same kind (0, false, "", [], {}; null stays null) */
    void clear();

    /** @brief The value as T: a number, bool, string, container or user type (convert.hpp);
     *  type_error when it does not have that kind, out_of_range when a number does not fit */
    template <typename T>
    T get() const;
    template <typename T>
    void get_to(T& v) const;
#ifndef JDAI_NO_IMPLICIT_CONVERSIONS
    /** @brief int n = j["n"]; std::vector<double> v = j["v"]; ... (as get<T>()) */
    template <typename T, typename std::enable_if<detail::is_implicit_target<T>::value, int>::type = 0>
    operator T() const {
        return get<T>();
    }
#endif

    /** @brief The items of an array, or the member values of an object (type_error for other kinds,
     *  nothing for null); iterator::key() gives a member's name */
    typedef value_iterator<false> iterator;
    typedef value_iterator<true> const_iterator;
    iterator begin();
    iterator end();
    const_iterator begin() const;
    const_iterator end() const;
    const_iterator cbegin() const;
    const_iterator cend() const;
    /** @brief for (auto& el : j.items()) { el.key(); el.value(); } (an item's key is its index) */
    value_items<false> items();
    value_items<true> items() const;

    /** @brief A typed view of an N-D array (convert.hpp): T is the element type exactly
     *  (std::complex<float/double> for complex arrays); type_error otherwise. The non-const view
     *  copies the array first when it is shared */
    template <typename T>
    ndview<T> nd();
    template <typename T>
    ndview<const T> nd() const;

    /** @brief The value at a JSON-Mmap path ("$.a.b[2]", "$['a.b']") or a JSON Pointer ("/a/b/2");
     *  out_of_range when there is none */
    const Value& at_path(const std::string& path) const;
    Value& at_path(const std::string& path);
    const Value& at_pointer(const std::string& pointer) const;
    Value& at_pointer(const std::string& pointer);

    /** @brief JSON text: indent < 0 compact (nlohmann's default), else that many spaces per level;
     *  floating-point numbers always with a decimal point or exponent (1.0), so they read back as such.
     *  Real N-D arrays of 1 or 2 dimensions are written as plain lists unless annotate is set
     *  (then every N-D array is a JData annotation, which keeps its element type) */
    std::string dump(int indent = -1, bool annotate = false) const;
    /** @brief JSON text to a value, JData decoded; whole numbers without a decimal point are
     *  integers (the second form: any format and options) */
    static Value parse(const std::string& text);
    static Value parse(const std::string& text, const LoadOptions& o);
    static Value from_bjdata(const std::vector<std::uint8_t>& bytes);
    static Value from_msgpack(const std::vector<std::uint8_t>& bytes);
    static Value from_ubjson(const std::vector<std::uint8_t>& bytes);
    /** @brief The binary formats (lists kept as lists, as save() keeps them) */
    static std::vector<std::uint8_t> to_bjdata(const Value& v);
    static std::vector<std::uint8_t> to_bjdata(const Value& v, const SaveOptions& o);
    static std::vector<std::uint8_t> to_msgpack(const Value& v);
    static std::vector<std::uint8_t> to_ubjson(const Value& v);
    /** @brief jdai::load and jdai::save (format from the file name). The writers here keep lists as
     *  lists (not typed arrays, whatever the options say), so a value reads back as it was */
    static Value load(const std::string& path);
    static Value load(const std::string& path, const LoadOptions& o);
    void save(const std::string& path) const;
    void save(const std::string& path, const SaveOptions& o) const;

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

namespace detail {

[[noreturn]] void kind_error(const char* want, const Value& j);

/** @brief A number in the range of T (out_of_range otherwise) */
template <typename T>
typename std::enable_if<std::is_integral<T>::value>::type number_to(const Value& j, T& x) {
    typedef std::numeric_limits<T> L;

    if (j.is_integer()) {
        if (j.is_unsigned()) {
            const std::uint64_t u = j.as_uint64();

            if (u > static_cast<std::uint64_t>(L::max())) {
                throw out_of_range("the number " + std::to_string(static_cast<unsigned long long>(u)) + " does not fit");
            }

            x = static_cast<T>(u);
        } else {
            const std::int64_t i = j.as_int64();

            if ((i < 0 && !L::is_signed) || (L::is_signed && i < static_cast<std::int64_t>(L::min())) ||
                    (i > 0 && static_cast<std::uint64_t>(i) > static_cast<std::uint64_t>(L::max()))) {
                throw out_of_range("the number " + std::to_string(static_cast<long long>(i)) + " does not fit");
            }

            x = static_cast<T>(i);
        }

        return;
    }

    const double d = j.as_double();

    if (!(d > static_cast<double>(L::min()) - 1.0 && d < static_cast<double>(L::max()) + 1.0)) {
        throw out_of_range("the number does not fit");
    }

    x = static_cast<T>(d);                  // truncated, as nlohmann/json does
}
template <typename T>
typename std::enable_if<std::is_floating_point<T>::value>::type number_to(const Value& j, T& x) {
    x = static_cast<T>(j.as_double());
}

} // namespace detail

template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type>
void from_jdata(const Value& j, T& x) {
    if (j.is_bool()) {
        x = static_cast<T>(j.as_bool() ? 1 : 0);
    } else if (j.is_number()) {
        detail::number_to(j, x);
    } else {
        detail::kind_error("a number", j);
    }
}

/** @brief An iterator over the items of an array or the members of an object */
template <bool Const>
class value_iterator {
    typedef typename std::conditional<Const, const Value, Value>::type V;
    typedef typename std::conditional<Const, std::vector<Value>::const_iterator, std::vector<Value>::iterator>::type AI;
    typedef typename std::conditional<Const, Members::const_iterator, Members::iterator>::type MI;

  public:
    typedef std::bidirectional_iterator_tag iterator_category;
    typedef Value value_type;
    typedef std::ptrdiff_t difference_type;
    typedef V* pointer;
    typedef V& reference;

    value_iterator() : obj_(false) {}
    value_iterator(AI a, AI base) : obj_(false), a_(a), base_(base) {}
    explicit value_iterator(MI m) : obj_(true), m_(m), base_() {}
    /** @brief A const iterator from a mutable one */
    template <bool C = Const, typename std::enable_if<C, int>::type = 0>
    value_iterator(const value_iterator<false>& o) : obj_(o.obj_), a_(o.a_), m_(o.m_), base_(o.base_) {}

    reference operator*() const {
        return obj_ ? m_->second : *a_;
    }
    pointer operator->() const {
        return &** this;
    }
    value_iterator& operator++() {
        if (obj_) {
            ++m_;
        } else {
            ++a_;
        }

        return *this;
    }
    value_iterator operator++(int) {
        value_iterator t = *this;
        ++*this;
        return t;
    }
    value_iterator& operator--() {
        if (obj_) {
            --m_;
        } else {
            --a_;
        }

        return *this;
    }
    value_iterator operator--(int) {
        value_iterator t = *this;
        --*this;
        return t;
    }
    bool operator==(const value_iterator& o) const {
        return obj_ == o.obj_ && (obj_ ? m_ == o.m_ : a_ == o.a_);
    }
    bool operator!=(const value_iterator& o) const {
        return !(*this == o);
    }
    /** @brief A member's name; an item's index as text (as nlohmann/json's items() gives it) */
    std::string key() const {
        return obj_ ? m_->first : std::to_string(static_cast<unsigned long long>(a_ - base_));
    }
    reference value() const {
        return **this;
    }

  private:
    friend class value_iterator < !Const >;
    bool obj_;
    AI a_;
    MI m_;
    AI base_;
};

/** @brief The range items() gives: its iterator is its own element, with key() and value() */
template <bool Const>
class value_items {
  public:
    class iterator : public value_iterator<Const> {
      public:
        explicit iterator(const value_iterator<Const>& i) : value_iterator<Const>(i) {}
        iterator& operator*() {
            return *this;
        }
        iterator& operator++() {
            value_iterator<Const>::operator++();
            return *this;
        }
    };
    value_items(const value_iterator<Const>& b, const value_iterator<Const>& e) : b_(b), e_(e) {}
    iterator begin() const {
        return iterator(b_);
    }
    iterator end() const {
        return iterator(e_);
    }

  private:
    value_iterator<Const> b_, e_;
};

/** @brief A value equals a number, a bool or a string: of that kind and value */
bool value_equals_double(const Value& v, double d);
bool value_equals_int(const Value& v, std::int64_t i);
bool value_equals_uint(const Value& v, std::uint64_t u);

template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type = 0>
bool operator==(const Value& v, T x) {
    return std::is_floating_point<T>::value ? value_equals_double(v, static_cast<double>(x))
           : std::is_signed<T>::value       ? value_equals_int(v, static_cast<std::int64_t>(x))
           : value_equals_uint(v, static_cast<std::uint64_t>(x));
}
template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type = 0>
bool operator==(T x, const Value& v) {
    return v == x;
}
template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type = 0>
bool operator!=(const Value& v, T x) {
    return !(v == x);
}
template <typename T, typename std::enable_if<detail::is_number<T>::value, int>::type = 0>
bool operator!=(T x, const Value& v) {
    return !(v == x);
}
bool operator==(const Value& v, bool b);
bool operator==(const Value& v, const char* s);
bool operator==(const Value& v, const std::string& s);
inline bool operator==(bool b, const Value& v) {
    return v == b;
}
inline bool operator==(const char* s, const Value& v) {
    return v == s;
}
inline bool operator==(const std::string& s, const Value& v) {
    return v == s;
}
inline bool operator!=(const Value& v, bool b) {
    return !(v == b);
}
inline bool operator!=(const Value& v, const char* s) {
    return !(v == s);
}
inline bool operator!=(const Value& v, const std::string& s) {
    return !(v == s);
}
inline bool operator!=(bool b, const Value& v) {
    return !(v == b);
}
inline bool operator!=(const char* s, const Value& v) {
    return !(v == s);
}
inline bool operator!=(const std::string& s, const Value& v) {
    return !(v == s);
}

/** @brief JSON text (std::setw(n) before the value: n spaces per level, as nlohmann/json) */
std::ostream& operator<<(std::ostream& os, const Value& v);
/** @brief Parse JSON from a stream (the rest of it) */
std::istream& operator>>(std::istream& is, Value& v);

inline namespace literals {
/** @brief R"({"a": 1})"_jdata */
Value operator"" _jdata(const char* s, std::size_t n);
} // namespace literals

} // namespace jdai
