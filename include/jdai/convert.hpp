// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    convert.hpp
 * @brief   neurojson::jdata's conversions: numbers, strings, standard containers and user types to values
 *          and back, typed views of N-D arrays, and the JDAI_DEFINE_TYPE macros
 *
 * \code
 *   neurojson::jdata j = {{"name", "scan"}, {"spectrum", std::vector<double>(1024)}};
 *   std::vector<double> s = j["spectrum"].get<std::vector<double>>();   // a list or a typed array
 *   neurojson::jdata m = neurojson::matrix({{1., 2.}, {3., 4.}});         // a 2x2 double array
 *   neurojson::jdata img = neurojson::zeros<float>({181, 217, 181});
 *   auto v = img.nd<float>();                                             // v(i, j, k), v.shape()
 *
 *   struct Point { double x, y; };
 *   JDAI_DEFINE_TYPE(Point, x, y)                                          // in Point's namespace
 *   neurojson::jdata p = std::vector<Point>(3);                           // records
 * \endcode
 *
 * A container of numbers (std::vector<double>, std::array<int, 3>, ...) becomes a typed 1-D N-D
 * array, as BJData stores it, not a list of values; jdata::list(c) makes a list. Containers of
 * other things become lists (a list of objects, std::vector of a user type, is marked as records,
 * which BJData writes as a structure-of-arrays); maps with string keys become objects, other maps
 * lists of [key, value] pairs. get<T>() takes either form back.
 */

#pragma once

#include <algorithm>
#include <array>
#include <complex>
#include <cstring>
#include <deque>
#include <limits>
#include <list>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "jdai/value.hpp"

namespace jdai {

template <typename T, typename Enable>
struct serializer {
    template <typename U>
    static void to(Value& j, U&& v) {
        to_jdata(j, std::forward<U>(v));
    }
    static void from(const Value& j, T& v) {
        from_jdata(j, v);
    }
};

namespace detail {

/** @brief The element type, complexity and scalar of an N-D array of T */
template <typename T, typename Enable = void>
struct nd_traits {
    static const bool ok = false;
};
template <typename T>
struct nd_traits<T, typename std::enable_if<is_number<T>::value>::type> {
    static const bool ok = true;
    static const bool complex = false;
    static DType dtype() {
        return dtype_of<T>::value;
    }
};
template <>
struct nd_traits<bool> {
    static const bool ok = true;
    static const bool complex = false;
    static DType dtype() {
        return DType::Bool;
    }
};
template <typename F>
struct nd_traits<std::complex<F>, typename std::enable_if<std::is_floating_point<F>::value>::type> {
    static const bool ok = true;
    static const bool complex = true;
    static DType dtype() {
        return sizeof(F) == 4 ? DType::Single : DType::Double;
    }
};

/** @brief Element k (memory order) of an array, as T */
template <typename T>
T nd_element(const NDArray& a, std::uint64_t k) {
    const std::uint8_t* p = a.bytes() + k * a.elem_size();
    switch (a.dtype) {
#define JDAI_ND_CASE(D, C) \
    case DType::D: { \
        C x; \
        std::memcpy(&x, p, sizeof(C)); \
        return static_cast<T>(x); \
    }
        JDAI_ND_CASE(Int8, std::int8_t)
        JDAI_ND_CASE(UInt8, std::uint8_t)
        JDAI_ND_CASE(Int16, std::int16_t)
        JDAI_ND_CASE(UInt16, std::uint16_t)
        JDAI_ND_CASE(Int32, std::int32_t)
        JDAI_ND_CASE(UInt32, std::uint32_t)
        JDAI_ND_CASE(Int64, std::int64_t)
        JDAI_ND_CASE(UInt64, std::uint64_t)
        JDAI_ND_CASE(Single, float)
        JDAI_ND_CASE(Double, double)
        JDAI_ND_CASE(Char, std::uint8_t)
        JDAI_ND_CASE(Byte, std::uint8_t)
#undef JDAI_ND_CASE
        case DType::Bool:
            return static_cast<T>(*p != 0);
        case DType::Half: {
            std::uint16_t h;
            std::memcpy(&h, p, 2);
            return static_cast<T>(half_to_float(h));
        }
    }
    return T();
}

template <typename F>
std::complex<F> nd_complex_element(const NDArray& a, std::uint64_t k) {
    if (!a.complex) {
        return std::complex<F>(nd_element<F>(a, k), 0);
    }
    const std::uint8_t* p = a.bytes() + k * a.elem_size();
    if (a.dtype == DType::Single) {
        float re, im;
        std::memcpy(&re, p, 4);
        std::memcpy(&im, p + 4, 4);
        return std::complex<F>(static_cast<F>(re), static_cast<F>(im));
    }
    double re, im;
    std::memcpy(&re, p, 8);
    std::memcpy(&im, p + 8, 8);
    return std::complex<F>(static_cast<F>(re), static_cast<F>(im));
}

template <typename T>
struct is_complex : std::false_type {};
template <typename F>
struct is_complex<std::complex<F> > : std::true_type {};

/** @brief Element k as T: a number, a bool or a complex number */
template <typename T>
typename std::enable_if<!is_complex<T>::value, T>::type nd_element_as(const NDArray& a, std::uint64_t k) {
    return nd_element<T>(a, k);
}
template <typename T>
typename std::enable_if<is_complex<T>::value, T>::type nd_element_as(const NDArray& a, std::uint64_t k) {
    return nd_complex_element<typename T::value_type>(a, k);
}

/** @brief The extents of an array other than its longest one are all 1 (a vector in any order) */
inline bool nd_is_vector(const NDArray& a) {
    std::size_t big = 0;
    for (std::size_t k = 0; k < a.dims.size(); ++k) {
        big += a.dims[k] > 1;
    }
    return big <= 1;
}

template <typename T>
typename std::enable_if<is_number<T>::value>::type nd_store(std::uint8_t* p, std::size_t es, std::size_t k, const T& x) {
    if (std::is_floating_point<T>::value && es == 4) {
        float f = static_cast<float>(x);
        std::memcpy(p + k * 4, &f, 4);
    } else if (std::is_floating_point<T>::value) {
        double d = static_cast<double>(x);
        std::memcpy(p + k * 8, &d, 8);
    } else {
        std::memcpy(p + k * es, &x, es);    // the integer's own bytes (dtype_of has its size)
    }
}
inline void nd_store(std::uint8_t* p, std::size_t, std::size_t k, bool x) {
    p[k] = x ? 1 : 0;
}
template <typename F>
void nd_store(std::uint8_t* p, std::size_t es, std::size_t k, const std::complex<F>& x) {
    nd_store(p, es, 2 * k, x.real());
    nd_store(p, es, 2 * k + 1, x.imag());
}

/** @brief A typed 1-D array from a range of n elements of T */
template <typename T, typename It>
NDArray nd_from_range(It b, std::size_t n) {
    NDArray a = NDArray::make(nd_traits<T>::dtype(), std::vector<std::uint64_t>(1, n), Order::RowMajor, nd_traits<T>::complex);
    std::uint8_t* p = a.mutable_bytes();
    const std::size_t es = dtype_size(a.dtype);
    for (std::size_t k = 0; k < n; ++k, ++b) {
        nd_store(p, es, k, *b);
    }
    return a;
}

/** @brief The rows of an N-D array (its sub-arrays along the first index), as values */
inline std::vector<Value> nd_rows(const NDArray& a) {
    std::vector<Value> rows;
    if (a.dims.size() < 2) {
        return rows;
    }
    NDArray rm = a.to_order(Order::RowMajor);
    std::vector<std::uint64_t> sub(a.dims.begin() + 1, a.dims.end());
    const std::size_t n = static_cast<std::size_t>(a.dims[0]);
    const std::size_t bytes = n ? rm.nbytes() / n : 0;
    for (std::size_t r = 0; r < n; ++r) {
        NDArray s = NDArray::make(a.dtype, sub, Order::RowMajor, a.complex);
        if (bytes) {
            std::memcpy(s.mutable_bytes(), rm.bytes() + r * bytes, bytes);
        }
        rows.push_back(Value(std::move(s)));
    }
    return rows;
}

template <typename C>
struct is_sequence : std::false_type {};
template <typename T, typename A>
struct is_sequence<std::vector<T, A> > : std::true_type {};
template <typename T, typename A>
struct is_sequence<std::list<T, A> > : std::true_type {};
template <typename T, typename A>
struct is_sequence<std::deque<T, A> > : std::true_type {};
template <typename T, std::size_t N>
struct is_sequence<std::array<T, N> > : std::true_type {};
template <typename T, typename C, typename A>
struct is_sequence<std::set<T, C, A> > : std::true_type {};
template <typename T, typename C, typename A>
struct is_sequence<std::multiset<T, C, A> > : std::true_type {};
template <typename T, typename H, typename E, typename A>
struct is_sequence<std::unordered_set<T, H, E, A> > : std::true_type {};
template <typename T, typename H, typename E, typename A>
struct is_sequence<std::unordered_multiset<T, H, E, A> > : std::true_type {};

template <typename C>
struct is_string_map : std::false_type {};
template <typename T, typename C, typename A>
struct is_string_map<std::map<std::string, T, C, A> > : std::true_type {};
template <typename T, typename H, typename E, typename A>
struct is_string_map<std::unordered_map<std::string, T, H, E, A> > : std::true_type {};

template <typename C>
struct is_other_map : std::false_type {};
template <typename K, typename T, typename C, typename A>
struct is_other_map<std::map<K, T, C, A> > : std::integral_constant<bool, !std::is_same<K, std::string>::value> {};
template <typename K, typename T, typename C, typename A>
struct is_other_map<std::multimap<K, T, C, A> > : std::true_type {};
template <typename K, typename T, typename H, typename E, typename A>
struct is_other_map<std::unordered_map<K, T, H, E, A> > : std::integral_constant<bool, !std::is_same<K, std::string>::value> {};

template <typename C>
struct is_std_array : std::false_type {};
template <typename T, std::size_t N>
struct is_std_array<std::array<T, N> > : std::true_type {};

template <typename C>
void reserve_if(C&, std::size_t) {}
template <typename T, typename A>
void reserve_if(std::vector<T, A>& c, std::size_t n) {
    c.reserve(n);
}

template <typename C, typename T>
typename std::enable_if<!is_std_array<C>::value>::type put_item(C& c, std::size_t, const T& x) {
    c.insert(c.end(), x);
}
template <typename C, typename T>
typename std::enable_if<is_std_array<C>::value>::type put_item(C& c, std::size_t k, const T& x) {
    c[k] = x;
}

template <typename C>
typename std::enable_if<!is_std_array<C>::value>::type check_count(const C&, std::size_t) {}
template <typename C>
typename std::enable_if<is_std_array<C>::value>::type check_count(const C&, std::size_t n) {
    if (n != std::tuple_size<C>::value) {
        throw out_of_range("expected " + std::to_string(static_cast<unsigned long long>(std::tuple_size<C>::value)) +
                           " items, the value has " + std::to_string(static_cast<unsigned long long>(n)));
    }
}

template <std::size_t... I>
struct index_seq {};
template <std::size_t N, std::size_t... I>
struct make_index_seq : make_index_seq<N - 1, N - 1, I...> {};
template <std::size_t... I>
struct make_index_seq<0, I...> {
    typedef index_seq<I...> type;
};

template <typename Tu, std::size_t... I>
void tuple_to(Value& j, const Tu& t, index_seq<I...>) {
    j = Value::array();
    int dummy[] = {0, (j.push_back(Value(std::get<I>(t))), 0)...};
    (void)dummy;
}
template <typename Tu, std::size_t... I>
void tuple_from(const Value& j, Tu& t, index_seq<I...>) {
    int dummy[] = {0, (j.at(I).get_to(std::get<I>(t)), 0)...};
    (void)dummy;
}

} // namespace detail

// ---- complex numbers: [re, im] -------------------------------------------------------------

template <typename F>
void to_jdata(Value& j, const std::complex<F>& c) {
    j = Value::array({Value(c.real()), Value(c.imag())});
}
template <typename F>
void from_jdata(const Value& j, std::complex<F>& c) {
    if (j.is_number()) {
        c = std::complex<F>(j.get<F>(), 0);
    } else if (j.is_array() && j.size() == 2) {
        c = std::complex<F>(j.at(0).get<F>(), j.at(1).get<F>());
    } else {
        detail::kind_error("a complex number", j);
    }
}

// ---- sequences: vector, array, list, deque, set, ... -----------------------------------------

/** @brief A container of numbers, booleans or complex numbers: a typed 1-D array */
template <typename C, typename std::enable_if<detail::is_sequence<C>::value && detail::nd_traits<typename C::value_type>::ok, int>::type = 0>
void to_jdata(Value& j, const C& c) {
    j = Value(detail::nd_from_range<typename C::value_type>(c.begin(), c.size()));
}

/** @brief A container of other things: a list (of records when its items are all objects) */
template <typename C, typename std::enable_if<detail::is_sequence<C>::value && !detail::nd_traits<typename C::value_type>::ok, int>::type = 0>
void to_jdata(Value& j, const C& c) {
    std::vector<Value> items;
    items.reserve(c.size());
    bool records = !c.empty();
    for (typename C::const_iterator it = c.begin(); it != c.end(); ++it) {
        items.push_back(Value(*it));
        records = records && items.back().is_object();
    }
    j = Value::array(std::move(items));
    j.set_records(records);
}

namespace detail {

/** @brief Whether an array's elements are T (one-byte integers also view char and byte arrays,
 *  uint16_t half-precision ones) */
template <typename T>
bool view_fits(const NDArray& a) {
    typedef typename std::remove_const<T>::type U;
    if (std::is_same<U, std::uint16_t>::value && !a.complex && a.dtype == DType::Half) {
        return true;                        // half-precision bits
    }
    if (!nd_traits<U>::ok || a.complex != nd_traits<U>::complex) {
        return false;
    }
    const DType d = nd_traits<U>::dtype();
    if (d == a.dtype) {
        return true;
    }
    return sizeof(U) == 1 && std::is_integral<U>::value && !std::is_same<U, bool>::value && (a.dtype == DType::Char || a.dtype == DType::Byte ||
                                                                                               a.dtype == DType::Int8 || a.dtype == DType::UInt8);
}

template <typename C, typename T>
typename std::enable_if<!is_std_array<C>::value>::type fill_from(C& c, const T* p, std::size_t n) {
    for (std::size_t k = 0; k < n; ++k) {
        c.insert(c.end(), p[k]);            // sequences and sets alike
    }
}
template <typename T, typename A>
void fill_from(std::vector<T, A>& c, const T* p, std::size_t n) {
    c.assign(p, p + n);
}
template <typename C, typename T>
typename std::enable_if<is_std_array<C>::value>::type fill_from(C& c, const T* p, std::size_t n) {
    std::copy(p, p + n, c.begin());
}

/** @brief An N-D array into a container of numbers: its elements (a vector in any order) */
template <typename C>
void nd_into(const NDArray& a, C& c, std::true_type) {
    if (!nd_is_vector(a)) {
        throw type_error("cannot convert an N-D array of more than one dimension to a container of numbers "
                         "(use a container of containers for its rows)");
    }
    typedef typename C::value_type T;
    const std::size_t n = static_cast<std::size_t>(a.numel());
    check_count(c, n);
    if (view_fits<T>(a) && sizeof(T) * n == a.nbytes()) {
        fill_from(c, reinterpret_cast<const T*>(a.bytes()), n);   // the same element type: copied as it is
        return;
    }
    reserve_if(c, n);
    for (std::size_t k = 0; k < n; ++k) {
        put_item(c, k, nd_element_as<T>(a, k));
    }
}

/** @brief An N-D array into a container of containers: its rows */
template <typename C>
void nd_into(const NDArray& a, C& c, std::false_type) {
    if (a.dims.size() < 2) {
        throw type_error("cannot convert a 1-D array to a container of containers");
    }
    std::vector<Value> rows = nd_rows(a);
    check_count(c, rows.size());
    reserve_if(c, rows.size());
    for (std::size_t k = 0; k < rows.size(); ++k) {
        put_item(c, k, rows[k].get<typename C::value_type>());
    }
}

} // namespace detail

template <typename C, typename std::enable_if<detail::is_sequence<C>::value, int>::type = 0>
void from_jdata(const Value& j, C& c) {
    typedef typename C::value_type T;
    c = C();
    if (j.is_ndarray()) {
        detail::nd_into(j.nd(), c, std::integral_constant<bool, detail::nd_traits<T>::ok>());
        return;
    }
    if (!j.is_array()) {
        detail::kind_error("a container", j);
    }
    const std::vector<Value>& items = j.array_items();
    detail::check_count(c, items.size());
    detail::reserve_if(c, items.size());
    for (std::size_t k = 0; k < items.size(); ++k) {
        detail::put_item(c, k, items[k].get<T>());
    }
}

// ---- maps ------------------------------------------------------------------------------------

/** @brief A map with string keys: an object */
template <typename M, typename std::enable_if<detail::is_string_map<M>::value, int>::type = 0>
void to_jdata(Value& j, const M& m) {
    j = Value::object();
    for (typename M::const_iterator it = m.begin(); it != m.end(); ++it) {
        j.append(it->first, Value(it->second));
    }
}

template <typename M, typename std::enable_if<detail::is_string_map<M>::value, int>::type = 0>
void from_jdata(const Value& j, M& m) {
    if (!j.is_object()) {
        detail::kind_error("a map", j);
    }
    m.clear();
    const Members& ms = j.members();
    for (std::size_t k = 0; k < ms.size(); ++k) {
        m[ms[k].first] = ms[k].second.template get<typename M::mapped_type>();
    }
}

/** @brief A map with other keys: a list of [key, value] pairs */
template <typename M, typename std::enable_if<detail::is_other_map<M>::value, int>::type = 0>
void to_jdata(Value& j, const M& m) {
    j = Value::array();
    for (typename M::const_iterator it = m.begin(); it != m.end(); ++it) {
        j.push_back(Value::array({Value(it->first), Value(it->second)}));
    }
}

template <typename M, typename std::enable_if<detail::is_other_map<M>::value, int>::type = 0>
void from_jdata(const Value& j, M& m) {
    if (!j.is_array()) {
        detail::kind_error("a map", j);
    }
    m.clear();
    for (const Value& p : j.array_items()) {
        if (!p.is_array() || p.size() != 2) {
            throw type_error("a map's items must be [key, value] pairs");
        }
        m.insert(std::make_pair(p.at(0).template get<typename M::key_type>(), p.at(1).template get<typename M::mapped_type>()));
    }
}

// ---- pairs and tuples ------------------------------------------------------------------------

template <typename A, typename B>
void to_jdata(Value& j, const std::pair<A, B>& p) {
    j = Value::array({Value(p.first), Value(p.second)});
}
template <typename A, typename B>
void from_jdata(const Value& j, std::pair<A, B>& p) {
    if (!j.is_array() || j.size() != 2) {
        detail::kind_error("a pair", j);
    }
    j.at(0).get_to(p.first);
    j.at(1).get_to(p.second);
}

template <typename... T>
void to_jdata(Value& j, const std::tuple<T...>& t) {
    detail::tuple_to(j, t, typename detail::make_index_seq<sizeof...(T)>::type());
}
template <typename... T>
void from_jdata(const Value& j, std::tuple<T...>& t) {
    if (!j.is_array() || j.size() != sizeof...(T)) {
        detail::kind_error("a tuple", j);
    }
    detail::tuple_from(j, t, typename detail::make_index_seq<sizeof...(T)>::type());
}

// ---- Value's templates -----------------------------------------------------------------------

template <typename T>
T Value::get() const {
    T v = T();
    serializer<T>::from(*this, v);
    return v;
}

template <typename T>
void Value::get_to(T& v) const {
    serializer<T>::from(*this, v);
}

template <typename T>
T Value::value(const std::string& key, const T& def) const {
    const Value* v = find(key);
    return v ? v->get<T>() : def;
}

// ---- typed views of N-D arrays ----------------------------------------------------------------

/**
 * @brief A typed view of an N-D array's memory: v(i, j, k) (unchecked), v.at(i, j, k) (checked),
 *        v[k] (memory order), begin()/end() over the elements in memory order. Valid while the
 *        value it came from is alive and not changed
 */
template <typename T>
class ndview {
public:
    typedef T value_type;
    typedef T* iterator;

    ndview(T* p, const std::vector<std::uint64_t>& dims, Order o) : p_(p), dims_(dims), strides_(dims.size()), order_(o), n_(1) {
        if (o == Order::RowMajor) {
            for (std::size_t k = dims.size(); k-- > 0;) {
                strides_[k] = n_;
                n_ *= dims[k];
            }
        } else {
            for (std::size_t k = 0; k < dims.size(); ++k) {
                strides_[k] = n_;
                n_ *= dims[k];
            }
        }
    }

    template <typename... I>
    T& operator()(I... i) const {
        static_assert(sizeof...(I) > 0, "give at least one index");
        const std::uint64_t idx[] = {static_cast<std::uint64_t>(i)...};
        std::uint64_t off = 0;
        for (std::size_t k = 0; k < sizeof...(I) && k < dims_.size(); ++k) {
            off += idx[k] * strides_[k];
        }
        return p_[off];
    }

    template <typename... I>
    T& at(I... i) const {
        static_assert(sizeof...(I) > 0, "give at least one index");
        const std::uint64_t idx[] = {static_cast<std::uint64_t>(i)...};
        if (sizeof...(I) != dims_.size()) {
            throw out_of_range("an array of " + std::to_string(static_cast<unsigned long long>(dims_.size())) + " dimensions takes as many indices");
        }
        std::uint64_t off = 0;
        for (std::size_t k = 0; k < dims_.size(); ++k) {
            if (idx[k] >= dims_[k]) {
                throw out_of_range("index " + std::to_string(static_cast<unsigned long long>(idx[k])) + " of dimension " +
                                   std::to_string(static_cast<unsigned long long>(k)) + " is past its extent");
            }
            off += idx[k] * strides_[k];
        }
        return p_[off];
    }

    T& operator[](std::size_t k) const {
        return p_[k];
    }
    const std::vector<std::uint64_t>& shape() const {
        return dims_;
    }
    std::size_t ndim() const {
        return dims_.size();
    }
    std::size_t size() const {
        return static_cast<std::size_t>(n_);
    }
    Order order() const {
        return order_;
    }
    T* data() const {
        return p_;
    }
    T* begin() const {
        return p_;
    }
    T* end() const {
        return p_ + n_;
    }

private:
    T* p_;
    std::vector<std::uint64_t> dims_, strides_;
    Order order_;
    std::uint64_t n_;
};

namespace detail {

template <typename T>
[[noreturn]] void view_error(const NDArray& a) {
    throw type_error(std::string("the N-D array holds ") + (a.complex ? "complex " : "") + dtype_name(a.dtype) +
                     " elements: view it with that element type");
}

} // namespace detail

template <typename T>
ndview<T> Value::nd() {
    static_assert(sizeof(bool) == 1, "jdai stores logical arrays as one byte per element");
    NDArray& a = nd_mut();
    if (!detail::view_fits<T>(a)) {
        detail::view_error<T>(a);
    }
    return ndview<T>(reinterpret_cast<T*>(a.mutable_bytes()), a.dims, a.order);
}

template <typename T>
ndview<const T> Value::nd() const {
    const NDArray& a = nd();
    if (!detail::view_fits<T>(a)) {
        detail::view_error<T>(a);
    }
    return ndview<const T>(reinterpret_cast<const T*>(a.bytes()), a.dims, a.order);
}

namespace detail {

/** @brief An element of ndarray()'s nested braces: a number of any arithmetic type (kept with its
 *  type) or a list of elements; the inner braces of {{1, 2}, {3, 4}} are lists */
class nd_elem {
public:
    template <typename T, typename std::enable_if<std::is_arithmetic<T>::value, int>::type = 0>
    nd_elem(T x) : list_(false), num_(x) {}
    nd_elem(std::initializer_list<nd_elem> items) : list_(true), sub_(items) {}

    bool is_list() const {
        return list_;
    }
    const Value& number() const {
        return num_;
    }
    const std::vector<nd_elem>& items() const {
        return sub_;
    }

private:
    bool list_;
    Value num_;
    std::vector<nd_elem> sub_;
};

/** @brief The array of nested braces: of their common element type (typed false; numpy's
 *  promotion, see ndarray()), or of type t, every number checked to fit (out_of_range) */
Value nd_from_braces(const nd_elem& root, bool typed, DType t, Order order);

} // namespace detail

/**
 * @brief An N-D array from nested braces, its shape from their nesting and its element type the
 *        common type of the numbers (as numpy promotes them): ndarray({{1, 2}, {3, 4}}) is a 2x2
 *        int32 array, ndarray({1, 2.5}) a double one. Any double, or floats mixed with integers:
 *        double; floats only: single; integers only: the widest type (signed when any is signed,
 *        wide enough for the unsigned ones; int64 with uint64: double); booleans only: logical.
 *        Ragged braces are an Error. matrix() is the same function
 */
inline Value ndarray(std::initializer_list<detail::nd_elem> data, Order order = Order::RowMajor) {
    return detail::nd_from_braces(detail::nd_elem(data), false, DType::Double, order);
}

/** @brief The same array with elements of type T (out_of_range when a number does not fit):
 *  ndarray<std::uint8_t>({{1, 2}, {3, 4}}) */
template <typename T>
Value ndarray(std::initializer_list<detail::nd_elem> data, Order order = Order::RowMajor) {
    static_assert(detail::nd_traits<T>::ok && !detail::nd_traits<T>::complex, "braces give real numbers or booleans");
    return detail::nd_from_braces(detail::nd_elem(data), true, detail::nd_traits<T>::dtype(), order);
}

/** @brief ndarray() under the name people reach for first: matrix({{1, 2}, {3, 4}}) */
inline Value matrix(std::initializer_list<detail::nd_elem> data, Order order = Order::RowMajor) {
    return ndarray(data, order);
}
template <typename T>
Value matrix(std::initializer_list<detail::nd_elem> data, Order order = Order::RowMajor) {
    return ndarray<T>(data, order);
}

/** @brief A zero-filled N-D array of T (a number type, bool or std::complex<float/double>) of this
 *  shape: zeros<float>({181, 217, 181}) */
template <typename T>
Value zeros(const std::vector<std::uint64_t>& dims, Order order = Order::RowMajor) {
    static_assert(detail::nd_traits<T>::ok, "an N-D array holds numbers, booleans or complex numbers");
    NDArray a = NDArray::make(detail::nd_traits<T>::dtype(), dims, order, detail::nd_traits<T>::complex);
    if (a.nbytes()) {
        std::memset(a.mutable_bytes(), 0, a.nbytes());
    }
    return Value(std::move(a));
}

/** @brief An N-D array of this shape from a flat buffer of its elements (in the given memory order;
 *  out_of_range when their number is not the product of dims) */
template <typename T>
Value ndarray(const std::vector<std::uint64_t>& dims, const std::vector<T>& data, Order order = Order::RowMajor) {
    Value v = zeros<T>(dims, order);
    NDArray& a = v.nd_mut();
    if (a.numel() != data.size()) {
        throw out_of_range("ndarray(): " + std::to_string(static_cast<unsigned long long>(data.size())) + " elements for " +
                           std::to_string(static_cast<unsigned long long>(a.numel())));
    }
    const std::size_t es = dtype_size(a.dtype);
    for (std::size_t k = 0; k < data.size(); ++k) {
        detail::nd_store(a.mutable_bytes(), es, k, data[k]);
    }
    return v;
}

/** @brief An N-D array over memory the caller owns, not copied: owner (when given) keeps it alive
 *  as long as the value and its copies need it; without one, the caller must */
template <typename T>
Value wrap(T* p, const std::vector<std::uint64_t>& dims, Order order = Order::RowMajor, std::shared_ptr<void> owner = std::shared_ptr<void>()) {
    static_assert(detail::nd_traits<T>::ok, "an N-D array holds numbers, booleans or complex numbers");
    NDArray a;
    a.dtype = detail::nd_traits<T>::dtype();
    a.dims = dims;
    a.order = order;
    a.complex = detail::nd_traits<T>::complex;
    a.buf.data = reinterpret_cast<std::uint8_t*>(p);
    a.buf.size = static_cast<std::size_t>(a.numel()) * sizeof(T);
    a.buf.owner = owner;
    return Value(std::move(a));
}

} // namespace jdai

// ---- user types ---------------------------------------------------------------------------------

#define JDAI_EXPAND(x) x
#define JDAI_GET_MACRO(_1, _2, _3, _4, _5, _6, _7, _8, _9, _10, _11, _12, _13, _14, _15, _16, _17, _18, _19, _20, _21, _22, _23, _24, _25, _26, _27, _28, _29, _30, _31, _32, _33, NAME, ...) NAME
#define JDAI_PASTE(...) JDAI_EXPAND(JDAI_GET_MACRO(__VA_ARGS__, JDAI_PASTE33, JDAI_PASTE32, JDAI_PASTE31, JDAI_PASTE30, JDAI_PASTE29, JDAI_PASTE28, JDAI_PASTE27, JDAI_PASTE26, JDAI_PASTE25, JDAI_PASTE24, JDAI_PASTE23, JDAI_PASTE22, JDAI_PASTE21, JDAI_PASTE20, JDAI_PASTE19, JDAI_PASTE18, JDAI_PASTE17, JDAI_PASTE16, JDAI_PASTE15, JDAI_PASTE14, JDAI_PASTE13, JDAI_PASTE12, JDAI_PASTE11, JDAI_PASTE10, JDAI_PASTE9, JDAI_PASTE8, JDAI_PASTE7, JDAI_PASTE6, JDAI_PASTE5, JDAI_PASTE4, JDAI_PASTE3, JDAI_PASTE2, JDAI_PASTE1)(__VA_ARGS__))
#define JDAI_PASTE1(func)
#define JDAI_PASTE2(func, v1) func(v1)
#define JDAI_PASTE3(func, v1, v2) JDAI_PASTE2(func, v1) JDAI_PASTE2(func, v2)
#define JDAI_PASTE4(func, v1, v2, v3) JDAI_PASTE3(func, v1, v2) JDAI_PASTE2(func, v3)
#define JDAI_PASTE5(func, v1, v2, v3, v4) JDAI_PASTE4(func, v1, v2, v3) JDAI_PASTE2(func, v4)
#define JDAI_PASTE6(func, v1, v2, v3, v4, v5) JDAI_PASTE5(func, v1, v2, v3, v4) JDAI_PASTE2(func, v5)
#define JDAI_PASTE7(func, v1, v2, v3, v4, v5, v6) JDAI_PASTE6(func, v1, v2, v3, v4, v5) JDAI_PASTE2(func, v6)
#define JDAI_PASTE8(func, v1, v2, v3, v4, v5, v6, v7) JDAI_PASTE7(func, v1, v2, v3, v4, v5, v6) JDAI_PASTE2(func, v7)
#define JDAI_PASTE9(func, v1, v2, v3, v4, v5, v6, v7, v8) JDAI_PASTE8(func, v1, v2, v3, v4, v5, v6, v7) JDAI_PASTE2(func, v8)
#define JDAI_PASTE10(func, v1, v2, v3, v4, v5, v6, v7, v8, v9) JDAI_PASTE9(func, v1, v2, v3, v4, v5, v6, v7, v8) JDAI_PASTE2(func, v9)
#define JDAI_PASTE11(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10) JDAI_PASTE10(func, v1, v2, v3, v4, v5, v6, v7, v8, v9) JDAI_PASTE2(func, v10)
#define JDAI_PASTE12(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11) JDAI_PASTE11(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10) JDAI_PASTE2(func, v11)
#define JDAI_PASTE13(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12) JDAI_PASTE12(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11) JDAI_PASTE2(func, v12)
#define JDAI_PASTE14(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13) JDAI_PASTE13(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12) JDAI_PASTE2(func, v13)
#define JDAI_PASTE15(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14) JDAI_PASTE14(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13) JDAI_PASTE2(func, v14)
#define JDAI_PASTE16(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15) JDAI_PASTE15(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14) JDAI_PASTE2(func, v15)
#define JDAI_PASTE17(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16) JDAI_PASTE16(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15) JDAI_PASTE2(func, v16)
#define JDAI_PASTE18(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17) JDAI_PASTE17(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16) JDAI_PASTE2(func, v17)
#define JDAI_PASTE19(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18) JDAI_PASTE18(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17) JDAI_PASTE2(func, v18)
#define JDAI_PASTE20(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19) JDAI_PASTE19(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18) JDAI_PASTE2(func, v19)
#define JDAI_PASTE21(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20) JDAI_PASTE20(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19) JDAI_PASTE2(func, v20)
#define JDAI_PASTE22(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21) JDAI_PASTE21(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20) JDAI_PASTE2(func, v21)
#define JDAI_PASTE23(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22) JDAI_PASTE22(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21) JDAI_PASTE2(func, v22)
#define JDAI_PASTE24(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23) JDAI_PASTE23(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22) JDAI_PASTE2(func, v23)
#define JDAI_PASTE25(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24) JDAI_PASTE24(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23) JDAI_PASTE2(func, v24)
#define JDAI_PASTE26(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25) JDAI_PASTE25(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24) JDAI_PASTE2(func, v25)
#define JDAI_PASTE27(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26) JDAI_PASTE26(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25) JDAI_PASTE2(func, v26)
#define JDAI_PASTE28(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27) JDAI_PASTE27(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26) JDAI_PASTE2(func, v27)
#define JDAI_PASTE29(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28) JDAI_PASTE28(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27) JDAI_PASTE2(func, v28)
#define JDAI_PASTE30(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29) JDAI_PASTE29(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28) JDAI_PASTE2(func, v29)
#define JDAI_PASTE31(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30) JDAI_PASTE30(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29) JDAI_PASTE2(func, v30)
#define JDAI_PASTE32(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31) JDAI_PASTE31(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30) JDAI_PASTE2(func, v31)
#define JDAI_PASTE33(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, v32) JDAI_PASTE32(func, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31) JDAI_PASTE2(func, v32)

#define JDAI_TO_MEMBER(m) j[#m] = v.m;
#define JDAI_FROM_MEMBER(m) j.at(#m).get_to(v.m);

/**
 * @brief to_jdata and from_jdata for a struct or class of public members, as objects of those
 *        members (in the type's namespace, outside the type; up to 32 members):
 *        struct Point { double x, y; }; JDAI_DEFINE_TYPE(Point, x, y)
 */
#define JDAI_DEFINE_TYPE(Type, ...) \
    inline void to_jdata(::jdai::Value& j, const Type& v) { \
        j = ::jdai::Value::object(); \
        JDAI_EXPAND(JDAI_PASTE(JDAI_TO_MEMBER, __VA_ARGS__)) \
    } \
    inline void from_jdata(const ::jdai::Value& j, Type& v) { \
        JDAI_EXPAND(JDAI_PASTE(JDAI_FROM_MEMBER, __VA_ARGS__)) \
    }

/** @brief The same inside the type (its members may be private) */
#define JDAI_DEFINE_TYPE_INTRUSIVE(Type, ...) \
    friend void to_jdata(::jdai::Value& j, const Type& v) { \
        j = ::jdai::Value::object(); \
        JDAI_EXPAND(JDAI_PASTE(JDAI_TO_MEMBER, __VA_ARGS__)) \
    } \
    friend void from_jdata(const ::jdai::Value& j, Type& v) { \
        JDAI_EXPAND(JDAI_PASTE(JDAI_FROM_MEMBER, __VA_ARGS__)) \
    }
