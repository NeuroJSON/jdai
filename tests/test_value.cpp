// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The data model: element types, half precision, N-D order conversion, values and copy on write.

#include <cmath>
#include <cstring>
#include <limits>
#include <random>

#include "../src/ndops.hpp"
#include "check.hpp"
#include "jdai/value.hpp"

using namespace jdai;

TEST(dtypes) {
    const DType all[] = {DType::Int8, DType::UInt8, DType::Int16, DType::UInt16, DType::Int32, DType::UInt32, DType::Int64,
                         DType::UInt64, DType::Half, DType::Single, DType::Double, DType::Bool, DType::Char, DType::Byte
                        };
    const std::size_t sizes[] = {1, 1, 2, 2, 4, 4, 8, 8, 2, 4, 8, 1, 1, 1};

    for (std::size_t k = 0; k < sizeof(all) / sizeof(all[0]); ++k) {
        CHECK(dtype_size(all[k]) == sizes[k]);
        DType t;
        CHECK(dtype_from_marker(dtype_marker(all[k]), t) && t == all[k]);

        if (all[k] != DType::Byte) {
            CHECK(dtype_from_name(dtype_name(all[k]), t) && t == all[k]);
        }
    }

    DType t;
    CHECK(dtype_from_name("float32", t) && t == DType::Single);
    CHECK(!dtype_from_name("float128", t));
    CHECK(!dtype_from_marker('S', t));
}

TEST(half_precision) {
    // every half survives half -> float -> half (NaNs stay NaN)
    for (std::uint32_t h = 0; h < 65536; ++h) {
        const float f = half_to_float(static_cast<std::uint16_t>(h));
        const std::uint16_t back = float_to_half(f);

        if (f != f) {
            CHECK((back & 0x7C00) == 0x7C00 && (back & 0x3FF) != 0);
        } else {
            CHECK(back == h);
        }
    }

    CHECK(half_to_float(0x3C00) == 1.0f);
    CHECK(half_to_float(0xC000) == -2.0f);
    CHECK(half_to_float(0x7BFF) == 65504.0f);
    CHECK(float_to_half(1e6f) == 0x7C00);   // overflow to infinity
    CHECK(float_to_half(65519.0f) == 0x7BFF);
    CHECK(float_to_half(65520.0f) == 0x7C00);
    CHECK(float_to_half(1.0f + 1.0f / 2048) == 0x3C00);   // a tie rounds to even
    CHECK(float_to_half(1.0f + 3.0f / 2048) == 0x3C02);
    CHECK(float_to_half(std::ldexp(1.0f, -25)) == 0);     // half the smallest subnormal: to even (0)
    CHECK(float_to_half(std::ldexp(1.5f, -25)) == 1);
}

namespace {

/** @brief The naive conversion: each element's row-major offset to its column-major one */
std::vector<std::uint8_t> naive_r2c(const std::vector<std::uint8_t>& src, const std::vector<std::uint64_t>& d, std::size_t es) {
    std::vector<std::uint8_t> dst(src.size());
    std::uint64_t n = 1;

    for (std::size_t k = 0; k < d.size(); ++k) {
        n *= d[k];
    }

    std::vector<std::uint64_t> idx(d.size(), 0);

    for (std::uint64_t e = 0; e < n; ++e) {
        // idx: the multi-index of row-major element e
        std::uint64_t r = e;

        for (std::size_t k = d.size(); k-- > 0;) {
            idx[k] = r % d[k];
            r /= d[k];
        }

        std::uint64_t c = 0, s = 1;

        for (std::size_t k = 0; k < d.size(); ++k) {
            c += idx[k] * s;
            s *= d[k];
        }

        std::memcpy(&dst[c * es], &src[e * es], es);
    }

    return dst;
}

} // namespace

TEST(order_conversion) {
    std::mt19937 rng(1);
    const std::size_t sizes[] = {1, 2, 4, 8, 16, 3};

    for (int trial = 0; trial < 300; ++trial) {
        const std::size_t nd = 1 + rng() % 5;
        std::vector<std::uint64_t> d(nd);
        std::uint64_t n = 1;

        for (std::size_t k = 0; k < nd; ++k) {
            d[k] = rng() % 4 == 0 ? 1 : 1 + rng() % 40;
            n *= d[k];
        }

        if (n > 200000) {
            continue;
        }

        const std::size_t es = sizes[rng() % 6];
        std::vector<std::uint8_t> src(static_cast<std::size_t>(n) * es);

        for (std::size_t k = 0; k < src.size(); ++k) {
            src[k] = static_cast<std::uint8_t>(rng());
        }

        std::vector<std::uint8_t> got(src.size()), back(src.size());
        nd::rowmajor_to_colmajor(src.data(), got.data(), d, es);
        CHECK(got == naive_r2c(src, d, es));
        nd::colmajor_to_rowmajor(got.data(), back.data(), d, es);
        CHECK(back == src);
    }

    // a large one, on threads: 3-D doubles
    const std::vector<std::uint64_t> d = {300, 70, 129};
    const std::size_t n = 300 * 70 * 129;
    std::vector<double> x(n), y(n), z(n);

    for (std::size_t k = 0; k < n; ++k) {
        x[k] = static_cast<double>(k);
    }

    nd::rowmajor_to_colmajor(reinterpret_cast<const std::uint8_t*>(x.data()), reinterpret_cast<std::uint8_t*>(y.data()), d, 8);
    // element (i, j, k): row-major offset (i*70 + j)*129 + k, column-major i + 300*(j + 70*k)
    CHECK(y[5 + 300 * (7 + 70 * 11)] == static_cast<double>((5 * 70 + 7) * 129 + 11));
    nd::colmajor_to_rowmajor(reinterpret_cast<const std::uint8_t*>(y.data()), reinterpret_cast<std::uint8_t*>(z.data()), d, 8);
    CHECK(z == x);
}

TEST(ndarray) {
    NDArray a = NDArray::make(DType::Int32, {2, 3});
    CHECK(a.numel() == 6 && a.nbytes() == 24 && a.order == Order::RowMajor);

    for (int k = 0; k < 6; ++k) {
        a.mutable_data<std::int32_t>()[k] = k;    // [[0 1 2], [3 4 5]]
    }

    const NDArray c = a.to_order(Order::ColMajor);
    const std::int32_t want[] = {0, 3, 1, 4, 2, 5};
    CHECK(std::memcmp(c.data<std::int32_t>(), want, 24) == 0);
    CHECK(c.dims == a.dims);
    CHECK(Value(a) == Value(c));            // the same array, in two orders

    // order-free arrays share memory
    NDArray row = NDArray::make(DType::Double, {1, 5});
    CHECK(row.order_free() && row.to_order(Order::ColMajor).buf.data == row.buf.data);

    // casts saturate, NaN becomes 0
    NDArray f = NDArray::make(DType::Double, {1, 4});
    const double fv[] = {-1e10, 3.7, 1e10, std::numeric_limits<double>::quiet_NaN()};
    std::memcpy(f.mutable_bytes(), fv, sizeof(fv));
    const NDArray i8 = nd::cast(f, DType::Int8);
    CHECK(i8.data<std::int8_t>()[0] == -128 && i8.data<std::int8_t>()[1] == 3 && i8.data<std::int8_t>()[2] == 127 &&
          i8.data<std::int8_t>()[3] == 0);
    CHECK(nd::cast(f, DType::Half).get(1) == static_cast<double>(half_to_float(float_to_half(3.7f))));

    // 64-bit integers exactly
    NDArray big = NDArray::make(DType::Int64, {1, 1});
    big.mutable_data<std::int64_t>()[0] = (std::int64_t(1) << 62) + 1;
    CHECK(nd::cast(big, DType::UInt64).data<std::uint64_t>()[0] == (std::uint64_t(1) << 62) + 1);

    CHECK_THROWS(NDArray::make(DType::Double, {std::uint64_t(1) << 40, std::uint64_t(1) << 40}));

    // complex planes
    const double re[] = {1, 2, 3}, im[] = {-1, -2, -3};
    double pairs[6], r2[3], i2[3];
    nd::join_complex(reinterpret_cast<const std::uint8_t*>(re), reinterpret_cast<const std::uint8_t*>(im),
                     reinterpret_cast<std::uint8_t*>(pairs), 3, 8);
    CHECK(pairs[0] == 1 && pairs[1] == -1 && pairs[4] == 3 && pairs[5] == -3);
    nd::split_complex(reinterpret_cast<const std::uint8_t*>(pairs), reinterpret_cast<std::uint8_t*>(r2), reinterpret_cast<std::uint8_t*>(i2), 3, 8);
    CHECK(r2[2] == 3 && i2[1] == -2);
}

namespace {

class CountingAllocator : public Allocator {
  public:
    int calls = 0;
    Buffer allocate(DType, const std::vector<std::uint64_t>&, Order, bool, std::size_t nbytes) {
        ++calls;
        return allocate_bytes(nbytes);
    }
};

} // namespace

TEST(allocator) {
    CountingAllocator ca;
    NDArray a = NDArray::make(DType::Single, {4, 4}, Order::RowMajor, true, &ca);
    CHECK(ca.calls == 1 && a.nbytes() == 128);
    CHECK((reinterpret_cast<std::uintptr_t>(a.buf.data) & 63) == 0);
    a.to_order(Order::ColMajor, &ca);
    CHECK(ca.calls == 2);
}

TEST(values) {
    Value v;
    CHECK(v.is_null() && v.size() == 0);
    v["name"] = "jdai";
    v["n"] = 3;
    v["pi"] = 3.14;
    v["ok"] = true;
    CHECK(v.is_object() && v.size() == 4);
    CHECK(v.find("name")->str() == "jdai");
    CHECK(v.find("n")->as_int64() == 3 && v.find("n")->dtype() == DType::Int32);
    CHECK(v.members()[2].first == "pi");    // insertion order
    CHECK(v.find("none") == nullptr);

    Value list = Value::array();
    list.push_back(Value::uinteger(255, DType::UInt8));
    list.push_back(Value());
    list.push_back("x");
    v["list"] = list;

    // copy on write: a copy is independent
    Value w = v;
    w["name"] = "changed";
    w.find_mut("list")->push_back(1.5);
    CHECK(v.find("name")->str() == "jdai" && v.find("list")->size() == 3);
    CHECK(w.find("list")->size() == 4);
    CHECK(v != w);
    Value u = v;
    CHECK(u == v);

    NDArray a = NDArray::make(DType::UInt16, {3});
    std::memset(a.mutable_bytes(), 0, a.nbytes());
    Value av(a), bv = av;
    bv.nd_mut().mutable_data<std::uint16_t>()[0] = 9;
    CHECK(av.nd().data<std::uint16_t>()[0] == 0 && bv.nd().data<std::uint16_t>()[0] == 9);

    CHECK(Value::number(DType::Single, 2.5).as_double() == 2.5);
    CHECK(Value::number(DType::Single, 2.5) != Value(2.5));   // the element type is part of the value
    CHECK(Value::integer(-5, DType::Int8).as_int64() == -5);
    CHECK(Value::uinteger(std::numeric_limits<std::uint64_t>::max()).as_uint64() == std::numeric_limits<std::uint64_t>::max());
    CHECK(Value::bignum("1.000000000000000000001").str().size() == 23);
    CHECK(Value::extension(8, std::vector<std::uint8_t>(8, 0)).ext().type == 8);
    CHECK_THROWS(Value(1.0).str());
    CHECK_THROWS(Value("a").array_items());
}

TEST(small_api_corners) {
    // a null becomes a list on push_back and on [i]
    Value n;
    n.push_back(Value(1));
    CHECK(n.is_array() && n.size() == 1);
    Value m;
    m[0] = Value(2);
    CHECK(m.is_array() && m[0].as_int64() == 2);
    // at(i) past the end throws
    bool threw = false;

    try {
        n.at(5);
    } catch (const std::exception&) {
        threw = true;
    }

    CHECK(threw);
    // an unsigned value of a float type is a float
    CHECK(Value::uinteger(7, DType::Double).is_float() && Value::uinteger(7, DType::Double).as_double() == 7);
    // copy on write: an N-D array and an extension shared by two values, one changed
    NDArray a = NDArray::make(DType::Int32, {2});
    a.mutable_data<std::int32_t>()[0] = 1;
    Value v1(a);
    Value v2 = v1;
    v2.nd_mut().mutable_data<std::int32_t>()[0] = 9;
    CHECK(v1.nd().data<std::int32_t>()[0] == 1 && v2.nd().data<std::int32_t>()[0] == 9);
    Value e1 = Value::extension(3, std::vector<std::uint8_t> {1, 2});
    Value list = Value::array();
    list.push_back(e1);
    Value list2 = list;
    list2.push_back(Value(1));
    CHECK(list.size() == 1 && list2.size() == 2 && list2[0] == e1);
    // an object of many members: its name index found, dropped by members_mut, and rebuilt
    Value o = Value::object();

    for (int k = 0; k < 20; ++k) {
        o["k" + std::to_string(k)] = Value(k);
    }

    CHECK(o["k17"].as_int64() == 17);
    o.members_mut()[17].first = "renamed";
    CHECK(o.find("k17") == nullptr && o["renamed"].as_int64() == 17);
    o.members_mut().pop_back();
    CHECK(o.find("k19") == nullptr && o["k18"].as_int64() == 18);
    // the size of a scalar and of an extension; type names
    CHECK(Value(3.5).size() == 1 && e1.size() == 1);
    CHECK(std::string(e1.type_name()).size() > 0);
}

JDAI_TEST_MAIN
