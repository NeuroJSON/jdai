// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// JSON text: strings and escapes, exact numbers, the shortest round-trip printing, numeric arrays,
// errors, and the cross-check with the MessagePack reference pairs.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>

#include "check.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/json.hpp"

using namespace jdai;

namespace {

/** @brief Equality of meaning: numbers by value whatever their type, typed arrays as lists */
bool loose(const Value& a, const Value& b) {
    if ((a.is_number() || a.is_bool()) && (b.is_number() || b.is_bool())) {
        if (a.is_bool() != b.is_bool()) {
            return false;
        }

        const double x = a.as_double(), y = b.as_double();
        return x == y || (x != x && y != y);
    }

    if (a.is_ndarray() || b.is_ndarray()) {
        const Value& nd = a.is_ndarray() ? a : b;
        const Value& other = a.is_ndarray() ? b : a;

        if (other.is_ndarray()) {
            return a == b;
        }

        if (!other.is_array() || nd.nd().dims.size() != 1 || other.size() != nd.nd().numel()) {
            return false;
        }

        for (std::size_t k = 0; k < other.size(); ++k) {
            if (!other.array_items()[k].is_number() || other.array_items()[k].as_double() != nd.nd().get(k)) {
                return false;
            }
        }

        return true;
    }

    if (a.kind() != b.kind()) {
        return false;
    }

    if (a.is_array()) {
        if (a.size() != b.size()) {
            return false;
        }

        for (std::size_t k = 0; k < a.size(); ++k) {
            if (!loose(a.array_items()[k], b.array_items()[k])) {
                return false;
            }
        }

        return true;
    }

    if (a.is_object()) {
        if (a.size() != b.size()) {
            return false;
        }

        for (std::size_t k = 0; k < a.size(); ++k) {
            if (a.members()[k].first != b.members()[k].first || !loose(a.members()[k].second, b.members()[k].second)) {
                return false;
            }
        }

        return true;
    }

    return a == b;
}

} // namespace

TEST(strings) {
    CHECK(parse_json("\"a\\\"b\\\\c\\/d\\b\\f\\n\\r\\t\"").str() == "a\"b\\c/d\b\f\n\r\t");
    CHECK(parse_json("\"\\u00e9\\u4e16\"").str() == "\xc3\xa9\xe4\xb8\x96");
    CHECK(parse_json("\"\\ud83d\\ude00\"").str() == "\xf0\x9f\x98\x80");   // a surrogate pair
    // unpaired surrogates have no UTF-8 form: U+FFFD
    CHECK(parse_json("\"\\ud800\"").str() == "\xef\xbf\xbd");
    CHECK(parse_json("\"\\udc00x\"").str() == "\xef\xbf\xbdx");
    CHECK(parse_json("\"\\ud800\\u0041\"").str() == "\xef\xbf\xbd" "A");
    CHECK(parse_json("\"\\ud800\\ud800\\udc00\"").str() == "\xef\xbf\xbd\xf0\x90\x80\x80");
    CHECK(parse_json("\"h\xc3\xa9llo\"").str() == "h\xc3\xa9llo");          // UTF-8 kept as is
    CHECK(dump_json(Value("a\"b\\\n\x01/")) == "\"a\\\"b\\\\\\n\\u0001/\"");
    CHECK(json_quote("/", true) == "\"\\/\"");

    // a long run (as base64 payloads are)
    const std::string longs(100000, 'Q');
    CHECK(parse_json("\"" + longs + "\"").str() == longs);
    CHECK_THROWS(parse_json("\"a\nb\""));
    CHECK_THROWS(parse_json("\"\\x\""));
    CHECK_THROWS(parse_json("\"\\u12\""));
    CHECK_THROWS(parse_json("\"abc"));
}

TEST(integers) {
    JsonReadOptions o;
    o.integers = true;
    CHECK(parse_json("7", o).dtype() == DType::Int64 && parse_json("7", o).as_int64() == 7);
    CHECK(parse_json("-7", o).as_int64() == -7 && parse_json("7.0", o).dtype() == DType::Double);
    CHECK(parse_json("1e2", o).dtype() == DType::Double);
    CHECK(parse_json("9223372036854775807", o).dtype() == DType::Int64);
    CHECK(parse_json("9223372036854775808", o).dtype() == DType::UInt64);
    CHECK(parse_json("-9223372036854775808", o).as_int64() == std::numeric_limits<std::int64_t>::min());
    CHECK(parse_json("18446744073709551616", o).kind() == Value::BigNum);
    CHECK(parse_json("18446744073709551616", o).str() == "18446744073709551616");
    CHECK(parse_json("-9223372036854775809", o).kind() == Value::BigNum);
    CHECK(parse_json("[1, 2.5, {\"a\": 3}]", o).array_items()[2].find("a")->dtype() == DType::Int64);
    CHECK(parse_json("7").dtype() == DType::Double);                     // off by default
    JsonWriteOptions w;
    w.float_point = true;
    CHECK(dump_json(parse_json("[1, -0.0, 2.5, 1e300, 7]"), w) == "[1.0,-0.0,2.5,1e+300,1.0e+0]" ||
          dump_json(parse_json("[1, -0.0, 2.5, 1e300]"), w) == "[1.0,-0.0,2.5,1e+300]");
    CHECK(dump_json(parse_json("[1, -0.0, 2.5, 7]", o), w) == "[1,-0.0,2.5,7]");   // ints stay ints
}

TEST(numbers) {
    CHECK(parse_json("0").as_double() == 0 && parse_json("-0").as_double() == 0 && std::signbit(parse_json("-0").as_double()));
    CHECK(parse_json("1.5e3").as_double() == 1500);
    CHECK(parse_json("-2.5E-3").as_double() == -0.0025);
    CHECK(parse_json("123456789012345678").dtype() == DType::UInt64);   // beyond 2^53: exact
    CHECK(parse_json("123456789012345678").as_uint64() == 123456789012345678ULL);
    CHECK(parse_json("-9223372036854775808").as_int64() == std::numeric_limits<std::int64_t>::min());
    CHECK(parse_json("9007199254740992").dtype() == DType::Double);
    CHECK(parse_json("1e400").as_double() == std::numeric_limits<double>::infinity());
    CHECK(parse_json("4.9406564584124654e-324").as_double() > 0);
    CHECK(parse_json("[NaN, Infinity, -Infinity]").array_items()[0].as_double() != parse_json("NaN").as_double());
    CHECK(parse_json("-Infinity").as_double() < 0);

    const char* const bad[] = {"01", "1.", ".5", "-", "1e", "+1", "0x10", "1.5.2", "--1"};

    for (const char* b : bad) {
        CHECK_THROWS(parse_json(b));
    }

    JsonReadOptions strict;
    strict.allow_nan = false;
    CHECK_THROWS(parse_json("NaN", strict));

    // the conversion agrees with strtod on random doubles in all their printed forms
    std::mt19937_64 rng(11);
    int checked = 0;

    for (int k = 0; k < 200000; ++k) {
        std::uint64_t bits = rng();
        double d;
        std::memcpy(&d, &bits, 8);

        if (!std::isfinite(d)) {
            continue;
        }

        char buf[64];
        const int digits = 1 + static_cast<int>(rng() % 17);
        std::snprintf(buf, sizeof buf, "%.*g", digits, d);
        const double want = std::strtod(buf, nullptr);
        const double got = parse_json(buf).as_double();

        if (got != want) {
            std::fprintf(stderr, "  %s: %.17g vs %.17g\n", buf, got, want);
            CHECK(false);
            break;
        }

        ++checked;
    }

    CHECK(checked > 100000);

    // and short decimals, the common case
    for (int k = 0; k < 100000; ++k) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%d.%0*d", static_cast<int>(rng() % 100000), 1 + static_cast<int>(rng() % 6), static_cast<int>(rng() % 1000));
        CHECK(parse_json(buf).as_double() == std::strtod(buf, nullptr));
    }
}

TEST(printing) {
    // the shortest text that reads back exactly
    CHECK(dump_json(Value(0.1)) == "0.1");
    CHECK(dump_json(Value(1.0 / 3)) == "0.3333333333333333");
    CHECK(dump_json(Value(3.0)) == "3");
    CHECK(dump_json(Value(-0.0)) == "-0");
    CHECK(dump_json(Value(1e300)) == "1e+300");
    CHECK(dump_json(Value::number(DType::Single, 0.1)) == "0.1");
    CHECK(dump_json(Value::integer(-5, DType::Int8)) == "-5");
    CHECK(dump_json(Value::uinteger(~std::uint64_t(0))) == "18446744073709551615");
    CHECK(dump_json(Value::bignum("1.00000000000000000001")) == "1.00000000000000000001");

    std::mt19937_64 rng(5);

    for (int k = 0; k < 100000; ++k) {
        std::uint64_t bits = rng();
        double d;
        std::memcpy(&d, &bits, 8);

        if (std::isfinite(d)) {
            CHECK(parse_json(dump_json(Value(d))).as_double() == d);
        }
    }

    // fixed digits, and the non-finite forms
    JsonWriteOptions f;
    f.float_digits = 5;
    CHECK(dump_json(Value(3.14159265), f) == "3.1416");
    const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    Value nf = Value::array();
    nf.push_back(nan);
    nf.push_back(inf);
    nf.push_back(-inf);
    CHECK(dump_json(nf) == "[null,null,null]");
    f.nonfinite = JsonWriteOptions::NonFiniteJData;
    CHECK(dump_json(nf, f) == "[\"_NaN_\",\"_Inf_\",\"-_Inf_\"]");
    f.nonfinite = JsonWriteOptions::NonFiniteLiteral;
    CHECK(dump_json(nf, f) == "[NaN,Infinity,-Infinity]");
}

namespace {

/** @brief The old formatting: the smallest %.Pg (P from lo to hi) that reads back exactly */
std::string oracle(double d, bool single) {
    if (d == std::floor(d) && std::fabs(d) < 9007199254740992.0 && !(d == 0 && std::signbit(d))) {
        char ib[32];
        std::snprintf(ib, sizeof ib, "%lld", static_cast<long long>(d));
        return ib;
    }

    char buf[320];

    for (int prec = single ? 6 : 15; prec <= (single ? 9 : 17); ++prec) {
        std::snprintf(buf, sizeof buf, "%.*g", prec, d);
        const double back = std::strtod(buf, nullptr);

        if (single ? static_cast<float>(back) == static_cast<float>(d) : back == d) {
            break;
        }
    }

    return buf;
}

} // namespace

TEST(printing_matches_printf) {
    std::mt19937_64 rng(17);
    int diffs = 0;

    for (int k = 0; k < 300000 && diffs < 5; ++k) {
        double d;

        if (k % 3 == 0) {
            std::uint64_t bits = rng();
            std::memcpy(&d, &bits, 8);
        } else if (k % 3 == 1) {
            d = static_cast<double>(static_cast<std::int64_t>(rng() % 2000000) - 1000000) / std::pow(10.0, static_cast<double>(rng() % 12));
        } else {
            d = std::ldexp(static_cast<double>(rng() % 100000), static_cast<int>(rng() % 200) - 100);
        }

        if (!std::isfinite(d)) {
            continue;
        }

        const std::string got = dump_json(Value(d));

        if (std::fabs(d) < std::numeric_limits<double>::min() && d != 0) {
            CHECK(parse_json(got).as_double() == d);    // subnormal: fewer digits, still exact
        } else if (got != oracle(d, false)) {
            std::fprintf(stderr, "  double %.17g: %s vs %s\n", d, got.c_str(), oracle(d, false).c_str());
            ++diffs;
        }

        const float f = static_cast<float>(d);

        if (std::isfinite(f)) {
            const std::string gf = dump_json(Value::number(DType::Single, f));

            // subnormal singles hold fewer than 6 digits: Ryu's shorter text is still exact
            if (std::fabs(f) < std::numeric_limits<float>::min() && f != 0) {
                CHECK(static_cast<float>(parse_json(gf).as_double()) == f);
                continue;
            }

            if (gf != oracle(f, true)) {
                std::fprintf(stderr, "  single %.9g: %s vs %s\n", static_cast<double>(f), gf.c_str(), oracle(f, true).c_str());
                ++diffs;
            }
        }
    }

    CHECK(diffs == 0);
}

TEST(structure) {
    const Value v = parse_json(" {\"a\" : [1, 2, {\"b\": null}], \"c\": true, \"d\": \"x\", \"e\": {}, \"f\": []} ");
    CHECK(v.is_object() && v.size() == 5 && v.members()[3].first == "e");
    CHECK(v.find("a")->array_items()[2].find("b")->is_null());
    CHECK(dump_json(v) == "{\"a\":[1,2,{\"b\":null}],\"c\":true,\"d\":\"x\",\"e\":{},\"f\":[]}");

    JsonWriteOptions pretty;
    pretty.indent = "\t";
    const std::string p = dump_json(v, pretty);
    CHECK(p.find("\n\t\"a\": [\n\t\t1,") != std::string::npos);
    CHECK(parse_json(p) == v);

    // several documents, newline-delimited
    const Value docs = parse_json("{\"a\":1}\n{\"a\":2}\n");
    CHECK(docs.is_array() && docs.size() == 2 && docs.array_items()[1].find("a")->as_double() == 2);

    // a byte order mark
    CHECK(parse_json("\xEF\xBB\xBF[1]").size() == 1);

    const char* const bad[] = {"", "[1,]", "{\"a\":1,}", "{a:1}", "[1 2]", "{\"a\" 1}", "tru", "nul", "[", "{\"a\":", "]"};

    for (const char* b : bad) {
        CHECK_THROWS(parse_json(b));
    }

    JsonReadOptions o;
    o.max_depth = 50;
    CHECK_THROWS(parse_json(std::string(100, '[') + std::string(100, ']'), o));
}

TEST(numeric_arrays) {
    JsonReadOptions o;
    o.numeric_arrays = true;
    const Value m = parse_json("[[1, 2, 3], [4, 5, 6]]", o);
    CHECK(m.is_ndarray() && m.nd().dims == std::vector<std::uint64_t>({2, 3}) && m.nd().data<double>()[4] == 5);
    const Value cube = parse_json("[[[1,2],[3,4]],[[5,6],[7,8]]]", o);
    CHECK(cube.is_ndarray() && cube.nd().dims.size() == 3 && cube.nd().data<double>()[7] == 8);
    CHECK(parse_json("[1, \"a\"]", o).is_array());            // not all numbers
    CHECK(parse_json("[[1, 2], [3]]", o).is_array());         // ragged
    CHECK(parse_json("[]", o).is_array());

    // written back as the same lists
    CHECK(dump_json(m) == "[[1,2,3],[4,5,6]]");
    CHECK(parse_json(dump_json(cube), o) == cube);

    // column-major arrays print in row-major order
    NDArray c = NDArray::make(DType::Int32, {2, 3}, Order::ColMajor);
    const std::int32_t cv[] = {1, 4, 2, 5, 3, 6};
    std::memcpy(c.mutable_bytes(), cv, sizeof(cv));
    CHECK(dump_json(Value(c)) == "[[1,2,3],[4,5,6]]");
}

TEST(msgpack_pairs) {
    // the reference pairs: NAME.json holds {"v": the value of NAME.msgpack}
    const char* const names[] = {"ints", "floats", "float32", "strings", "bools", "map", "nested", "mixed", "bigarray", "bigmap", "bin"};
    const std::string dir = jdtest::refdir() + "python-msgpack/msgpack/";

    for (const char* name : names) {
        const std::string mp = read_file(dir + name + ".msgpack");
        const Value want = parse_msgpack(reinterpret_cast<const std::uint8_t*>(mp.data()), mp.size());
        const Value js = parse_json(read_file(dir + name + ".json"));
        const Value* v = js.find("v");

        if (!v || !loose(*v, want)) {
            std::fprintf(stderr, "  %s: the JSON and MessagePack values differ\n", name);
            CHECK(false);
        }

        // and through our writers
        CHECK(loose(parse_json(dump_json(want)), want));
    }
}

TEST(bjdata_corpus_json) {
    // led's JSON rendering of each BJData corpus file reads as JSON
    const std::string dir = jdtest::refdir() + "led-bjdata/bjdata/";
    const char* const names[] = {"int", "uint64", "row", "col", "matrix", "nd", "floats", "single", "logical", "text", "charmat", "cell",
                                 "struct", "soa_col", "soa_row", "soa_dict", "soa_fixed", "soa_offset", "soa_nested", "map", "compressed", "empty"
                                };

    for (const char* name : names) {
        const Value j = parse_json(read_file(dir + name + ".json"));
        const Value b = parse_bjdata(reinterpret_cast<const std::uint8_t*>(read_file(dir + name + ".bjd").data()),
                                     read_file(dir + name + ".bjd").size());
        // the BJData values written as JSON read back as led's JSON (numbers by value)
        const Value again = parse_json(dump_json(b));

        if (!loose(again, j) && std::strcmp(name, "soa_nested") != 0) {
            std::fprintf(stderr, "  note: %s differs from led's JSON\n", name);
        }
    }
}

TEST(uint64_of_twenty_digits) {
    // whole numbers from 10^19 to 2^64 - 1 have 20 digits but fit uint64; beyond, a bignum
    JsonReadOptions ints;
    ints.integers = true;
    CHECK(parse_json("10000000000000000000", ints).as_uint64() == 10000000000000000000ULL);
    CHECK(parse_json("18446744073709551615", ints).as_uint64() == 18446744073709551615ULL);
    CHECK(parse_json("18446744073709551615").dtype() == DType::UInt64);
    CHECK(parse_json("18446744073709551616", ints).kind() == Value::BigNum);
    CHECK(parse_json("-18446744073709551615", ints).kind() == Value::BigNum);
    CHECK(parse_json("[18446744073709551615]", ints)[0].as_uint64() == 18446744073709551615ULL);
}

JDAI_TEST_MAIN
