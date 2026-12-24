// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The BJData/UBJSON syntax layer: the reference corpus (files written by mimagen's savebj and by
// led's bjdata.pas), byte-exact rewriting, round trips, the specification's examples, SoA, and
// malformed input.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "check.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/json.hpp"

using namespace jdai;

namespace {

/** @brief Element k of a as the number x, in a's type */
void put(NDArray& a, std::size_t k, double x) {
    switch (a.dtype) {
        case DType::Double:
            a.mutable_data<double>()[k] = x;
            break;

        case DType::Single:
            a.mutable_data<float>()[k] = static_cast<float>(x);
            break;

        case DType::Half:
            a.mutable_data<std::uint16_t>()[k] = float_to_half(static_cast<float>(x));
            break;

        case DType::Int8:
            a.mutable_data<std::int8_t>()[k] = static_cast<std::int8_t>(x);
            break;

        case DType::Int16:
            a.mutable_data<std::int16_t>()[k] = static_cast<std::int16_t>(x);
            break;

        case DType::Int32:
            a.mutable_data<std::int32_t>()[k] = static_cast<std::int32_t>(x);
            break;

        case DType::Int64:
            a.mutable_data<std::int64_t>()[k] = static_cast<std::int64_t>(x);
            break;

        case DType::UInt16:
            a.mutable_data<std::uint16_t>()[k] = static_cast<std::uint16_t>(x);
            break;

        case DType::UInt32:
            a.mutable_data<std::uint32_t>()[k] = static_cast<std::uint32_t>(x);
            break;

        case DType::UInt64:
            a.mutable_data<std::uint64_t>()[k] = static_cast<std::uint64_t>(x);
            break;

        default:
            a.mutable_bytes()[k] = static_cast<std::uint8_t>(x);
            break;
    }
}


const char* const kCorpus[] = {"int", "uint64", "row", "col", "matrix", "nd", "floats", "single", "special", "logical", "complex", "text",
                               "charmat", "cell", "struct", "soa_col", "soa_row", "soa_dict", "soa_fixed", "soa_offset", "soa_nested",
                               "soa_nd", "map", "compressed", "empty"
                              };

std::string corpus(const std::string& name) {
    return jdtest::refdir() + "led-bjdata/bjdata/" + name;
}

Value parse(const std::string& s, const ReadOptions& o = ReadOptions()) {
    return parse_bjdata(reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), o);
}

std::string B(const char* s, std::size_t n) {
    return std::string(s, n);
}

} // namespace

TEST(corpus_parses_and_rewrites) {
    int exact = 0, total = 0;

    for (const char* name : kCorpus) {
        const char* const kinds[] = {".bjd", ".led.bjd"};

        for (const char* kind : kinds) {
            const std::string path = corpus(std::string(name) + kind);

            if (!jdtest::exists(path)) {
                continue;
            }

            const std::string bytes = read_file(path);
            Value v;

            try {
                v = parse(bytes);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  %s: %s\n", path.c_str(), e.what());
                CHECK(false);
                continue;
            }

            ++total;
            // the same bytes back when lists are not collapsed
            WriteOptions w;
            w.typed_list_min = 0;

            // the options cases.m wrote these with
            if (std::strcmp(name, "soa_row") == 0) {
                w.soa = WriteOptions::SoARow;
            } else if (std::strcmp(name, "soa_offset") == 0) {
                w.soa_threshold = 0;
            }

            const std::string again = dump_bjdata(v, w);

            if (again == bytes) {
                ++exact;
            } else if (std::strcmp(kind, ".bjd") == 0) {
                // files written by savebj must come back byte for byte
                CHECK(again == bytes);
                std::fprintf(stderr, "  note: %s%s rewrites to different bytes (%zu vs %zu)\n", name, kind, again.size(), bytes.size());
            }

            // and the same value back in any case
            CHECK(parse(again) == v);
        }
    }

    std::printf("  %d of %d corpus files rewrite byte for byte\n", exact, total);
    CHECK(total >= 25);
}

TEST(corpus_values) {
    // spot checks of what the files hold (each file is the bare value)
    const Value nd = parse(read_file(corpus("nd.bjd")));
    CHECK(nd.is_object() && nd.find("_ArrayType_")->str() == "int16");
    const Value* sz = nd.find("_ArraySize_");
    CHECK(sz && sz->is_ndarray() && sz->nd().numel() == 3 && sz->nd().bytes()[2] == 4);
    const Value* data = nd.find("_ArrayData_");
    CHECK(data && data->is_ndarray() && data->nd().numel() == 24 && data->nd().bytes()[1] == 7);

    const Value row = parse(read_file(corpus("row.bjd")));
    CHECK(row.is_ndarray() && row.nd().dtype == DType::UInt8 && row.nd().dims == std::vector<std::uint64_t>(1, 3));

    const Value u64 = parse(read_file(corpus("uint64.bjd")));
    CHECK(u64.is_number() && u64.dtype() == DType::UInt64 && u64.as_uint64() == 18446744073709551615ULL);

    // a file and led's rewrite of it hold the same value
    for (const char* name : kCorpus) {
        if (!jdtest::exists(corpus(std::string(name) + ".led.bjd"))) {
            continue;
        }

        const Value a = parse(read_file(corpus(std::string(name) + ".bjd")));
        const Value b = parse(read_file(corpus(std::string(name) + ".led.bjd")));

        if (!(a == b)) {
            std::fprintf(stderr, "  note: %s.bjd and %s.led.bjd parse to different values\n", name, name);
        }
    }
}

TEST(spec_examples) {
    // a 2x3x4 uint8 array, row-major and column-major (the specification's example)
    const unsigned char rm[] = {'[', '$', 'U', '#', '[', '$', 'U', '#', 'U', 3, 2, 3, 4, 1, 9, 6, 0, 2, 9, 3, 1, 8, 0, 9, 6, 6, 4, 2, 7, 8, 5, 1, 2, 3, 3, 2, 6};
    const unsigned char cm[] = {'[', '$', 'U', '#', '[', '[', '$', 'U', '#', 'U', 3, 2, 3, 4, ']', 1, 6, 2, 8, 8, 3, 9, 4, 9, 5, 0, 3, 6, 2, 3, 1, 9, 2, 0, 7, 1, 2, 6, 6};
    const Value r = parse(B(reinterpret_cast<const char*>(rm), sizeof(rm)));
    const Value c = parse(B(reinterpret_cast<const char*>(cm), sizeof(cm)));
    CHECK(r.is_ndarray() && r.nd().order == Order::RowMajor && r.nd().dims == std::vector<std::uint64_t>({2, 3, 4}));
    CHECK(c.is_ndarray() && c.nd().order == Order::ColMajor && c.nd().dims == std::vector<std::uint64_t>({2, 3, 4}));
    CHECK(r == c);                          // the same array
    CHECK(r.nd().bytes()[1] == 9 && c.nd().bytes()[1] == 6);   // kept in file order

    // written back: row-major as it was, column-major kept or converted
    CHECK(dump_bjdata(r) == B(reinterpret_cast<const char*>(rm), sizeof(rm)));
    CHECK(dump_bjdata(c) == B(reinterpret_cast<const char*>(cm), sizeof(cm)));
    WriteOptions w;
    w.keep_order = false;
    CHECK(dump_bjdata(c, w) == B(reinterpret_cast<const char*>(rm), sizeof(rm)));

    // the outer wrapper and the dims in other spellings
    const unsigned char cm2[] = {'[', '$', 'U', '#', '[', '#', 'U', 1, '[', 'U', 2, 'U', 3, 'U', 4, ']', 1, 6, 2, 8, 8, 3, 9, 4, 9, 5, 0, 3, 6, 2, 3, 1, 9, 2, 0, 7, 1, 2, 6, 6};
    CHECK(parse(B(reinterpret_cast<const char*>(cm2), sizeof(cm2))) == c);

    // optimized objects, typed and counted
    const unsigned char obj[] = {'{', '$', 'U', '#', 'U', 2, 'U', 1, 'a', 7, 'U', 1, 'b', 9};
    const Value o = parse(B(reinterpret_cast<const char*>(obj), sizeof(obj)));
    CHECK(o.is_object() && o.size() == 2 && o.find("b")->as_int64() == 9 && o.find("b")->dtype() == DType::UInt8);
    WriteOptions to;
    to.typed_objects = true;
    CHECK(dump_bjdata(o, to) == B(reinterpret_cast<const char*>(obj), sizeof(obj)));

    // no-ops between values, counted arrays, 1-D char arrays as text, extensions, high precision
    const unsigned char misc[] = {'[', 'N', 'T', 'N', 'Z', '[', '$', 'C', '#', 'U', 3, 'a', 'b', 'c', 'E', 'U', 10, 'U', 2, 0xAB, 0xCD, 'H', 'U', 3, '1', '.', '5', 'B', 7, ']'};
    const Value m = parse(B(reinterpret_cast<const char*>(misc), sizeof(misc)));
    CHECK(m.is_array() && m.size() == 6);
    CHECK(m.array_items()[0] == Value(true) && m.array_items()[1].is_null());
    CHECK(m.array_items()[2] == Value("abc"));
    CHECK(m.array_items()[3].kind() == Value::Ext && m.array_items()[3].ext().type == 10 && m.array_items()[3].ext().bytes.size() == 2);
    CHECK(m.array_items()[4].kind() == Value::BigNum && m.array_items()[4].str() == "1.5");
    CHECK(m.array_items()[5].dtype() == DType::Byte && m.array_items()[5].as_int64() == 7);

    // several documents in one buffer
    const Value two = parse(std::string("TF"));
    CHECK(two.is_array() && two.size() == 2);
}

TEST(soa) {
    // the specification's particles, row-major and columnar: {x:D, y:D, id:m, active:T} x 3
    std::string schema = "{U\x01xDU\x01yDU\x02idmU\x06" "activeT}";
    std::string rows, cols;
    const double xs[] = {1.5, 2.5, 3.5}, ys[] = {-1, -2, -3};
    const std::uint32_t ids[] = {10, 20, 30};
    const char act[] = {'T', 'F', 'T'};

    for (int e = 0; e < 3; ++e) {
        rows.append(reinterpret_cast<const char*>(&xs[e]), 8);
        rows.append(reinterpret_cast<const char*>(&ys[e]), 8);
        rows.append(reinterpret_cast<const char*>(&ids[e]), 4);
        rows.push_back(act[e]);
    }

    cols.append(reinterpret_cast<const char*>(xs), 24);
    cols.append(reinterpret_cast<const char*>(ys), 24);
    cols.append(reinterpret_cast<const char*>(ids), 12);
    cols.append(act, 3);
    const Value r = parse("[$" + schema + "#U\x03" + rows);
    const Value c = parse("{$" + schema + "#U\x03" + cols);
    CHECK(r.is_array() && r.size() == 3);
    CHECK(r == c);
    const Value& e1 = r.array_items()[1];
    CHECK(e1.find("x")->as_double() == 2.5 && e1.find("id")->as_int64() == 20 && e1.find("id")->dtype() == DType::UInt32);
    CHECK(e1.find("active")->as_bool() == false && r.array_items()[2].find("active")->as_bool());

    // as columns
    ReadOptions co;
    co.soa_columns = true;
    const Value rc = parse("[$" + schema + "#U\x03" + rows, co);
    const Value cc = parse("{$" + schema + "#U\x03" + cols, co);
    CHECK(rc.is_object() && rc.find("x")->is_ndarray() && rc.find("x")->nd().numel() == 3);
    CHECK(rc == cc);
    CHECK(rc.find("active")->nd().dtype == DType::Bool && rc.find("active")->nd().bytes()[1] == 0);
    CHECK(rc.find("id")->nd().data<std::uint32_t>()[2] == 30);

    // strings: fixed, dictionary and offset table, with nested and array fields
    std::string s2 = "{U\x01" "fSU\x04" "U\x01" "d[$S#U\x02U\x02onU\x03off" "U\x01o[$U]" "U\x01p{U\x01" "aiU\x01" "bi}" "U\x01v[UUU]}";
    std::string pay;
    const char* fixed[] = {"ab\0\0", "wxyz"};

    for (int e = 0; e < 2; ++e) {
        pay.append(fixed[e], 4);
        pay.push_back(static_cast<char>(1 - e));   // dictionary index
        pay.push_back(static_cast<char>(e));       // offset index
        pay.push_back(static_cast<char>(-e));
        pay.push_back(static_cast<char>(e + 5));
        pay.push_back(1);
        pay.push_back(2);
        pay.push_back(static_cast<char>(3 + e));
    }

    pay += std::string("\x00\x05\x06", 3) + "hellox";
    const Value s = parse("[$" + s2 + "#U\x02" + pay);
    CHECK(s.is_array() && s.size() == 2);
    const Value& a0 = s.array_items()[0];
    const Value& a1 = s.array_items()[1];
    CHECK(a0.find("f")->str() == "ab" && a1.find("f")->str() == "wxyz");
    CHECK(a0.find("d")->str() == "off" && a1.find("d")->str() == "on");
    CHECK(a0.find("o")->str() == "hello" && a1.find("o")->str() == "x");
    CHECK(a1.find("p")->find("a")->as_int64() == -1 && a1.find("p")->find("b")->as_int64() == 6);
    CHECK(a1.find("v")->is_ndarray() && a1.find("v")->nd().bytes()[2] == 4);

    // N-D counts: a 2x3 grid of records nests as lists
    std::string g = "[${U\x01" "aU}#[$U#U\x02\x02\x03" + std::string("\x01\x02\x03\x04\x05\x06", 6);
    const Value grid = parse(g);
    CHECK(grid.is_array() && grid.size() == 2 && grid.array_items()[1].size() == 3);
    CHECK(grid.array_items()[1].array_items()[0].find("a")->as_int64() == 4);
}

TEST(soa_array_fields) {
    // every element of an array field is a column of its own in {$ (spec: leaf columns); records
    // {id, m:[[11,12,13],[14,15,16]]} and {id, m:[[21,22,23],[24,25,26]]}
    const std::string s23 = "{U\x02idUU\x01m[[UUU][UUU]]}";
    const Value r23 = parse("[$" + s23 + "#U\x02" + B("\x01\x0b\x0c\x0d\x0e\x0f\x10\x02\x15\x16\x17\x18\x19\x1a", 14));
    const Value c23 = parse("{$" + s23 + "#U\x02" + B("\x01\x02\x0b\x15\x0c\x16\x0d\x17\x0e\x18\x0f\x19\x10\x1a", 14));
    CHECK(r23 == c23);
    const Value& m1 = *c23.array_items()[1].find("m");
    CHECK(m1.is_ndarray() && m1.nd().dims.size() == 2 && m1.nd().dims[0] == 2 && m1.nd().dims[1] == 3);
    CHECK(m1.nd().bytes()[0] == 21 && m1.nd().bytes()[3] == 24 && m1.nd().bytes()[5] == 26);

    // as columns: one (count, 2, 3) array, the same from either layout
    ReadOptions co;
    co.soa_columns = true;
    const Value cc = parse("{$" + s23 + "#U\x02" + B("\x01\x02\x0b\x15\x0c\x16\x0d\x17\x0e\x18\x0f\x19\x10\x1a", 14), co);
    const Value rc = parse("[$" + s23 + "#U\x02" + B("\x01\x0b\x0c\x0d\x0e\x0f\x10\x02\x15\x16\x17\x18\x19\x1a", 14), co);
    CHECK(cc == rc);
    const NDArray& mc = cc.find("m")->nd();
    CHECK(mc.dims.size() == 3 && mc.dims[0] == 2 && mc.dims[1] == 2 && mc.dims[2] == 3);
    CHECK(mc.bytes()[0] == 11 && mc.bytes()[5] == 16 && mc.bytes()[6] == 21);

    // ragged: m [[1,2],[1,2,3]] and [[4,5],[4,5,6]]
    const std::string sr = "{U\x02idUU\x01m[[UU][UUU]]}";
    const Value rr = parse("[$" + sr + "#U\x02" + B("\x01\x01\x02\x01\x02\x03\x02\x04\x05\x04\x05\x06", 12));
    const Value cr = parse("{$" + sr + "#U\x02" + B("\x01\x02\x01\x04\x02\x05\x01\x04\x02\x05\x03\x06", 12));
    CHECK(rr == cr);
    const Value& g1 = *cr.array_items()[1].find("m");
    CHECK(g1.is_array() && g1.size() == 2 && g1.array_items()[1].nd().numel() == 3 && g1.array_items()[1].nd().bytes()[2] == 6);

    // mixed types inside a nested object: p.v [U D]
    const std::string sm = "{U\x02idUU\x01p{U\x01v[UD]}}";
    const double v[] = {1.5, 2.5};
    std::string cm = B("\x01\x02\x07\x08", 4);
    cm.append(reinterpret_cast<const char*>(v), 16);
    std::string rm = B("\x01\x07", 2);
    rm.append(reinterpret_cast<const char*>(&v[0]), 8);
    rm += B("\x02\x08", 2);
    rm.append(reinterpret_cast<const char*>(&v[1]), 8);
    const Value mm = parse("{$" + sm + "#U\x02" + cm);
    CHECK(mm == parse("[$" + sm + "#U\x02" + rm));
    CHECK(mm.array_items()[1].find("p")->find("v")->array_items()[1].as_double() == 2.5);

    // the writer: a vector field as element columns, and back
    const std::string s3 = "{U\x02idUU\x01v[UUU]}";
    const Value rec = parse("[$" + s3 + "#U\x02" + B("\x01\x0b\x0c\x0d\x02\x15\x16\x17", 8));
    WriteOptions w;
    w.soa = WriteOptions::SoAColumn;
    const std::string out = dump_bjdata(rec, w);
    CHECK(out == "{$" + s3 + "#U\x02" + B("\x01\x02\x0b\x15\x0c\x16\x0d\x17", 8));
    CHECK(parse(out) == rec);
    w.soa = WriteOptions::SoARow;
    CHECK(dump_bjdata(rec, w) == "[$" + s3 + "#U\x02" + B("\x01\x0b\x0c\x0d\x02\x15\x16\x17", 8));
}

TEST(soa_threads) {
    // many records: filled on threads
    const std::size_t n = 200000;
    std::string pay;

    for (std::size_t e = 0; e < n; ++e) {
        const std::uint32_t id = static_cast<std::uint32_t>(e);
        pay.append(reinterpret_cast<const char*>(&id), 4);
        pay.push_back(static_cast<char>(e % 2));
    }

    const Value v = parse("[${U\x02idmU\x01k[$S#U\x02U\x01" "aU\x01" "b}#m" + std::string("\x40\x0d\x03\x00", 4) + pay);
    CHECK(v.size() == n);
    CHECK(v.array_items()[123457].find("id")->as_int64() == 123457 && v.array_items()[123457].find("k")->str() == "b");
}

TEST(ubjson) {
    // big-endian numbers, typed arrays of any type
    ReadOptions o;
    o.ubjson = true;
    const unsigned char b[] = {'[', 'I', 0x01, 0x02, 'l', 0, 0, 0, 5, '[', '$', 'S', '#', 'U', 2, 'U', 1, 'a', 'U', 2, 'b', 'c', ']'};
    const Value v = parse(B(reinterpret_cast<const char*>(b), sizeof(b)), o);
    CHECK(v.size() == 3 && v.array_items()[0].as_int64() == 0x0102 && v.array_items()[1].as_int64() == 5);
    CHECK(v.array_items()[2].is_array() && v.array_items()[2].array_items()[1].str() == "bc");

    // writing: no u/m/M/h markers, big-endian
    WriteOptions w;
    w.ubjson = true;
    Value arr = Value::array();
    arr.push_back(Value::uinteger(40000, DType::UInt16));
    arr.push_back(Value::number(DType::Half, 0.5));
    arr.push_back(Value::uinteger(std::uint64_t(1) << 63, DType::UInt64));
    const std::string out = dump_bjdata(arr, w);
    CHECK(out.find('u') == std::string::npos && out.find('h') == std::string::npos);
    const Value back = parse(out, o);
    CHECK(back.array_items()[0].as_int64() == 40000 && back.array_items()[1].as_double() == 0.5);
    CHECK(back.array_items()[2].kind() == Value::BigNum && back.array_items()[2].str() == "9223372036854775808");

    NDArray m = NDArray::make(DType::Int32, {2, 2});
    const std::int32_t mv[] = {1, 2, 3, 4};
    std::memcpy(m.mutable_bytes(), mv, 16);
    const Value nested = parse(dump_bjdata(Value(m), w), o);   // N-D as nested typed rows
    CHECK(nested.is_array() && nested.size() == 2 && nested.array_items()[1].nd().data<std::int32_t>()[0] == 3);
}

TEST(round_trips) {
    std::mt19937 rng(3);
    Value doc;
    doc["null"] = Value();
    doc["t"] = true;
    doc["i8"] = Value::integer(-100, DType::Int8);
    doc["u64"] = Value::uinteger(~std::uint64_t(0), DType::UInt64);
    doc["half"] = Value::number(DType::Half, 1.5);
    doc["single"] = Value::number(DType::Single, -0.25);
    doc["double"] = 1e-300;
    doc["nan"] = std::nan("");
    doc["text"] = "h\xc3\xa9llo";
    doc["c"] = "x";
    doc["empty"] = "";
    doc["big"] = Value::bignum("123456789012345678901234567890");
    doc["ext"] = Value::extension(300, std::vector<std::uint8_t>(5, 1));
    doc["list"] = Value::array();
    doc["obj"] = Value::object();

    const DType types[] = {DType::Int8, DType::UInt8, DType::Int16, DType::UInt16, DType::Int32, DType::UInt32, DType::Int64, DType::UInt64,
                           DType::Half, DType::Single, DType::Double, DType::Byte
                          };

    for (DType t : types) {
        NDArray a = NDArray::make(t, {3, 1 + rng() % 5, 2}, rng() % 2 ? Order::RowMajor : Order::ColMajor);

        for (std::size_t k = 0; k < a.nbytes(); ++k) {
            a.mutable_bytes()[k] = static_cast<std::uint8_t>(rng());
        }

        if (t == DType::Half) {
            for (std::size_t k = 0; k < a.numel(); ++k) {
                a.mutable_data<std::uint16_t>()[k] &= 0x3FFF;   // no NaNs (they compare unequal by bits anyway)
            }
        }

        doc[std::string("nd_") + dtype_name(t) + (t == DType::Byte ? "b" : "")] = a;
    }

    NDArray b = NDArray::make(DType::Bool, {2, 3});

    for (int k = 0; k < 6; ++k) {
        b.mutable_bytes()[k] = static_cast<std::uint8_t>(k % 2);
    }

    doc["bools"] = b;
    NDArray big = NDArray::make(DType::Double, {300, 400}, Order::ColMajor);

    for (std::size_t k = 0; k < big.numel(); ++k) {
        big.mutable_data<double>()[k] = static_cast<double>(k);
    }

    doc["bigarray"] = big;
    const std::string bytes = dump_bjdata(doc);
    const Value back = parse(bytes);

    // booleans come back as lists of booleans (no typed form)
    Value want = doc;
    Value bl = Value::array();

    for (int r = 0; r < 2; ++r) {
        Value row = Value::array();

        for (int k = 0; k < 3; ++k) {
            row.push_back(Value(((r * 3 + k) % 2) != 0));
        }

        bl.push_back(row);
    }

    want["bools"] = bl;

    for (std::size_t k = 0; k < want.members().size(); ++k) {
        const std::string& key = want.members()[k].first;
        const Value* g = back.find(key);

        if (!g || !(*g == want.members()[k].second)) {
            std::fprintf(stderr, "  member %s differs\n", key.c_str());
            CHECK(false);
        }
    }

    // a file: the large payload is written from the array's memory
    const std::string path = std::string(JDAI_TEST_OUT) + "/test_roundtrip.bjd";
    save_bjdata(path, doc);
    CHECK(read_file(path) == bytes);
    CHECK(load_bjdata(path) == back);
    ReadOptions zc;
    zc.zero_copy = true;
    const Value z = load_bjdata(path, zc);
    CHECK(z == back);
    std::remove(path.c_str());
}

TEST(malformed) {
    const char* const bad[] = {"", "[", "{U\x01", "S\x05", "[$U#U\x05\x01", "[$S#U\x01", "q", "{$U}", "[$U#[$U#U\x02\x02", "SiU",
                               "[#U\x09T", "[$U#i\xff", "E\x01", "[[[[["
                              };

    for (const char* b : bad) {
        CHECK_THROWS(parse(std::string(b)));
    }

    // depth limit
    ReadOptions o;
    o.max_depth = 10;
    CHECK_THROWS(parse(std::string(20, '[') + std::string(20, ']'), o));
    CHECK(parse(std::string(5, '[') + std::string(5, ']'), o).is_array());

    // a schema's nested fields count toward the depth limit: deep ones are an error, not a
    // stack overflow
    const auto nested = [](int levels, bool arrays) {
        std::string d = "[$";

        for (int i = 0; i < levels; ++i) {
            d += arrays ? std::string("{U\x01" "a[", 5) : std::string("{U\x01" "a", 4);
        }

        d += "U";

        for (int i = 0; i < levels; ++i) {
            d += arrays ? "]}" : "}";
        }

        return d + std::string("#U\x01\x01", 4);
    };
    CHECK_THROWS(parse(nested(200000, false)));
    CHECK_THROWS(parse(nested(100000, true)));
    CHECK_THROWS(parse(nested(20, false), o));
    CHECK(parse(nested(3, false), o).is_array());
    CHECK(parse(nested(3, true), o).is_array());

    // huge dimensions do not allocate
    CHECK_THROWS(parse(std::string("[$D#[$M#U\x02") + std::string(16, '\xff')));

    // an SoA whose records take no bytes is refused whatever its count (spec, schema rule 8)
    const std::string zrec[] = {std::string("[${U\x01" "aZ}#L\x00\x00\x00\x00\x00\x01\x00\x00", 18),
                                std::string("{${U\x01" "aZ}#U\x05", 11), std::string("[${U\x01" "a{U\x01" "bZ}}#U\x02", 15),
                                std::string("[${U\x01" "aSU\x00}#U\x03", 12)
                               };

    for (const std::string& z : zrec) {
        CHECK_THROWS(parse(z));
    }

    CHECK(parse(std::string("[${U\x01" "aZU\x01" "bU}#U\x02\x07\x08", 17)).is_array());   // Z beside a byte field

    // a no-op takes the place of a key (counted objects too), never of the value after one
    CHECK_THROWS(parse(std::string("{U\x01" "aNU\x07}")));
    CHECK_THROWS(parse(std::string("{#U\x01U\x01" "aNU\x07")));
    CHECK(dump_json(parse(std::string("{NU\x01" "aU\x07NNU\x01" "bU\x08N}"))) == "{\"a\":7,\"b\":8}");
    CHECK(dump_json(parse(std::string("{#U\x02NU\x01" "aU\x07NU\x01" "bU\x08N"))) == "{\"a\":7,\"b\":8}");
    CHECK(dump_json(parse(std::string("{$U#U\x01U\x01" "aN"))) == "{\"a\":78}");   // 'N' is a typed payload byte
    CHECK(dump_json(parse(std::string("N[NU\x01NNU\x02N]N"))) == "[1,2]");

    // every truncation of a valid document fails cleanly
    const std::string doc = dump_bjdata(parse(read_file(corpus("struct.bjd"))));

    for (std::size_t k = 0; k < doc.size(); ++k) {
        bool threw = false;

        try {
            std::size_t at = 0;
            parse_bjdata(reinterpret_cast<const std::uint8_t*>(doc.data()), k, at);
        } catch (const Error&) {
            threw = true;
        }

        CHECK(threw);
    }
}

TEST(msgpack_reference) {
    // msgpack's own packing of each value comes back byte for byte
    const char* const names[] = {"ints", "floats", "float32", "strings", "bools", "map", "nested", "mixed", "bigarray", "bigmap", "bin"};
    const std::string dir = jdtest::refdir() + "python-msgpack/msgpack/";

    for (const char* name : names) {
        const std::string bytes = read_file(dir + name + ".msgpack");
        const Value v = parse_msgpack(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
        const std::string again = dump_msgpack(v);

        if (again != bytes) {
            std::fprintf(stderr, "  %s.msgpack rewrites to different bytes\n", name);
            CHECK(false);
        }
    }

    const std::string ib = read_file(dir + "ints.msgpack");
    const Value ints = parse_msgpack(reinterpret_cast<const std::uint8_t*>(ib.data()), ib.size());
    CHECK(ints.size() == 19 && ints.array_items()[9].as_uint64() == 4294967296ULL && ints.array_items()[18].as_int64() == -2147483649LL);
    CHECK(ints.array_items()[0].dtype() == DType::UInt8 && ints.array_items()[11].dtype() == DType::Int8);
    const std::string bb = read_file(dir + "bin.msgpack");
    const Value bin = parse_msgpack(reinterpret_cast<const std::uint8_t*>(bb.data()), bb.size());
    CHECK(bin.is_ndarray() && bin.nd().dtype == DType::Byte && bin.nd().numel() == 4 && bin.nd().bytes()[3] == 0xFF);

    // N-D arrays as nested lists, extensions, the doubles-as-integers option
    NDArray m = NDArray::make(DType::Int16, {2, 2}, Order::ColMajor);
    const std::int16_t mv[] = {1, 3, -2, 400};   // [[1, -2], [3, 400]]
    std::memcpy(m.mutable_bytes(), mv, 8);
    const std::string mp = dump_msgpack(Value(m));
    const Value back = parse_msgpack(reinterpret_cast<const std::uint8_t*>(mp.data()), mp.size());
    CHECK(back.size() == 2 && back.array_items()[0].array_items()[1].as_int64() == -2 && back.array_items()[1].array_items()[1].as_int64() == 400);
    const Value e = Value::extension(static_cast<std::uint64_t>(-1), std::vector<std::uint8_t>(4, 7));
    const std::string ep = dump_msgpack(e);
    CHECK(static_cast<unsigned char>(ep[0]) == 0xD6 && ep[1] == '\xff');
    CHECK(parse_msgpack(reinterpret_cast<const std::uint8_t*>(ep.data()), ep.size()) == e);
    CHECK(dump_msgpack(Value(3.0), true) == std::string(1, '\x03'));
    CHECK(dump_msgpack(Value(3.0)).size() == 9);

    const char* const bad[] = {"\x92\x01", "\xc1", "\xda\x00\x05" "ab", "\x81\x90\x01"};

    for (const char* b : bad) {
        const std::string s(b);
        CHECK_THROWS(parse_msgpack(reinterpret_cast<const std::uint8_t*>(s.data()), s.size()));
    }
}

TEST(msgpack_typed_arrays) {
    // 0xc1 forms (msgpack PR 267, issue 268): typed N-D arrays, containers of unknown length
    const auto mp = [](const std::string & hex) {
        std::string b;

        for (std::size_t k = 0; k + 1 < hex.size(); k += 2) {
            b.push_back(static_cast<char>(std::stoi(hex.substr(k, 2), nullptr, 16)));
        }

        return parse_msgpack(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
    };
    const Value a = mp("c1d102000000020000000200010002fed40004");      // int16 [[1, 2], [-300, 4]]
    CHECK(a.is_ndarray() && a.nd().dtype == DType::Int16 && a.nd().dims == std::vector<std::uint64_t>({2, 2}));
    CHECK(a.nd().get(2) == -300 && a.nd().get(3) == 4);
    const Value f = mp("c1cb0100000002400c000000000000bff8000000000000");   // double [3.5, -1.5]
    CHECK(f.is_ndarray() && f.nd().dims.size() == 1 && f.nd().get(0) == 3.5 && f.nd().get(1) == -1.5);
    const Value s = mp("c1cf000000010000000000");          // D = 0: one uint64
    CHECK(s.is_number() && s.dtype() == DType::UInt64 && s.as_uint64() == (std::uint64_t(1) << 40));
    const Value l = mp("c1c301a161c1c2");                  // [1, "a"] of unknown length
    CHECK(l.is_array() && l.size() == 2 && l[1].str() == "a");
    const Value m = mp("c101a16101a162c1c30102c1c2c100");  // {"a": 1, "b": [1, 2]} of unknown length
    CHECK(m.is_object() && m.size() == 2 && m["b"].size() == 2);
    CHECK(mp("c1c3c1c2").is_array() && mp("c1c3c1c2").size() == 0);
    bool threw = false;

    try {
        mp("c19201");                                       // a record template: not read
    } catch (const Error&) {
        threw = true;
    }

    CHECK(threw);
    threw = false;

    try {
        mp("92c1c2");                                       // an end where none is open
    } catch (const Error&) {
        threw = true;
    }

    CHECK(threw);

    // the writer's packed form reads back the same array
    NDArray x = NDArray::make(DType::Single, {2, 3});

    for (int k = 0; k < 6; ++k) {
        x.mutable_data<float>()[k] = static_cast<float>(k) - 2.5f;
    }

    const std::string packed = dump_msgpack(Value(x), false, true);
    CHECK(static_cast<std::uint8_t>(packed[0]) == 0xC1 && static_cast<std::uint8_t>(packed[1]) == 0xCA && packed[2] == 2);
    const Value back = parse_msgpack(reinterpret_cast<const std::uint8_t*>(packed.data()), packed.size());
    CHECK(back == Value(x));

    // every element type packed and read back (half as float32; bool, char, byte as uint8)
    const DType types[] = {DType::Double, DType::UInt8, DType::UInt16, DType::UInt32, DType::UInt64, DType::Int8,
                           DType::Int16, DType::Int32, DType::Int64, DType::Half, DType::Bool, DType::Byte
                          };

    for (DType t : types) {
        NDArray z = NDArray::make(t, {2, 2});

        for (int k = 0; k < 4; ++k) {
            put(z, k, t == DType::Bool ? k % 2 : k + 1);
        }

        const std::string zp = dump_msgpack(Value(z), false, true);
        const Value zb = parse_msgpack(reinterpret_cast<const std::uint8_t*>(zp.data()), zp.size());
        CHECK(zb.is_ndarray() && zb.nd().numel() == 4);

        for (int k = 0; k < 4; ++k) {
            CHECK(zb.nd().get(k) == z.get(k));
        }
    }

    // D = 0 (one value) of each type; an unknown 0xc1 form; a truncated typed array
    CHECK(mp("c1ca003fc00000").as_double() == 1.5);
    CHECK(mp("c1cb00bff8000000000000").as_double() == -1.5);
    CHECK(mp("c1d000ff").as_int64() == -1 && mp("c1d100fffe").as_int64() == -2 && mp("c1d200fffffffd").as_int64() == -3);
    CHECK(mp("c1d300fffffffffffffffc").as_int64() == -4 && mp("c1cc0007").as_int64() == 7);
    CHECK_THROWS(mp("c100"));
    CHECK_THROWS(mp("c1d1010000000a0001"));
    // dimensions whose product overflows
    CHECK_THROWS(mp("c1cb02ffffffffffffffff"));
    // a typed array of more than 255 dimensions is refused by the writer
    NDArray many = NDArray::make(DType::UInt8, std::vector<std::uint64_t>(256, 1));
    CHECK_THROWS(dump_msgpack(Value(many), false, true));
}

TEST(soa_text_with_nulls) {
    // a text field of a structure-of-arrays has no form for null: such records stay objects
    Value somenull = Value::array({Value::object({{"s", "a"}}), Value::object({{"s", Value()}})});
    Value allnull = Value::array({Value::object({{"z", Value()}}), Value::object({{"z", Value()}})});

    for (const Value& v : {
                somenull, allnull
            }) {
        CHECK(!bjdata_soa_eligible(v));
        const std::string b = dump_bjdata(v);
        Value back = parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
        CHECK(back[1].find("s") ? back[1]["s"].is_null() : back[1]["z"].is_null());
    }
}

TEST(soa_text_dictionary_bounds) {
    // a text column becomes a dictionary ([$S# in the schema) when its distinct values are at
    // most soa_threshold of the records and fit a 16-bit index; the writer stops counting past
    // that bound
    auto records = [](std::size_t n, std::size_t distinct) {
        std::vector<Value> r;
        r.reserve(n);

        for (std::size_t i = 0; i < n; ++i) {
            std::string s = std::to_string(i % distinct);
            s.resize(8, 'x');
            r.push_back(Value::object({{"name", s}}));
        }

        return Value::array(std::move(r));
    };
    auto dictionary = [](const Value & v, double threshold) {
        WriteOptions w;
        w.soa_threshold = threshold;
        const std::string b = dump_bjdata(v, w);
        CHECK(parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size()) == v);
        const std::size_t schema_end = b.find('}');
        return b.compare(0, 3, "{${") == 0 && b.find("[$S#") < schema_end;
    };

    // 10 records: 5 distinct names (half) are a dictionary, 6 are not
    CHECK(dictionary(records(10, 5), 0.5));
    CHECK(!dictionary(records(10, 6), 0.5));

    // the 16-bit index: 65535 distinct values can be a dictionary, 65536 cannot
    CHECK(dictionary(records(65535, 65535), 1.0));
    CHECK(!dictionary(records(65536, 65536), 1.0));

    // many distinct values round trip, without a search per record
    CHECK(!dictionary(records(200000, 100000), 0.5));
}

TEST(soa_integer_columns) {
    // integers of different types in one field (as Python and JSON give the smallest type that holds
    // each): the column takes the smallest type that holds them all
    std::vector<Value> recs;
    const DType types[] = {DType::UInt8, DType::Int16, DType::UInt16, DType::Int32};
    const std::int64_t vals[] = {7, -300, 60000, -2000000000};

    for (int k = 0; k < 4; ++k) {
        recs.push_back(Value::object({{"n", Value::integer(vals[k], types[k])}, {"x", 0.5 * k}}));
    }

    const Value list = Value::array(std::move(recs));
    CHECK(bjdata_soa_eligible(list));

    for (int row = 0; row < 2; ++row) {
        WriteOptions o;
        o.soa = row ? WriteOptions::SoARow : WriteOptions::SoAColumn;
        const std::string b = dump_bjdata(list, o);
        CHECK(b.size() > 2 && (b.compare(0, 2, "[$") == 0 || b.compare(0, 2, "{$") == 0));
        const Value back = parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
        CHECK(back.size() == 4);

        for (int k = 0; k < 4; ++k) {
            CHECK(back[k]["n"].as_int64() == vals[k] && back[k]["n"].dtype() == DType::Int32);
        }
    }

    // a negative value beside one above INT64_MAX: no common type, a list of objects
    const Value wide = Value::array({Value::object({{"n", Value::integer(-1, DType::Int8)}}),
        Value::object({{"n", Value::uinteger(9223372036854775808ULL, DType::UInt64)}})});
    CHECK(!bjdata_soa_eligible(wide));
}

TEST(soa_nested_fields) {
    // as jdai-rs's structure_of_arrays_with_nested_fields
    const std::string b1 = std::string("[${U\x01" "a[[UU][UU]]}#U\x02") + std::string("\x01\x02\x03\x04\x05\x06\x07\x08", 8);
    Value v = parse(b1);
    CHECK(v.size() == 2 && v[1]["a"].is_ndarray() && v[1]["a"].nd().dims == std::vector<std::uint64_t>({2, 2}));
    CHECK(v[1]["a"].nd().bytes()[0] == 5 && v[1]["a"].nd().bytes()[3] == 8);
    const std::string b2 = std::string("[${U\x01" "a[U[UU]]}#U\x02") + std::string("\x01\x02\x03\x04\x05\x06", 6);
    CHECK(parse(b2)[0]["a"].size() == 2);
    const std::string b3 = std::string("{${U\x01" "a[UU]U\x01" "bT}#U\x02") + std::string("\x01\x02\x03\x04TF", 6);
    v = parse(b3);
    CHECK(v.size() == 2 && v[0]["b"].as_bool() && v[0]["a"].nd().bytes()[1] == 3);
    const std::string b4 = std::string("[${U\x01" "aU}#[$U#U\x02\x02\x02") + std::string("\x01\x02\x03\x04", 4);
    CHECK(parse(b4).size() == 2);
    const char* bad[] = {"[${}#U\x01", "[$#U\x01", "[$q#U\x02\x01\x02"};

    for (const char* b : bad) {
        CHECK_THROWS(parse(std::string(b)));
    }
}

TEST(soa_empty_rows) {
    // no records in N rows: the rows are made, but only so many (no data bounds N)
    auto rows = [](std::uint32_t n, const std::string & rest) {
        std::string s("[${U\x01" "aU}#[");

        for (int k = 0; k < 2; ++k) {       // [2, n / 2, ...]
            const std::uint32_t d = k ? n / 2 : 2;
            s += 'm';

            for (int b = 0; b < 4; ++b) {
                s += static_cast<char>(d >> (8 * b));
            }
        }

        return s + rest;
    };
    const std::string zero("U\0]", 3);
    Value v = parse(rows(6, zero));
    CHECK(v.size() == 2 && v[0].size() == 3 && v[1][2].is_array() && v[1][2].size() == 0);
    CHECK(parse(rows(1u << 20, zero))[1].size() == 1u << 19);
    CHECK_THROWS(parse(rows((1u << 20) + 2, zero)));
    CHECK_THROWS(parse(rows(1u << 31, zero)));
    CHECK_THROWS(parse(rows(1u << 31, std::string("U\0U\x05]", 5))));
    // nothing before the zero, however long the dimensions after it
    CHECK(parse(std::string("[${U\x01" "aU}#[U\0m\0\0\0\x40]", 18)).size() == 0);
}

JDAI_TEST_MAIN
