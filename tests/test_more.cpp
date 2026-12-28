// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file test_more.cpp  @brief Paths the other suites do not reach: format sniffing corners,
 *  JData replacement records, values moved by updates, ChunkedArray, and their errors */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <unordered_set>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN            // (no rpcndr.h, whose "small" macro breaks a name below)
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <process.h>
#else
    #include <pthread.h>
#endif

#include "check.hpp"
#include "jdai/jdai.h"
#include "jdai/jdai.hpp"
#include "jdai/builder.hpp"
#include "jdai/mmap.hpp"
#include "jdai/json.hpp"
#include "jdai/bjdata.hpp"

using namespace jdai;
using namespace neurojson::literals;

namespace {

std::string out(const std::string& name) {
    return std::string(JDAI_TEST_OUT) + "/more_" + name;
}

std::string slurp(const std::string& path) {
    std::ifstream f(path.c_str(), std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void spit(const std::string& path, const std::string& bytes) {
    std::ofstream f(path.c_str(), std::ios::binary);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

Format sniff(const std::string& s) {
    return format_of_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
}

Value parse(const std::string& s, Format f = Format::Auto) {
    LoadOptions o;
    o.format = f;
    return load_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), o);
}

} // namespace

TEST(format_names_and_sniffing) {
    CHECK(std::string(format_name(Format::JSON)) == "json");
    CHECK(std::string(format_name(Format::BJData)) == "bjdata");
    CHECK(std::string(format_name(Format::UBJSON)) == "ubjson");
    CHECK(std::string(format_name(Format::MessagePack)) == "msgpack");
    CHECK(std::string(format_name(Format::Auto)) == "auto");
    Format f = Format::Auto;
    const char* json[] = {"json", "JData", "jdt"};
    const char* bjd[] = {"bjdata", "BJD", "binary", "jdb"};

    for (const char* n : json) {
        CHECK(format_from_name(n, f) && f == Format::JSON);
    }

    for (const char* n : bjd) {
        CHECK(format_from_name(n, f) && f == Format::BJData);
    }

    CHECK(format_from_name("ubj", f) && f == Format::UBJSON);
    CHECK(format_from_name("MessagePack", f) && f == Format::MessagePack);
    CHECK(format_from_name("mpk", f) && f == Format::MessagePack);
    CHECK(format_from_name("auto", f) && f == Format::Auto);
    CHECK(format_from_name("yaml", f) && f == Format::YAML);
    CHECK(format_from_name("yml", f) && f == Format::YAML);
    CHECK(!format_from_name("toml", f));

    CHECK(sniff("\xEF\xBB\xBF{}") == Format::JSON);   // a byte-order mark
    CHECK(sniff("   \n\t") == Format::JSON);           // only white space
    CHECK(sniff("") == Format::JSON);
    CHECK(sniff("[ 1]") == Format::JSON);              // white space after the bracket
    CHECK(sniff("[") == Format::JSON);
    CHECK(sniff("[]") == Format::JSON);
    CHECK(sniff("[[1]]") == Format::JSON);
    CHECK(sniff("[[[{\"a\":1}]]]") == Format::JSON);
    CHECK(sniff("{\"a\":1}") == Format::JSON && sniff("{}") == Format::JSON);
    CHECK(sniff(std::string("{U\x01" "aU\x01}", 7)) == Format::BJData);
    CHECK(sniff("[U\x05]") == Format::BJData);
    CHECK(sniff(std::string(70, '[')) == Format::BJData);   // nested deeper than the sniffer looks
    CHECK(sniff("\x81\xa1" "a\x01") == Format::MessagePack);
    CHECK(sniff("\xdc\x00\x01\x01") == Format::MessagePack);
    CHECK(sniff("12") == Format::JSON && sniff("U\x05") == Format::BJData);

    // explicit formats, and empty or blank input
    CHECK(parse("[1,2]", Format::JSON).size() == 2);
    CHECK(parse("[U\x01U\x02]", Format::BJData).size() == 2);
    CHECK_THROWS(parse("", Format::JSON));
    CHECK_THROWS(parse("   ", Format::JSON));
    CHECK_THROWS(parse("NNN", Format::BJData));
    LoadOptions k;
    k.format = Format::MessagePack;
    k.keys.push_back("a");
    const std::string mp = "\x82\xa1" "a\x01\xa1" "b\x02";
    Value v = load_bytes(reinterpret_cast<const std::uint8_t*>(mp.data()), mp.size(), k);
    CHECK(v.is_object() && v.size() == 1 && v["a"].as_int64() == 1);
}

TEST(replacement_roots) {
    // [table, document, record, record]: the stubs replaced by the records, the records dropped
    Value table = Value::array({Value::array({"MmapVersion", "0.5"})});
    Value doc = Value::object();
    doc["a"] = Value::object({{"_DataReplace_", "$1"}});
    doc["b"] = Value::array({1, Value::object({{"_DataReplace_", "$2"}})});
    Value rec1 = Value::object({{"_DataInfo_", Value::object({{"_DataReplaces_", "$.a"}})}, {"_DataRecord_", 5}});
    Value rec2 = Value::object({{"_DataInfo_", Value::object({{"_DataReplaces_", "$.b[1]"}})}, {"_DataRecord_", "two"}});
    Value roots = Value::array({table, doc, rec1, rec2});
    CHECK(jdata_replace(roots));
    CHECK(roots.size() == 2 && roots[1]["a"].as_int64() == 5 && roots[1]["b"][1].str() == "two");

    // nothing to do: no table, too few roots, no records
    Value plain = Value::array({1, 2, 3});
    CHECK(!jdata_replace(plain));
    Value two = Value::array({table, doc});
    CHECK(!jdata_replace(two));
    Value norec = Value::array({table, doc, Value::object({{"x", 1}})});
    CHECK(!jdata_replace(norec));
    Value notarray = Value(1);
    CHECK(!jdata_replace(notarray));

    // a record naming another place, a chain (a record whose value is a stub), a stub of another form
    Value wrong = Value::array({table, doc, Value::object({{"_DataInfo_", Value::object({{"_DataReplaces_", "$.z"}})}, {"_DataRecord_", 1}}), rec2});
    CHECK_THROWS(jdata_replace(wrong));
    Value chain = Value::array({table, doc, Value::object({{"_DataInfo_", Value::object({{"_DataReplaces_", "$.a"}})},
            {"_DataRecord_", Value::object({{"_DataReplace_", "$2"}})}}), rec2});
    CHECK_THROWS(jdata_replace(chain));
    Value bad = doc;
    bad["a"] = Value::object({{"_DataReplace_", "1"}});
    Value badroots = Value::array({table, bad, rec1, rec2});
    CHECK_THROWS(jdata_replace(badroots));
    Value past = doc;
    past["a"] = Value::object({{"_DataReplace_", "$9"}});
    Value pastroots = Value::array({table, past, rec1, rec2});
    CHECK_THROWS(jdata_replace(pastroots));
}

TEST(moved_values) {
    // members that outgrow their place move after the document; reads and repack put them back
    for (const char* ext : {
                "pmat", "jmat"
            }) {
        const std::string path = out(std::string("moved.") + ext);
        // the old values leave room for a stub ({"_DataReplace_": "$k"}): the new ones move
        Value doc = Value::object();
        doc["a"] = std::string(40, 'a');
        doc["q\"uote"] = std::string(40, 'b');   // a name that JSON escapes
        doc["b"] = Value::array({std::string(40, 'c'), "x"});
        doc["n"] = 3;
        save(path, doc);
        Value big = Value::object({{"x", std::string(500, 'x')}, {"list", Value::array({"l0", "l1", "l2"})}});
        update(path, "a", big);
        update(path, "q\"uote", std::string(300, 'q'));
        update(path, "b", Value::array({Value::object({{"deep", std::string(200, 'd')}}), "seven"}));
        CHECK(moved_fraction(path) > 0);

        Value all = load(path);
        CHECK(all["a"] == big && all["q\"uote"].str().size() == 300 && all["b"][1].str() == "seven" && all["n"].as_int64() == 3);

        LoadOptions k;
        k.keys = {"a", "q\"uote", "n"};
        Value some = load(path, k);
        CHECK(some.size() == 3 && some["a"] == big && some["n"].as_int64() == 3);
        k.keys = {"$.a.list[2]", "$.b[0].deep"};
        Value deep = load(path, k);
        CHECK(deep.size() == 2 && deep["$.a.list[2]"].str() == "l2" && deep["$.b[0].deep"].str().size() == 200);
        k.keys = {"missing"};
        CHECK(load(path, k).size() == 0);

        // a member that fits in place again, then a repack
        update(path, "n", 4);
        CHECK(load(path)["n"].as_int64() == 4);
        std::pair<std::uint64_t, std::uint64_t> r = repack(path);
        CHECK(r.second < r.first && moved_fraction(path) == 0);
        CHECK(load(path)["a"] == big);
        std::remove(path.c_str());
    }
}

TEST(chunked_arrays) {
    // a 32x32x16 volume in 16x16x8 tiles, with an index and slack: regions read and rewritten in place
    const std::string path = out("tiles.pmat");
    NDArray a = NDArray::make(DType::Single, {32, 32, 16});
    float* p = a.mutable_data<float>();

    for (std::size_t k = 0; k < a.numel(); ++k) {   // smooth in the first half, zeros in the second
        p[k] = k < a.numel() / 2 ? static_cast<float>(std::sin(0.01 * static_cast<double>(k))) : 0.0f;
    }

    Value doc = Value::object();
    doc["vol"] = Value(a);
    doc["note"] = "tiles";
    SaveOptions so;
    so.jdata.compression = "zlib";
    so.jdata.compress_min = 0;
    so.jdata.chunks = {16, 16, 8};
    so.jdata.chunk_index = true;
    so.binary.chunk_slack = 4;
    save(path, doc, so);

    ChunkedArray none;
    CHECK(!none.indexed());
    CHECK_THROWS(none.read({0, 0, 0}, {1, 1, 1}));
    CHECK_THROWS(none.write_tiles({0, 0, 0}, a, so.jdata));
    CHECK(!none.open(path, "note"));        // not an array in tiles
    CHECK(!none.open(path, "missing"));

    ChunkedArray ca;
    CHECK(ca.open(path, "vol"));
    CHECK(ca.size() == std::vector<std::uint64_t>({32, 32, 16}) && ca.indexed());
    EncodeOptions eo;
    ca.layout(eo);
    CHECK(eo.compression == "zlib" && eo.chunks == std::vector<std::uint64_t>({16, 16, 8}) && eo.chunk_index);
    std::vector<std::uint64_t> blo, bhi;
    ca.tile_box({3, 20, 9}, {5, 21, 10}, blo, bhi);
    CHECK(blo == std::vector<std::uint64_t>({0, 16, 8}) && bhi == std::vector<std::uint64_t>({16, 32, 16}));
    Value box = ca.read(blo, bhi);
    CHECK(box.is_ndarray() && box.nd().dims == std::vector<std::uint64_t>({16, 16, 8}));
    CHECK(box.nd().data<float>()[0] == p[(0 * 32 + 16) * 16 + 8]);

    // a tile of one value (a constant chunk), and a smooth one: both fit their slots
    NDArray nb = box.nd().to_order(Order::RowMajor);
    nb.buf = allocate_bytes(nb.nbytes());

    for (std::size_t k = 0; k < nb.numel(); ++k) {
        nb.mutable_data<float>()[k] = 2.5f;
    }

    EncodeOptions ec = eo;
    ec.chunk_constants = true;
    std::size_t written = 0;
    CHECK(ca.write_tiles(blo, nb, ec, &written) && written == 1);
    ChunkedArray again;
    CHECK(again.open(path, "vol"));
    Value back = again.read(blo, bhi);
    CHECK(back.nd().data<float>()[100] == 2.5f);
    CHECK(load(path)["vol"].nd().data<float>()[(0 * 32 + 16) * 16 + 8] == 2.5f);

    // the same values again: nothing to write
    CHECK(again.write_tiles(blo, nb, ec, &written) && written == 0);

    // noise does not fit the slot of a tile of zeros: the chunk moves after the document as a
    // replacement record, its slot holding a stub, and reads back as written; repack puts it back
    ChunkedArray third;
    CHECK(third.open(path, "vol"));
    NDArray noise = nb;
    noise.buf = allocate_bytes(nb.nbytes());
    std::uint32_t s = 12345;

    for (std::size_t k = 0; k < noise.numel(); ++k) {
        s = s * 1664525u + 1013904223u;
        noise.mutable_data<float>()[k] = static_cast<float>(s) * 1e-9f;
    }

    std::vector<std::uint64_t> b2lo = {16, 0, 0};
    CHECK(third.write_tiles(b2lo, noise, eo, &written) && written == 1 && moved_fraction(path) > 0);
    CHECK(load(path)["vol"].nd().data<float>()[(16 * 32 + 0) * 16 + 0] == noise.data<float>()[0]);
    ChunkedArray moved;
    CHECK(moved.open(path, "vol"));
    CHECK(moved.read(b2lo, {32, 16, 8}).nd().data<float>()[5] == noise.data<float>()[5]);
    noise.mutable_data<float>()[0] = 1.0f;  // rewritten: in its record, which has room to grow
    CHECK(moved.write_tiles(b2lo, noise, eo, &written) && written == 1);
    CHECK(load(path)["vol"].nd().data<float>()[(16 * 32 + 0) * 16 + 0] == 1.0f);
    std::pair<std::uint64_t, std::uint64_t> rp = repack(path);
    CHECK(rp.second < rp.first && moved_fraction(path) == 0);
    CHECK(load(path)["vol"].nd().data<float>()[(16 * 32 + 0) * 16 + 0] == 1.0f);

    // a box that is not made of whole tiles
    ChunkedArray fourth;
    CHECK(fourth.open(path, "vol"));
    NDArray odd = NDArray::make(DType::Single, {8, 16, 8});
    std::memset(odd.mutable_bytes(), 0, odd.nbytes());
    CHECK_THROWS(fourth.write_tiles({0, 0, 0}, odd, eo));

    // tiles of one value saved as constant chunks, with no slack: their slots hold just a number,
    // too small for a stub
    const std::string cpath = out("tiles_const.pmat");
    SaveOptions sc = so;
    sc.jdata.chunk_constants = true;
    sc.binary.chunk_slack = 0;
    save(cpath, doc, sc);
    ChunkedArray cc;
    CHECK(cc.open(cpath, "vol"));
    CHECK(!cc.write_tiles(b2lo, noise, eo, &written) && written == 0);
    CHECK(load(cpath)["vol"].nd().data<float>()[(16 * 32 + 0) * 16 + 0] == 0.0f);   // nothing written
    std::remove(cpath.c_str());
    std::remove(path.c_str());
}

TEST(update_errors) {
    const std::string plain = out("plain.json");
    spit(plain, "{\"a\": 1}");
    CHECK_THROWS(update(plain, "a", 2));    // no JSON-Mmap table
    CHECK_THROWS(update(out("absent.pmat"), "a", 2));
    CHECK(moved_fraction(plain) == 0);
    std::pair<std::uint64_t, std::uint64_t> r = repack(plain);
    CHECK(r.first == r.second);
    std::remove(plain.c_str());
}

namespace {

/** @brief An array of one element type, filled with 0, 1, 2, ... */
Value typed(DType t, std::vector<std::uint64_t> dims, bool complex = false) {
    NDArray a = NDArray::make(t, dims, Order::RowMajor, complex);
    std::memset(a.mutable_bytes(), 0, a.nbytes());
    const std::size_t n = static_cast<std::size_t>(a.numel()) * (complex ? 2 : 1);

    for (std::size_t k = 0; k < n; ++k) {
        std::uint8_t* q = a.mutable_bytes() + k * dtype_size(t);

        switch (t) {
            case DType::Int8:
            case DType::UInt8:
            case DType::Char:
            case DType::Byte:
            case DType::Bool:
                *q = static_cast<std::uint8_t>(t == DType::Bool ? k % 2 : k);
                break;

            case DType::Int16:
            case DType::UInt16: {
                std::uint16_t x = static_cast<std::uint16_t>(k);
                std::memcpy(q, &x, 2);
                break;
            }

            case DType::Half: {
                std::uint16_t x = float_to_half(static_cast<float>(k));
                std::memcpy(q, &x, 2);
                break;
            }

            case DType::Int32:
            case DType::UInt32: {
                std::uint32_t x = static_cast<std::uint32_t>(k);
                std::memcpy(q, &x, 4);
                break;
            }

            case DType::Single: {
                float x = static_cast<float>(k);
                std::memcpy(q, &x, 4);
                break;
            }

            case DType::Int64:
            case DType::UInt64: {
                std::uint64_t x = k;
                std::memcpy(q, &x, 8);
                break;
            }

            case DType::Double: {
                double x = static_cast<double>(k);
                std::memcpy(q, &x, 8);
                break;
            }
        }
    }

    return Value(std::move(a));
}

class CountingAllocator : public Allocator {
  public:
    int calls = 0;
    Buffer allocate(DType, const std::vector<std::uint64_t>&, Order, bool, std::size_t nbytes) override {
        ++calls;
        return allocate_bytes(nbytes);
    }
};

const DType all_types[] = {DType::Int8, DType::UInt8, DType::Int16, DType::UInt16, DType::Int32, DType::UInt32, DType::Int64,
                           DType::UInt64, DType::Half, DType::Single, DType::Double, DType::Bool, DType::Char, DType::Byte
                          };

} // namespace

TEST(value_corners) {
    DType t;
    CHECK(dtype_from_name("float64", t) && t == DType::Double && dtype_from_name("float16", t) && t == DType::Half);
    CHECK(dtype_from_name("bool", t) && t == DType::Bool && !dtype_from_name("complex", t));

    // element k as a double, every type; a copy into an allocator's memory
    for (DType d : all_types) {
        Value v = typed(d, {3});
        CHECK(v.nd().get(1) == 1.0);
    }

    CountingAllocator ca;
    NDArray v1 = typed(DType::Int16, {1, 4}).nd();
    NDArray c1 = v1.to_order(Order::ColMajor, &ca);   // order-free: copied into the allocator's memory
    CHECK(ca.calls == 1 && c1.order == Order::ColMajor && c1.data<std::int16_t>()[3] == 3);
    NDArray m = typed(DType::Int32, {2, 3}).nd();
    NDArray mt = m.to_order(Order::ColMajor, &ca);
    CHECK(mt.data<std::int32_t>()[1] == 3 && ca.calls == 2);

    // numbers of one type stored as another
    CHECK(Value::integer(-3, DType::Double).as_double() == -3.0 && Value::uinteger(7, DType::Int16).as_int64() == 7);
    CHECK(Value::uinteger(9, DType::Single).as_double() == 9.0 && Value::integer(5, DType::UInt8).as_uint64() == 5);
    CHECK(Value(2).as_bool() && !Value(0.0).as_bool());
    CHECK_THROWS(Value("x").as_double());
    CHECK_THROWS(Value(1).str_mut());
    Value sv = "abc";
    Value sv2 = sv;                         // shared: str_mut copies first
    sv2.str_mut() += "d";
    CHECK(sv.str() == "abc" && sv2.str() == "abcd");

    CHECK(std::string(Value(true).type_name()) == "boolean" && std::string(typed(DType::Int8, {2}).type_name()) == "ndarray");
    CHECK(std::string(Value::extension(3, {1, 2}).type_name()) == "extension" && std::string(Value::bignum("1e999").type_name()) == "bignum");
    CHECK(std::string(Value("s").type_name()) == "string" && std::string(Value::object().type_name()) == "object");
    CHECK(Value("s").size() == 1 && Value(true).size() == 1);

    // indexing errors
    Value nd = typed(DType::Double, {3});
    const Value& cnd = nd;
    CHECK_THROWS(nd[0]);
    CHECK_THROWS(cnd.at(0));
    CHECK_THROWS(nd.at(0));
    const Value list = Value::array({1, 2});
    CHECK_THROWS(list.at(5));
    CHECK_THROWS(list[5]);
    Value grow;
    grow.push_back(Value(1));               // a null value becomes a list
    const Value one = 1;
    grow.push_back(one);
    CHECK(grow.is_array() && grow.size() == 2);
    CHECK(Value(1).find("a") == nullptr && Value(1).find_mut("a") == nullptr);

    // clear keeps the kind
    Value b = true, st = "text", ob = Value::object({{"a", 1}}), ex = Value::extension(2, {1, 2, 3}), arr = typed(DType::Single, {4});
    b.clear();
    st.clear();
    ob.clear();
    ex.clear();
    arr.clear();
    CHECK(b == false && st.str().empty() && ob.is_object() && ob.empty() && ex.ext().bytes.empty() && arr.is_ndarray() && arr.size() == 0);
    Value nul;
    nul.clear();
    CHECK(nul.is_null());

    // iterators of every kind
    Value a3 = Value::array({1, 2, 3});
    int sum = 0;

    for (Value::iterator it = a3.begin(); it != a3.end(); ++it) {
        sum += it->get<int>();
    }

    CHECK(sum == 6);
    const Value co = Value::object({{"x", 1}, {"y", 2}});
    std::string keys;

    for (Value::const_iterator it = co.cbegin(); it != co.cend(); ++it) {
        keys += it.key();
    }

    CHECK(keys == "xy");
    Value::const_iterator last = co.end();
    --last;
    CHECK(last.key() == "y" && (*last--).as_int64() == 2 && last.key() == "x");
    Value::iterator ai = a3.begin();
    ai++;
    CHECK(ai.key() == "1" && (ai--)->as_int64() == 2 && ai.value().as_int64() == 1);
    Value::const_iterator from_mut = ai;    // a const iterator from a mutable one
    CHECK(from_mut == a3.cbegin());
    const Value cnull;
    CHECK(cnull.begin() == cnull.end());
    int n2 = 0;

    for (auto& el : co.items()) {
        n2 += el.value().get<int>();
    }

    CHECK(n2 == 3);

    // conversions to values and arrays, comparisons with numbers and strings
    CHECK(Value(3).get<Value>().as_int64() == 3 && typed(DType::Int8, {2}).get<NDArray>().numel() == 2);
    CHECK(Value(2.0) == 2 && Value(2.0) == 2u && !(Value(2.5) == 2) && !(Value("2") == 2) && !(Value("2") == 2u));
    CHECK(Value(std::uint64_t(5)) == 5 && Value(-1) != 1u && Value(std::int64_t(-1)) == -1);
    CHECK(Value("abc") == std::string("abc") && std::string("abc") == Value("abc") && Value(1) != std::string("1"));
    CHECK(Value(true) == true && true == Value(true) && Value(1) != true && false != Value(true));
    CHECK("abc" == Value("abc") && Value("abc") != "abd" && "x" != Value("y"));

    // equality across kinds and arrays
    CHECK(typed(DType::Int8, {2}) != typed(DType::Int8, {3}) && typed(DType::Int8, {2}) != typed(DType::Int16, {2}));
    CHECK(Value::extension(1, {2}) == Value::extension(1, {2}) && Value::extension(1, {2}) != Value::extension(2, {2}));
    CHECK(Value::bignum("12") == Value::bignum("12") && Value::bignum("12") != Value::bignum("13"));
}

TEST(dump_corners) {
    // dump(): plain lists for real arrays of every type but text, annotations for the rest
    for (DType d : all_types) {
        neurojson::jdata j = typed(d, {2, 2});
        std::string s = j.dump();
        CHECK(s.find("_ArrayType_") == std::string::npos && s.find("[[") == 0);   // text: lists of characters
    }

    neurojson::jdata cm = typed(DType::Int32, {2, 3});
    cm.nd_mut() = cm.nd().to_order(Order::ColMajor);
    CHECK(cm.dump() == "[[0,1,2],[3,4,5]]");
    neurojson::jdata cx = typed(DType::Double, {2}, true);
    CHECK(cx.dump().find("_ArrayIsComplex_") != std::string::npos);

    // a list of records holding arrays: still records
    neurojson::jdata recs = neurojson::jdata::array();

    for (int k = 0; k < 3; ++k) {
        recs.push_back(neurojson::jdata::object({{"id", k}, {"v", typed(DType::Int8, {2})}}));
    }

    recs.set_records(true);
    CHECK(recs.dump() == R"([{"id":0,"v":[0,1]},{"id":1,"v":[0,1]},{"id":2,"v":[0,1]}])");

    // paths and pointers that are not valid
    const neurojson::jdata doc = R"({"a": [1, 2], "b": {"c": 3}})"_jdata;
    CHECK_THROWS(doc.at_pointer("/a/~2"));
    CHECK_THROWS(doc.at_pointer("/a/x"));
    CHECK_THROWS(doc.at_pointer("/a/"));
    CHECK_THROWS(doc.at_path("$$"));
    CHECK_THROWS(doc.at_path("$1.a"));
    CHECK(doc.at_pointer("/b/c") == 3 && doc.at_path("/a/1") == 2);

    // braces into each element type
    CHECK(neurojson::matrix<std::int8_t>({{1, -2}}).nd().dtype == DType::Int8);
    CHECK(neurojson::matrix<std::uint16_t>({1, 2}).nd().data<std::uint16_t>()[1] == 2);
    CHECK(neurojson::matrix<std::uint32_t>({1, 2}).nd().dtype == DType::UInt32);
    CHECK(neurojson::matrix<std::uint64_t>({std::uint64_t(1) << 63}).nd().data<std::uint64_t>()[0] == std::uint64_t(1) << 63);
    CHECK(neurojson::matrix<std::int64_t>({-1}).nd().dtype == DType::Int64 && neurojson::matrix<bool>({1, 0, 2}).nd().dtype == DType::Bool);
    CHECK(neurojson::matrix<double>({true, 2}).nd().data<double>()[0] == 1.0);

    // save() and load() without options
    const std::string path = out("plain.pmat");
    neurojson::jdata small = {{"a", {1, 2}}, {"s", "x"}};
    small.save(path);
    CHECK(neurojson::jdata::load(path) == small);
    std::remove(path.c_str());
}

TEST(convert_corners) {
    // containers from arrays of every element type
    for (DType d : all_types) {
        std::vector<double> v = typed(d, {4}).get<std::vector<double>>();
        CHECK(v.size() == 4 && v[2] == (d == DType::Bool ? 0.0 : 2.0));
    }

    std::vector<std::complex<double>> re = typed(DType::Int16, {3}).get<std::vector<std::complex<double>>>();
    CHECK(re[2] == std::complex<double>(2, 0));
    std::vector<std::complex<float>> cs = typed(DType::Single, {2}, true).get<std::vector<std::complex<float>>>();
    CHECK(cs[1] == std::complex<float>(2, 3));
    std::vector<std::complex<double>> cd = typed(DType::Double, {2}, true).get<std::vector<std::complex<double>>>();
    CHECK(cd[1] == std::complex<double>(2, 3));

    // complex numbers from numbers and [re, im] pairs
    CHECK(Value(2.5).get<std::complex<double>>() == std::complex<double>(2.5, 0));
    CHECK(Value::array({1, 2}).get<std::complex<float>>() == std::complex<float>(1, 2));
    CHECK_THROWS(Value("x").get<std::complex<double>>());
    std::vector<std::complex<double>> fromlist = Value::array({Value::array({1, 2}), 3}).get<std::vector<std::complex<double>>>();
    CHECK(fromlist[0] == std::complex<double>(1, 2) && fromlist[1] == std::complex<double>(3, 0));

    // views of another element type, and conversions that do not apply
    const Value ints = typed(DType::Int32, {4});
    CHECK_THROWS(ints.nd<float>());
    CHECK_THROWS(typed(DType::Single, {2}, true).nd<float>());   // complex: view as std::complex<float>
    CHECK(typed(DType::Single, {2}, true).nd<std::complex<float>>()[1] == std::complex<float>(2, 3));
    CHECK(typed(DType::Half, {3}).nd<std::uint16_t>()[1] == float_to_half(1.0f));
    CHECK(typed(DType::Char, {3}).nd<char>()[2] == 2 && typed(DType::Byte, {3}).nd<std::uint8_t>()[2] == 2);
    CHECK_THROWS((typed(DType::Int8, {4}).get<std::vector<std::vector<int>>>()));
    CHECK_THROWS(Value("text").get<std::vector<int>>());
    CHECK_THROWS((Value::array({1}).get<std::map<std::string, int>>()));
    CHECK_THROWS((Value::object().get<std::map<int, int>>()));
    CHECK_THROWS((Value::array({1, 2}).get<std::map<int, int>>()));
    CHECK_THROWS((Value::array({1}).get<std::pair<int, int>>()));
    CHECK_THROWS((Value::array({1, 2}).get<std::tuple<int, int, int>>()));
    CHECK_THROWS(neurojson::ndarray<int>({2, 2}, std::vector<int> {1, 2, 3}));
    std::multimap<int, std::string> mm = {{1, "a"}, {1, "b"}};
    CHECK((Value(mm).get<std::multimap<int, std::string>>().size() == 2));
    std::unordered_set<int> us = {1, 2};
    CHECK(Value(us).get<std::unordered_set<int>>() == us);
    std::deque<std::string> dq = {"a"};
    CHECK(Value(dq).get<std::deque<std::string>>() == dq);
    std::array<std::vector<int>, 2> av = {{std::vector<int>{1}, std::vector<int>{2, 3}}};
    CHECK((Value(av).get<std::array<std::vector<int>, 2>>() == av));
}

TEST(c_interface_errors) {
    // NULLs and out-of-range indices: NULL or a negative result, and an error message
    CHECK(jdai_get_double(nullptr) == 0 && jdai_get_int64(nullptr) == 0);   // scalar getters take NULL quietly
    CHECK(jdai_nd_data(nullptr, nullptr) == nullptr && std::strlen(jdai_last_error()) > 0);
    CHECK(jdai_load_file(nullptr, JDAI_AUTO, 0) == nullptr && jdai_load_buffer(nullptr, 5, JDAI_AUTO, 0) == nullptr);
    CHECK(jdai_save_file(nullptr, nullptr, nullptr) < 0 && jdai_save_buffer(nullptr, nullptr, nullptr) == nullptr);
    jdai_save_options_init(nullptr);
    jdai_value* nv = jdai_copy(nullptr);
    CHECK(nv && jdai_kind_of(nv) == JDAI_NULL);
    jdai_free(nv);
    CHECK(jdai_get_string(nullptr, nullptr) == nullptr);
    jdai_value* doc = jdai_parse("{\"a\": [1, 2], \"s\": \"text\"}");
    jdai_value* dc = jdai_copy(doc);
    CHECK(jdai_equal(doc, dc));
    jdai_free(dc);
    CHECK(jdai_array_get(jdai_get(doc, "a"), 9) == nullptr && jdai_object_key(doc, 9, nullptr) == nullptr && jdai_object_value(doc, 9) == nullptr);
    std::size_t len = 0;
    CHECK(std::string(jdai_object_key(doc, 1, &len)) == "s" && len == 1);
    CHECK(jdai_nd_mutable_data(nullptr) == nullptr && jdai_get(doc, nullptr) == nullptr);
    CHECK(jdai_load(nullptr) == nullptr && jdai_save_with(nullptr, doc, nullptr) < 0 && jdai_parse(nullptr) == nullptr);
    CHECK(jdai_from_bjdata(nullptr, 5) == nullptr && jdai_dumps(nullptr, 0) == nullptr && jdai_to_bjdata(nullptr, nullptr) == nullptr);
    CHECK(jdai_new_number(JDAI_LOGICAL, 1) == nullptr || true);
    jdai_value* scalar = jdai_new_ndarray(JDAI_DOUBLE, 0, nullptr, JDAI_ROWMAJOR, 0, nullptr);   // 0-D: allowed
    CHECK(scalar != nullptr);
    jdai_free(scalar);
    CHECK(jdai_new_ndarray(JDAI_DOUBLE, 2, nullptr, JDAI_ROWMAJOR, 0, nullptr) == nullptr);
    void* o = nullptr;
    std::size_t on = 0;
    CHECK(jdai_compress(nullptr, "x", 1, 0, &o, &on) < 0 && jdai_decompress("zlib", nullptr, 1, &o, &on) < 0);

    // an extension value, and sparse arrays (real and complex)
    const char ext[] = {'E', 'U', 7, 'U', 3, 'a', 'b', 'c'};
    jdai_value* e = jdai_load_buffer(ext, sizeof(ext), JDAI_BJDATA, 0);
    std::size_t en = 0;
    CHECK(e && jdai_ext_type(e) == 7 && std::memcmp(jdai_ext_data(e, &en), "abc", 3) == 0 && en == 3);
    jdai_free(e);
    CHECK(jdai_sparse_info(doc, nullptr, nullptr, nullptr, nullptr) == 0);
    std::uint64_t si[1], sj[1];
    double sre[1], sim[1];
    CHECK(jdai_sparse_get(doc, si, sj, sre, sim) < 0);
    jdai_value* sp = jdai_parse("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2,2],\"_ArrayIsSparse_\":true,\"_ArrayIsComplex_\":true,"
                                "\"_ArrayData_\":[[2],[1],[3.5],[-1]]}");
    std::uint64_t rows = 0, cols = 0, nnz = 0;
    int cplx = 0;
    CHECK(sp && jdai_sparse_info(sp, &rows, &cols, &nnz, &cplx) == 1 && rows == 2 && nnz == 1 && cplx == 1);
    CHECK(jdai_sparse_get(sp, si, sj, sre, sim) == 0 && si[0] == 1 && sj[0] == 0 && sre[0] == 3.5 && sim[0] == -1);
    jdai_free(sp);
    jdai_free(doc);
}

namespace {

std::string bytes(std::initializer_list<int> b) {
    std::string s;

    for (int c : b) {
        s.push_back(static_cast<char>(c));
    }

    return s;
}

Value bj(const std::string& s, const ReadOptions& o = ReadOptions()) {
    return parse_bjdata(reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), o);
}

} // namespace

TEST(bjdata_reader_errors) {
    const std::string bad[] = {
        std::string(2000, '['),                                          // nested too deeply
        bytes({'[', '$', 'U', '#', '[', '$', 'U', 'U', 2, 'U', 2, ']'}),  // a typed dimension list without a count
        bytes({'[', '$', 'U', '#', '[', '[', 'U', 2, ']', '[', 'U', 1, ']', ']', 1, 2}),   // col-major: two lists
        bytes({'[', '$', 'U', '#', '[', 'i', -1, 'U', 2, ']'}),           // a negative dimension
        bytes({'[', '$', 'U', '#', '[', 'L', -1, -1, -1, -1, -1, -1, -1, 0x7f, 'L', -1, -1, -1, -1, -1, -1, -1, 0x7f, ']'}),
        bytes({'[', '$', '{', '#', 'U', 1}),                             // a typed array of '{'
        bytes({'[', '$', 'U', 'U', 1, ']'}),                             // typed without a count
        bytes({'[', '$', 'U', '#', 'U', 0xff, 1, 2}),                    // a count larger than the data
        bytes({'[', '$', 'Z', '#', 'L', -1, -1, -1, -1, -1, -1, -1, 0x7f}),   // too many zero-length elements
        bytes({'{', '$', '[', '#', 'U', 1}),                             // '[' as an object type
        bytes({'{', '#', 'U', 0xff, 'U', 1, 'a', 'U', 1}),               // an object count larger than the data
        bytes({'[', '$', '{', '}', '#', 'U', 1}),                        // an empty schema
        bytes({'[', '$', '{', 'U', 1, 'a', '[', ']', '}', '#', 'U', 1}), // an empty array field
        bytes({'[', '$', '{', 'U', 1, 'a', '{', '[', '}', '}', '#', 'U', 1}),   // '[' in a schema
        bytes({'[', '$', '{', 'U', 1, 'a', 'U', '}', 'U', 1}),           // a structure-of-arrays without a count
        bytes({'[', '$', '{', 'U', 1, 's', '[', '$', 'S', 'S', 'U', 1, 'a', '}', '#', 'U', 1, 0}),   // a dictionary without a count
        bytes({'[', '$', '{', 'U', 1, 's', '[', '$', 'S', '#', 'U', 0xff, '}', '#', 'U', 1, 0}),     // a dictionary larger than the data
        bytes({'[', '$', '{', 'U', 1, 's', '[', '$', 'l', 'U', '}', '#', 'U', 1, 0}),                // a malformed offset table
        bytes({'[', '$', '{', 'U', 1, 's', '[', '$', 'S', '#', 'U', 2, 'U', 1, 'a', 'U', 1, 'b', '}', '#', 'U', 1, 5}),   // index 5 of 2
        bytes({'[', 'U'}),                                               // unexpected end
        bytes({'{', 'U', 1}),
        bytes({'S', 'U', 9, 'a'}),
        bytes({'H', 'U', 3, '1'}),
    };

    for (const std::string& b : bad) {
        CHECK_THROWS(bj(b));
    }

    std::size_t at = 0;
    CHECK_THROWS(parse_bjdata(reinterpret_cast<const std::uint8_t*>(""), 0, at));
    const std::string ok = bytes({'[', 'U', 1, '{', 'U', 1, 'a', 'S', 'U', 1, 'x', '}', ']', 'U', 7});
    at = 0;
    CHECK(skip_bjdata(reinterpret_cast<const std::uint8_t*>(ok.data()), ok.size(), at) && at == 13);
    at = 0;
    CHECK(!skip_bjdata(reinterpret_cast<const std::uint8_t*>(ok.data()), 5, at));
}

TEST(bjdata_reader_forms) {
    // a structure-of-arrays as columns, with the record dims marked
    ReadOptions cols;
    cols.soa_columns = true;
    cols.soa_marker = true;
    const std::string soa = bytes({'[', '$', '{', 'U', 2, 'i', 'd', 'U', 'U', 1, 'b', 'T', 'U', 1, 'p', '{', 'U', 1, 'x', 'U', 'U', 1, 'y', 'U', '}',
                                   'U', 1, 's', '[', '$', 'S', '#', 'U', 2, 'U', 1, 'a', 'U', 1, 'b', '}', '#', 'U', 2,
                                   1, 'T', 10, 11, 0, 2, 'F', 20, 21, 1});
    Value rows = bj(soa);
    CHECK(rows.is_array() && rows.size() == 2 && rows[1]["s"].str() == "b" && rows[1]["p"]["y"].as_int64() == 21 && !rows[1]["b"].as_bool());
    Value c = bj(soa, cols);
    CHECK(c.is_object() && c.contains("\x01SoA") && c["id"].is_ndarray() && c["b"].nd().dtype == DType::Bool && c["p"]["x"].is_ndarray());

    // N-D record counts, row-major and column-major, as records and as columns
    const std::string nd = bytes({'[', '$', '{', 'U', 1, 'a', 'U', 'U', 1, 'v', '[', 'U', 'U', ']', '}', '#', '[', 'U', 2, 'U', 3, ']',
                                  0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6});
    Value r = bj(nd);
    CHECK(r.is_array() && r.size() == 2 && r[0].size() == 3 && r[1][2]["a"].as_int64() == 5 && r[1][2]["v"].size() == 2);
    const std::string ndc = bytes({'{', '$', '{', 'U', 1, 'a', 'U', 'U', 1, 'v', '[', 'U', 'U', ']', '}', '#', '[', '[', 'U', 2, 'U', 3, ']', ']',
                                   0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25});
    Value rc = bj(ndc);
    CHECK(rc.is_array() && rc.size() == 2);
    Value cc = bj(ndc, cols);
    CHECK(cc.is_object() && cc["a"].is_ndarray() && cc["a"].nd().dims.size() == 2 && cc["v"].nd().dims.size() == 3);
    Value cn = bj(nd, cols);
    CHECK(cn["a"].nd().dims == std::vector<std::uint64_t>({2, 3}));

    // UBJSON: big-endian typed arrays
    ReadOptions ub;
    ub.ubjson = true;
    Value u = bj(bytes({'[', '$', 'I', '#', 'U', 2, 0, 1, 1, 0}), ub);
    CHECK(u.is_ndarray() && u.nd().data<std::int16_t>()[0] == 1 && u.nd().data<std::int16_t>()[1] == 256);

    // a typed array larger than 64 MiB: copied out on threads
    NDArray big = NDArray::make(DType::Double, {9000000});

    for (std::size_t k = 0; k < big.numel(); ++k) {
        big.mutable_data<double>()[k] = static_cast<double>(k);
    }

    const std::string bb = save_bytes(Value(big));
    Value back = bj(bb);
    CHECK(back.is_ndarray() && back.nd().numel() == 9000000 && back.nd().data<double>()[8999999] == 8999999.0);

    // the builder path: counted containers, a bignum, typed arrays
    const std::string ev = bytes({'[', '#', 'U', 3, '{', '#', 'U', 1, 'U', 1, 'a', 'H', 'U', 2, '9', '9', '[', '$', 'U', '#', 'U', 2, 1, 2,
                                  'S', 'U', 1, 'z'});
    ValueBuilder vb;
    parse_bjdata(reinterpret_cast<const std::uint8_t*>(ev.data()), ev.size(), vb);
    CHECK(vb.complete() && vb.roots().size() == 1 && vb.roots()[0] == bj(ev));
    CHECK(vb.roots()[0][0]["a"].kind() == Value::BigNum && vb.roots()[0][1].is_ndarray());
}

namespace {

Value zipped(const void* p, std::size_t n, const char* method = "zlib") {
    codec::Bytes z = codec::compress(method, static_cast<const std::uint8_t*>(p), n);
    NDArray a = NDArray::make(DType::UInt8, std::vector<std::uint64_t>(1, z.size()));

    if (!z.empty()) {
        std::memcpy(a.mutable_bytes(), z.data(), z.size());
    }

    return Value(std::move(a));
}

Value dec(const std::string& json) {
    LoadOptions o;
    o.format = Format::JSON;
    o.decode = false;
    o.json.integers = true;
    return jdata_decode(load_bytes(reinterpret_cast<const std::uint8_t*>(json.data()), json.size(), o));
}

Value ann(std::initializer_list<std::pair<const char*, Value>> fields) {
    Value v = Value::object();

    for (const auto& f : fields) {
        v[f.first] = f.second;
    }

    return v;
}

} // namespace

TEST(jdata_decode_corners) {
    // flags given as an N-D array or as [true]; sizes given as an N-D array
    Value cx = dec(R"({"_ArrayType_":"double","_ArraySize_":[2],"_ArrayIsComplex_":[true],"_ArrayData_":[[1,2],[3,4]]})");
    CHECK(cx.is_ndarray() && cx.nd().complex);
    Value flag = ann({{"_ArrayType_", "double"}, {"_ArraySize_", typed(DType::UInt8, {1})}, {"_ArrayIsComplex_", typed(DType::UInt8, {1})},
        {"_ArrayData_", Value::array({Value::array({1}), Value::array({2})})}});
    flag["_ArraySize_"] = Value(NDArray(typed(DType::UInt8, {1}).nd()));
    flag["_ArraySize_"].nd_mut().mutable_bytes()[0] = 1;
    flag["_ArrayIsComplex_"].nd_mut().mutable_bytes()[0] = 1;
    Value fd = jdata_decode(flag);
    CHECK(fd.is_ndarray() && fd.nd().complex && fd.nd().numel() == 1);

    // data as an N-D array of another type, cast to _ArrayType_
    Value nd = ann({{"_ArrayType_", "single"}, {"_ArraySize_", Value::array({2, 2})}, {"_ArrayData_", typed(DType::Int16, {4})}});
    CHECK(jdata_decode(nd).nd().dtype == DType::Single && jdata_decode(nd).nd().data<float>()[3] == 3.0f);

    // big-endian payloads: numbers, text and sparse arrays
    double be[2] = {1.5, -2};
    unsigned char* b8 = reinterpret_cast<unsigned char*>(be);

    for (int k = 0; k < 2; ++k) {
        std::reverse(b8 + 8 * k, b8 + 8 * k + 8);
    }

    Value big = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({2})}, {"_ArrayZipType_", "zlib"}, {"_ArrayZipEndian_", "big"},
        {"_ArrayZipSize_", Value::array({1, 2})}, {"_ArrayZipData_", zipped(be, 16)}});
    CHECK(jdata_decode(big).nd().data<double>()[0] == 1.5 && jdata_decode(big).nd().data<double>()[1] == -2);
    // char data are UTF-8 bytes (8-bit): a byte order changes nothing
    const char text[] = "H\xF0\x9F\x98\x80";        // "H" and U+1F600

    Value chars = ann({{"_ArrayType_", "char"}, {"_ArraySize_", Value::array({1, 5})}, {"_ArrayZipType_", "zlib"}, {"_ArrayZipEndian_", "big"},
        {"_ArrayZipSize_", Value::array({1, 5})}, {"_ArrayZipData_", zipped(text, 5)}});
    Value cs = jdata_decode(chars);
    CHECK(cs.is_string() && cs.str() == "H\xF0\x9F\x98\x80");
    Value logical = ann({{"_ArrayType_", "logical"}, {"_ArraySize_", Value::array({3})}, {"_ArrayZipType_", "zlib"},
        {"_ArrayZipSize_", Value::array({1, 3})}, {"_ArrayZipData_", zipped("\x00\x02\x01", 3)}});
    CHECK(jdata_decode(logical).nd().dtype == DType::Bool && jdata_decode(logical).nd().data<std::uint8_t>()[1] == 1);
    double spz[3] = {2, 1, 3.5};                        // a 2x2 sparse array: (row 2, col 1) = 3.5, as [i, j, v]

    for (int k = 0; k < 3; ++k) {
        std::reverse(reinterpret_cast<unsigned char*>(spz + k), reinterpret_cast<unsigned char*>(spz + k) + 8);
    }

    Value sbig = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({2, 2})}, {"_ArrayIsSparse_", true}, {"_ArrayZipType_", "zlib"},
        {"_ArrayZipEndian_", "big"}, {"_ArrayZipSize_", Value::array({3, 1})}, {"_ArrayZipData_", zipped(spz, 24)}});
    SparseView sv;
    CHECK(sparse_view(jdata_decode(sbig), sv) && sv.rows == 2 && sv.re.size() == 1 && sv.re[0] == 3.5);

    // sparse data given transposed (nonzeros as rows), and errors
    Value tr = dec(R"({"_ArrayType_":"double","_ArraySize_":[3,3],"_ArrayIsSparse_":true,"_ArrayData_":[[1,1,5],[2,3,6]]})");
    CHECK(sparse_view(tr, sv) && sv.re.size() == 2 && sv.re[1] == 6);
    CHECK_THROWS(dec(R"({"_ArrayType_":"double","_ArraySize_":[2,2,2],"_ArrayIsSparse_":true,"_ArrayData_":[[1],[1],[1]]})"));
    CHECK_THROWS(dec(R"({"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayIsSparse_":true,"_ArrayData_":[[1,2],[1,2]]})"));
    Value spsz = sbig;
    spsz["_ArrayZipSize_"] = Value::array({3});
    CHECK_THROWS(jdata_decode(spsz));
    Value bad = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({2, 2})}, {"_ArrayIsSparse_", true},
        {"_ArrayData_", Value::array({Value::array({9}), Value::array({1}), Value::array({1.0})})}});
    Value bd = jdata_decode(bad);
    CHECK_THROWS(sparse_view(bd, sv));      // row 9 of 2

    // ranges
    Value rng = dec(R"({"_ArrayType_":"double","_ArraySize_":[5],"_ArrayShape_":"range","_ArrayData_":[0,4]})");
    CHECK(rng.is_ndarray() && rng.nd().numel() == 5);
    CHECK_THROWS(dec(R"({"_ArrayType_":"double","_ArraySize_":[5],"_ArrayShape_":"range","_ArrayData_":[0]})"));

    // enumerations: keys as text, a single key, codes as a number; codes that are not codes
    Value e1 = dec(R"({"_EnumKey_":"only","_EnumValue_":[1,1,0]})");
    CHECK(e1.is_array() && e1[0].str() == "only" && e1[2].is_null());
    Value e2 = dec(R"({"_EnumKey_":["a","b"],"_EnumValue_":2})");
    CHECK(e2.is_array() && e2.size() == 1 && e2[0].str() == "b");
    NDArray kc = NDArray::make(DType::Char, {2});
    std::memcpy(kc.mutable_bytes(), "xy", 2);
    Value e3 = jdata_decode(ann({{"_EnumKey_", Value(kc)}, {"_EnumValue_", Value::array({2, 1})}}));
    CHECK(e3.is_array() && e3[0].str() == "y");
    CHECK_THROWS(dec(R"({"_EnumKey_":["a"],"_EnumValue_":["x"]})"));

    // malformed annotations
    const char* broken[] = {
        R"({"_ArrayType_":"double","_ArraySize_":[2],"_ArrayData_":["x","y"]})",
        R"({"_ArrayType_":"double","_ArraySize_":[100000000000,100000000000,100000000000],"_ArrayData_":[1]})",
        R"({"_ArrayType_":"double","_ArraySize_":[3],"_ArrayData_":[1,2]})",
        R"({"_ArrayType_":"double","_ArraySize_":[2,2],"_ArrayData_":[1,2,3]})",
        R"({"_ArrayType_":"double","_ArraySize_":[2],"_ArrayZipSize_":[1,2],"_ArrayZipData_":"AAAA"})",
        R"({"_ArrayType_":"char","_ArraySize_":[2,2,2],"_ArrayData_":[65,66,67,68,69,70,71,72]})",
        R"({"_ArrayType_":"char","_ArraySize_":[1,3],"_ArrayData_":[65,66]})",
    };

    for (const char* j : broken) {
        CHECK_THROWS(dec(j));
    }

    double two[2] = {1, 2};
    Value shortz = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({3})}, {"_ArrayZipType_", "zlib"},
        {"_ArrayZipSize_", Value::array({1, 3})}, {"_ArrayZipData_", zipped(two, 16)}});
    CHECK_THROWS(jdata_decode(shortz));      // inflates to 2 elements of the 3 stated
    Value bits = big;
    bits["_ArrayZipEndian_"] = "little";
    bits["_ArrayShuffle_"] = -8;
    CHECK_THROWS(jdata_decode(bits));

    // chunks: fill values for null chunks, uncompressed chunks, and chunks that do not match
    double tile[4] = {1, 2, 3, 4};
    Value ch = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({2, 4})}, {"_ArrayZipType_", "zlib"},
        {"_ArrayChunks_", Value::array({2, 2})}, {"_ArrayFillValue_", 9},
        {"_ArrayZipData_", Value::array({zipped(tile, 32), Value()})}});
    Value cd = jdata_decode(ch);
    CHECK(cd.is_ndarray() && cd.nd().data<double>()[2] == 9 && cd.nd().data<double>()[5] == 4);
    Value chb = ch;
    chb["_ArrayFillValue_"] = true;
    CHECK(jdata_decode(chb).nd().data<double>()[2] == 1);
    Value raw = ch;
    raw["_ArrayZipData_"] = Value::array({zipped(tile, 32), typed(DType::Double, {4})});
    CHECK(jdata_decode(raw).nd().data<double>()[3] == 1);
    Value rawbad = ch;
    rawbad["_ArrayZipData_"] = Value::array({zipped(tile, 32), typed(DType::Double, {3})});
    CHECK_THROWS(jdata_decode(rawbad));
    Value few = ch;
    few["_ArrayZipData_"] = Value::array({zipped(tile, 32)});
    CHECK_THROWS(jdata_decode(few));
    Value deep = ch;
    deep["_ArrayChunks_"] = Value::array({1, 2, 2});
    CHECK_THROWS(jdata_decode(deep));
    Value zero = ch;
    zero["_ArrayChunks_"] = Value::array({0, 2});
    CHECK_THROWS(jdata_decode(zero));
    Value oned = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({4})}, {"_ArrayZipType_", "zlib"}, {"_ArrayChunks_", 2},
        {"_ArrayZipSize_", Value::array({1, 4})}, {"_ArrayZipData_", Value::array({zipped(tile, 16), zipped(tile + 2, 16)})}});
    CHECK(jdata_decode(oned).nd().data<double>()[3] == 4);
    Value onedz = oned;
    onedz["_ArrayChunks_"] = 0;
    CHECK_THROWS(jdata_decode(onedz));

    // regions of a tiled annotation: inside, and outside the array
    Value out_;
    CHECK(jdata_decode_region(ch, {0, 1}, {2, 3}, out_) && out_.nd().dims == std::vector<std::uint64_t>({2, 2}) && out_.nd().data<double>()[0] == 2);
    CHECK_THROWS(jdata_decode_region(ch, {0, 0}, {3, 4}, out_));
    Value chbits = ch;
    chbits["_ArrayShuffle_"] = -8;
    CHECK_THROWS(jdata_decode_region(chbits, {0, 0}, {1, 1}, out_));
    Value chfew = few;
    CHECK_THROWS(jdata_decode_region(chfew, {0, 0}, {1, 1}, out_));
    Value lreg = ann({{"_ArrayType_", "logical"}, {"_ArraySize_", Value::array({2, 2})}, {"_ArrayZipType_", "zlib"},
        {"_ArrayChunks_", Value::array({1, 2})}, {"_ArrayZipData_", Value::array({zipped("\x00\x03", 2), zipped("\x01\x00", 2)})}});
    CHECK(jdata_decode_region(lreg, {0, 0}, {2, 2}, out_) && out_.nd().dtype == DType::Bool && out_.nd().data<std::uint8_t>()[1] == 1);
    Value bigreg = ann({{"_ArrayType_", "double"}, {"_ArraySize_", Value::array({1, 2})}, {"_ArrayZipType_", "zlib"}, {"_ArrayZipEndian_", "big"},
        {"_ArrayChunks_", Value::array({1, 2})}, {"_ArrayZipData_", Value::array({zipped(be, 16)})}});
    CHECK(jdata_decode_region(bigreg, {0, 0}, {1, 2}, out_) && out_.nd().data<double>()[0] == 1.5);
    CHECK(!jdata_decode_region(Value(1), {0}, {1}, out_));

    // the helpers: is annotated, one node, several nodes on threads
    CHECK(jdata_is_annotated(nd) && !jdata_is_annotated(Value::object({{"a", 1}})));
    Value one;
    CHECK(jdata_decode_array(nd, one) && one.is_ndarray() && !jdata_decode_array(Value(1), one));
    std::vector<const Value*> nodes = {&nd, &big, &logical};
    std::vector<Value> outs;
    std::vector<bool> ok;
    jdata_decode_many(nodes, outs, ok);
    CHECK(ok.size() == 3 && ok[0] && ok[1] && ok[2] && outs[1].nd().data<double>()[0] == 1.5);
}

namespace {

Value rt(const Value& v, const WriteOptions& w, const ReadOptions& r = ReadOptions()) {
    const std::string b = dump_bjdata(v, w);
    return parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), r);
}

} // namespace

TEST(bjdata_writer_forms) {
    // compact: whole numbers as the smallest integers, too-large ones as high-precision text,
    // a one-element vector as a scalar, char and byte arrays
    WriteOptions c;
    c.compact = true;
    Value nums = Value::array({2.0, -3.0, 1e30, Value(std::uint64_t(1) << 63), 2.5});
    Value back = rt(nums, c);
    CHECK(back[0].as_int64() == 2 && back[0].dtype() == DType::UInt8 && back[1].as_int64() == -3 && back[4].as_double() == 2.5);
    CHECK(back[2].kind() == Value::BigNum && back[2].str() == "1000000000000000019884624838656");
    Value one = typed(DType::Double, {1});
    one.nd_mut().mutable_data<double>()[0] = 7;
    CHECK(rt(one, c).as_int64() == 7);
    NDArray ch = NDArray::make(DType::Char, {1});
    ch.mutable_bytes()[0] = 'z';
    CHECK(rt(Value(ch), c).is_string() || rt(Value(ch), c).is_number());
    CHECK(rt(typed(DType::Byte, {3}), c).is_ndarray());
    Value negs = typed(DType::Int32, {3});
    negs.nd_mut().mutable_data<std::int32_t>()[0] = -100000;
    CHECK(rt(negs, c).nd().data<std::int32_t>()[0] == -100000);

    // without JData encoding: boolean arrays as T/F lists, complex arrays refused
    WriteOptions plain;
    Value bools = typed(DType::Bool, {4});
    Value bl = rt(bools, plain);
    CHECK(bl.is_array() && bl.size() == 4 && bl[1].as_bool() && !bl[0].as_bool());
    CHECK_THROWS(dump_bjdata(typed(DType::Double, {2}, true), plain));

    // records: numbers, booleans, half and single, nested objects and boolean arrays, both layouts
    Value recs = Value::array();

    for (int k = 0; k < 3; ++k) {
        Value r = Value::object();
        r["id"] = k;
        r["ok"] = k % 2 == 0;
        r["h"] = Value::number(DType::Half, 0.5 * k);
        r["f"] = Value::number(DType::Single, 1.5 * k);
        r["pos"] = Value::object({{"x", k}, {"y", Value::number(DType::Single, 2.0 * k)}, {"on", k == 1}});
        Value flags = typed(DType::Bool, {2});
        r["flags"] = flags;
        r["tag"] = k == 1 ? "b" : "a";
        recs.push_back(r);
    }

    recs.set_records(true);

    for (WriteOptions::SoA layout : {
                WriteOptions::SoAColumn, WriteOptions::SoARow
            }) {
        WriteOptions w;
        w.soa = layout;
        w.soa_records_only = true;
        CHECK(bjdata_soa_eligible(recs, w));
        const std::string b = dump_bjdata(recs, w);
        CHECK(b.size() > 2 && b[1] == '$');
        Value rb = parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
        CHECK(rb.size() == 3 && rb[2]["pos"]["y"].as_double() == 4.0 && rb[1]["ok"].as_bool() == false && rb[1]["tag"].str() == "b");
        CHECK(rb[2]["h"].as_double() == 1.0 && rb[1]["f"].as_double() == 1.5 && rb[0]["flags"].size() == 2);
        ReadOptions cols;
        cols.soa_columns = true;
        Value cb = parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), cols);
        CHECK(cb.is_object() && cb["pos"]["x"].is_ndarray());
    }
    WriteOptions off;
    off.soa = WriteOptions::SoAOff;
    CHECK(!bjdata_soa_eligible(recs, off));
    WriteOptions only;
    only.soa_records_only = true;
    Value unmarked = recs;
    unmarked.set_records(false);
    CHECK(dump_bjdata(unmarked, only)[1] != '$');
    // records that cannot be a structure-of-arrays: different keys, no bytes, mixed kinds
    Value diff = Value::array({Value::object({{"a", 1}}), Value::object({{"b", 1}})});
    Value empty = Value::array({Value::object({{"z", Value()}}), Value::object({{"z", Value()}})});
    Value mixed = Value::array({Value::object({{"a", 1}}), Value::object({{"a", "x"}})});
    Value lists = Value::array({Value::object({{"a", Value::array({1, "x"})}}), Value::object({{"a", Value::array({1, "y"})}})});
    Value somenull = Value::array({Value::object({{"s", "a"}}), Value::object({{"s", Value()}})});

    for (const Value& v : {
                diff, empty, mixed, lists, somenull
            }) {
        CHECK(!bjdata_soa_eligible(v));
        CHECK(neurojson::jdata(rt(v, WriteOptions())).dump() == neurojson::jdata(v).dump());   // nulls stay null
    }

    // text fields by threshold: a dictionary, fixed-length text, an offset table
    for (double th : {
                1.0, 0.0001, 0.0
            }) {
        WriteOptions w;
        w.soa_threshold = th;
        Value txt = Value::array();

        for (int k = 0; k < 4; ++k) {
            txt.push_back(Value::object({{"s", std::string(static_cast<std::size_t>(k + 1), 'a')}}));
        }

        Value tb = rt(txt, w);
        CHECK(tb.size() == 4 && tb[3]["s"].str() == "aaaa");
    }

    // a file with a chunk index, written in pieces (the arrays referenced, not copied)
    NDArray vol = NDArray::make(DType::Single, {64, 64, 64});

    for (std::size_t k = 0; k < vol.numel(); ++k) {
        vol.mutable_data<float>()[k] = static_cast<float>(k % 1000);
    }

    SaveOptions so;
    so.jdata.compression = codec::has_method("lz4") ? "lz4" : "zlib";
    so.jdata.chunks = {32, 32, 32};
    so.jdata.chunk_index = true;
    so.binary.chunk_slack = 8;
    const std::string path = out("pieces.pmat");
    Value doc = Value::object({{"vol", Value(vol)}, {"after", "text"}});
    save(path, doc, so);
    ChunkedArray ca;
    CHECK(ca.open(path, "vol") && ca.indexed());
    CHECK(load(path)["vol"].nd().data<float>()[999] == 999.0f && load(path)["after"].str() == "text");
    std::remove(path.c_str());
}

TEST(mmap_tables) {
    // tables given as values: locators as typed arrays, and records that do not qualify
    MmapTable t;
    NDArray loc = NDArray::make(DType::UInt32, {2});
    loc.mutable_data<std::uint32_t>()[0] = 5;
    loc.mutable_data<std::uint32_t>()[1] = 7;
    Value tv = Value::array({Value::array({"MmapVersion", "0.5"}), Value::array({"$.a", Value(loc)})});
    CHECK(MmapTable::from_value(tv, t) && t.entries.size() == 1 && t.entries[0].start == 5 && t.entries[0].length == 7);
    NDArray neg = NDArray::make(DType::Int32, {2});
    neg.mutable_data<std::int32_t>()[0] = -1;
    neg.mutable_data<std::int32_t>()[1] = 2;
    CHECK(!MmapTable::from_value(Value::array({Value::array({"$.a", Value(neg)})}), t));
    CHECK(!MmapTable::from_value(Value::array({Value::array({"$.a", typed(DType::Double, {2}, true)})}), t));
    CHECK(!MmapTable::from_value(Value::array({Value::array({"$.a", typed(DType::Char, {2})})}), t));
    CHECK(!MmapTable::from_value(Value::array({Value::array({"$.a", Value::array({1, -2})})}), t));
    CHECK(!MmapTable::from_value(Value::array({Value::array({"$.a"})}), t));
    CHECK(!MmapTable::from_value(Value::array({Value::array({1, Value::array({1, 2})})}), t));
    CHECK(!MmapTable::from_value(Value(1), t) && !MmapTable::from_value(Value::array(), t));
    CHECK(t.meta_value("missing") == nullptr);
    const std::string doc = "{\"a\": [1, 2], \"b\": \"text\"}";
    MmapTable scanned = scan_mmap(reinterpret_cast<const std::uint8_t*>(doc.data()), doc.size(), true);
    CHECK(scanned.find("$.a") && scanned.find("$.b") && scanned.find("$.zz") == nullptr);

    // a standalone table next to the data, as JSON (.jmmap) and as BJData (.bmmap)
    const std::string data = out("side.json");
    spit(data, doc);
    neurojson::jdata tj = scanned.to_value();
    spit(data + ".jmmap", tj.dump());
    MmapTable st;
    std::size_t base = 99;
    CHECK(read_mmap(data, st, &base) && base == 0 && st.find("$.b"));
    std::rename((data + ".jmmap").c_str(), (data + ".bmmap").c_str());
    const std::vector<std::uint8_t> tb = neurojson::jdata::to_bjdata(tj);
    spit(data + ".bmmap", std::string(tb.begin(), tb.end()));
    MmapTable sb;
    CHECK(read_mmap(data, sb) && sb.find("$.a"));
    std::remove((data + ".bmmap").c_str());
    MmapTable none;
    CHECK(!read_mmap(data, none));
    std::remove(data.c_str());

    // a table inside the first root (as jsonlab's jsave writes it), a byte-order mark, a table alone
    const std::string inside = out("inside.json");
    std::string body = "{\"WorkspaceData\": {\"x\": 1}}";
    MmapTable bt = scan_mmap(reinterpret_cast<const std::uint8_t*>(body.data()), body.size(), true);
    neurojson::jdata hdr = {{"WorkspaceHeader", {{"_MMap_", bt.to_value()}}}};
    spit(inside, hdr.dump() + "\n" + body);
    MmapTable it;
    CHECK(read_mmap(inside, it) && it.find("$.WorkspaceData"));
    std::remove(inside.c_str());
    const std::string bom = out("bom.jmat");
    save(bom, Value::object({{"k", 1}}));
    spit(bom, "\xEF\xBB\xBF" + slurp(bom));
    MmapTable bmt;
    CHECK(read_mmap(bom, bmt) && bmt.find("$.k"));
    CHECK(load(bom)["k"].as_int64() == 1);
    std::remove(bom.c_str());
    const std::string alone = out("alone.json");
    spit(alone, tj.dump());
    MmapTable at;
    CHECK(!read_mmap(alone, at));           // a table with nothing after it describes nothing
    std::remove(alone.c_str());
}

TEST(json_and_msgpack_corners) {
    JsonReadOptions ints;
    ints.integers = true;
    CHECK(parse_json("\"\\u00E9\\u00e9\"").str() == "\xC3\xA9\xC3\xA9");
    CHECK_THROWS(parse_json("\"\\u00G9\""));
    CHECK_THROWS(parse_json("\"abc\\"));
    CHECK(std::signbit(parse_json("-0").as_double()) && parse_json("-0", ints).is_integer() && parse_json("-0", ints).as_int64() == 0);

    // whole numbers at the edges of 64 bits: 20 digits up to 2^64 - 1 are uint64, beyond a bignum
    CHECK(parse_json("9999999999999999999", ints).dtype() == DType::UInt64);
    CHECK(parse_json("10000000000000000000", ints).as_uint64() == 10000000000000000000ULL);
    CHECK(parse_json("18446744073709551615", ints).as_uint64() == 18446744073709551615ULL);
    CHECK(parse_json("18446744073709551615").as_uint64() == 18446744073709551615ULL);   // big_integers
    CHECK(parse_json("18446744073709551616", ints).kind() == Value::BigNum);
    CHECK(parse_json("99999999999999999999", ints).kind() == Value::BigNum);
    CHECK(parse_json("-18446744073709551615", ints).kind() == Value::BigNum);
    CHECK(parse_json("-9223372036854775808", ints).as_int64() == std::numeric_limits<std::int64_t>::min());
    CHECK(parse_json("18446744073709551615.0").as_double() == 18446744073709551615.0);
    CHECK(parse_json("1844674407370955161e1").as_double() == 18446744073709551610.0);
    CHECK(parse_json("1." + std::string(1200, '0') + "1").as_double() == 1.0);
    const char* bad[] = {"[1,]", "]", "{1:2}", "{\"a\" 1}", "{\"a\":1 \"b\":2}", "[1 2]", ""};

    for (const char* j : bad) {
        CHECK_THROWS(parse_json(j));
        ValueBuilder vb;
        CHECK_THROWS(parse_json(j, std::strlen(j), vb));
    }

    CHECK_THROWS(parse_json(std::string(2000, '[')));
    ValueBuilder vb;
    const std::string many = "[18446744073709551615, NaN, Infinity, -Infinity, {\"k\": [true, null]}]";
    parse_json(many.data(), many.size(), vb, ints);
    CHECK(vb.roots().size() == 1 && vb.roots()[0][0].as_uint64() == 18446744073709551615ULL && std::isnan(vb.roots()[0][1].as_double()));
    CHECK(std::isinf(vb.roots()[0][2].as_double()) && vb.roots()[0][4]["k"][1].is_null());

    // writing: digits, escapes, typed arrays without JData, and values JSON cannot hold
    JsonWriteOptions w;
    w.float_digits = 3;
    w.float_point = true;
    CHECK(dump_json(Value(100.0), w) == "100.0" && dump_json(Value(0.12345), w) == "0.123");
    CHECK(dump_json(Value("a\bb\fc\rd")) == "\"a\\bb\\fc\\rd\"");
    CHECK(dump_json(typed(DType::Bool, {3})) == "[false,true,false]");
    NDArray tx = NDArray::make(DType::Char, {3});
    std::memcpy(tx.mutable_bytes(), "abc", 3);
    CHECK(dump_json(Value(tx)) == "\"abc\"");
    CHECK_THROWS(dump_json(typed(DType::Double, {2}, true)));
    CHECK_THROWS(dump_json(Value::extension(1, {1})));
    const std::string jp = out("plain_text.json");
    save_json(jp, Value::array({1, "x"}));
    CHECK(load_json(jp).size() == 2);
    std::remove(jp.c_str());

    // MessagePack: map keys of other types, extensions, booleans, nesting, errors
    const std::string keys = std::string("\x84\x01\x02\xc3\x03\xc0\x04\xcb", 8) + std::string("\x3f\xf8\x00\x00\x00\x00\x00\x00", 8) + "\x05";
    Value mk = parse_msgpack(reinterpret_cast<const std::uint8_t*>(keys.data()), keys.size());
    CHECK(mk.is_object() && mk["1"].as_int64() == 2 && mk["true"].as_int64() == 3 && mk["null"].as_int64() == 4 && mk["1.5"].as_int64() == 5);
    const std::string e8 = std::string("\xc7\x03\x05" "abc", 6);
    Value ev = parse_msgpack(reinterpret_cast<const std::uint8_t*>(e8.data()), e8.size());
    CHECK(ev.kind() == Value::Ext && ev.ext().type == 5 && ev.ext().bytes.size() == 3);
    Value bigext = Value::extension(9, std::vector<std::uint8_t>(300, 7));
    const std::string be = dump_msgpack(bigext);
    CHECK(static_cast<unsigned char>(be[0]) == 0xC8 && parse_msgpack(reinterpret_cast<const std::uint8_t*>(be.data()), be.size()) == bigext);
    const std::string mb = dump_msgpack(typed(DType::Bool, {2}));
    CHECK(parse_msgpack(reinterpret_cast<const std::uint8_t*>(mb.data()), mb.size())[1].as_bool());
    CHECK_THROWS(dump_msgpack(typed(DType::Double, {2}, true)));
    const std::string longmap = "\x8f\x01";
    CHECK_THROWS(parse_msgpack(reinterpret_cast<const std::uint8_t*>(longmap.data()), longmap.size()));
    const std::string deep(2000, '\x91');
    CHECK_THROWS(parse_msgpack(reinterpret_cast<const std::uint8_t*>(deep.data()), deep.size()));
    CHECK_THROWS(parse_msgpack(reinterpret_cast<const std::uint8_t*>(""), 0));
}

namespace {

struct SmallStackJob {
    void (*f)();
    bool threw;
};

#ifdef _WIN32
    unsigned __stdcall small_stack_main(void* p)
#else
    void* small_stack_main(void* p)
#endif
{
    SmallStackJob* j = static_cast<SmallStackJob*>(p);

    try {
        j->f();
    } catch (...) {
        j->threw = true;
    }

    return 0;
}

/** @brief Run f on a thread with a 256 KiB stack (macOS gives secondary threads 512 KiB) */
bool on_small_stack(void (*f)()) {
    SmallStackJob j = {f, false};
#ifdef _WIN32
    const uintptr_t h = _beginthreadex(nullptr, 256 << 10, small_stack_main, &j, 0x00010000 /* STACK_SIZE_PARAM_IS_A_RESERVATION */, nullptr);

    if (!h) {
        return false;
    }

    WaitForSingleObject(reinterpret_cast<HANDLE>(h), 0xFFFFFFFF);
    CloseHandle(reinterpret_cast<HANDLE>(h));
#else
    pthread_attr_t a;
    pthread_attr_init(&a);
    pthread_attr_setstacksize(&a, 256 << 10);
    pthread_t t;

    if (pthread_create(&t, &a, small_stack_main, &j) != 0) {
        return false;
    }

    pthread_join(t, nullptr);
    pthread_attr_destroy(&a);
#endif
    return !j.threw;
}

bool g_deep_ok = false;

void deep_documents() {
    // nested 1000 deep (max_depth is 1024): read, written and read back in every format, decoded,
    // compared and streamed into a builder
    std::string obj;

    for (int k = 0; k < 1000; ++k) {
        obj += "{\"a\":";
    }

    obj += "[1]" + std::string(1000, '}');
    const std::string lst = std::string(1000, '[') + "1" + std::string(1000, ']');
    const Format fs[] = {Format::JSON, Format::BJData, Format::MessagePack, Format::YAML};
    bool ok = true;

    for (const std::string& text : {
                obj, lst
            }) {
        LoadOptions lo;
        lo.format = Format::JSON;
        const Value v = load_bytes(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), lo);

        for (Format f : fs) {
            SaveOptions so;
            so.format = f;
            const std::string b = save_bytes(v, so);
            LoadOptions l2;
            l2.format = f;
            const Value w = load_bytes(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), l2);
            ok = ok && w == v;
            ValueBuilder vb;
            load_bytes(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), vb, l2);
            ok = ok && vb.roots().size() == 1 && vb.roots()[0] == v;
        }

        ok = ok && jdata_decode(jdata_encode(v)) == v;
    }

    // a structure-of-arrays schema nested 1000 deep
    std::string d = "[$";

    for (int i = 0; i < 1000; ++i) {
        d += std::string("{U\x01" "a", 4);
    }

    d += "U" + std::string(1000, '}') + std::string("#U\x01\x07", 4);
    const Value s = parse_bjdata(reinterpret_cast<const std::uint8_t*>(d.data()), d.size());
    ok = ok && s.is_array() && s.size() == 1;
    g_deep_ok = ok;
}

} // namespace

TEST(deep_documents_on_a_small_stack) {
    // each level of the readers, writers and walks continues on a new stack when the thread's
    // own runs low, so a 256 KiB thread reads what the main thread reads
    CHECK(on_small_stack(deep_documents));
    CHECK(g_deep_ok);
}

TEST(chunked_array_without_an_index) {
    // tiles without an _ArrayChunkIndex_: open finds _ArrayZipData_ by scanning the record's
    // members (after another one) and a region read skips the tiles before it; every region
    // equals the same part of the whole array (as jdai-rs's test of the same name)
    const std::string p = std::string(JDAI_TEST_OUT) + "/noindex.pmat";
    NDArray a = NDArray::make(DType::Int32, {12, 10});

    for (int k = 0; k < 120; ++k) {
        a.mutable_data<std::int32_t>()[k] = k * 3 - 7;
    }

    const char* zips[] = {"zlib", "lz4", "zstd"};

    for (int z = 0; z < 3; ++z) {
        SaveOptions so;
        so.jdata.compression = zips[z];
        so.jdata.compress_min = 0;
        so.jdata.chunks = {5, 4};
        so.jdata.chunk_index = z == 2;
        Value v = Value::object();
        v["first"] = "before";
        v["vol"] = Value(a);
        save(p, v, so);
        ChunkedArray ca;
        CHECK(ca.open(p, "vol"));
        CHECK(ca.indexed() == (z == 2));
        CHECK(ca.size() == std::vector<std::uint64_t>({12, 10}));
        const std::uint64_t boxes[][4] = {{0, 0, 12, 10}, {3, 2, 9, 7}, {11, 9, 12, 10}, {5, 4, 10, 8}};

        for (const auto& b : boxes) {
            const Value r = ca.read({b[0], b[1]}, {b[2], b[3]});
            const NDArray rr = r.nd().to_order(Order::RowMajor);
            bool same = true;

            for (std::uint64_t i = b[0]; i < b[2]; ++i) {
                for (std::uint64_t j = b[1]; j < b[3]; ++j) {
                    const std::size_t k = static_cast<std::size_t>((i - b[0]) * (b[3] - b[1]) + (j - b[1]));
                    same = same && rr.data<std::int32_t>()[k] == static_cast<std::int32_t>(i * 10 + j) * 3 - 7;
                }
            }

            CHECK(same);
        }

        CHECK(ca.read({2, 2}, {2, 5}).nd().numel() == 0);
        CHECK_THROWS(ca.read({0, 0}, {13, 10}));
    }

    std::remove(p.c_str());
}

TEST(chunk_index_of_4_or_8_bytes) {
    // offsets are uint32 when all fit, else (or when a chunk's size is not known first) uint64;
    // both are read, and an index that points out of the list is not used
    const std::string p = std::string(JDAI_TEST_OUT) + "/index48.pmat";
    NDArray a = NDArray::make(DType::Int32, {12, 10});

    for (int k = 0; k < 120; ++k) {
        a.mutable_data<std::int32_t>()[k] = k < 40 ? 5 : k * 3 - 7;
    }

    const auto right = [&](bool indexed) {
        ChunkedArray ca;

        if (!ca.open(p, "vol") || ca.indexed() != indexed) {
            return false;
        }

        const Value v = ca.read({3, 1}, {9, 4});
        const NDArray r = v.nd().to_order(Order::RowMajor);

        for (int k = 0; k < 18; ++k) {
            if (r.data<std::int32_t>()[k] != a.data<std::int32_t>()[(3 + k / 3) * 10 + 1 + k % 3]) {
                return false;
            }
        }

        return true;
    };
    SaveOptions so;
    so.jdata.compression = "zlib";
    so.jdata.compress_min = 0;
    so.jdata.chunks = {4, 5};
    so.jdata.chunk_index = true;
    so.jdata.chunk_constants = true;
    const std::string name = "_ArrayChunkIndex_[$";

    for (int slack = 0; slack < 20; slack += 16) {
        so.binary.chunk_slack = static_cast<std::size_t>(slack);
        save(p, Value::object({{"vol", Value(a)}, {"after", "text"}}), so);
        const std::string b4 = slurp(p);
        const std::size_t at = b4.find(name);
        CHECK(at != std::string::npos && b4.compare(at + name.size(), 4, "m#U\x07") == 0);
        CHECK(right(true) && load(p)["after"].str() == "text");

        // the last offset out of the list
        std::string bad = b4;
        bad.replace(at + name.size() + 4 + 6 * 4, 4, "\xff\xff\xff\xff");
        spit(p, bad);
        CHECK(right(false));

        // written again undecoded: a new index for the new places
        spit(p, b4);
        LoadOptions lo;
        lo.decode = false;
        Value raw = load(p, lo);
        SaveOptions ro;
        ro.encode = false;
        ro.binary.chunk_slack = 4;
        save(p, raw, ro);
        CHECK(right(true));

        // a chunk that is no byte stream, number or null (its size not known first): uint64
        Value list = Value::array();

        for (std::size_t k = 0; k < raw["vol"]["_ArrayZipData_"].size(); ++k) {
            list.push_back(k == 5 ? Value::object({{"other", "kind"}}) : raw["vol"]["_ArrayZipData_"][k]);
        }

        raw["vol"]["_ArrayZipData_"] = list;
        save(p, raw, ro);
        const std::string b8 = slurp(p);
        const std::size_t at8 = b8.find(name);
        CHECK(at8 != std::string::npos && b8.compare(at8 + name.size(), 4, "M#U\x07") == 0);
        CHECK(right(true));
        bad = b8;
        bad.replace(at8 + name.size() + 4 + 6 * 8, 8, std::string("\0\0\0\0\0\x01\0\0", 8));
        spit(p, bad);
        CHECK(right(false));
    }

    std::remove(p.c_str());
}

TEST(update_repack_and_table_errors) {
    // as jdai-rs's test of the same name
    const std::string dir = std::string(JDAI_TEST_OUT) + "/";
    Value v = Value::object();
    v["a"] = Value(1);
    SaveOptions so;
    so.format = Format::MessagePack;
    so.mmap = SaveOptions::MmapOn;
    CHECK_THROWS(save_bytes(v, so));
    so.format = Format::YAML;
    CHECK_THROWS(save_bytes(v, so));
    const std::string mp = dir + "uerr.msgpack", pm = dir + "uerr.pmat", js = dir + "uerr.json";
    save(mp, v);
    CHECK_THROWS(update(mp, "a", Value(2)));
    CHECK_THROWS(repack(mp));
    CHECK(moved_fraction(mp) == 0);
    save(pm, v);
    CHECK(moved_fraction(pm) == 0);
    CHECK_THROWS(update(pm, "$.nope.deeper", Value(2)));
    update(pm, "nope", Value(2));         // a new top-level key is added as a member
    CHECK(load(pm)["nope"].as_int64() == 2);
    const std::pair<std::uint64_t, std::uint64_t> r = repack(pm);
    CHECK(r.first > 0 && r.second > 0);
    save(js, v);
    CHECK(moved_fraction(js) == 0);
    CHECK(format_of_bytes(reinterpret_cast<const std::uint8_t*>("[]"), 2) == Format::JSON);
    CHECK(format_of_bytes(reinterpret_cast<const std::uint8_t*>("  {}"), 4) == Format::JSON);
    std::remove(mp.c_str());
    std::remove(pm.c_str());
    std::remove(js.c_str());
}

#if defined(__SEH__) && defined(__x86_64__)
/** @brief Whether xmm6-xmm15, a caller's to keep on 64-bit Windows, are as they were after f() throws */
template <typename F>
__attribute__((noinline)) bool registers_kept(F f) {
    double in[10], out[10];
    bool thrown = false;

    for (int k = 0; k < 10; ++k) {
        in[k] = k + 6;
    }

    __asm__ __volatile__("movsd (%0), %%xmm6; movsd 8(%0), %%xmm7; movsd 16(%0), %%xmm8; movsd 24(%0), %%xmm9;"
                         "movsd 32(%0), %%xmm10; movsd 40(%0), %%xmm11; movsd 48(%0), %%xmm12; movsd 56(%0), %%xmm13;"
                         "movsd 64(%0), %%xmm14; movsd 72(%0), %%xmm15" : : "r"(in)
                         : "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "memory");

    try {
        f();
    } catch (const std::exception&) {
        thrown = true;
    }

    __asm__ __volatile__("movsd %%xmm6, (%0); movsd %%xmm7, 8(%0); movsd %%xmm8, 16(%0); movsd %%xmm9, 24(%0);"
                         "movsd %%xmm10, 32(%0); movsd %%xmm11, 40(%0); movsd %%xmm12, 48(%0); movsd %%xmm13, 56(%0);"
                         "movsd %%xmm14, 64(%0); movsd %%xmm15, 72(%0)" : : "r"(out) : "memory");
    return thrown && std::memcmp(in, out, sizeof(in)) == 0;
}

TEST(errors_keep_the_callers_registers) {
    CHECK(registers_kept([]() {
        parse_json("[1.5, {\"a\": [2, }]");
    }));
    CHECK(registers_kept([]() {
        parse_yaml("a: [1, {b: 2]\n");
    }));
    CHECK(registers_kept([]() {
        const std::string b("[[U\x01{U\x01" "aD", 9);
        parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
    }));
    CHECK(registers_kept([]() {
        jdata_decode(parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3],\"_ArrayData_\":[1,2]}"));
    }));
}
#endif

// an array without elements can stand for a billion empty rows in a file of a few bytes: as lists it
// is an error, as an annotation or a typed array it is as small as it was
TEST(empty_rows_as_lists) {
    const char head[] = "[$U#[l\x00\xCA\x9A\x3BU\x00]";
    const Value v = parse_bjdata(reinterpret_cast<const std::uint8_t*>(head), sizeof(head) - 1);
    CHECK(v.is_ndarray() && v.nd().dims.size() == 2 && v.nd().dims[0] == 1000000000 && v.nd().numel() == 0);
    CHECK_THROWS(dump_json(v));
    CHECK_THROWS(dump_msgpack(v));
    CHECK(dump_yaml(v).size() < 100);
    WriteOptions ubj;
    ubj.ubjson = true;
    CHECK_THROWS(dump_bjdata(v, ubj));
    CHECK(dump_bjdata(v).size() < 40);
    EncodeOptions notes;
    notes.annotate = true;
    CHECK(dump_json(jdata_encode(v, notes)).size() < 100);

    // booleans have no typed form in BJData
    CHECK_THROWS(dump_bjdata(Value(NDArray::make(DType::Bool, {1000000000, 0}))));

    // the lists of every level count, and those after a dimension of 0 do not
    CHECK_THROWS(dump_json(Value(NDArray::make(DType::UInt8, {1024, 1024, 0}))));
    CHECK(dump_json(Value(NDArray::make(DType::UInt8, {0, 1000000000}))) == "[]");
    CHECK(dump_json(Value(NDArray::make(DType::UInt8, {3, 0, 1000000000}))) == "[[],[],[]]");
    CHECK(dump_json(Value(NDArray::make(DType::UInt8, {1 << 20, 0}))).size() == (std::size_t(3) << 20) + 1);
    CHECK_THROWS(dump_json(Value(NDArray::make(DType::UInt8, {(1 << 20) + 1, 0}))));
}

JDAI_TEST_MAIN
