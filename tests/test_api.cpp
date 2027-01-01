// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// The one-call interface: format detection by name and by content, and load/save round trips.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
    #include <dirent.h>
    #include <signal.h>
    #include <sys/resource.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

#include "check.hpp"
#include "jdai/jdai.hpp"
#include "jdai/stream.hpp"

using namespace jdai;

namespace {

Format sniff(const std::string& s) {
    return format_of_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
}

} // namespace

TEST(names) {
    CHECK(format_of_path("a/b.JSON") == Format::JSON);
    CHECK(format_of_path("x.jnii") == Format::JSON);
    CHECK(format_of_path("x.bjd") == Format::BJData);
    CHECK(format_of_path("x.pmat") == Format::BJData);
    CHECK(format_of_path("x.ubj") == Format::UBJSON);
    CHECK(format_of_path("x.msgpack") == Format::MessagePack);
    CHECK(format_of_path("dir.json/file") == Format::Auto);
    CHECK(format_of_path("noext") == Format::Auto);
    Format f;
    CHECK(format_from_name("BJData", f) && f == Format::BJData);
    CHECK(!format_from_name("xml", f));
    CHECK(std::string(format_name(Format::MessagePack)) == "msgpack");
}

TEST(sniffing_nan_text) {
    // NaN and Infinity, which JSON writers emit, start with the BJData markers N and I
    for (const char* t : {
                "[NaN, 1]", "[Infinity]", "[[NaN]]", "NaN", "{\"a\":NaN}", "[NaN]", "[1,NaN]", "[NaN\n]"
            }) {
        CHECK(sniff(t) == Format::JSON);
    }

    Value v = load_bytes(reinterpret_cast<const std::uint8_t*>("[NaN, 1, Infinity]"), 18);
    CHECK(std::isnan(v[0].get<double>()) && v[1].get<double>() == 1 && std::isinf(v[2].get<double>()));

    // BJData that starts with the no-op marker or the int16 marker stays BJData
    CHECK(sniff(std::string("[NU\x01]", 5)) == Format::BJData);
    CHECK(sniff(std::string("[I\x01\x00]", 5)) == Format::BJData);
}

TEST(sniffing_yaml) {
    // YAML by its bytes: directives, document markers, comments, block lists, block mappings,
    // flow collections of plain scalars; with a byte-order mark, text (JSON or YAML)
    CHECK(sniff("a: 1\n") == Format::YAML);
    CHECK(sniff("  name: x\n  n: 2\n") == Format::YAML);
    CHECK(sniff("\"a b\": 1\n") == Format::YAML);
    CHECK(sniff("t: 12:30\n") == Format::YAML);
    CHECK(sniff("---\na: 1\n") == Format::YAML);
    CHECK(sniff("%YAML 1.2\n---\n[1]\n") == Format::YAML);
    CHECK(sniff("# a comment\na: 1\n") == Format::YAML);
    CHECK(sniff("- 1\n- 2\n") == Format::YAML);
    CHECK(sniff("-\n  a: 1\n") == Format::YAML);
    CHECK(sniff("{a: 1, b: [x, y]}") == Format::YAML);
    CHECK(sniff("[a, b]") == Format::YAML);
    CHECK(sniff("[[x, 1]]") == Format::YAML);
    CHECK(sniff("\xef\xbb\xbf" "a: 1\n") == Format::YAML);
    CHECK(sniff("\xef\xbb\xbf" "{\"a\":1}") == Format::JSON);
    CHECK(sniff("\xef\xbb\xbf" "[1,2]") == Format::JSON);
    CHECK(sniff("\xef\xbb\xbf" "true") == Format::JSON);
    // still JSON, BJData and MessagePack
    CHECK(sniff("{\"a\": 1}") == Format::JSON);
    CHECK(sniff("[1, 2]") == Format::JSON);
    CHECK(sniff("-1.5") == Format::JSON);
    CHECK(sniff("\"a: b\"") == Format::JSON);
    CHECK(sniff("null") == Format::JSON);
    CHECK(sniff(std::string("{U\x01" "aU\x01}", 6)) == Format::BJData);
    CHECK(sniff(std::string("{i\x01" "ai\x02}", 6)) == Format::BJData);
    CHECK(sniff(std::string("{$U#U\x01U\x01a\x05", 10)) == Format::BJData);
    CHECK(sniff(std::string("{NNNU\x01" "aU\x01}", 9)) == Format::BJData);      // aligned: no-op padding
    CHECK(sniff(std::string("[$U#U\x02\x01\x02", 7)) == Format::BJData);
    CHECK(sniff(std::string("[SU\x02a:]", 7)) == Format::BJData);
    CHECK(sniff(std::string("SU\x04" "a: b", 7)) == Format::BJData);
    CHECK(sniff(std::string("\x81\xa1" "a\xa3: x", 7)) == Format::MessagePack);

    // and loaded as YAML, from bytes and from a file with no known extension
    const std::string doc = "\xef\xbb\xbf# settings\nname: jdai\nlist:\n  - 1\n  - 2\n";
    const Value v = load_bytes(reinterpret_cast<const std::uint8_t*>(doc.data()), doc.size());
    CHECK(v["name"].str() == "jdai" && v["list"].size() == 2);
    const std::string path = std::string(JDAI_TEST_OUT) + "/sniff_yaml.cfg";
    {
        std::ofstream f(path.c_str(), std::ios::binary);
        f << doc;
    }
    CHECK(load(path)["name"].str() == "jdai");
    std::remove(path.c_str());
}

TEST(byte_stream_all_formats) {
    // an explicit _ByteStream_ of bytes is written as its payload (Base64 text in JSON and YAML,
    // a byte array in BJData, UBJSON and MessagePack), never annotated, and reads back as bytes
    NDArray u8 = NDArray::make(DType::UInt8, {5});
    const unsigned char bytes[] = {0, 1, 0x7f, 0x80, 0xff};
    std::memcpy(u8.buf.data, bytes, 5);
    Value v = Value::object();
    v["b"] = Value::object();
    v["b"]["_ByteStream_"] = Value(u8);
    v["n"] = Value(3);
    Value one = Value::object();
    one["_ByteStream_"] = Value(u8);
    v["list"] = Value::array({one, one});

    const Format fmts[] = {Format::BJData, Format::JSON, Format::YAML, Format::UBJSON, Format::MessagePack};

    for (const Format f : fmts) {
        for (int threads = 1; threads <= 4; threads += 3) {
            set_threads(threads);           // the parallel encoder collects the same arrays
            SaveOptions so;
            so.format = f;
            const std::string s = save_bytes(v, so);
            LoadOptions lo;
            lo.format = f;
            Value back;

            try {
                back = load_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), lo);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "  %s: %s\n", format_name(f), e.what());
                CHECK(false);
                continue;
            }

            const Value* bs[] = {&back["b"], &back["list"].array_items()[0], &back["list"].array_items()[1]};

            for (const Value* b : bs) {
                CHECK(b->is_ndarray() && b->nd().dtype == DType::Byte && b->nd().numel() == 5 && std::memcmp(b->nd().bytes(), bytes, 5) == 0);
            }

            CHECK(back["n"].as_int64() == 3);

            if (f == Format::JSON) {
                CHECK(s.find("\"_ByteStream_\":\"AAF/gP8=\"") != std::string::npos);
            }
        }
    }

    set_threads(0);

    // as jdai 0.2.0 wrote it: the payload annotated
    const char* const old[] = {"{\"b\":{\"_ByteStream_\":{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[3],\"_ArrayData_\":[97,98,99]}}}",
                               "{\"b\":{\"_ByteStream_\":{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,3],"
                               "\"_ArrayZipData_\":\"eJxLTEoGAAJNASc=\"}}}"
                              };

    for (const char* s : old) {
        const Value b = load_bytes(reinterpret_cast<const std::uint8_t*>(s), std::strlen(s))["b"];
        CHECK(b.is_ndarray() && b.nd().dtype == DType::Byte && b.nd().numel() == 3 && std::memcmp(b.nd().bytes(), "abc", 3) == 0);
    }

    const std::string ub = std::string("{U\x01" "b{U\x0c_ByteStream_{U\x0b_ArrayType_SU\x05uint8U\x0b_ArraySize_[$U#U\x01\x03U\x0b_ArrayData_[$U#U\x03" "abc}}}", 86);
    LoadOptions lo;
    lo.format = Format::UBJSON;
    const Value b = load_bytes(reinterpret_cast<const std::uint8_t*>(ub.data()), ub.size(), lo)["b"];
    CHECK(b.is_ndarray() && b.nd().dtype == DType::Byte && b.nd().numel() == 3 && std::memcmp(b.nd().bytes(), "abc", 3) == 0);
}

TEST(byte_arrays_all_formats) {
    // bytes are annotated as _ArrayType_ "byte" (the spec's alias) where the format has no byte
    // type, plain or compressed, and read back as bytes; BJData keeps its [$B
    NDArray b = NDArray::make(DType::Byte, {600});

    for (std::size_t k = 0; k < 600; ++k) {
        b.buf.data[k] = static_cast<std::uint8_t>(k * 7);
    }

    Value v = Value::object();
    v["b"] = Value(b);
    const Format fmts[] = {Format::BJData, Format::JSON, Format::YAML, Format::UBJSON, Format::MessagePack};

    for (const Format f : fmts) {
        for (int z = 0; z < 2; ++z) {
            SaveOptions so;
            so.format = f;

            if (z) {
                so.jdata.compression = "zlib";
            }

            const std::string s = save_bytes(v, so);
            LoadOptions lo;
            lo.format = f;
            const Value back = load_bytes(reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), lo)["b"];
            const bool ok = back.is_ndarray() && back.nd().dtype == DType::Byte && back.nd().numel() == 600 && std::memcmp(back.nd().bytes(), b.bytes(), 600) == 0;

            if (!ok) {
                std::fprintf(stderr, "  %s%s\n", format_name(f), z ? " zlib" : "");
            }

            CHECK(ok);

            if (f == Format::JSON) {
                CHECK(s.find("\"_ArrayType_\":\"byte\"") != std::string::npos);
            }
        }
    }

    // "byte" as written by other writers, plain and compressed (zlib of "abc")
    const char* const docs[] = {"{\"_ArrayType_\":\"byte\",\"_ArraySize_\":[3],\"_ArrayData_\":[97,98,99]}",
                                "{\"_ArrayType_\":\"byte\",\"_ArraySize_\":[1,3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,3],"
                                "\"_ArrayZipData_\":\"eJxLTEoGAAJNASc=\"}"
                               };

    for (const char* d : docs) {
        const Value x = load_bytes(reinterpret_cast<const std::uint8_t*>(d), std::strlen(d));
        CHECK(x.is_ndarray() && x.nd().dtype == DType::Byte && x.nd().numel() == 3 && std::memcmp(x.nd().bytes(), "abc", 3) == 0);
    }

    DType t;
    CHECK(dtype_from_name("byte", t) && t == DType::Byte);
}

TEST(sniffing) {
    // every corpus file by its content alone
    const std::string bj = jdtest::refdir() + "led-bjdata/bjdata/";
    const char* const names[] = {"int", "uint64", "row", "col", "matrix", "nd", "floats", "single", "special", "logical", "complex", "text",
                                 "charmat", "cell", "struct", "soa_col", "soa_row", "soa_dict", "soa_fixed", "soa_offset", "soa_nested",
                                 "soa_nd", "map", "compressed", "empty"
                                };

    for (const char* n : names) {
        const Format b = sniff(read_file(bj + n + ".bjd"));
        const Format j = sniff(read_file(bj + n + ".json"));

        if (b != Format::BJData || j != Format::JSON) {
            std::fprintf(stderr, "  %s: %s / %s\n", n, format_name(b), format_name(j));
            CHECK(false);
        }
    }

    const std::string mp = jdtest::refdir() + "python-msgpack/msgpack/";
    const char* const mnames[] = {"map", "nested", "mixed", "bigarray", "bigmap", "strings", "bools"};

    for (const char* n : mnames) {
        CHECK(sniff(read_file(mp + n + ".msgpack")) == Format::MessagePack);
    }

    CHECK(sniff("  [ 1 ]") == Format::JSON);
    CHECK(sniff("[[1,2],[3]]") == Format::JSON);
    CHECK(sniff("[[\"a\"]]") == Format::JSON);
    CHECK(sniff("[[U\x01]]") == Format::BJData);
    CHECK(sniff("[{\"a\":1}]") == Format::JSON);
    CHECK(sniff("[{U\x01" "aT}]") == Format::BJData);
    CHECK(sniff("{}") == Format::JSON);
    CHECK(sniff("\xEF\xBB\xBF{}") == Format::JSON);
    CHECK(sniff("Z") == Format::BJData);
    CHECK(sniff("D\x00\x00\x00\x00\x00\x00\xf0\x3f") == Format::BJData);
}

TEST(load_save) {
    Value v;
    v["text"] = "\xe4\xb8\x96\xe7\x95\x8c";
    v["nan"] = std::nan("");
    v["inf"] = -HUGE_VAL;
    v["u64"] = Value::uinteger(1234567890123ULL);
    NDArray m = NDArray::make(DType::Int16, {3, 4}, Order::ColMajor);

    for (int k = 0; k < 12; ++k) {
        m.mutable_data<std::int16_t>()[k] = static_cast<std::int16_t>(k * 100 - 600);
    }

    v["matrix"] = m;
    NDArray c = NDArray::make(DType::Double, {2}, Order::RowMajor, true);
    const double cv[] = {1, 2, 3, 4};
    std::memcpy(c.mutable_bytes(), cv, sizeof(cv));
    v["complex"] = c;
    NDArray b = NDArray::make(DType::Bool, {5});

    for (int k = 0; k < 5; ++k) {
        b.mutable_bytes()[k] = static_cast<std::uint8_t>(k & 1);
    }

    v["bools"] = b;
    NDArray big = NDArray::make(DType::Single, {50, 40});

    for (int k = 0; k < 2000; ++k) {
        big.mutable_data<float>()[k] = static_cast<float>(k % 31);
    }

    v["big"] = big;
    Value recs = Value::array();

    for (int k = 0; k < 3; ++k) {
        Value r;
        r["id"] = Value::integer(k, DType::Int32);
        r["name"] = std::string(1, static_cast<char>('a' + k));
        recs.push_back(r);
    }

    v["records"] = recs;

    const char* const exts[] = {".bjd", ".json", ".ubj", ".msgpack"};
    const char* const zips[] = {"", "zlib", "lzma", "zstd"};

    for (const char* ext : exts) {
        for (const char* z : zips) {
            if (*z && !codec::has_method(z)) {
                continue;                   // a codec this build leaves out
            }

            SaveOptions so;
            so.jdata.compression = z;
            const std::string path = std::string(JDAI_TEST_OUT) + "/test_api_out" + ext;
            save(path, v, so);
            const Value back = load(path);

            for (std::size_t k = 0; k < v.members().size(); ++k) {
                const std::string& key = v.members()[k].first;
                const Value* g = back.find(key);
                bool same = g && *g == v.members()[k].second;

                // MessagePack keeps no float32 for NaN..., JSON has no uint64 type for small values
                if (!same && g && (key == "u64") && g->as_uint64() == 1234567890123ULL) {
                    same = true;
                }

                if (!same && g && key == "records") {
                    // ids read back as the integer type of their encoding
                    same = g->size() == 3 && g->array_items()[2].find("id")->as_int64() == 2 && g->array_items()[2].find("name")->str() == "c";
                }

                if (!same && g && key == "bools" && !g->is_ndarray()) {
                    same = false;
                }

                if (!same) {
                    std::fprintf(stderr, "  %s with '%s': member %s differs\n", ext, z, key.c_str());
                    CHECK(false);
                }
            }

            std::remove(path.c_str());
        }
    }

    // bytes, with the format sniffed
    const std::string bytes = save_bytes(v);
    CHECK(load_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()) == v);
    SaveOptions js;
    js.format = Format::JSON;
    const std::string text = save_bytes(v, js);
    CHECK(text.find("\"_NaN_\"") != std::string::npos);
    CHECK(load_bytes(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()).find("matrix")->nd().dims ==
          std::vector<std::uint64_t>({3, 4}));

    // raw: annotations kept as they are
    LoadOptions raw;
    raw.decode = false;
    const Value r = load_bytes(reinterpret_cast<const std::uint8_t*>(text.data()), text.size(), raw);
    CHECK(r.find("matrix")->is_object() && r.find("nan")->is_string());
}

TEST(threads) {
    // many arrays encode and decode side by side: the bytes do not depend on the thread count
    Value doc;

    for (int a = 0; a < 40; ++a) {
        NDArray x = NDArray::make(a % 3 ? DType::Single : DType::Int16, {64, 33 + static_cast<std::uint64_t>(a)}, a % 2 ? Order::ColMajor : Order::RowMajor);

        for (std::size_t k = 0; k < x.nbytes(); ++k) {
            x.mutable_bytes()[k] = static_cast<std::uint8_t>((k * 7 + static_cast<std::size_t>(a)) % 61);
        }

        doc["a" + std::to_string(a)] = x;
    }

    const char* const zips[] = {"zlib", "zstd", "lz4"};

    for (const char* z : zips) {
        if (!codec::has_method(z)) {
            continue;                       // a codec this build leaves out
        }

        SaveOptions so;
        so.jdata.compression = z;
        so.jdata.compress_min = 100;
        set_threads(1);
        const std::string one = save_bytes(doc, so);
        const Value back1 = load_bytes(reinterpret_cast<const std::uint8_t*>(one.data()), one.size());
        set_threads(16);
        const std::string many = save_bytes(doc, so);
        const Value back16 = load_bytes(reinterpret_cast<const std::uint8_t*>(many.data()), many.size());
        set_threads(3);
        CHECK(save_bytes(doc, so) == one);
        CHECK(many == one);
        CHECK(back1 == doc && back16 == doc);
    }

    // an error in one of the parallel decodes reaches the caller
    Value bad = jdata_encode(doc, EncodeOptions());
    Value broken;
    broken["_ArrayType_"] = "double";
    broken["_ArraySize_"] = parse_json("[5]");
    broken["_ArrayData_"] = parse_json("[1,2]");
    bad["a7"] = broken;
    set_threads(8);
    CHECK_THROWS(jdata_decode(bad));
    set_threads(0);
    CHECK(threads() >= 1);
}

namespace {

/** @brief A file loaded into a builder, as one value (several roots: a list, as the Value loaders give) */
Value built(const std::uint8_t* p, std::size_t n, const LoadOptions& o) {
    ValueBuilder vb;
    load_bytes(p, n, vb, o);
    CHECK(vb.complete());
    std::vector<Value>& r = vb.roots();
    return r.size() == 1 ? r[0] : Value::array(std::vector<Value>(r));
}

bool same_both_ways(const std::string& bytes, const LoadOptions& o) {
    const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(bytes.data());
    const Value a = load_bytes(p, bytes.size(), o), b = built(p, bytes.size(), o);

    if (!(a == b)) {
        std::fprintf(stderr, "  builder and Value loads differ: %s vs %s\n", dump_json(a).substr(0, 200).c_str(), dump_json(b).substr(0, 200).c_str());
        return false;
    }

    return true;
}

} // namespace

TEST(builder_same_as_value) {
    // the reference corpus, decoded and not
    const std::string dir = std::string(JDAI_TEST_DIR) + "/reference/led-bjdata/bjdata/";
    const char* const names[] = {"cell", "charmat", "col", "complex", "compressed", "empty", "floats", "int", "logical", "map",
                                 "matrix", "nd", "row", "single", "soa_col", "soa_dict", "soa_fixed", "soa_nd", "soa_nested",
                                 "soa_offset", "soa_row", "special", "struct", "text", "uint64"
                                };

    for (const char* nm : names) {
        for (const char* ext : {
                    ".bjd", ".json"
                }) {
            const std::string bytes = read_file(dir + nm + ext);

            for (int dec = 0; dec < 2; ++dec) {
                LoadOptions o;
                o.decode = dec != 0;

                if (!same_both_ways(bytes, o)) {
                    std::fprintf(stderr, "  in %s%s (decode %d)\n", nm, ext, dec);
                    CHECK(false);
                }
            }
        }
    }

    // annotations (first member a keyword, or not), special strings, an enumeration, several roots,
    // escapes, empty containers, a column-major order asked for
    const char* const docs[] = {
        "{\"a\":{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2,3],\"_ArrayData_\":[1,2,3,4,5,6]},\"b\":\"_NaN_\",\"c\":[\"-_Inf_\",{}]}",
        "{\"e\":{\"x0x5F_EnumKey_\":[\"lo\",\"hi\"],\"x0x5F_EnumValue_\":[1,2,2,0]},\"s\":\"a\\\"b\\u00e9\",\"k\\n\":[]}",
        "[1,2,3]{\"x\":[{\"y\":null}]} [true,false]",
        "{\"z\":{\"_ByteStream_\":\"AAEC\"}}",
        // the _DataInfo_ metadata node first (as the specification puts it): before an annotation,
        // before ordinary members, alone, holding an annotation, with jsonlab's prefixes
        "{\"t\":{\"_DataInfo_\":{\"Class\":\"x\"},\"_ArrayType_\":\"single\",\"_ArraySize_\":[2],\"_ArrayData_\":[1,2]},"
        "\"m\":{\"_DataInfo_\":{\"Author\":\"q\"},\"a\":1},\"o\":{\"_DataInfo_\":[1,{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[1],"
        "\"_ArrayData_\":[7]}]},\"s\":{\"x0x5F_DataInfo_\":5,\"x0x5F_ArrayType_\":\"uint8\",\"x0x5F_ArraySize_\":[1],"
        "\"x0x5F_ArrayData_\":[3]},\"l\":[{\"_DataInfo_\":{},\"_ArrayType_\":\"int8\",\"_ArraySize_\":[1],\"_ArrayData_\":[-1]}]}"
    };

    for (const char* d : docs) {
        for (int dec = 0; dec < 2; ++dec) {
            LoadOptions o;
            o.decode = dec != 0;
            o.json.integers = dec != 0;
            CHECK(same_both_ways(d, o));
        }
    }

    // the one difference: keywords after an ordinary first member are not an annotation to a builder
    // (JData writers put them first); the Value decoder looks at every member
    const std::string late = "{\"name\":\"x\",\"_ArrayType_\":\"double\",\"_ArraySize_\":[1],\"_ArrayData_\":[1]}";
    const Value lb = built(reinterpret_cast<const std::uint8_t*>(late.data()), late.size(), LoadOptions());
    CHECK(lb.is_object() && lb.find("name") && lb.find("_ArrayData_"));

    // but an annotation with its _DataInfo_ metadata first is one (pyjdata writes torch tensors so)
    const std::string info = "{\"_DataInfo_\":{\"PythonClass\":\"torch.Tensor\"},\"_ArrayType_\":\"single\",\"_ArraySize_\":[2,3],"
                             "\"_ArrayData_\":[0,1,2,3,4,5]}";
    const Value ib = built(reinterpret_cast<const std::uint8_t*>(info.data()), info.size(), LoadOptions());
    CHECK(ib.is_ndarray() && ib.nd().dims == std::vector<std::uint64_t>({2, 3}) && ib.nd().dtype == DType::Single);

    // BJData with typed N-D arrays, records, an inline table, a value moved by an update; UBJSON
    Value v = Value::object();
    NDArray a = NDArray::make(DType::Int16, {3, 4}, Order::ColMajor);

    for (int k = 0; k < 12; ++k) {
        a.mutable_data<std::int16_t>()[k] = static_cast<std::int16_t>(k);
    }

    v["nd"] = Value(a);
    v["recs"] = parse_json("[{\"i\":1,\"f\":1.5},{\"i\":2,\"f\":2.5},{\"i\":3,\"f\":3.5}]");
    v["words"] = parse_json("[\"x\",\"y\",\"x\",\"x\",\"y\",\"x\",\"y\",\"x\",\"x\",\"y\",\"x\",\"y\",\"x\",\"x\",\"y\",\"x\",\"y\"]");

    for (int fmt = 0; fmt < 3; ++fmt) {
        SaveOptions so;
        so.format = fmt == 0 ? Format::BJData : fmt == 1 ? Format::UBJSON : Format::JSON;
        so.jdata.compression = "zlib";
        so.jdata.compress_min = 4;
        const std::string bytes = save_bytes(v, so);
        LoadOptions o;
        o.format = so.format;
        CHECK(same_both_ways(bytes, o));
        o.jdata.order = DecodeOptions::RowMajor;
        CHECK(same_both_ways(bytes, o));
    }

    const std::string path = std::string(JDAI_TEST_OUT) + "/builder_table.pmat";
    save(path, v);
    update(path, "words", Value(std::string(500, 'w')));     // moved after the document
    const std::string tb = read_file(path);
    CHECK(same_both_ways(tb, LoadOptions()));
    std::remove(path.c_str());
}

TEST(file_io_paths) {
    const std::string dir = std::string(JDAI_TEST_OUT) + "/";
    // an empty file is not mapped but read: no document in it
    const std::string empty = dir + "io_empty.json";
    {
        std::FILE* f = std::fopen(empty.c_str(), "wb");
        std::fclose(f);
    }
    CHECK_THROWS(load(empty));
    std::remove(empty.c_str());
    // missing files and folders
    CHECK_THROWS(load(dir + "io_no_such_file.json"));
    CHECK_THROWS(load(dir + "io_no_such_file.yaml"));
    CHECK_THROWS(save(Value(1), dir + "io_no_such_dir/x.json"));
#ifndef _WIN32
    // a folder: opened, but neither mapped nor read
    const std::string sub = dir + "io_dir.json";
    ::mkdir(sub.c_str(), 0700);
    CHECK_THROWS(load(sub));
    CHECK_THROWS(load(dir + "io_dir.json/../io_dir.json"));
    ::rmdir(sub.c_str());
    // a pipe has no size: read in pieces until its writer closes it
    const std::string fifo = dir + "io_fifo.json";
    std::remove(fifo.c_str());

    if (::mkfifo(fifo.c_str(), 0600) == 0) {
        std::string big = "[";

        for (int k = 0; k < 30000; ++k) {
            big += std::to_string(k) + (k + 1 < 30000 ? "," : "]");
        }

        std::thread writer([&]() {
            std::FILE* f = std::fopen(fifo.c_str(), "wb");
            std::fwrite(big.data(), 1, big.size(), f);
            std::fclose(f);
        });
        const Value v = load(fifo);
        writer.join();
        CHECK(v.size() == 30000 && v[29999].as_int64() == 29999);
        std::remove(fifo.c_str());
    }

    // a device that is always full: the write fails
    if (::access("/dev/full", W_OK) == 0) {
        SaveOptions so;
        so.format = Format::JSON;
        CHECK_THROWS(save(Value(std::string(1 << 17, 'x')), "/dev/full", so));
    }

#endif
}

#ifndef _WIN32

namespace {

/** @brief The names in a folder (without . and ..) */
std::size_t count_files(const std::string& dir) {
    std::size_t n = 0;

    if (DIR* d = ::opendir(dir.c_str())) {
        while (const dirent* e = ::readdir(d)) {
            n += e->d_name[0] != '.';
        }

        ::closedir(d);
    }

    return n;
}

Value ramp_doc(std::size_t n, double first) {
    NDArray a = NDArray::make(DType::Double, {n});
    double* x = a.mutable_data<double>();

    for (std::size_t k = 0; k < n; ++k) {
        x[k] = first + static_cast<double>(k);
    }

    Value v = Value::object();
    v["x"] = Value(a);
    return v;
}

bool is_ramp_doc(const Value& v, std::size_t n, double first) {
    const NDArray& a = v["x"].nd();

    if (a.dims.size() != 1 || a.dims[0] != n) {
        return false;
    }

    const std::size_t at[] = {0, n / 2, n - 1};

    for (std::size_t k = 0; k < 3; ++k) {
        double x;
        std::memcpy(&x, a.bytes() + at[k] * sizeof(x), sizeof(x));      // (a view may not be aligned)

        if (x != first + static_cast<double>(at[k])) {
            return false;
        }
    }

    return true;
}

} // namespace

TEST(save_over_its_own_views) {
    const std::string dir = std::string(JDAI_TEST_OUT) + "/io_replace";
    ::mkdir(dir.c_str(), 0700);
    const std::string path = dir + "/v.pmat", link = dir + "/l.pmat", hard = dir + "/h.pmat";
    const std::size_t n = 200000;
    LoadOptions view;
    view.binary.zero_copy = true;

    for (int kind = 0; kind < 4; ++kind) {
        // 0: a file, 1: through a symbolic link, 2: a file with a second name, 3: in a folder that takes no new files
        std::remove(path.c_str());
        std::remove(link.c_str());
        std::remove(hard.c_str());
        save(path, ramp_doc(n, 5));
        ::chmod(path.c_str(), 0640);

        if (kind == 1) {
            CHECK(::symlink("v.pmat", link.c_str()) == 0);
        } else if (kind == 2) {
            CHECK(::link(path.c_str(), hard.c_str()) == 0);
        } else if (kind == 3) {
            ::chmod(dir.c_str(), 0500);
        }

        {
            const Value v = load(path, view);
            save(kind == 1 ? link : path, v);
            CHECK(is_ramp_doc(v, n, 5));        // the views are still readable
        }

        ::chmod(dir.c_str(), 0700);
        CHECK(is_ramp_doc(load(path), n, 5));
        struct stat st;
        CHECK(::stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0640);

        if (kind == 1) {
            CHECK(::lstat(link.c_str(), &st) == 0 && S_ISLNK(st.st_mode));
        } else if (kind == 2) {
            save(path, ramp_doc(n, 7));
            CHECK(is_ramp_doc(load(hard), n, 7));   // both names still name one file
        }

        CHECK(count_files(dir) == (kind == 1 || kind == 2 ? 2u : 1u));
    }

    // a file that may not be written is not replaced either
    ::chmod(path.c_str(), 0400);

    if (::access(path.c_str(), W_OK) != 0) {
        CHECK_THROWS(save(path, ramp_doc(10, 0)));
        CHECK(is_ramp_doc(load(path), n, 5));
    }

    ::chmod(path.c_str(), 0600);
    // a save that fails half way (files limited to 64 KiB) leaves the old file, and nothing else
    struct rlimit was, small;
    ::getrlimit(RLIMIT_FSIZE, &was);
    small = was;
    small.rlim_cur = 1 << 16;
    void (*handler)(int) = ::signal(SIGXFSZ, SIG_IGN);
    ::setrlimit(RLIMIT_FSIZE, &small);
    bool failed = false;

    try {
        save(path, ramp_doc(n, 9));
    } catch (const Error&) {
        failed = true;
    }

    ::setrlimit(RLIMIT_FSIZE, &was);
    ::signal(SIGXFSZ, handler);
    CHECK(failed);
    CHECK(is_ramp_doc(load(path), n, 5));
    CHECK(count_files(dir) == 1);
    std::remove(path.c_str());
    std::remove(link.c_str());
    std::remove(hard.c_str());
    ::rmdir(dir.c_str());
}

TEST(save_large_files) {
    // large enough to be written by several threads (on ext4 and XFS: see fill_mapped in fileio.cpp)
    const std::string dir = std::string(JDAI_TEST_OUT) + "/io_large";
    ::mkdir(dir.c_str(), 0700);
    const std::string path = dir + "/v.pmat";
    const std::size_t n = 3000000;
    const int threads0 = threads();
    const mode_t mask = ::umask(027);
    LoadOptions view;
    view.binary.zero_copy = true;
    std::string one;

    for (int t = 1; t <= 4; t += 3) {
        set_threads(t);
        std::remove(path.c_str());
        save(path, ramp_doc(n, 5));
        struct stat st;
        CHECK(::stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0640);
        CHECK(static_cast<std::size_t>(st.st_size) > n * 8);
        const std::string bytes = read_file(path);

        if (t == 1) {
            one = bytes;
        } else {
            CHECK(bytes == one);
        }

        const Value v = load(path, view);
        save(path, v);                              // over its own views
        CHECK(is_ramp_doc(v, n, 5));
        CHECK(is_ramp_doc(load(path), n, 5));
        CHECK(count_files(dir) == 1);
    }

    // no room for it: an error, and the old file stays
    struct rlimit was, small;
    ::getrlimit(RLIMIT_FSIZE, &was);
    small = was;
    small.rlim_cur = 1 << 24;
    void (*handler)(int) = ::signal(SIGXFSZ, SIG_IGN);
    ::setrlimit(RLIMIT_FSIZE, &small);
    int failed = 0;

    try {
        save(path, ramp_doc(n, 9));
    } catch (const Error&) {
        ++failed;
    }

    ::setrlimit(RLIMIT_FSIZE, &was);
    ::signal(SIGXFSZ, handler);
    CHECK(failed == 1);
    CHECK(is_ramp_doc(load(path), n, 5));
    CHECK(count_files(dir) == 1);
    std::remove(path.c_str());
    ::rmdir(dir.c_str());
    ::umask(mask);
    set_threads(threads0);
}

#endif

namespace {

/** @brief A document loaded through a DecodingBuilder from memory that is overwritten and freed right after */
Value load_then_drop(const std::string& doc) {
    std::vector<std::uint8_t>* in = new std::vector<std::uint8_t>(doc.begin(), doc.end());
    ValueBuilder vb;
    LoadOptions o;
    o.format = Format::BJData;
    load_bytes(in->data(), in->size(), vb, o);
    std::fill(in->begin(), in->end(), std::uint8_t(0xEE));
    delete in;
    return vb.roots().at(0);
}

/** @brief The same through a Value; keys: the members to load (all) */
Value value_then_drop(const std::string& doc, const std::vector<std::string>& keys = std::vector<std::string>()) {
    std::vector<std::uint8_t>* in = new std::vector<std::uint8_t>(doc.begin(), doc.end());
    LoadOptions o;
    o.format = Format::BJData;
    o.keys = keys;
    const Value v = load_bytes(in->data(), in->size(), o);
    std::fill(in->begin(), in->end(), std::uint8_t(0xEE));
    delete in;
    return v;
}

NDArray ramp(std::uint64_t n) {
    NDArray a = NDArray::make(DType::Double, {n});

    for (std::uint64_t k = 0; k < n; ++k) {
        reinterpret_cast<double*>(a.buf.data)[k] = 0.5 * static_cast<double>(k % 1000);
    }

    return a;
}

} // namespace

// compressed payloads are decoded in the input, without a copy: nothing of the result may still be in it
TEST(payloads_are_not_kept) {
    const NDArray a = ramp(1 << 18);

    for (const char* c : {
                "zstd", "zlib", "lz4"
            }) {
        for (int chunks = 0; chunks < 2; ++chunks) {
            EncodeOptions e;
            e.compression = c;
            e.shuffle = -1;
            e.block_bytes = chunks ? e.block_bytes : 0;
            const Value doc = Value::object({{"a", Value(a)}, {"l", Value::array({Value(a), Value(1)})}});
            const Value r = load_then_drop(dump_bjdata(jdata_encode(doc, e)));
            CHECK(r["a"].nd().nbytes() == a.nbytes() && std::memcmp(r["a"].nd().bytes(), a.bytes(), a.nbytes()) == 0);
            CHECK(std::memcmp(r["l"].array_items()[0].nd().bytes(), a.bytes(), a.nbytes()) == 0);
            const Value v = value_then_drop(dump_bjdata(jdata_encode(doc, e)));
            CHECK(std::memcmp(v["a"].nd().bytes(), a.bytes(), a.nbytes()) == 0);
            CHECK(std::memcmp(v["l"].array_items()[0].nd().bytes(), a.bytes(), a.nbytes()) == 0);
            const Value k = value_then_drop(dump_bjdata(jdata_encode(doc, e)), {"a"});
            CHECK(std::memcmp((k.is_object() ? k["a"] : k).nd().bytes(), a.bytes(), a.nbytes()) == 0);
        }
    }

    // payloads no annotation uses stay in the result, as copies
    NDArray z = NDArray::make(DType::UInt8, {100});
    std::memset(z.buf.data, 7, 100);
    const Value zip(z), list = Value::array({zip, zip});
    const auto kept = [&](const Value & v) {
        bool ok = v.is_ndarray() && v.nd().nbytes() == 100;

        for (std::size_t k = 0; ok && k < 100; ++k) {
            ok = v.nd().bytes()[k] == 7;
        }

        return ok;
    };

    for (int tree = 0; tree < 2; ++tree) {
        const auto load = [&](const Value & v) {
            return tree ? value_then_drop(dump_bjdata(v)) : load_then_drop(dump_bjdata(v));
        };
        const Value lone = load(Value::object({{"x", Value(1)}, {"_ArrayZipData_", zip}}));
        CHECK(kept(lone["_ArrayZipData_"]));
        const Value first = load(Value::object({{"_ArrayZipData_", list}, {"x", Value(1)}}));
        CHECK(kept(first["_ArrayZipData_"].array_items()[1]));
        const Value deep = load(Value::object({{"y", Value::object({{"_ArrayZipData_", zip}})}, {"b", zip}}));
        CHECK(kept(deep["y"]["_ArrayZipData_"]));
        CHECK(kept(deep["b"]));
    }
}

// freed large arrays are reused: never two arrays in one buffer, nothing left of the old contents
TEST(buffer_cache) {
    set_buffer_cache(std::size_t(64) << 20);
    const std::uint64_t n = 1 << 20;        // 8 MiB
    std::uint8_t* p;
    {
        const NDArray a = NDArray::make(DType::Double, {n});
        p = a.buf.data;
        std::memset(p, 0xA5, a.nbytes());
    }
    const NDArray b = NDArray::make(DType::Double, {n}), c = NDArray::make(DType::Double, {n});
    CHECK(b.buf.data == p);
    CHECK(c.buf.data != p);
    CHECK((reinterpret_cast<std::uintptr_t>(c.buf.data) & 63) == 0);

    // decoded into buffers with old contents: every element is written
    EncodeOptions e;
    e.compression = "zstd";
    e.shuffle = -1;
    const NDArray a = ramp(n);
    const std::string doc = dump_bjdata(jdata_encode(Value::object({{"a", Value(a)}}), e));

    for (int k = 0; k < 3; ++k) {
        {
            const NDArray old = NDArray::make(DType::Double, {n});
            std::memset(old.buf.data, 0xA5, old.nbytes());
        }
        const Value r = load_then_drop(doc);
        CHECK(std::memcmp(r["a"].nd().bytes(), a.bytes(), a.nbytes()) == 0);
    }

    // from several threads, each checking its own arrays
    std::vector<std::thread> ts;
    std::atomic<int> wrong(0);

    for (int t = 0; t < 4; ++t) {
        ts.push_back(std::thread([t, &wrong]() {
            for (int k = 0; k < 20; ++k) {
                const NDArray x = NDArray::make(DType::UInt8, {static_cast<std::uint64_t>((4 + (t + k) % 5) << 20)});
                std::memset(x.buf.data, t + 1, x.nbytes());

                for (std::size_t j = 0; j < x.nbytes(); j += 4099) {
                    wrong += x.buf.data[j] != t + 1;
                }
            }
        }));
    }

    for (std::thread& t : ts) {
        t.join();
    }

    CHECK(wrong == 0);
    set_buffer_cache(0);                    // all freed, none kept
    set_buffer_cache(std::size_t(256) << 20);
}

TEST(stream_pieces) {
    // a long document kept in pieces: the same bytes from out(), append(), bytes() and save()
    for (int table = 0; table < 2; ++table) {
        SaveOptions o;
        o.format = Format::BJData;
        BjdataStream a(o, table != 0), b(o, table != 0);
        std::string big(std::size_t(3) << 20, 'x'), small(1000, 'y');
        const NDArray nd = NDArray::make(DType::UInt8, {std::uint64_t(100000)});
        std::memset(nd.buf.data, 7, nd.nbytes());
        std::vector<std::string> parts;
        parts.push_back("[");

        for (int k = 0; k < 2500; ++k) {
            parts.push_back(std::string("Su") + static_cast<char>(small.size() & 0xFF) + static_cast<char>(small.size() >> 8) + small);
        }

        parts.push_back(std::string("Sm") + std::string("\0\0\x30\0", 4) + big);

        for (std::size_t k = 0; k < parts.size(); ++k) {
            a.out() += parts[k];
            b.append(parts[k].data(), parts[k].size());
            CHECK(a.pos() == b.pos());

            if (k == 1300) {
                a.value(Value(nd));
                b.value(Value(nd));
            }
        }

        a.out() += "]";
        b.append("]", 1);
        const std::string x = a.bytes();
        std::string y;
        b.bytes([&](std::size_t n) {
            y.resize(n);
            return &y[0];
        });
        CHECK(x == y && x == b.bytes());
        b.save("test_api_stream.bjd");
        const Value v = load("test_api_stream.bjd");
        std::remove("test_api_stream.bjd");
        CHECK(v.size() == 2502 && v[2501].str() == big && v[0].str() == small && v[1300].nd().numel() == 100000);
    }
}

TEST(msgpack_builder_same_as_value) {
    Value v = Value::object();
    v.append("n", Value::array({Value(1), Value(-5), Value(300), Value(1.5), Value(), Value(true)}));
    v.append("t", Value(std::string(300, 'x')));
    v.append("o", Value::array({Value::object(), Value::array(), Value::array({Value::array({Value("a")})})}));
    v.append("a", Value(NDArray::make(DType::UInt8, {std::uint64_t(5)})));
    const std::string b = dump_msgpack(v), two = b + b;
    ValueBuilder one, both;
    parse_msgpack(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), one);
    CHECK(one.complete() && one.roots().size() == 1);
    CHECK(dump_msgpack(one.roots()[0]) == b);
    parse_msgpack(reinterpret_cast<const std::uint8_t*>(two.data()), two.size(), both);
    CHECK(both.roots().size() == 2 && dump_msgpack(both.roots()[1]) == b);

    for (std::size_t k = 0; k < b.size(); ++k) {
        ValueBuilder cut;
        CHECK_THROWS(parse_msgpack(reinterpret_cast<const std::uint8_t*>(b.data()), k, cut));
    }
}

JDAI_TEST_MAIN
