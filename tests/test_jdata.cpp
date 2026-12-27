// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// JData annotations: savebj's bytes reproduced from MATLAB-shaped values, the corpus decoded,
// compressed/shuffled/chunked/complex/sparse/char arrays, and round trips through BJData and JSON.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>

#include "check.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/codec.hpp"
#include "jdai/jdata.hpp"
#include "jdai/json.hpp"

using namespace jdai;

namespace {

std::string corpus(const std::string& name) {
    return read_file(jdtest::refdir() + "led-bjdata/bjdata/" + name);
}

Value parse(const std::string& s) {
    return parse_bjdata(reinterpret_cast<const std::uint8_t*>(s.data()), s.size());
}

template <typename T>
NDArray array(DType t, const std::vector<std::uint64_t>& dims, Order o, const std::vector<T>& v, bool complex = false) {
    NDArray a = NDArray::make(t, dims, o, complex);
    std::memcpy(a.mutable_bytes(), v.data(), a.nbytes());
    return a;
}

/** @brief A MATLAB value as savebj writes it (jdata_encode, then the compact writer) */
std::string savebj(const Value& v, const std::string& zip = "") {
    EncodeOptions e;
    e.compression = zip;
    e.annotate_bool = false;
    WriteOptions w;
    w.compact = true;
    w.typed_list_min = 0;
    w.keep_order = false;
    return dump_bjdata(jdata_encode(v, e), w);
}

} // namespace

TEST(savebj_bytes) {
    struct Case {
        const char* name;
        Value v;
        const char* zip;
    };
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::int16_t> nd(24);

    for (int k = 0; k < 24; ++k) {
        nd[k] = static_cast<std::int16_t>(k + 1);   // reshape(int16(1:24), 2, 3, 4): column-major
    }

    std::vector<std::uint8_t> zipped(1000);

    for (int k = 0; k < 1000; ++k) {
        zipped[k] = static_cast<std::uint8_t>(k % 7);   // reshape(uint8(mod(0:999, 7)), 10, 100)
    }

    const Case cases[] = {
        {"int", Value::integer(-5, DType::Int8), ""},
        {"uint64", Value::uinteger(18446744073709551615ULL, DType::UInt64), ""},
        {"row", array<double>(DType::Double, {3}, Order::RowMajor, {1, 2, 3}), ""},
        {"col", array<double>(DType::Double, {3, 1}, Order::ColMajor, {1, 2, 3}), ""},
        {"matrix", array<double>(DType::Double, {3, 2}, Order::ColMajor, {1, 3, 5, 2, 4, 6}), ""},
        {"nd", array<std::int16_t>(DType::Int16, {2, 3, 4}, Order::ColMajor, nd), ""},
        {"floats", array<double>(DType::Double, {4}, Order::RowMajor, {0.5, -1.25, 1e300, 3.141592653589793}), ""},
        {"single", array<float>(DType::Single, {2, 2}, Order::ColMajor, {1.5f, 3.5f, 2.5f, 4.5f}), ""},
        {"special", array<double>(DType::Double, {4}, Order::RowMajor, {nan, inf, -inf, 1}), ""},
        {"logical", array<std::uint8_t>(DType::Bool, {3}, Order::RowMajor, {1, 0, 1}), ""},
        {"complex", array<double>(DType::Double, {1, 2}, Order::ColMajor, {1, 2, 3, -4}, true), ""},
        {"compressed", array<std::uint8_t>(DType::UInt8, {10, 100}, Order::ColMajor, zipped), "zlib"},
    };

    for (const Case& c : cases) {
        const std::string want = corpus(std::string(c.name) + ".bjd");
        const std::string got = savebj(c.v, c.zip);

        if (*c.zip) {
            // the corpus came from an older version of the same deflater: the annotation must
            // match byte for byte, the payload by what it holds
            const std::size_t at = want.find("_ArrayZipData_");
            CHECK(at != std::string::npos && got.compare(0, at, want, 0, at) == 0);
            CHECK(jdata_decode(parse(got)) == jdata_decode(parse(want)));
            continue;
        }

        if (got != want) {
            std::fprintf(stderr, "  %s: %zu bytes vs savebj's %zu\n", c.name, got.size(), want.size());
            CHECK(false);
        }
    }
}

TEST(spec_codecs_and_bytestreams) {
    // "identity" and "base64": the payload's Base64 text in JSON (a "base64" payload encoded a
    // second time, as earlier jdai wrote it, also reads); "+_Inf_"; a _ByteStream_ as [$B and as H
    const char* once = "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2],\"_ArrayZipType_\":\"%s\",\"_ArrayZipSize_\":[1,2],\"_ArrayZipData_\":\"%s\"}";
    const char* forms[][2] = {{"identity", "AAAAAAAA8D8AAAAAAAAAQA=="}, {"base64", "QUFBQUFBQUE4RDhBQUFBQUFBQUFRQT09"}, {"base64", "AAAAAAAA8D8AAAAAAAAAQA=="}};

    for (std::size_t k = 0; k < 3; ++k) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), once, forms[k][0], forms[k][1]);
        const Value v = jdata_decode(parse_json(buf));
        CHECK(v.is_ndarray() && v.nd().numel() == 2 && v.nd().get(0) == 1.0 && v.nd().get(1) == 2.0);
    }

    const Value inf = jdata_decode(parse_json("{\"a\":\"+_Inf_\"}"));
    CHECK(std::isinf(inf["a"].as_double()) && inf["a"].as_double() > 0);
    const std::string b = std::string("{U\x0c_ByteStream_[$B#U\x03", 21) + std::string("\x00\x01\xff}", 4);
    const std::string h = std::string("{U\x0c_ByteStream_HU\x03", 18) + std::string("\x00\x01\xff}", 4);

    for (const std::string& raw : {
                b, h
            }) {
        const Value v = jdata_decode(parse(raw));
        CHECK(v.is_ndarray() && v.nd().numel() == 3 && v.nd().bytes()[0] == 0 && v.nd().bytes()[2] == 255);
    }

    CHECK(codec::decompress("identity", reinterpret_cast<const std::uint8_t*>("ab"), 2, codec::CodecOptions()).size() == 2);

    // writing: the base64 codec's text is the JSON string, once
    NDArray a = NDArray::make(DType::Double, std::vector<std::uint64_t>(1, 2));
    a.mutable_data<double>()[0] = 1;
    a.mutable_data<double>()[1] = 2;
    EncodeOptions e;
    e.compression = "base64";
    e.compress_min = 0;
    e.base64 = true;
    const Value enc = jdata_encode(Value(a), e);
    CHECK(enc["_ArrayZipData_"].is_string() && enc["_ArrayZipData_"].str() == "AAAAAAAA8D8AAAAAAAAAQA==");

    // several codecs: applied from the last in the list to the first, decoded the other way;
    // in JSON, a last-applied base64 codec's text is the string (Base64 once)
    const char* lists[] = {"base64,zlib", "zlib,base64", "lzma,zstd", "zlib,zlib"};

    for (const char* l : lists) {
        e.compression = l;
        const Value m = jdata_encode(Value(a), e);
        CHECK(m["_ArrayZipType_"].is_array() && m["_ArrayZipType_"].size() == 2);
        const Value d = jdata_decode(parse_json(dump_json(m)));
        CHECK(d.is_ndarray() && d.nd().numel() == 2 && d.nd().get(0) == 1.0 && d.nd().get(1) == 2.0);
    }

    e.compression = "base64,zlib";
    CHECK(jdata_encode(Value(a), e)["_ArrayZipData_"].str().compare(0, 2, "eJ") == 0);   // zlib's header, in Base64
}

TEST(decode_corpus) {
    // nd.bjd: int16 2x3x4 annotated, its data stored as uint8
    const Value nd = jdata_decode(parse(corpus("nd.bjd")));
    CHECK(nd.is_ndarray() && nd.nd().dtype == DType::Int16 && nd.nd().dims == std::vector<std::uint64_t>({2, 3, 4}));
    // element (1,2,3) 0-based: reshape(1:24,2,3,4)(2,3,4) in MATLAB = 1 + 1 + 2*2 + 3*6 = 24
    const NDArray c = nd.nd().to_order(Order::ColMajor);
    CHECK(c.data<std::int16_t>()[23] == 24 && c.data<std::int16_t>()[1] == 2);

    const Value z = jdata_decode(parse(corpus("compressed.bjd")));
    CHECK(z.is_ndarray() && z.nd().dtype == DType::UInt8 && z.nd().dims == std::vector<std::uint64_t>({10, 100}));
    const NDArray zc = z.nd().to_order(Order::ColMajor);

    for (int k = 0; k < 1000; ++k) {
        CHECK(zc.bytes()[k] == k % 7);
    }

    const Value cx = jdata_decode(parse(corpus("complex.bjd")));
    CHECK(cx.is_ndarray() && cx.nd().complex && cx.nd().numel() == 2);
    const double* cp = cx.nd().data<double>();
    CHECK(cp[0] == 1 && cp[1] == 2 && cp[2] == 3 && cp[3] == -4);

    // the same decoding into column-major memory
    DecodeOptions cm;
    cm.order = DecodeOptions::ColMajor;
    const Value ndc = jdata_decode(parse(corpus("nd.bjd")), cm);
    CHECK(ndc.nd().order == Order::ColMajor && ndc.nd().data<std::int16_t>()[23] == 24);
    CHECK(ndc == nd);
}

TEST(round_trips) {
    std::mt19937 rng(7);
    const char* const methods[] = {"", "zlib", "gzip", "lz4", "lz4hc", "lzma", "lzip", "xz", "zstd"};
    const DType types[] = {DType::Int8, DType::UInt16, DType::Int32, DType::UInt64, DType::Half, DType::Single, DType::Double, DType::Bool};
    int checked = 0, skipped = 0;

    for (const char* m : methods) {
        if (*m && !codec::has_method(m)) {
            ++skipped;                      // a codec this build leaves out
            continue;
        }

        for (DType t : types) {
            for (int variant = 0; variant < 4; ++variant) {
                const bool cpx = variant == 1 && dtype_is_float(t);
                const Order ord = variant >= 2 ? Order::ColMajor : Order::RowMajor;
                NDArray a = NDArray::make(t, {7, 1 + rng() % 9, 3}, ord, cpx);

                for (std::size_t k = 0; k < a.nbytes(); ++k) {
                    a.mutable_bytes()[k] = static_cast<std::uint8_t>(rng() % 50);   // no NaN bit patterns
                }

                if (t == DType::Bool) {
                    for (std::size_t k = 0; k < a.nbytes(); ++k) {
                        a.mutable_bytes()[k] &= 1;
                    }
                }

                EncodeOptions e;
                e.compression = m;
                e.compress_min = 10;
                e.shuffle = variant == 3 ? -1 : 0;
                e.keep_order = variant == 2;
                const Value enc = jdata_encode(Value(a), e);
                CHECK(enc.is_object());

                // through BJData
                const Value b = jdata_decode(parse(dump_bjdata(enc)));
                CHECK(b == Value(a));

                // through JSON, payloads as base64
                e.base64 = true;
                const Value j = jdata_decode(parse_json(dump_json(jdata_encode(Value(a), e))));

                if (!(j == Value(a))) {
                    std::fprintf(stderr, "  json round trip failed: method '%s' type %s variant %d\n", m, dtype_name(t), variant);
                    CHECK(false);
                }

                ++checked;
            }
        }
    }

    CHECK(checked == (9 - skipped) * 8 * 4);

    // 1-D chunks
    NDArray big = NDArray::make(DType::Double, {1000});

    for (int k = 0; k < 1000; ++k) {
        big.mutable_data<double>()[k] = k * 0.5;
    }

    EncodeOptions ch;
    ch.compression = "zstd";
    ch.chunks.assign(1, 128);
    const Value enc = jdata_encode(Value(big), ch);
    CHECK(jdata_field(enc, "_ArrayZipData_")->size() == 8);
    CHECK(jdata_decode(parse(dump_bjdata(enc))) == Value(big));
}

TEST(chunked_tiles) {
    // the specification's example: a 100x100 single array in 32x32 zlib tiles
    NDArray a = NDArray::make(DType::Single, {100, 100});

    for (int k = 0; k < 10000; ++k) {
        a.mutable_data<float>()[k] = static_cast<float>(k);
    }

    Value tiles = Value::array();

    for (int ti = 0; ti < 4; ++ti) {
        for (int tj = 0; tj < 4; ++tj) {
            std::vector<float> t;

            for (int i = ti * 32; i < std::min(100, ti * 32 + 32); ++i) {
                for (int j = tj * 32; j < std::min(100, tj * 32 + 32); ++j) {
                    t.push_back(a.data<float>()[i * 100 + j]);
                }
            }

            const codec::Bytes z = codec::compress("zlib", reinterpret_cast<const std::uint8_t*>(t.data()), t.size() * 4);
            const codec::Bytes b = codec::base64_encode(z.data(), z.size());
            tiles.push_back(std::string(b.begin(), b.end()));
        }
    }

    Value doc;
    doc["_ArrayType_"] = "single";
    doc["_ArraySize_"] = parse_json("[100, 100]");
    doc["_ArrayChunks_"] = parse_json("[32, 32]");
    doc["_ArrayZipType_"] = "zlib";
    doc["_ArrayZipSize_"] = parse_json("[100, 100]");
    doc["_ArrayZipData_"] = tiles;
    CHECK(jdata_decode(parse_json(dump_json(doc))) == Value(a));
}

TEST(declared_size_checked_before_allocating) {
    const auto msg = [](const std::string & json) {
        try {
            jdata_decode(parse_json(json));
        } catch (const Error& e) {
            return std::string(e.what());
        }

        return std::string("no error");
    };
    // four numbers for 191 million doubles; 12 bytes of zlib for 4 GB: errors before the 1.5 GB
    // and 4 GB arrays are allocated
    CHECK(msg("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[95516161,2],\"_ArrayData_\":[1,2,3,4]}").find("wrong number of elements") !=
          std::string::npos);
    CHECK(msg("{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[4000000000],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4000000000],"
              "\"_ArrayZipData_\":\"eJwDAAAAAAE=\"}").find("more than its") != std::string::npos);
    // a zstd payload that stops short is an error (its array is allocated untouched)
    const std::vector<std::uint8_t> z8(4096, 0);
    const codec::Bytes zs = codec::compress("zstd", z8.data(), z8.size());
    const codec::Bytes zb = codec::base64_encode(zs.data(), zs.size());
    CHECK(msg("{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[400000000],\"_ArrayZipType_\":\"zstd\",\"_ArrayZipSize_\":[1,400000000],"
              "\"_ArrayZipData_\":\"" + std::string(zb.begin(), zb.end()) + "\"}") != "no error");
    // highly compressible data still read: 32 MiB of zeros in four zlib chunks of 8 MiB (each
    // payload a few KB, bounded by the chunks' sum) and as one zstd payload
    const std::uint64_t n = std::uint64_t(32) << 20, c = n / 4;
    const std::vector<std::uint8_t> zeros(static_cast<std::size_t>(c), 0);
    const codec::Bytes zc = codec::compress("zlib", zeros.data(), zeros.size());
    const codec::Bytes bc = codec::base64_encode(zc.data(), zc.size());
    Value tiles = Value::array();

    for (int k = 0; k < 4; ++k) {
        tiles.push_back(std::string(bc.begin(), bc.end()));
    }

    Value doc;
    doc["_ArrayType_"] = "uint8";
    doc["_ArraySize_"] = parse_json("[" + std::to_string(n) + "]");
    doc["_ArrayChunks_"] = parse_json("[" + std::to_string(c) + "]");
    doc["_ArrayZipType_"] = "zlib";
    doc["_ArrayZipSize_"] = parse_json("[1, " + std::to_string(n) + "]");
    doc["_ArrayZipData_"] = tiles;
    const Value v = jdata_decode(parse_json(dump_json(doc)));
    CHECK(v.is_ndarray() && v.nd().numel() == n && v.nd().bytes()[n - 1] == 0);
    const std::vector<std::uint8_t> big(static_cast<std::size_t>(n), 0);
    const codec::Bytes zz = codec::compress("zstd", big.data(), big.size());
    const codec::Bytes bz = codec::base64_encode(zz.data(), zz.size());
    const Value w = jdata_decode(parse_json("{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[" + std::to_string(n) +
                                            "],\"_ArrayZipType_\":\"zstd\",\"_ArrayZipSize_\":[1," + std::to_string(n) + "],\"_ArrayZipData_\":\"" +
                                            std::string(bz.begin(), bz.end()) + "\"}"));
    CHECK(w.is_ndarray() && w.nd().numel() == n && w.nd().bytes()[n / 2] == 0);
}

TEST(shuffled_blocks) {
    typedef std::vector<std::uint64_t> U;
    const std::size_t k256 = std::size_t(256) << 10;
    CHECK(block_chunks(U{2048, 2048}, 8, k256) == (U{16, 2048}));
    CHECK(block_chunks(U{2048, 2048}, 8, k256, true) == (U{2048, 16}));
    CHECK(block_chunks(U{1u << 20}, 8, k256) == (U{32768}));
    CHECK(block_chunks(U{3, 100000}, 4, k256) == (U{1, 50000}));      // even pieces, no small rest
    CHECK(block_chunks(U{1000000, 3, 2}, 4, k256) == (U{10870, 3, 2}));
    CHECK(block_chunks(U{50, 200000}, 1, k256) == (U{1, 200000}));
    CHECK(block_chunks(U{4, 4}, 8, 1) == (U{1, 1}));

    // arrays of every shape and order come back; small ones, JSON and block_bytes = 0: one payload
    const std::vector<U> shapes = {U{300000}, U{512, 600}, U{3, 100000}, U{100, 3, 1000}, U{1, 300000}};

    for (const char* codec : {
                "zstd", "lz4", "zlib", "gzip", "lzma"
            }) {
        for (const U& dims : shapes) {
            if (std::string(codec) == "lzma" && dims.size() > 1) {
                continue;                   // slow, and one payload whatever the shape
            }

            for (int variant = 0; variant < 3; ++variant) {
                NDArray a = NDArray::make(DType::Double, dims, variant == 1 ? Order::ColMajor : Order::RowMajor, variant == 2);
                double* d = a.mutable_data<double>();

                for (std::size_t k = 0; k < a.nbytes() / 8; ++k) {
                    d[k] = std::sin(1e-3 * static_cast<double>(k));
                }

                EncodeOptions o;
                o.compression = codec;
                o.shuffle = -1;
                o.keep_order = true;
                const Value v(a), enc = jdata_encode(v, o);
                const bool blocks = std::string(codec) != "lzma";
                CHECK((jdata_field(enc, "_ArrayChunks_") != nullptr) == blocks);
                CHECK(jdata_decode(enc) == v);
                CHECK(jdata_decode(parse(dump_bjdata(enc))) == v);

                if (std::string(codec) != "lz4") {
                    continue;               // (which arrays are cut does not depend on the codec)
                }

                EncodeOptions one = o;
                one.block_bytes = 0;
                CHECK(jdata_field(jdata_encode(v, one), "_ArrayChunks_") == nullptr);
                one = o;
                one.base64 = true;
                CHECK(jdata_field(jdata_encode(v, one), "_ArrayChunks_") == nullptr);
                one = o;
                one.shuffle = 0;
                CHECK(jdata_field(jdata_encode(v, one), "_ArrayChunks_") == nullptr);
            }
        }
    }

    EncodeOptions o;
    o.compression = "zstd";
    o.shuffle = -1;
    // complex: 256 KiB of each plane
    CHECK(dump_json(*jdata_field(jdata_encode(Value(NDArray::make(DType::Double, {1024, 1024}, Order::RowMajor, true)), o), "_ArrayChunks_")) == "[32,1024]");
    CHECK(jdata_field(jdata_encode(Value(NDArray::make(DType::UInt8, {k256 * 4 - 1})), o), "_ArrayChunks_") == nullptr);
    CHECK(jdata_field(jdata_encode(Value(NDArray::make(DType::UInt8, {k256 * 4})), o), "_ArrayChunks_") != nullptr);
    o.level = 19;
    CHECK(jdata_field(jdata_encode(Value(NDArray::make(DType::UInt8, {k256 * 4})), o), "_ArrayChunks_") == nullptr);
}

TEST(auto_chunks) {
    typedef std::vector<std::uint64_t> U;
    // one payload: 1-D, or under 2 MiB
    CHECK(auto_chunks(U{1u << 24}, 4).empty());
    CHECK(auto_chunks(U{64, 64, 64}, 4).empty());
    CHECK(auto_chunks(U{256, 2047}, 4).empty());
    // 256 KiB tiles up to 64 MiB, 1 MiB above; edges powers of two, nearest by their logarithm
    CHECK(auto_chunks(U{256, 2048}, 4) == (U{256, 256}));
    CHECK(auto_chunks(U{4096, 4096}, 4) == (U{256, 256}));
    CHECK(auto_chunks(U{128, 128, 128}, 4) == (U{32, 32, 32}));
    CHECK(auto_chunks(U{181, 217, 181}, 4) == (U{32, 32, 32}));
    CHECK(auto_chunks(U{181, 217, 181}, 8) == (U{32, 32, 32}));
    CHECK(auto_chunks(U{362, 434, 181}, 4) == (U{64, 64, 64}));
    CHECK(auto_chunks(U{8192, 8192}, 4) == (U{512, 512}));
    // short dimensions whole, the rest shared among the others
    CHECK(auto_chunks(U{39277, 181}, 4) == (U{512, 181}));
    CHECK(auto_chunks(U{1, 1u << 20}, 4) == (U{1, 65536}));
    CHECK(auto_chunks(U{3, 1000, 1000}, 4) == (U{3, 128, 128}));
    CHECK(auto_chunks(U{1000, 1000, 3}, 4) == (U{128, 128, 3}));
    CHECK(auto_chunks(U{2, 2, 2, 1u << 20}, 1) == (U{2, 2, 2, 32768}));

    // encoded: tiles for the large array, one payload for the small one; both read back
    NDArray big = NDArray::make(DType::Single, {128, 128, 64});
    NDArray small = NDArray::make(DType::Single, {64, 64});

    for (std::size_t k = 0; k < big.numel(); ++k) {
        big.mutable_data<float>()[k] = static_cast<float>(k % 977);
    }

    for (std::size_t k = 0; k < small.numel(); ++k) {
        small.mutable_data<float>()[k] = static_cast<float>(k % 31);
    }

    Value doc;
    doc["big"] = Value(big);
    doc["small"] = Value(small);
    EncodeOptions o;
    o.compression = "zstd";
    o.shuffle = -1;
    o.chunk_auto = true;
    o.chunks.assign(1, 7);                  // not used with chunk_auto
    const Value enc = jdata_encode(doc, o);
    CHECK(dump_json(*jdata_field(*enc.find("big"), "_ArrayChunks_")) == "[32,32,32]");
    CHECK(jdata_field(*enc.find("big"), "_ArrayZipData_")->size() == 32);
    CHECK(jdata_field(*enc.find("small"), "_ArrayChunks_") == nullptr);
    CHECK(jdata_decode(parse(dump_bjdata(enc))) == doc);

    // chunks as BJData byte strings of type B (pybj writes Python bytes so) are compressed chunks
    Value asb = enc;
    const Value& zd = *jdata_field(*enc.find("big"), "_ArrayZipData_");
    Value bytes = Value::array();

    for (std::size_t k = 0; k < zd.size(); ++k) {
        NDArray b = zd.array_items()[k].nd();
        b.dtype = DType::Byte;
        bytes.push_back(Value(std::move(b)));
    }

    asb["big"]["_ArrayZipData_"] = bytes;
    CHECK(dump_bjdata(asb) != dump_bjdata(enc));

    CHECK(jdata_decode(parse(dump_bjdata(asb))) == doc);
}

TEST(sparse) {
    // MATLAB sparse([1 3 2], [1 1 3], [5 6 7], 3, 3): rows of indices and values
    const Value s = parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,"
                               "\"_ArrayZipSize_\":[3,3],\"_ArrayData_\":[1,3,2,1,1,3,5,6,7]}");
    const Value d = jdata_decode(s);
    SparseView v;
    CHECK(sparse_view(d, v));
    CHECK(v.rows == 3 && v.cols == 3 && v.i.size() == 3 && v.i[1] == 2 && v.j[2] == 2 && v.re[2] == 7 && !v.complex);

    // compressed, as savebj writes it
    const double rows[] = {1, 3, 2, 1, 1, 3, 5, 6, 7};
    const codec::Bytes z = codec::compress("zlib", reinterpret_cast<const std::uint8_t*>(rows), sizeof(rows));
    Value cz;
    cz["_ArrayType_"] = "double";
    cz["_ArraySize_"] = parse_json("[3,3]");
    cz["_ArrayIsSparse_"] = true;
    cz["_ArrayZipSize_"] = parse_json("[3,3]");
    cz["_ArrayZipType_"] = "zlib";
    NDArray zb = NDArray::make(DType::UInt8, std::vector<std::uint64_t>(1, z.size()));
    std::memcpy(zb.mutable_bytes(), z.data(), z.size());
    cz["_ArrayZipData_"] = zb;
    SparseView w;
    CHECK(sparse_view(jdata_decode(cz), w) && w.re == v.re && w.i == v.i && w.j == v.j);

    // a column vector: one index row; complex values
    const Value cv = parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[5,1],\"_ArrayIsSparse_\":true,\"_ArrayIsComplex_\":true,"
                                "\"_ArrayData_\":[[2,4],[1.5,2.5],[-1,-2]]}");
    SparseView c;
    CHECK(sparse_view(jdata_decode(cv), c) && c.complex && c.i[1] == 3 && c.j[1] == 0 && c.im[1] == -2);
}

TEST(other_keywords) {
    // prefixed keywords, special strings, byte streams, ranges, char arrays, nested trees
    const Value p = jdata_decode(parse_json("{\"x0x5F_ArrayType_\":\"uint8\",\"x0x5F_ArraySize_\":[2],\"x0x5F_ArrayData_\":[7,9]}"));
    CHECK(p.is_ndarray() && p.nd().dtype == DType::UInt8 && p.nd().bytes()[1] == 9);
    const Value q = jdata_decode(parse_json("{\"x_ArrayType_\":\"int8\",\"x_ArraySize_\":[1],\"x_ArrayData_\":[-3]}"));
    CHECK(q.is_ndarray() && q.nd().data<std::int8_t>()[0] == -3);

    const Value sp = jdata_decode(parse_json("[\"_NaN_\", \"_Inf_\", \"-_Inf_\", \"x\"]"));
    CHECK(std::isnan(sp.array_items()[0].as_double()) && sp.array_items()[2].as_double() < 0 && sp.array_items()[3].str() == "x");

    const Value bs = jdata_decode(parse_json("{\"_ByteStream_\":\"AAEC/w==\"}"));
    CHECK(bs.is_ndarray() && bs.nd().dtype == DType::Byte && bs.nd().numel() == 4 && bs.nd().bytes()[3] == 0xFF);

    const Value r = jdata_decode(parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[1,5],\"_ArrayShape_\":\"range\",\"_ArrayData_\":[0,1]}"));
    CHECK(r.is_ndarray() && r.nd().numel() == 5 && r.nd().data<double>()[1] == 0.25 && r.nd().data<double>()[4] == 1);

    const Value ch = jdata_decode(parse_json("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,3],\"_ArrayData_\":[104,233,121]}"));
    CHECK(ch.is_string() && ch.str() == "h\xc3\xa9y");
    const Value cm = jdata_decode(parse_json("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[2,2],\"_ArrayData_\":[97,98,99,100]}"));
    CHECK(cm.is_array() && cm.array_items()[1].str() == "cd");

    // char data are the UTF-8 bytes of the text: a, e-acute, b and an emoji are 8 bytes, plain or
    // compressed (one byte per element)
    const auto text = [](const char* json) {
        const Value v = jdata_decode(parse_json(std::string(json)));
        return v.is_string() ? v.str() : std::string("(not a string)");
    };
    const std::string aeb = "a\xc3\xa9" "b\xf0\x9f\x98\x80";
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,8],\"_ArrayData_\":[97,195,169,98,240,159,152,128]}") == aeb);
    // (savejson in Octave, Compression zlib and CompressStringSize 0)
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,8],\"_ArrayZipSize_\":[1,8],\"_ArrayZipType_\":\"zlib\","
               "\"_ArrayZipData_\":\"eJxLPLwy6cP8GQ0AFZIE1w==\"}") == aeb);
    // earlier jsonlab in MATLAB: one byte per UTF-16 unit (units past 255 saturated to 255), or
    // the units as numbers: not UTF-8, read as one code point per element
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,5],\"_ArrayZipSize_\":[1,5],\"_ArrayZipType_\":\"zlib\","
               "\"_ArrayZipData_\":\"eJwBBQD6/2HpYv//CbEDqw==\"}") == "a\xc3\xa9" "b\xc3\xbf\xc3\xbf");
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,5],\"_ArrayData_\":[97,233,98,55357,56832]}") == aeb);
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,4],\"_ArrayData_\":[99,97,102,233]}") == "caf\xc3\xa9");
    // unpaired surrogates and values that are no code point: U+FFFD
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,3],\"_ArrayData_\":[55357,120,1114112]}") == "\xef\xbf\xbdx\xef\xbf\xbd");
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,2],\"_ArrayData_\":[56832,1.5]}") == "\xef\xbf\xbd\xef\xbf\xbd");
    // overlong forms and encoded surrogates are not valid UTF-8 (read as Latin-1)
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,2],\"_ArrayData_\":[192,128]}") == "\xc3\x80\xc2\x80");
    CHECK(text("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,3],\"_ArrayData_\":[237,160,128]}") == "\xc3\xad\xc2\xa0\xc2\x80");
    // a matrix: the rows, each by the same rule (column-major data, as jsonlab writes it)
    const Value rows = jdata_decode(parse_json("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[2,3],\"_ArrayOrder_\":\"c\","
                                    "\"_ArrayData_\":[97,120,195,121,169,122]}"));
    CHECK(rows.is_array() && rows.size() == 2 && rows.array_items()[0].str() == "a\xc3\xa9" && rows.array_items()[1].str() == "xyz");

    // inside a tree, and nothing else changes
    const Value tree = parse_json("{\"a\":{\"b\":[1,{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[2],\"_ArrayData_\":[1,0]}]},\"c\":\"_NaN_x\"}");
    const Value dt = jdata_decode(tree);
    const Value& lg = dt.find("a")->find("b")->array_items()[1];
    CHECK(lg.is_ndarray() && lg.nd().dtype == DType::Bool && lg.nd().bytes()[0] == 1 && lg.nd().bytes()[1] == 0);
    CHECK(dt.find("c")->str() == "_NaN_x");
    const Value untouched = parse_json("{\"a\":[1,2],\"b\":\"t\"}");
    CHECK(jdata_decode(untouched) == untouched);

    // malformed annotations
    CHECK_THROWS(jdata_decode(parse_json("{\"_ArrayType_\":\"float128\",\"_ArraySize_\":[1],\"_ArrayData_\":[1]}")));
    CHECK_THROWS(jdata_decode(parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3],\"_ArrayData_\":[1,2]}")));
    CHECK_THROWS(jdata_decode(parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipData_\":\"AAAA\"}")));
    CHECK_THROWS(jdata_decode(parse_json("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[-1],\"_ArrayData_\":[]}")));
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

TEST(decode_into_allocator) {
    // a compressed column-major array decodes straight into the caller's memory: one allocation
    NDArray a = NDArray::make(DType::Double, {300, 200}, Order::ColMajor);

    for (std::size_t k = 0; k < a.numel(); ++k) {
        a.mutable_data<double>()[k] = static_cast<double>(k % 977);
    }

    EncodeOptions e;
    e.compression = "zlib";
    e.keep_order = true;
    e.shuffle = -1;
    const Value enc = jdata_encode(Value(a), e);
    CountingAllocator ca;
    DecodeOptions d;
    d.order = DecodeOptions::ColMajor;
    d.allocator = &ca;
    const Value out = jdata_decode(enc, d);
    CHECK(out == Value(a) && ca.calls == 1 && out.nd().order == Order::ColMajor);

    // a row-major payload asked for column-major: decoded, then transposed into the caller's memory
    e.keep_order = false;
    CountingAllocator cb;
    d.allocator = &cb;
    const Value out2 = jdata_decode(jdata_encode(Value(a), e), d);
    CHECK(out2 == Value(a) && cb.calls == 1 && out2.nd().order == Order::ColMajor);
}

namespace {

Value bj_round(const Value& v) {
    const std::string b = dump_bjdata(v);
    return parse_bjdata(reinterpret_cast<const std::uint8_t*>(b.data()), b.size());
}

} // namespace

TEST(enumerations) {
    // a list of strings with few distinct ones: _EnumKey_ (first-seen order), 1-based uint8 codes
    Value list = Value::array();
    const char* const words[] = {"red", "green", "blue"};

    for (int k = 0; k < 100; ++k) {
        list.push_back(k == 7 ? Value() : Value(words[(k * 7) % 3]));
    }

    const Value e = jdata_encode(list);
    CHECK(e.is_object() && e.find("_EnumKey_") && e.find("_EnumValue_"));
    CHECK(e.find("_EnumKey_")->size() == 3 && e.find("_EnumKey_")->array_items()[0].str() == "red");
    const NDArray& codes = e.find("_EnumValue_")->nd();
    CHECK(codes.dtype == DType::UInt8 && codes.numel() == 100 && codes.bytes()[0] == 1 && codes.bytes()[7] == 0);
    CHECK(jdata_decode(e) == list);                                   // nulls come back from code 0

    // through BJData and JSON (and compressed codes)
    CHECK(jdata_decode(bj_round(e)) == list);
    EncodeOptions z;
    z.compression = "zstd";
    z.compress_min = 0;
    const Value ez = jdata_encode(list, z);
    CHECK(ez.find("_EnumValue_")->is_object() && ez.find("_EnumValue_")->find("_ArrayZipData_"));
    CHECK(jdata_decode(bj_round(ez)) == list);
    JsonReadOptions ji;
    ji.integers = true;
    CHECK(jdata_decode(parse_json(dump_json(e), ji)) == list);

    // what stays a list: too many distinct strings, too short, not all strings, or turned off
    Value distinct = Value::array();

    for (int k = 0; k < 100; ++k) {
        distinct.push_back(Value("s" + std::to_string(k % 60)));
    }

    CHECK(jdata_encode(distinct).is_array());
    Value few = Value::array();

    for (int k = 0; k < 10; ++k) {
        few.push_back(Value("a"));
    }

    CHECK(jdata_encode(few).is_array());
    Value mixed(list);
    mixed.array_items_mut()[3] = Value(1);
    CHECK(jdata_encode(mixed).is_array());
    EncodeOptions off;
    off.enums = false;
    CHECK(jdata_encode(list, off).is_array());

    // many distinct strings: wider codes
    Value wide = Value::array();

    for (int k = 0; k < 1200; ++k) {
        wide.push_back(Value("w" + std::to_string(k % 300)));
    }

    const Value ew = jdata_encode(wide);
    CHECK(ew.find("_EnumValue_")->nd().dtype == DType::UInt16 && jdata_decode(ew) == wide);

    // the specification's example (with jsonlab's name prefixes), ordered, and N-D codes
    const Value spec = parse_json("{\"g\": {\"x0x5F_EnumKey_\": [\"M\",\"F\"], \"x0x5F_EnumOrdered_\": true, "
                                  "\"x0x5F_EnumValue_\": [1,1,2,0,2]}}");
    const Value g = *jdata_decode(spec).find("g");
    CHECK(g.is_array() && g.size() == 5 && g.array_items()[2].str() == "F" && g.array_items()[3].is_null());
    NDArray c2 = NDArray::make(DType::UInt8, {2, 3});

    for (int k = 0; k < 6; ++k) {
        c2.mutable_data<std::uint8_t>()[k] = static_cast<std::uint8_t>(k % 2 + 1);
    }

    Value nd = Value::object();
    nd["_EnumKey_"] = parse_json("[\"a\",\"b\"]");
    nd["_EnumValue_"] = Value(c2);
    const Value d2 = jdata_decode(nd);
    CHECK(d2.is_array() && d2.size() == 2 && d2.array_items()[1].size() == 3 && d2.array_items()[1].array_items()[0].str() == "b");

    // numbers as keys, a bad code
    const Value nums = jdata_decode(parse_json("{\"_EnumKey_\": [10, 20], \"_EnumValue_\": [2, 1]}"));
    CHECK(nums.array_items()[0].as_double() == 20);
    bool threw = false;

    try {
        jdata_decode(parse_json("{\"_EnumKey_\": [\"a\"], \"_EnumValue_\": [2]}"));
    } catch (const Error&) {
        threw = true;
    }

    CHECK(threw);
    DecodeOptions keep;
    keep.enums = false;
    CHECK(jdata_decode(e, keep).is_object());
}

namespace {

/** @brief An enumeration of the keys a and b with its codes stored as the type t; "" + the text, or "error" */
template <class T>
std::string enum_of(DType t, const std::vector<T>& codes) {
    NDArray c = NDArray::make(t, {1, codes.size()});
    std::copy(codes.begin(), codes.end(), c.mutable_data<T>());
    Value v = Value::object();
    v["_EnumKey_"] = parse_json("[\"a\",\"b\"]");
    v["_EnumValue_"] = Value(c);
    std::string s;

    try {
        const Value d = jdata_decode(v);

        for (const Value& x : d.array_items()) {
            s += x.is_null() ? "-" : x.str();
        }
    } catch (const Error&) {
        return "error";
    }

    return s;
}

} // namespace

TEST(enumeration_code_types) {
    const std::string want = "ab-b";
    CHECK(enum_of<std::uint8_t>(DType::UInt8, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::int8_t>(DType::Int8, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::uint16_t>(DType::UInt16, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::int16_t>(DType::Int16, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::uint32_t>(DType::UInt32, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::int32_t>(DType::Int32, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::uint64_t>(DType::UInt64, {1, 2, 0, 2}) == want);
    CHECK(enum_of<std::int64_t>(DType::Int64, {1, 2, 0, 2}) == want);
    CHECK(enum_of<float>(DType::Single, {1, 2, 0, 2}) == want);
    CHECK(enum_of<double>(DType::Double, {1, 2, 0, 2}) == want);
    // not codes, or beyond the keys
    CHECK(enum_of<std::int8_t>(DType::Int8, {1, -1}) == "error");
    CHECK(enum_of<std::int64_t>(DType::Int64, {1, -1}) == "error");
    CHECK(enum_of<double>(DType::Double, {1, 1.5}) == "error");
    CHECK(enum_of<std::uint8_t>(DType::UInt8, {3}) == "error");
    CHECK(enum_of<std::uint64_t>(DType::UInt64, {~std::uint64_t(0)}) == "error");
}

namespace {

std::string zb64(const char* method, const std::vector<std::uint8_t>& b) {
    const codec::Bytes z = codec::compress(method, b.data(), b.size());
    const codec::Bytes t = codec::base64_encode(z.data(), z.size(), 0);
    return std::string(t.begin(), t.end());
}

std::vector<std::uint8_t> i16(const std::vector<int>& v, bool big) {
    std::vector<std::uint8_t> b;

    for (int x : v) {
        const std::uint16_t u = static_cast<std::uint16_t>(static_cast<std::int16_t>(x));
        b.push_back(static_cast<std::uint8_t>(big ? u >> 8 : u & 0xFF));
        b.push_back(static_cast<std::uint8_t>(big ? u & 0xFF : u >> 8));
    }

    return b;
}

Value dec(const std::string& doc) {
    JsonReadOptions o;
    o.integers = true;
    o.numeric_arrays = true;
    return jdata_decode(parse_json(doc, o));
}

bool dec_throws(const std::string& doc) {
    try {
        dec(doc);
    } catch (const std::exception&) {
        return true;
    }

    return false;
}

} // namespace

TEST(decoding_corners) {
    const std::string h16 = "{\"_ArrayType_\":\"int16\",";
    // a big-endian payload, real, complex and column-major
    Value v = dec(h16 + "\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"" +
                  zb64("zlib", i16({1, -2, 300}, true)) + "\"}");
    CHECK(dump_json(v) == "[1,-2,300]");
    v = dec(h16 + "\"_ArraySize_\":[2],\"_ArrayIsComplex_\":true,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[2,2],"
            "\"_ArrayZipData_\":\"" + zb64("zlib", i16({1, 2, 3, 4}, true)) + "\"}");
    CHECK(v.nd().complex && v.nd().get(0) == 1 && v.nd().get(1) == 2);
    v = dec(h16 + "\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayZipType_\":\"zlib\",\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[1,4],"
            "\"_ArrayZipData_\":\"" + zb64("zlib", i16({1, 2, 3, 4}, true)) + "\"}");
    CHECK(v.nd().get(1) == 2);
    // a compressed logical array: any nonzero byte is true
    v = dec("{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[4],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"" +
            zb64("zlib", {0, 7, 1, 255}) + "\"}");
    CHECK(v.nd().bytes()[0] == 0 && v.nd().bytes()[1] == 1 && v.nd().bytes()[3] == 1);
    // chunks: a typed (uncompressed) chunk, a constant chunk, a null chunk with a fill value
    const std::string z78 = zb64("zlib", i16({7, 8}, false));
    NDArray t = NDArray::make(DType::Int16, {2});
    t.mutable_data<std::int16_t>()[0] = 500;
    t.mutable_data<std::int16_t>()[1] = 600;
    Value a = parse_json("{\"_ArrayType_\":\"int16\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4]}");
    Value zd = Value::array();
    zd.push_back(Value(t));
    zd.push_back(Value(z78));
    a["_ArrayZipData_"] = zd;
    CHECK(dump_json(jdata_decode(a)) == "[500,600,7,8]");
    NDArray t3 = NDArray::make(DType::Int16, {3});
    zd.array_items_mut()[0] = Value(t3);
    a["_ArrayZipData_"] = zd;
    bool threw = false;

    try {
        jdata_decode(a);
    } catch (const std::exception&) {
        threw = true;
    }

    CHECK(threw);
    v = dec(h16 + "\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[9,\"" + z78 + "\"]}");
    CHECK(dump_json(v) == "[9,9,7,8]");
    v = dec(h16 + "\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayFillValue_\":-1,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],"
            "\"_ArrayZipData_\":[null,\"" + z78 + "\"]}");
    CHECK(dump_json(v) == "[-1,-1,7,8]");
    // NaN and infinities are strings in JSON, as a constant chunk and as the fill value; -0.0 keeps its sign
    v = dec("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[10],\"_ArrayChunks_\":[2],\"_ArrayFillValue_\":\"-_Inf_\",\"_ArrayZipType_\":\"zlib\","
            "\"_ArrayZipSize_\":[1,10],\"_ArrayZipData_\":[\"_NaN_\",\"_Inf_\",\"+_Inf_\",null,-0.0]}");
    const double* f = v.nd().data<double>();
    CHECK(f[0] != f[0] && f[1] != f[1] && f[2] > 1e308 && f[3] > 1e308 && f[5] > 1e308 && f[6] < -1e308 && f[7] < -1e308);
    CHECK(f[8] == 0 && std::signbit(f[8]) && std::signbit(f[9]));
    v = dec("{\"_ArrayType_\":\"logical\",\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],"
            "\"_ArrayZipData_\":[true,\"" + zb64("zlib", {0, 1}) + "\"]}");
    CHECK(v.nd().bytes()[0] == 1 && v.nd().bytes()[2] == 0 && v.nd().bytes()[3] == 1);
    // errors: more chunk dimensions than the size, a chunk count that does not match, a
    // negative shuffle, too few numbers, a payload that is not the size declared, zlib as lz4
    CHECK(dec_throws(h16 + "\"_ArraySize_\":[4],\"_ArrayChunks_\":[2,1,1],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[\"" +
                     z78 + "\",\"" + z78 + "\"]}"));
    CHECK(dec_throws(h16 + "\"_ArraySize_\":[4],\"_ArrayChunks_\":[2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":[\"" +
                     z78 + "\"]}"));
    CHECK(dec_throws(h16 + "\"_ArraySize_\":[4],\"_ArrayShuffle_\":-1,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"" + z78 +
                     "\"}"));
    CHECK(dec_throws("{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[3],\"_ArrayData_\":[1,2]}"));
    CHECK(dec_throws("{\"_ArrayType_\":\"uint64\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[1,2,3]}"));
    CHECK(dec_throws(h16 + "\"_ArraySize_\":[3],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"" + z78 + "\"}"));
    CHECK(dec_throws(h16 + "\"_ArraySize_\":[3],\"_ArrayZipType_\":\"lz4\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"" + z78 + "\"}"));
    // a shuffled payload (_ArrayShuffle_: the element size), 64-bit integers exactly
    const std::vector<std::uint8_t> raw = i16({1, 2, 3}, false);
    std::vector<std::uint8_t> sh(6);

    for (int k = 0; k < 3; ++k) {
        sh[k] = raw[2 * k];
        sh[3 + k] = raw[2 * k + 1];
    }

    v = dec(h16 + "\"_ArraySize_\":[3],\"_ArrayShuffle_\":2,\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,3],\"_ArrayZipData_\":\"" + zb64("zlib", sh) +
            "\"}");
    CHECK(dump_json(v) == "[1,2,3]");
    v = dec("{\"_ArrayType_\":\"uint64\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[18446744073709551615,1,2,3]}");
    CHECK(v.nd().data<std::uint64_t>()[0] == ~std::uint64_t(0));
    v = dec("{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[2],\"_ArrayIsComplex_\":true,\"_ArrayData_\":[[-9223372036854775808,1],[2,3]]}");
    CHECK(v.nd().complex);
    // a payload given as a list of the bytes, and null for no elements
    v = dec("{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[2],\"_ArrayZipType_\":\"base64\",\"_ArrayZipSize_\":[1,2],\"_ArrayZipData_\":[1,2]}");
    CHECK(dump_json(v) == "[1,2]");
    v = dec("{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[0],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,0],\"_ArrayZipData_\":null}");
    CHECK(v.is_ndarray() && v.nd().numel() == 0);
}

TEST(decoding_corners_char_and_sparse) {
    // as jdai-rs's test of the same name
    std::vector<std::uint8_t> hello = {'h', 'e', 'l', 'l', 'o'};
    Value v = dec("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,5],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,5],\"_ArrayZipData_\":\"" +
                  zb64("zlib", hello) + "\"}");
    CHECK(v.is_string() && v.str() == "hello");
    v = dec("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[2,2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,4],\"_ArrayZipData_\":\"" +
            zb64("zlib", {'a', 'b', 'c', 'd'}) + "\"}");
    CHECK(v.size() == 2);
    CHECK(dec_throws("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,5],\"_ArrayData_\":[104,105]}"));
    CHECK(dec_throws("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,2,2],\"_ArrayData_\":[97,98,99,100]}"));
    CHECK(dec_throws("{\"_ArrayType_\":\"char\",\"_ArraySize_\":[1,6],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,6],\"_ArrayZipData_\":\"" +
                     zb64("zlib", hello) + "\"}"));
    // sparse: compressed, the same big-endian, a zip size of the wrong shape, N x 3 data, too few
    std::vector<std::uint8_t> pay, be;
    const double xs[] = {1, 2, 1, 3, 5, 6};

    for (double x : xs) {
        std::uint8_t b[8];
        std::memcpy(b, &x, 8);
        pay.insert(pay.end(), b, b + 8);
        be.insert(be.end(), std::reverse_iterator<std::uint8_t*>(b + 8), std::reverse_iterator<std::uint8_t*>(b));
    }

    const std::string head = "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayZipType_\":\"zlib\",";
    const Value a = dec(head + "\"_ArrayZipSize_\":[3,2],\"_ArrayZipData_\":\"" + zb64("zlib", pay) + "\"}");
    const Value b = dec(head + "\"_ArrayZipEndian_\":\"big\",\"_ArrayZipSize_\":[3,2],\"_ArrayZipData_\":\"" + zb64("zlib", be) + "\"}");
    CHECK(a == b);
    CHECK(dec_throws(head + "\"_ArrayZipSize_\":[6],\"_ArrayZipData_\":\"" + zb64("zlib", pay) + "\"}"));
    const Value t = dec("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,1,5],[2,3,6]]}");
    const Value n = dec("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3],[5,6]]}");
    CHECK(t == n);
    CHECK(dec_throws("{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3]]}"));
    v = dec("{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[2,2],\"_ArrayOrder_\":\"c\",\"_ArrayData_\":[[9007199254740993,2],[3,4]]}");
    CHECK(v.is_ndarray());
}

JDAI_TEST_MAIN
