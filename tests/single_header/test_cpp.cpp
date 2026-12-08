// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// single_include/jdai.hpp from C++ (a file without JDAI_IMPLEMENTATION; impl.cpp has it): the codecs it
// keeps (zlib and gzip, block-parallel), streams of the reference zlib, JData files with compressed arrays,
// and the error of a codec it leaves out
#include "jdai.hpp"
#include "vectors.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c) \
    do { \
        if (!(c)) { \
            std::fprintf(stderr, "  FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures; \
        } \
    } while (0)

int main() {
    namespace codec = jdai::codec;
    jdai::set_threads(4);

    // block-parallel zlib and gzip, read back by jdai and in the reference streams' formats
    std::vector<std::uint8_t> raw(12u << 20);

    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<std::uint8_t>(((i * 2654435761u) >> 27) + i % 5);
    }

    for (const char* m : {
                "zlib", "gzip"
            }) {
        codec::Bytes z = codec::compress(m, raw.data(), raw.size());
        CHECK(z.size() > 0 && z.size() < raw.size() / 2);
        CHECK(codec::decompress(m, z.data(), z.size()) == raw);
    }
    codec::Bytes a = codec::zlib_decompress(kZlib, sizeof(kZlib));
    codec::Bytes b = codec::gzip_decompress(kGzip, sizeof(kGzip));
    CHECK(a.size() == sizeof(kText) - 1 && std::memcmp(a.data(), kText, a.size()) == 0);
    CHECK(b.size() == sizeof(kText) - 1 && std::memcmp(b.data(), kText, b.size()) == 0);

    // a JData document with a zlib-compressed 2-D array, as BJData and as JSON
    jdai::NDArray nd = jdai::NDArray::make(jdai::DType::Double, {300, 4});

    for (std::uint64_t k = 0; k < 1200; ++k) {
        nd.mutable_data<double>()[k] = 0.5 * static_cast<double>(k);
    }

    jdai::Value doc = jdai::Value::object();
    doc["name"] = jdai::Value("single header");
    doc["data"] = jdai::Value(std::move(nd));

    for (jdai::Format f : {
                jdai::Format::BJData, jdai::Format::JSON
            }) {
        jdai::SaveOptions so;
        so.format = f;
        so.jdata.compression = "zlib";
        std::string bytes = jdai::save_bytes(doc, so);
        CHECK(bytes.find("_ArrayZipType_") != std::string::npos);
        jdai::Value back = jdai::load_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
        CHECK(back["data"].is_ndarray() && back["data"].nd().get(1199) == 599.5);
        CHECK(back["name"].str() == "single header");
    }

    // what the header leaves out
    CHECK(codec::has_method("zlib") && codec::has_method("gzip") && codec::has_method("base64"));
    CHECK(!codec::has_method("zstd") && !codec::has_method("lz4") && !codec::has_method("lzma"));
    bool threw = false;

    try {
        codec::compress("zstd", raw.data(), 100);
    } catch (const std::exception&) {
        threw = true;
    }

    CHECK(threw);

    std::printf("single header (C++): %d failed checks\n", failures);
    return failures ? 1 : 0;
}
