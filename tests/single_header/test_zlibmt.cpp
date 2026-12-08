// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// single_include/jdai_zlibmt.hpp: the codecs alone (implementation in this file)
#define JDAI_IMPLEMENTATION
#include "jdai_zlibmt.hpp"
#include "vectors.h"

#include <cstdio>
#include <cstring>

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
    std::vector<std::uint8_t> raw(10u << 20);

    for (std::size_t i = 0; i < raw.size(); ++i) {
        raw[i] = static_cast<std::uint8_t>((i * 40503u) >> 9);
    }

    for (int t : {
                1, 4
            }) {
        jdai::set_threads(t);
        codec::Bytes z = codec::zlib_compress(raw.data(), raw.size());
        CHECK(codec::zlib_decompress(z.data(), z.size()) == raw);
        codec::Bytes g = codec::gzip_compress(raw.data(), raw.size());
        CHECK(codec::gzip_decompress(g.data(), g.size()) == raw);
    }
    codec::Bytes a = codec::zlib_decompress(kZlib, sizeof(kZlib));
    CHECK(a.size() == sizeof(kText) - 1 && std::memcmp(a.data(), kText, a.size()) == 0);
    codec::Bytes e = codec::compress("base64", kText, sizeof(kText) - 1);
    CHECK(codec::decompress("base64", e.data(), e.size()) == a);
    CHECK(codec::has_method("gzip") && !codec::has_method("zstd"));
    std::printf("single header (zlibmt): %d failed checks\n", failures);
    return failures ? 1 : 0;
}
