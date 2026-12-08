// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    jdai_wasm.cpp
 * @brief   The few C entry points the WebAssembly build adds to jdai's C ABI (jdai.h): the codecs on
 *          bytes, and the JSON-Mmap table of a file's first bytes (for reading parts of a big File
 *          or URL from JavaScript)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "jdai/codec.hpp"
#include "jdai/jdai.h"
#include "jdai/jdai.hpp"
#include "jdai/json.hpp"
#include "jdai/mmap.hpp"
#include "../../src/mmap_internal.hpp"
#include "../../src/ndops.hpp"

namespace {

std::string g_error;

template <class T>
unsigned char* out(const T& b, size_t* n) {
    unsigned char* p = static_cast<unsigned char*>(std::malloc(b.size() ? b.size() : 1));

    if (p && b.size()) {
        std::memcpy(p, b.data(), b.size());
    }

    *n = b.size();
    return p;
}

template <class F>
unsigned char* guard(F f) {
    try {
        g_error.clear();
        return f();
    } catch (const std::exception& e) {
        g_error = e.what();
    } catch (...) {
        g_error = "unknown error";
    }

    return nullptr;
}

/** The table as JSON text, written here rather than by jdai's JSON writer, which a read-only
 *  build leaves out: metadata values are strings, numbers, booleans or null (others become null) */
std::string table_json(const jdai::MmapTable& t) {
    std::string j = "[";
    char num[32];
    auto sep = [&j]() {
        if (j.size() > 1) {
            j += ',';
        }
    };

    for (const auto& m : t.meta) {
        const jdai::Value& v = m.second;
        sep();
        j += "[" + jdai::json_quote(m.first) + ",";

        if (v.is_string()) {
            j += jdai::json_quote(v.str());
        } else if (v.is_boolean()) {
            j += v.as_bool() ? "true" : "false";
        } else if (v.is_integer()) {
            std::snprintf(num, sizeof num, "%lld", static_cast<long long>(v.as_int64()));
            j += num;
        } else if (v.is_number()) {
            std::snprintf(num, sizeof num, "%.17g", v.as_double());
            j += num;
        } else {
            j += "null";
        }

        j += "]";
    }

    for (const jdai::MmapEntry& e : t.entries) {
        const unsigned long long f[4] = {e.start, e.length, e.before, e.after};
        sep();
        j += "[" + jdai::json_quote(e.path) + ",[";

        for (int k = 0; k < e.fields && k < 4; ++k) {
            std::snprintf(num, sizeof num, k ? ",%llu" : "%llu", f[k]);
            j += num;
        }

        j += "]]";
    }

    return j + "]";
}

} // namespace

extern "C" {

    /** @brief The last error of the jw_* functions ("" when none) */
    const char* jw_last_error(void) {
        return g_error.c_str();
    }

    void jw_set_threads(int n) {
        jdai::set_threads(n);
    }

    int jw_threads(void) {
        return jdai::threads();
    }

#ifndef JDAI_WASM_READONLY
    /** @brief Compress n bytes with a method (zlib, gzip, lz4, lz4hc, lzma, lzip, xz, zstd); level 0
     *  for the method's default. Returns malloc'd bytes (free with free()), their count in *outn */
    unsigned char* jw_compress(const char* method, const unsigned char* p, size_t n, int level, size_t* outn) {
        return guard([&]() -> unsigned char* {
            using namespace jdai::codec;
            const std::string m = method ? method : "";

            if (m == "zlib" || m == "gzip") {
                ParallelOptions o;

                if (level > 0) {
                    o.level = level;
                }

                return out(m == "zlib" ? zlib_compress(p, n, o) : gzip_compress(p, n, o), outn);
            }

            if (m == "lz4" || m == "lz4hc") {
                return out(lz4_compress(p, n, m == "lz4hc" ? (level > 0 ? level : 9) : 0), outn);
            }

            if (m == "lzma") {
                return out(lzma_compress(p, n, level > 0 ? level : 5), outn);
            }

            if (m == "lzip") {
                return out(lzip_compress(p, n, level > 0 ? level : 5), outn);
            }

            if (m == "xz") {
                return out(xz_compress(p, n, level > 0 ? level : 5), outn);
            }

            if (m == "zstd") {
                return out(zstd_compress(p, n, level > 0 ? level : 3), outn);
            }

            throw jdai::Error("unknown compression method: " + m);
        });
    }

#endif // JDAI_WASM_READONLY

    /** @brief Decompress; size: the expected output size (0 when not known; lz4 needs it) */
    unsigned char* jw_decompress(const char* method, const unsigned char* p, size_t n, size_t size, size_t* outn) {
        return guard([&]() -> unsigned char* {
            using namespace jdai::codec;
            const std::string m = method ? method : "";

            if (m == "zlib") {
                return out(zlib_decompress(p, n), outn);
            }

            if (m == "gzip") {
                return out(gzip_decompress(p, n), outn);
            }

            if (m == "lz4" || m == "lz4hc") {
                return out(lz4_decompress(p, n, size), outn);
            }

            if (m == "lzma") {
                return out(lzma_decompress(p, n), outn);
            }

            if (m == "lzip") {
                return out(lzip_decompress(p, n), outn);
            }

            if (m == "xz") {
                return out(xz_decompress(p, n), outn);
            }

            if (m == "zstd") {
                return out(zstd_decompress(p, n), outn);
            }

            if (m == "labelac") {
                return out(labelac_decompress(p, n), outn);
            }

            if (m == "slabelac") {
                return out(slabelac_decompress(p, n), outn);
            }

            throw jdai::Error("unknown compression method: " + m);
        });
    }

    /**
     * @brief One chunk of a chunked array (an element of its _ArrayZipData_, as its BJData bytes) into
     *        out, numel elements of type dtype (a JData type name): a compressed chunk (a uint8 array)
     *        is decompressed with method and, when shuffle > 1, unshuffled (shuffle: the element size);
     *        a constant chunk (a number; JData chunk extension 4.3) fills out with its value.
     *        0 on success, -1 on failure (jw_last_error)
     */
    int jw_chunk_decode(const unsigned char* p, size_t n, const char* method, const char* dtype, size_t shuffle, size_t numel,
                        unsigned char* out) {
        unsigned char* r = guard([&]() -> unsigned char* {
            jdai::DType dt;

            if (!jdai::dtype_from_name(dtype ? dtype : "", dt)) {
                throw jdai::Error(std::string("unknown element type ") + (dtype ? dtype : ""));
            }

            const std::size_t es = jdai::dtype_size(dt), bytes = numel* es;
            const jdai::Value v = jdai::parse_bjdata(p, n);

            if (v.is_number() || v.is_bool()) {
                // a constant chunk: its value in the array's type, repeated
                const double d = v.as_double();
                unsigned char one[16];
                jdai::nd::convert(reinterpret_cast<const std::uint8_t*>(&d), jdai::DType::Double, one, dt, 1);

                for (std::size_t k = 0; k < bytes; k += es) {
                    std::memcpy(out + k, one, es);
                }

                return out;
            }

            if (!v.is_ndarray() || jdai::dtype_size(v.nd().dtype) != 1) {
                throw jdai::Error("a chunk is neither a byte array nor a number");
            }

            jdai::codec::CodecOptions o;
            o.expected = bytes;
            const jdai::codec::Bytes b = jdai::codec::decompress(method, v.nd().bytes(), static_cast<std::size_t>(v.nd().numel()), o);

            if (b.size() != bytes) {
                throw jdai::Error("a chunk decompressed to " + std::to_string(b.size()) + " bytes, " + std::to_string(bytes) + " expected");
            }

            if (shuffle > 1 && bytes % shuffle == 0) {
                jdai::codec::unshuffle_bytes(b.data(), out, bytes / shuffle, shuffle);
            } else {
                std::memcpy(out, b.data(), bytes);
            }

            return out;
        });
        return r ? 0 : -1;
    }

    /** @brief The JSON-Mmap table that leads p (the first bytes of a file; json: a JSON file, else
     *  BJData), as JSON text ([[name, value], ..., [path, [start, length, ...]], ...]), and *docbase,
     *  the byte where locator positions count from. NULL (and jw_last_error "") when p has no table,
     *  or when n is too short to hold all of it: read more bytes and ask again */
    unsigned char* jw_mmap_table(const unsigned char* p, size_t n, int json, size_t* docbase, size_t* outn) {
        return guard([&]() -> unsigned char* {
            jdai::MmapTable t;
            std::size_t base = 0;

            try {
                if (!jdai::mmapi::inline_table(p, n, json != 0, t, base)) {
                    return nullptr;
                }
            } catch (const jdai::Error&) {
                return nullptr;                 // a table cut short: the caller reads more
            }

            *docbase = base;
            return out(table_json(t), outn);
        });
    }

} // extern "C"

// jdai-api.js writes jdai_save_options fields at these byte offsets (wasm32)
#include <cstddef>
#if defined(__EMSCRIPTEN__)
static_assert(offsetof(jdai_save_options, format) == 0 && offsetof(jdai_save_options, encode) == 4 &&
              offsetof(jdai_save_options, compression) == 8 && offsetof(jdai_save_options, level) == 12 &&
              offsetof(jdai_save_options, compress_min) == 16 && offsetof(jdai_save_options, shuffle) == 24 &&
              offsetof(jdai_save_options, compact) == 28 && offsetof(jdai_save_options, keep_order) == 32 &&
              offsetof(jdai_save_options, soa) == 36 && offsetof(jdai_save_options, indent) == 40 &&
              offsetof(jdai_save_options, float_digits) == 44 && sizeof(jdai_save_options) <= 128,
              "jdai-api.js assumes this layout of jdai_save_options");
#endif
