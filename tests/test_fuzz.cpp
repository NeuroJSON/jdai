// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// A mutation fuzzer over every reader, the JData decoder, the writers and the codecs: seeds from
// the reference corpus and from documents made here (every format, compressed and chunked arrays,
// sparse and complex arrays, tables, YAML and JSON text with escapes), mutated, read, and written
// back in every format. Malformed input must end in jdai's own errors (jdai::Error,
// codec::BadData, std::invalid_argument); a crash fails the test, as does any other exception
// (std::bad_alloc, std::out_of_range, ...: a size or an index not checked). Under the sanitizer
// build (the CI's ASan + UBSan job) a memory error fails it too.
//
// A few thousand runs by default; more with JDAI_FUZZ_RUNS=N, another sequence with
// JDAI_FUZZ_SEED=S.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <dirent.h>
#endif

#include "check.hpp"
#include "jdai/codec.hpp"
#include "jdai/jdai.hpp"

using namespace jdai;

namespace {

typedef std::vector<std::uint8_t> Bytes;

struct Rng {
    std::uint64_t s;
    std::uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    std::size_t below(std::size_t n) {
        return n ? static_cast<std::size_t>(next() % n) : 0;
    }
};

const Format kFormats[] = {Format::JSON, Format::BJData, Format::UBJSON, Format::MessagePack, Format::YAML};

const char* const kTokens[] = {"[", "]", "{", "}", "[$", "#", "$U#U\x03", "[$d#[$U#U\x02\x02\x03", "[${", "U\x01" "a",
                               "L\xff\xff\xff\xff\xff\xff\xff\x7f", "m\xff\xff\xff\xff", "\xc1", "\xdc\xff\xff", "\xdf\xff\xff\xff\xff",
                               "\xc7\x05\x01", "\x92", "\"", "\\u", "\\uD800\\u", "\\x", "\\U0010FFFF", "\xe2\x82\xac", "\xf0\x9f\x98\x80",
                               "\xff\xfe", "\n", "\n  ", "\t", "- ", ": ", "? ", "&a ", "*a", "<<: ", "!!str ", "|", ">-", "---\n", "...\n",
                               "_ArraySize_", "_ArrayZipData_", "_ArrayType_", "1e999", "-9223372036854775809"
                              };

const char* const kJData[] = {"\"_ArraySize_\":[3,0,2],", "\"_ArraySize_\":[4294967296,4294967296],", "\"_ArrayType_\":\"uint64\",",
                              "\"_ArrayType_\":\"half\",", "\"_ArrayZipType_\":\"lz4\",", "\"_ArrayZipType_\":\"zstd\",", "\"_ArrayShuffle_\":3,",
                              "\"_ArrayChunks_\":[1,1],", "\"_ArrayIsComplex_\":true,", "\"_ArrayIsSparse_\":true,",
                              "\"_ArrayZipSize_\":[1,99999999999],", "\"_EnumKey_\":[1],", "\"_ArrayOrder_\":\"c\",", "\"_DataReplace_\":\"$.a\","
                             };

void splice(Bytes& d, std::size_t at, const char* t, std::size_t n) {
    d.insert(d.begin() + static_cast<std::ptrdiff_t>(at), t, t + n);
}

Bytes mutate(Rng& r, const Bytes& s) {
    Bytes d = s;
    const std::size_t times = 1 + r.below(4);

    for (std::size_t t = 0; t < times; ++t) {
        const std::size_t n = d.size();

        switch (r.below(10)) {
            case 0:
                if (n) {
                    d[r.below(n)] ^= static_cast<std::uint8_t>(1u << r.below(8));
                }

                break;

            case 1:
                if (n) {
                    static const std::uint8_t b[] = {0, 0xff, 0x7f, 0x80, '0', '9', '-', 'Z', 'N', 'H'};
                    d[r.below(n)] = b[r.below(10)];
                }

                break;

            case 2:
                if (n) {
                    d.resize(r.below(n));
                }

                break;

            case 3:
                if (n > 1) {
                    const std::size_t a = r.below(n), e = std::min(n, a + 1 + r.below(16));
                    const Bytes chunk(d.begin() + static_cast<std::ptrdiff_t>(a), d.begin() + static_cast<std::ptrdiff_t>(e));
                    const std::size_t at = r.below(d.size());
                    d.insert(d.begin() + static_cast<std::ptrdiff_t>(at), chunk.begin(), chunk.end());
                }

                break;

            case 4:
                if (n > 1) {
                    const std::size_t a = r.below(n), e = std::min(n, a + 1 + r.below(16));
                    d.erase(d.begin() + static_cast<std::ptrdiff_t>(a), d.begin() + static_cast<std::ptrdiff_t>(e));
                }

                break;

            case 5:
                if (n > 8) {
                    static const std::uint64_t vals[] = {~std::uint64_t(0), 0x7fffffffffffffffULL, std::uint64_t(1) << 40, 0xffffffffULL,
                                                         0x80000000ULL, 0, 1, 65535
                                                        };
                    const std::uint64_t v = vals[r.below(8)];
                    const std::size_t i = r.below(n - 8), w = std::size_t(1) << r.below(4);

                    for (std::size_t b = 0; b < w; ++b) {
                        d[i + b] = static_cast<std::uint8_t>(v >> (8 * b));
                    }
                }

                break;

            case 6:
            case 7: {
                const char* tk = kTokens[r.below(sizeof(kTokens) / sizeof(kTokens[0]))];
                // (tokens may hold a 0 byte: "$U#U\x03" does not, the others none either)
                splice(d, r.below(n + 1), tk, std::strlen(tk));
                break;
            }

            case 8: {
                const char* jd = kJData[r.below(sizeof(kJData) / sizeof(kJData[0]))];
                splice(d, r.below(n + 1), jd, std::strlen(jd));
                break;
            }

            default:
                break;
        }
    }

    return d;
}

Value nd(DType t, const std::vector<std::uint64_t>& dims, int mul) {
    NDArray a = NDArray::make(t, dims);
    const std::size_t es = dtype_size(t);

    for (std::size_t k = 0; k < a.numel(); ++k) {
        const std::int64_t x = static_cast<std::int64_t>(k) * mul - 5;

        if (t == DType::Double) {
            const double v = static_cast<double>(x) * 0.5;
            std::memcpy(a.mutable_bytes() + k * es, &v, 8);
        } else {
            std::memcpy(a.mutable_bytes() + k * es, &x, es);  // (little-endian hosts)
        }
    }

    return Value(a);
}

Value rich() {
    Value v = Value::object();
    v["name"] = "fuzz \xe2\x82\xac \"q\" \\ \t";
    v["int"] = Value::integer(-123456789012LL, DType::Int64);
    v["big"] = Value::uinteger(~std::uint64_t(0), DType::UInt64);
    v["pi"] = 3.25;
    v["t"] = true;
    v["nothing"] = Value();
    v["vec"] = nd(DType::Double, {6}, 1);
    v["mat"] = nd(DType::Int32, {3, 4}, 1);
    v["cube"] = nd(DType::UInt16, {2, 2, 3}, 7);
    v["bytes"] = nd(DType::UInt8, {16}, 1);
    Value recs = Value::array();
    const char* tags[] = {"a", "b", "a", "c"};

    for (int k = 0; k < 4; ++k) {
        Value r = Value::object();
        r["id"] = Value::integer(k, DType::Int64);
        r["x"] = k / 3.0;
        r["tag"] = tags[k];
        recs.push_back(r);
    }

    v["table"] = recs;
    return v;
}

std::vector<Bytes> seeds() {
    std::vector<Bytes> s;
    const std::string dir = jdtest::refdir() + "led-bjdata/bjdata/";
    std::vector<std::string> names;

#ifdef _WIN32
    WIN32_FIND_DATAA fd;
    const HANDLE h = FindFirstFileA((dir + "*").c_str(), &fd);

    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (fd.cFileName[0] != '.') {
                names.push_back(fd.cFileName);
            }
        } while (FindNextFileA(h, &fd));

        FindClose(h);
    }

#else

    if (DIR* d = opendir(dir.c_str())) {
        while (dirent* e = readdir(d)) {
            if (e->d_name[0] != '.') {
                names.push_back(e->d_name);
            }
        }

        closedir(d);
    }

#endif

    std::sort(names.begin(), names.end());

    for (const std::string& n : names) {
        const Bytes b = jdtest::file(dir + n);

        if (!b.empty() && b.size() < (64u << 10)) {
            s.push_back(b);
        }
    }

    const Value v = rich();
    const char* zips[] = {"", "zlib", "lz4", "zstd", "lzma"};

    for (Format f : kFormats) {
        for (const char* z : zips) {
            SaveOptions so;
            so.format = f;
            so.jdata.compression = z;
            so.jdata.compress_min = 0;

            if (std::string(z) == "lz4") {
                so.jdata.chunks.assign(1, 2);
            }

            try {
                const std::string b = save_bytes(v, so);
                s.push_back(Bytes(b.begin(), b.end()));
            } catch (const std::exception&) {
                // a codec left out of this build
            }
        }
    }

    const char* texts[] = {
        "a: \"\\u00e9\\x41\\U0001F600\\uD83D\\uDE00\\t\"\nb: 'it''s'\nc: |+\n  keep\n\nd: >-\n  fold\n  ed\n",
        "x: &x {a: 1, b: [1, 2]}\ny:\n  <<: *x\n  c: !!str 3\nz: [*x, *x]\n--- 2\n...\n",
        "- - 1\n  - 2\n-\n  k: v\n- ? q\n  : r\n",
        "{\"a\":[1,2.5e10,-0,\"\\ud83d\\ude00\",null,true],\"b\":{\"c\":\"_NaN_\"}}",
        "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[2,2],\"_ArrayData_\":[1,2,3,4]}",
        "{\"_ArrayType_\":\"double\",\"_ArraySize_\":[3,3],\"_ArrayIsSparse_\":true,\"_ArrayData_\":[[1,2],[1,3],[5,6]]}",
        "{\"_ArrayType_\":\"single\",\"_ArraySize_\":[2],\"_ArrayIsComplex_\":true,\"_ArrayData_\":[[1,2],[3,4]]}",
        "{\"_TableCols_\":[\"a\",\"b\"],\"_TableRows_\":[],\"_TableRecords_\":[[1,2],[3,4]]}",
        "{\"_ByteStream_\":\"aGVsbG8=\"}",
        "{\"_MapData_\":[[\"k\",1],[2,3]]}"
    };

    for (const char* t : texts) {
        s.push_back(Bytes(t, t + std::strlen(t)));
    }

    return s;
}

std::uint64_t env_u64(const char* name, std::uint64_t dflt) {
    const char* e = std::getenv(name);
    return e && *e ? std::strtoull(e, nullptr, 10) : dflt;
}

std::string hex(const Bytes& d) {
    std::string h;
    char b[3];

    for (std::size_t k = 0; k < d.size() && k < 256; ++k) {
        std::snprintf(b, sizeof b, "%02x", d[k]);
        h += b;
    }

    return h;
}

/** @brief Read d as format f, then write it in every format and read each back */
void round_trip(const Bytes& d, Format f, bool decode) {
    LoadOptions o;
    o.format = f;
    o.decode = decode;
    Value v;

    try {
        v = load_bytes(d.data(), d.size(), o);
    } catch (const Error&) {
        return;
    } catch (const codec::BadData&) {
        return;
    } catch (const std::invalid_argument&) {
        return;
    }

    for (Format g : kFormats) {
        SaveOptions so;
        so.format = g;
        std::string b;

        try {
            b = save_bytes(v, so);
        } catch (const Error&) {
            continue;
        } catch (const std::invalid_argument&) {
            continue;
        }

        LoadOptions lo;
        lo.format = g;

        try {
            load_bytes(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), lo);
        } catch (const Error&) {
        } catch (const codec::BadData&) {
        }
    }
}

} // namespace

TEST(readers_and_writers_survive_mutated_input) {
    const std::vector<Bytes> s = seeds();
    CHECK(s.size() > 40);
    const std::uint64_t runs = env_u64("JDAI_FUZZ_RUNS", 3000);
    Rng r = {env_u64("JDAI_FUZZ_SEED", 0x9E3779B97F4A7C15ULL) | 1};
    const Format readers[] = {Format::Auto, Format::JSON, Format::BJData, Format::UBJSON, Format::MessagePack, Format::YAML};

    for (std::uint64_t run = 0; run < runs; ++run) {
        Bytes d;

        if (run < s.size()) {
            d = s[run];
        } else {
            const std::size_t i = r.below(s.size());
            d = mutate(r, s[i]);
        }

        const Format f = readers[r.below(6)];
        const bool decode = r.below(4) != 0;

        try {
            round_trip(d, f, decode);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  run %llu, format %d, decode %d: %s\n  input (%zu bytes): %s\n", static_cast<unsigned long long>(run),
                         static_cast<int>(f), decode ? 1 : 0, e.what(), d.size(), hex(d).c_str());
            CHECK(!"an exception other than jdai's errors");
            return;
        }
    }
}

TEST(numbers_out_of_range_are_clamped) {
    // found by tests/fuzz: undefined conversions of doubles to integers
    CHECK(Value(1e99).as_int64() == INT64_MAX);
    CHECK(Value(-1e99).as_int64() == INT64_MIN);
    CHECK(Value(1e99).as_uint64() == UINT64_MAX);
    CHECK(Value(-1.0).as_uint64() == UINT64_MAX);           // (wraps, as an int64 -1 does)
    CHECK(Value(1e19).as_uint64() == 10000000000000000000ULL);
    CHECK(Value(std::strtod("nan", nullptr)).as_int64() == 0);
    CHECK(Value(-2.9).as_int64() == -2);
    const char* hostile[] = {
        "{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[1,2],\"_ArrayZipType_\":\"zlib\",\"_ArrayZipSize_\":[1,2],\"_ArrayZipData_\":[8.9e98,-1e300]}",
        "{\"_EnumKey_\":[\"a\"],\"_EnumValue_\":[1e99]}",
        "{\"_ArrayType_\":\"int64\",\"_ArraySize_\":[0],\"_ArrayData_\":[]}"
    };

    for (const char* t : hostile) {
        round_trip(Bytes(t, t + std::strlen(t)), Format::JSON, true);
    }
}

/** @brief Whether t is refused with jdai's own error (not std::bad_alloc) */
static bool refused(const std::string& t, const LoadOptions& o) {
    try {
        load_bytes(reinterpret_cast<const std::uint8_t*>(t.data()), t.size(), o);
    } catch (const Error&) {
        return true;
    }

    return false;
}

TEST(zero_length_elements_are_bounded) {
    // 10 bytes that ask for 67 million values (3 GB)
    LoadOptions o;
    o.format = Format::UBJSON;
    CHECK(refused(std::string("[$F#l\x04\x00\x00\x00", 9), o));
    CHECK(refused(std::string("[$Z#l\x00\x10\x00\x01", 9), o));
    const std::string ok("[$T#l\x00\x00\x00\x03", 9);
    CHECK(load_bytes(reinterpret_cast<const std::uint8_t*>(ok.data()), ok.size(), o).size() == 3);
}

TEST(text_lengths_in_mmap_tables_do_not_wrap) {
    // a table's text of 2^64 - 1 bytes: the length passed the check, and std::length_error came out
    LoadOptions o;
    o.format = Format::BJData;
    CHECK(refused(std::string("[[SM\xff\xff\xff\xff\xff\xff\xff\xff\xff\xffz[N\x00\x00", 19), o));
}

TEST(unknown_codecs_are_refused_before_allocating) {
    // 180 GB declared: jdai's error, not std::bad_alloc
    for (const char* zip : {
                "\"nosuch\"", "[\"base64\",\"nosuch\"]", "\"identity\""
            }) {
        const std::string t = std::string("{\"_ArrayType_\":\"uint8\",\"_ArraySize_\":[227,193,20,205,10,100],\"_ArrayZipSize_\":[1,1000],"
                                          "\"_ArrayZipType_\":") + zip + ",\"_ArrayZipData_\":[120,156,99]}";
        LoadOptions o;
        o.format = Format::JSON;
        CHECK(refused(t, o));
    }
}

TEST(decompressors_survive_mutated_streams) {
    std::string text;

    for (unsigned k = 0; k < 3000; ++k) {
        text += std::to_string(k % 97) + " " + std::to_string(k * k) + " ";
    }

    const char* methods[] = {"zlib", "gzip", "base64", "lz4", "lz4hc", "lzma", "lzip", "zstd"};
    std::vector<std::pair<std::string, Bytes>> streams;

    for (const char* m : methods) {
        try {
            const codec::Bytes z = codec::compress(m, reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
            streams.push_back(std::make_pair(std::string(m), Bytes(z.begin(), z.end())));
        } catch (const std::exception&) {
            // a codec left out of this build
        }
    }

    CHECK(streams.size() >= 3);
    const std::uint64_t runs = env_u64("JDAI_FUZZ_RUNS", 3000) / 2;
    Rng r = {env_u64("JDAI_FUZZ_SEED", 0x2545F4914F6CDD1DULL) | 1};

    for (std::uint64_t run = 0; run < runs && !streams.empty(); ++run) {
        const std::pair<std::string, Bytes>& z = streams[r.below(streams.size())];
        const Bytes d = mutate(r, z.second);
        codec::CodecOptions co;
        co.expected = r.below(2) ? text.size() : 0;

        try {
            codec::decompress(z.first.c_str(), d.data(), d.size(), co);
        } catch (const codec::BadData&) {
        } catch (const std::invalid_argument&) {
        } catch (const std::exception& e) {
            std::fprintf(stderr, "  %s: %s\n  input (%zu bytes): %s\n", z.first.c_str(), e.what(), d.size(), hex(d).c_str());
            CHECK(!"an exception other than BadData");
            return;
        }
    }
}

JDAI_TEST_MAIN
