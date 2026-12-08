// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    bench_jdai.cpp
 * @brief   save/load timings of jdai in every format and codec (bench/README.md)
 *
 *   bench_jdai [folder] [repeats] [document.json ...]
 *
 * Writes files to folder (default: the current one; use a RAM disk such as /dev/shm for numbers
 * that are not the disk's), each save and load timed as the best of `repeats` runs (default 3),
 * warm. Prints CSV: case,format,save_s,load_s,bytes. Cases: rand_big (2048 x 2048 normal doubles,
 * 32 MiB, incompressible), smooth_big (a smooth signal, compressible), zero_big (zeros), int_big
 * (int32 below 10^6), small (1000 members of 1 x 100 doubles), nested (lists and objects, about
 * 80 KB), and each JSON document given (read once, then saved and loaded as a tree).
 */

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "jdai/jdai.hpp"

using namespace jdai;

namespace {

double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

NDArray doubles(std::uint64_t r, std::uint64_t c) {
    return NDArray::make(DType::Double, {r, c});
}

std::vector<std::pair<std::string, Value>> cases() {
    std::vector<std::pair<std::string, Value>> out;
    std::mt19937_64 rng(1);
    std::normal_distribution<double> normal;
    const std::uint64_t n = 2048;

    NDArray a = doubles(n, n);

    for (std::uint64_t k = 0; k < n * n; ++k) {
        a.mutable_data<double>()[k] = normal(rng);
    }

    out.push_back(std::make_pair(std::string("rand_big"), Value(a)));

    NDArray s = doubles(n, n);

    for (std::uint64_t k = 0; k < n * n; ++k) {
        s.mutable_data<double>()[k] = std::sin(static_cast<double>(k) * 1e-4) * 100 + std::cos(static_cast<double>(k) * 3.7e-3);
    }

    out.push_back(std::make_pair(std::string("smooth_big"), Value(s)));

    NDArray z = doubles(n, n);
    std::memset(z.mutable_bytes(), 0, z.nbytes());
    out.push_back(std::make_pair(std::string("zero_big"), Value(z)));

    NDArray i = NDArray::make(DType::Int32, {n, n});
    std::uniform_int_distribution<std::int32_t> below(0, 999999);

    for (std::uint64_t k = 0; k < n * n; ++k) {
        i.mutable_data<std::int32_t>()[k] = below(rng);
    }

    out.push_back(std::make_pair(std::string("int_big"), Value(i)));

    Value small = Value::object();

    for (int k = 1; k <= 1000; ++k) {
        NDArray v = doubles(1, 100);

        for (int j = 0; j < 100; ++j) {
            v.mutable_data<double>()[j] = std::uniform_real_distribution<double>()(rng);
        }

        char key[16];
        std::snprintf(key, sizeof key, "v%04d", k);
        small.append(key, Value(v));
    }

    out.push_back(std::make_pair(std::string("small"), small));

    Value nested = Value::object();
    Value list = Value::array();
    list.push_back(Value(1));
    list.push_back(Value("text"));
    NDArray i16 = NDArray::make(DType::Int16, std::vector<std::uint64_t>(1, 100));

    for (int k = 0; k < 100; ++k) {
        i16.mutable_data<std::int16_t>()[k] = static_cast<std::int16_t>(k + 1);
    }

    list.push_back(Value(i16));
    nested.append("a", std::move(list));
    Value inner = Value::object();
    NDArray x = doubles(100, 100);

    for (int k = 0; k < 10000; ++k) {
        x.mutable_data<double>()[k] = std::uniform_real_distribution<double>()(rng);
    }

    inner.append("x", Value(x));
    inner.append("y", Value("abc"));
    nested.append("s", std::move(inner));
    out.push_back(std::make_pair(std::string("nested"), nested));
    return out;
}

struct Fmt {
    const char* name;
    const char* ext;
    const char* zip;
};

std::size_t file_size(const std::string& p) {
    std::FILE* f = std::fopen(p.c_str(), "rb");

    if (!f) {
        return 0;
    }

    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fclose(f);
    return static_cast<std::size_t>(n);
}

void run(const std::string& name, const Value& v, const std::string& dir, int repeats, bool tree) {
    static const Fmt big[] = {{"bjd", "bjd", ""}, {"bjd_zlib", "bjd", "zlib"}, {"bjd_zstd", "bjd", "zstd"},
        {"bjd_lz4", "bjd", "lz4"}, {"json_zstd", "json", "zstd"}, {"msgpack", "msgpack", ""}
    };
    static const Fmt docs[] = {{"json", "json", ""}, {"bjd", "bjd", ""}, {"ubjson", "ubj", ""}, {"msgpack", "msgpack", ""}};
    const Fmt* fmts = tree ? docs : big;
    const std::size_t nf = tree ? sizeof(docs) / sizeof(docs[0]) : sizeof(big) / sizeof(big[0]);

    for (std::size_t f = 0; f < nf; ++f) {
        const std::string path = dir + "/bench_" + name + "_" + fmts[f].name + "." + fmts[f].ext;
        SaveOptions so;
        so.jdata.compression = fmts[f].zip;
        so.jdata.compress_min = 0;
        double ts = 1e30, tl = 1e30;

        for (int r = 0; r < repeats; ++r) {
            std::remove(path.c_str());
            double t = now();
            save(path, v, so);
            ts = std::min(ts, now() - t);
        }

        for (int r = 0; r < repeats; ++r) {
            double t = now();
            {
                Value back = load(path);
                (void)back;
            }
            tl = std::min(tl, now() - t);
        }

        std::printf("%s,%s,%.4f,%.4f,%zu\n", name.c_str(), fmts[f].name, ts, tl, file_size(path));
        std::fflush(stdout);
        std::remove(path.c_str());
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const int repeats = argc > 2 ? std::max(1, std::atoi(argv[2])) : 3;
    std::printf("# jdai %s, %d threads, best of %d, files in %s\n", version(), threads(), repeats, dir.c_str());
    std::printf("case,format,save_s,load_s,bytes\n");

    std::vector<std::pair<std::string, Value>> all = cases();

    for (std::size_t k = 0; k < all.size(); ++k) {
        run(all[k].first, all[k].second, dir, repeats, false);
    }

    // JSON-Mmap: one small member of a 256 MiB file (.pmat: a table), read through the table or by a
    // full load (save_s: the save with its table; load_s: the member alone; the _full row a full load)
    {
        Value big = Value::object();
        std::mt19937_64 rng(2);

        for (int k = 0; k < 8; ++k) {
            NDArray a = NDArray::make(DType::Double, {2048, 2048});

            for (std::uint64_t i = 0; i < a.numel(); ++i) {
                a.mutable_data<double>()[i] = static_cast<double>(rng() >> 11) / 9007199254740992.0;
            }

            big.append("a" + std::to_string(k), Value(a));
        }

        big.append("note", Value("the small member"));

        for (const char* ext : {
                    "pmat", "jmat"
                }) {
            const std::string path = dir + "/bench_member." + ext;
            const bool json = std::string(ext) == "jmat";
            Value v = json ? Value::object() : big;

            if (json) {                     // JSON: 1/8 of the data (text is slow to write and read)
                v.append("a0", Value(*big.find("a0")));
                v.append("note", Value("the small member"));
            }

            double ts = 1e30, tm = 1e30, tf = 1e30;

            for (int r = 0; r < repeats; ++r) {
                std::remove(path.c_str());
                const double t = now();
                save(path, v);
                ts = std::min(ts, now() - t);
            }

            LoadOptions one;
            one.keys = {"note"};

            for (int r = 0; r < repeats; ++r) {
                double t = now();
                Value m = load(path, one);
                tm = std::min(tm, now() - t);

                if (!m.find("note")) {
                    std::fprintf(stderr, "member read failed\n");
                    return 1;
                }

                t = now();
                {
                    Value all = load(path);
                }
                tf = std::min(tf, now() - t);
            }

            std::printf("member_%s,%s_table,%.4f,%.6f,%zu\n", ext, ext, ts, tm, file_size(path));
            std::printf("member_%s,%s_full_load,%.4f,%.6f,%zu\n", ext, ext, ts, tf, file_size(path));
            std::remove(path.c_str());
        }
    }

    for (int k = 3; k < argc; ++k) {
        const std::string p = argv[k];
        std::string base = p.substr(p.find_last_of("/\\") + 1);
        base = base.substr(0, base.find('.'));
        LoadOptions lo;
        lo.json.integers = true;
        run(base, load(p, lo), dir, repeats, true);
    }

    return 0;
}
