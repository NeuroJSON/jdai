// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file bench_cxx_api.cpp
 * @brief neurojson::jdata against nlohmann/json, the same operations written the same way:
 *
 *     bench_cxx_api [repeats] [document.json ...]
 *
 * Built with -DJDAI_BUILD_BENCH=ON; nlohmann/json is compared when CMake finds its header
 * (nlohmann/json.hpp on the include path, or -DJDAI_NLOHMANN_INCLUDE=dir). Prints CSV:
 * case,library,ms (the best of the repeats).
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "jdai/jdai.hpp"

#ifdef JDAI_WITH_NLOHMANN
    #include <nlohmann/json.hpp>
#endif

namespace {

int repeats = 5;
volatile double sink = 0;

double best_ms(const std::function<void()>& f) {
    double t = 1e30;

    for (int r = 0; r < repeats; ++r) {
        const auto a = std::chrono::steady_clock::now();
        f();
        const auto b = std::chrono::steady_clock::now();
        t = std::min(t, std::chrono::duration<double, std::milli>(b - a).count());
    }

    return t;
}

void row(const std::string& c, const char* lib, double ms) {
    std::printf("%s,%s,%.3f\n", c.c_str(), lib, ms);
    std::fflush(stdout);
}

std::vector<std::string> keys(std::size_t n) {
    std::vector<std::string> k;

    for (std::size_t i = 0; i < n; ++i) {
        k.push_back("key" + std::to_string(static_cast<unsigned long long>(i)));
    }

    return k;
}

template <typename J>
void run(const char* lib, const std::vector<std::string>& docs) {
    const std::vector<std::string> k1000 = keys(1000), k100k = keys(100000);
    std::vector<double> vec(1000000);

    for (std::size_t i = 0; i < vec.size(); ++i) {
        vec[i] = std::sin(0.001 * static_cast<double>(i));
    }

    // members added one by one
    row("object of 100000 members: j[key] = i", lib, best_ms([&] {
        J j;

        for (std::size_t i = 0; i < k100k.size(); ++i) {
            j[k100k[i]] = static_cast<int>(i);
        }
        sink = sink + static_cast<double>(j.size());
    }));

    // a nested document from initializer lists, many times
    row("10000 small documents from initializer lists", lib, best_ms([&] {
        for (int i = 0; i < 10000; ++i) {
            J j = {{"id", i}, {"name", "scan"}, {"tags", {"a", "b", "c"}}, {"pos", {{"x", 1.5}, {"y", 2.5}}}};
            sink = sink + static_cast<double>(j.size());
        }
    }));

    // a vector of a million doubles in and out
    J big;
    row("std::vector<double>(1e6) to a value", lib, best_ms([&] {
        J j = vec;
        big = j;
    }));
    row("the value back to std::vector<double>", lib, best_ms([&] {
        std::vector<double> back = big.template get<std::vector<double>>();
        sink = sink + back[10];
    }));

    // lookups in an object of 1000 members
    J obj;

    for (std::size_t i = 0; i < k1000.size(); ++i) {
        obj[k1000[i]] = static_cast<int>(i);
    }

    const J& cobj = obj;
    std::mt19937 rng(1);
    std::vector<std::size_t> pick(1000000);

    for (std::size_t i = 0; i < pick.size(); ++i) {
        pick[i] = rng() % k1000.size();
    }

    row("1e6 lookups in an object of 1000 members: j.at(key)", lib, best_ms([&] {
        long long s = 0;

        for (std::size_t i = 0; i < pick.size(); ++i) {
            s += cobj.at(k1000[pick[i]]).template get<int>();
        }
        sink = sink + static_cast<double>(s);
    }));

    // iteration
    row("iterate the 100000-member object and sum the values", lib, best_ms([&] {
        J j;

        for (std::size_t i = 0; i < k100k.size(); ++i) {
            j[k100k[i]] = static_cast<int>(i);
        }
        long long s = 0;

        for (auto& el : j.items()) {
            s += el.value().template get<int>();
        }
        sink = sink + static_cast<double>(s);
    }));

    // BJData
    J bjdoc = {{"v", vec}, {"n", 3}};
    std::vector<std::uint8_t> bytes;
    row("the vector of 1e6 doubles to BJData", lib, best_ms([&] { bytes = J::to_bjdata(bjdoc); }));
    row("the vector of 1e6 doubles from BJData", lib, best_ms([&] {
        J j = J::from_bjdata(bytes);
        sink = sink + static_cast<double>(j.size());
    }));

    // JSON documents
    for (std::size_t d = 0; d < docs.size(); ++d) {
        std::ifstream f(docs[d].c_str(), std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string name = docs[d].substr(docs[d].find_last_of("/\\") + 1);
        J doc;
        row("parse " + name, lib, best_ms([&] { doc = J::parse(text); }));
        row("dump " + name, lib, best_ms([&] {
            std::string s = doc.dump();
            sink = sink + static_cast<double>(s.size());
        }));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        repeats = std::max(1, std::atoi(argv[1]));
    }

    std::vector<std::string> docs(argv + std::min(argc, 2), argv + argc);
    std::printf("# jdai %s", jdai::version());
#ifdef JDAI_WITH_NLOHMANN
    std::printf(", nlohmann/json %d.%d.%d", NLOHMANN_JSON_VERSION_MAJOR, NLOHMANN_JSON_VERSION_MINOR, NLOHMANN_JSON_VERSION_PATCH);
#endif
    std::printf("; best of %d; ms\ncase,library,ms\n", repeats);
    run<neurojson::jdata>("neurojson::jdata", docs);
#ifdef JDAI_WITH_NLOHMANN
    run<nlohmann::json>("nlohmann::json", docs);
    run<nlohmann::ordered_json>("nlohmann::ordered_json", docs);
#endif
    return sink > 0 ? 0 : 0;
}
