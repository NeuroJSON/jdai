// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file check.hpp  @brief A minimal test harness: TEST(name) bodies, CHECK(cond), run by main() */

#pragma once

#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace jdtest {

struct Case {
    const char* name;
    void (*fn)();
};

inline std::vector<Case>& cases() {
    static std::vector<Case> c;
    return c;
}

inline int& failures() {
    static int f = 0;
    return f;
}

struct Reg {
    Reg(const char* n, void (*f)()) {
        Case c = {n, f};
        cases().push_back(c);
    }
};

inline std::string& refdir() {
    static std::string d = JDAI_TEST_DIR "/reference/";
    return d;
}

inline std::vector<std::uint8_t> file(const std::string& path) {
    std::ifstream s(path.c_str(), std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(s)), std::istreambuf_iterator<char>());
}

inline bool exists(const std::string& path) {
    return std::ifstream(path.c_str()).good();
}

} // namespace jdtest

#define TEST(name) \
    static void test_##name(); \
    static jdtest::Reg reg_##name(#name, test_##name); \
    static void test_##name()

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++jdtest::failures(); \
        } \
    } while (0)

#define CHECK_THROWS(expr) \
    do { \
        bool thrown_ = false; \
        try { \
            expr; \
        } catch (...) { \
            thrown_ = true; \
        } \
        if (!thrown_) { \
            std::fprintf(stderr, "  FAILED %s:%d: no exception from %s\n", __FILE__, __LINE__, #expr); \
            ++jdtest::failures(); \
        } \
    } while (0)

#define JDAI_TEST_MAIN \
    int main(int argc, char** argv) { \
        int ran = 0; \
        for (std::size_t i = 0; i < jdtest::cases().size(); ++i) { \
            const jdtest::Case& c = jdtest::cases()[i]; \
            if (argc > 1 && std::string(argv[1]) != c.name) continue; \
            const int before = jdtest::failures(); \
            try { \
                c.fn(); \
            } catch (const std::exception& e) { \
                std::fprintf(stderr, "  FAILED %s: exception: %s\n", c.name, e.what()); \
                ++jdtest::failures(); \
            } \
            std::printf("%s %s\n", jdtest::failures() == before ? "ok  " : "FAIL", c.name); \
            ++ran; \
        } \
        std::printf("%d tests, %d failed checks\n", ran, jdtest::failures()); \
        return jdtest::failures() ? 1 : 0; \
    }
