// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    json.cpp
 * @brief   JSON text reader and writer
 *
 * The reader follows mimagen's jsonlab loader (mima_jsonlab.cpp): strings are copied in runs up
 * to the next quote or escape, \u escapes join surrogate pairs, and numbers are checked against
 * the JSON grammar. Numbers are converted without the C locale's help where that is exact (up to
 * 19 significant digits and a power of ten up to 22: Clinger's fast path), so a host process
 * with another decimal separator does not change them. Rectangular lists of numbers can be read
 * straight into one NDArray. The writer prints doubles in the shortest form that reads back
 * exactly.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#include "bits.hpp"
#include "fast_float/fast_float.h"
#include "fileio.hpp"
#include "jdai/bjdata.hpp"
#include "jdai/json.hpp"
#include "jdai/builder.hpp"
#include "jdai/mmap.hpp"
#include "mmap_internal.hpp"
#include "ryu/ryu.h"
#include "threads.hpp"

namespace jdai {

namespace {

inline bool is_ws(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

void put_utf8(std::string& o, std::uint32_t cp) {
    const int extra = cp < 0x80 ? 0 : (cp < 0x800 ? 1 : (cp < 0x10000 ? 2 : 3));
    static const unsigned char lead[] = {0x00, 0xC0, 0xE0, 0xF0};
    o.push_back(static_cast<char>(lead[extra] | (cp >> (6 * extra))));

    for (int k = extra - 1; k >= 0; --k) {
        o.push_back(static_cast<char>(0x80 | ((cp >> (6 * k)) & 0x3F)));
    }
}

const double kPow10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                         1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
                        };

/** @brief A validated JSON number token as a double: exact and independent of the locale (fast_float) */
double to_double(const char* b, std::size_t len) {
    double d = 0;
    fast_float::from_chars(b, b + len, d);
    return d;
}

struct JsonReader {
    const char* s;
    std::size_t n;
    const JsonReadOptions& o;
    int depth = 0;
    std::string path = "$";                 ///< the JSON-Mmap path of the value being read (o.mmap)

    /** @brief The value at p (after `before` white-space bytes), located under path sub */
    Value located(std::size_t& p, const std::string& sub, std::size_t before) {
        MmapEntry e;
        e.path = sub;
        e.start = p + 1;
        e.before = before;
        e.fields = before ? 3 : 2;
        o.mmap->entries.push_back(e);
        const std::size_t row = o.mmap->entries.size() - 1;
        std::string base;
        base.swap(path);
        path = sub;
        Value v = value(p);
        path.swap(base);
        o.mmap->entries[row].length = p - (o.mmap->entries[row].start - 1);
        o.mmap->entries[row].after = skip(p) - p;
        return v;
    }

    JsonReader(const char* b, std::size_t len, const JsonReadOptions& opt) : s(b), n(len), o(opt) {}

    [[noreturn]] void bad(std::size_t p, const std::string& what) const {
        throw Error("json: " + what, p);
    }

    std::size_t skip(std::size_t p) const {
        while (p < n && is_ws(s[p])) {
            ++p;
        }

        return p;
    }

    bool hex4(std::size_t q, std::uint32_t& v) const {
        if (q + 4 > n) {
            return false;
        }

        v = 0;

        for (std::size_t k = q; k < q + 4; ++k) {
            const char h = s[k];
            int d;

            if (h >= '0' && h <= '9') {
                d = h - '0';
            } else if (h >= 'a' && h <= 'f') {
                d = h - 'a' + 10;
            } else if (h >= 'A' && h <= 'F') {
                d = h - 'A' + 10;
            } else {
                return false;
            }

            v = v * 16 + static_cast<std::uint32_t>(d);
        }

        return true;
    }

    /** @brief A string's text (the opening quote at p); p ends after the closing quote */
    std::string text(std::size_t& p) const {
        std::string out;
        ++p;

        for (;;) {
            // the run up to the next quote or escape, copied at once (base64 payloads are long runs)
            std::size_t q = p;

            while (q < n && s[q] != '"' && s[q] != '\\') {
                if (static_cast<unsigned char>(s[q]) < 0x20) {
                    bad(q, "a control character inside a string");
                }

                ++q;
            }

            out.append(s + p, q - p);
            p = q;

            if (p >= n) {
                bad(p, "the text ends inside a string");
            }

            if (s[p] == '"') {
                ++p;
                return out;
            }

            if (p + 1 >= n) {
                bad(p, "the text ends right after an escape character");
            }

            const char e = s[p + 1];
            p += 2;

            switch (e) {
                case '"':
                case '\\':
                case '/':
                    out.push_back(e);
                    break;

                case 'b':
                    out.push_back('\b');
                    break;

                case 'f':
                    out.push_back('\f');
                    break;

                case 'n':
                    out.push_back('\n');
                    break;

                case 'r':
                    out.push_back('\r');
                    break;

                case 't':
                    out.push_back('\t');
                    break;

                case 'u': {
                    std::uint32_t cp;

                    if (!hex4(p, cp)) {
                        bad(p, "a \\u escape needs four hexadecimal digits");
                    }

                    p += 4;

                    if (cp >= 0xD800 && cp < 0xDC00 && p + 6 <= n && s[p] == '\\' && s[p + 1] == 'u') {
                        std::uint32_t lo;

                        if (hex4(p + 2, lo) && lo >= 0xDC00 && lo < 0xE000) {
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            p += 6;
                        }
                    }

                    if (cp >= 0xD800 && cp < 0xE000) {
                        cp = 0xFFFD;                // an unpaired surrogate has no UTF-8 form: U+FFFD
                    }

                    put_utf8(out, cp);
                    break;
                }

                default:
                    bad(p - 2, std::string("an unknown escape \\") + e);
            }
        }
    }

    /** @brief A number token at p: its value (as double, or exact integer when big_integers asks) */
    Value number(std::size_t& p) const {
        const std::size_t start = p;
        bool neg = false;

        if (s[p] == '-') {
            neg = true;
            ++p;
        }

        if (p >= n || !is_digit(s[p])) {
            if (o.allow_nan && neg && n - p >= 8 && std::memcmp(s + p, "Infinity", 8) == 0) {
                p += 8;
                return Value(-std::numeric_limits<double>::infinity());
            }

            bad(start, "a number was expected");
        }

        std::uint64_t mant = 0;
        int digits = 0, dropped = 0;           // significant digits kept, integer digits beyond 19
        // a whole number of 20 digits that still fits 64 bits (10^19 to 2^64 - 1): kept apart, for
        // the integer results only (the floating-point path keeps 19 digits)
        std::uint64_t mant20 = 0;
        bool fits20 = false;
        const bool leading_zero = s[p] == '0';

        while (p < n && is_digit(s[p])) {
            if (digits < 19) {
                if (mant || s[p] != '0') {
                    mant = mant * 10 + static_cast<std::uint64_t>(s[p] - '0');
                    ++digits;
                }
            } else {
                const std::uint64_t d = static_cast<std::uint64_t>(s[p] - '0');

                fits20 = dropped == 0 && mant <= (std::numeric_limits<std::uint64_t>::max() - d) / 10;

                if (fits20) {
                    mant20 = mant * 10 + d;
                }

                ++dropped;
            }

            ++p;
        }

        const bool whole20 = fits20 && dropped == 1;   // exactly 20 digits, within 64 bits

        if (leading_zero && p - start - (neg ? 1 : 0) > 1) {
            bad(start, "a number with a leading zero");
        }

        int exp10 = dropped;
        bool integral = true;

        if (p < n && s[p] == '.') {
            integral = false;
            ++p;

            if (p >= n || !is_digit(s[p])) {
                bad(p, "a digit was expected after '.'");
            }

            while (p < n && is_digit(s[p])) {
                if (digits < 19) {
                    if (mant || s[p] != '0') {
                        mant = mant * 10 + static_cast<std::uint64_t>(s[p] - '0');
                        ++digits;
                    }

                    --exp10;
                } else {
                    // beyond 19 digits: the fast path no longer applies
                    dropped = 1000;
                }

                ++p;
            }
        }

        if (p < n && (s[p] == 'e' || s[p] == 'E')) {
            integral = false;
            ++p;
            bool eneg = false;

            if (p < n && (s[p] == '+' || s[p] == '-')) {
                eneg = s[p] == '-';
                ++p;
            }

            if (p >= n || !is_digit(s[p])) {
                bad(p, "a digit was expected in the exponent");
            }

            int e = 0;

            while (p < n && is_digit(s[p])) {
                if (e < 100000) {
                    e = e * 10 + (s[p] - '0');
                }

                ++p;
            }

            exp10 += eneg ? -e : e;
        }

        if (integral && o.integers) {
            if (whole20 && !neg) {
                return Value::uinteger(mant20, DType::UInt64);   // above 10^19: beyond int64 too
            }

            if (dropped == 0) {
                if (!neg) {
                    return mant <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
                           ? Value::integer(static_cast<std::int64_t>(mant), DType::Int64)
                           : Value::uinteger(mant, DType::UInt64);
                }

                if (mant <= (std::uint64_t(1) << 63)) {
                    return Value::integer(static_cast<std::int64_t>(0 - mant), DType::Int64);
                }
            }

            return Value::bignum(std::string(s + start, p - start));
        }

        // whole numbers that a double cannot hold exactly
        if (integral && o.big_integers && whole20 && !neg) {
            return Value::uinteger(mant20, DType::UInt64);
        }

        if (integral && o.big_integers && dropped == 0 && mant > (std::uint64_t(1) << 53)) {
            if (!neg) {
                return Value::uinteger(mant, DType::UInt64);
            }

            if (mant <= (std::uint64_t(1) << 63)) {
                return Value::integer(static_cast<std::int64_t>(0 - mant), DType::Int64);
            }
        }

        // exact: a mantissa below 2^53 and a power of ten a double holds exactly
        if (dropped < 1000 && mant <= (std::uint64_t(1) << 53) && exp10 >= -22 && exp10 <= 22) {
            double d = static_cast<double>(mant);
            d = exp10 < 0 ? d / kPow10[-exp10] : d * kPow10[exp10];
            return Value(neg ? -d : d);
        }

        if (mant == 0 && dropped < 1000) {
            return Value(neg ? -0.0 : 0.0);
        }

        return Value(to_double(s + start, p - start));
    }

    Value value(std::size_t& p) {
        return stack_guard([&]() {
            return value_here(p);
        });
    }

    Value value_here(std::size_t& p) {
        p = skip(p);

        if (p >= n) {
            bad(p, "a value was expected");
        }

        if (++depth > o.max_depth) {
            bad(p, "the data are nested too deeply");
        }

        Value v;
        const char c = s[p];

        if (c == '"') {
            v = Value(text(p));
        } else if (c == '{') {
            v = object(p);
        } else if (c == '[') {
            v = array(p);
        } else if (c == '-' || is_digit(c)) {
            v = number(p);
        } else if (n - p >= 4 && std::memcmp(s + p, "true", 4) == 0) {
            p += 4;
            v = Value(true);
        } else if (n - p >= 5 && std::memcmp(s + p, "false", 5) == 0) {
            p += 5;
            v = Value(false);
        } else if (n - p >= 4 && std::memcmp(s + p, "null", 4) == 0) {
            p += 4;
        } else if (o.allow_nan && n - p >= 3 && std::memcmp(s + p, "NaN", 3) == 0) {
            p += 3;
            v = Value(std::numeric_limits<double>::quiet_NaN());
        } else if (o.allow_nan && n - p >= 8 && std::memcmp(s + p, "Infinity", 8) == 0) {
            p += 8;
            v = Value(std::numeric_limits<double>::infinity());
        } else {
            bad(p, "a value was expected");
        }

        --depth;
        return v;
    }

    // ---- into a builder ----

    std::string scratch;                    ///< text with escapes, decoded

    /** @brief The string at p (on its quote) to the builder: in place when it has no escapes */
    void string_to(std::size_t& p, Builder& b, bool key) {
        std::size_t q = p + 1;

        while (q < n && s[q] != '"' && s[q] != '\\' && static_cast<unsigned char>(s[q]) >= 0x20) {
            ++q;
        }

        if (q < n && s[q] == '"') {
            if (key) {
                b.key(s + p + 1, q - p - 1);
            } else {
                b.string(s + p + 1, q - p - 1);
            }

            p = q + 1;
            return;
        }

        scratch = text(p);

        if (key) {
            b.key(scratch.data(), scratch.size());
        } else {
            b.string(scratch.data(), scratch.size());
        }
    }

    void emit(std::size_t& p, Builder& b) {
        stack_guard([&]() {
            emit_here(p, b);
        });
    }

    void emit_here(std::size_t& p, Builder& b) {
        p = skip(p);

        if (p >= n) {
            bad(p, "a value was expected");
        }

        if (++depth > o.max_depth) {
            bad(p, "the data are nested too deeply");
        }

        const char c = s[p];

        if (c == '"') {
            string_to(p, b, false);
        } else if (c == '{') {
            emit_object(p, b);
        } else if (c == '[') {
            emit_array(p, b);
        } else if (c == '-' || is_digit(c)) {
            const Value v = number(p);

            if (v.kind() == Value::BigNum) {
                b.bignum(v.str().data(), v.str().size());
            } else if (dtype_is_signed(v.dtype())) {
                b.integer(v.as_int64(), v.dtype());
            } else if (dtype_is_integer(v.dtype())) {
                b.uinteger(v.as_uint64(), v.dtype());
            } else {
                b.real(v.as_double(), v.dtype());
            }
        } else if (n - p >= 4 && std::memcmp(s + p, "true", 4) == 0) {
            p += 4;
            b.boolean(true);
        } else if (n - p >= 5 && std::memcmp(s + p, "false", 5) == 0) {
            p += 5;
            b.boolean(false);
        } else if (n - p >= 4 && std::memcmp(s + p, "null", 4) == 0) {
            p += 4;
            b.null();
        } else if (o.allow_nan && n - p >= 3 && std::memcmp(s + p, "NaN", 3) == 0) {
            p += 3;
            b.real(std::numeric_limits<double>::quiet_NaN(), DType::Double);
        } else if (o.allow_nan && n - p >= 8 && std::memcmp(s + p, "Infinity", 8) == 0) {
            p += 8;
            b.real(std::numeric_limits<double>::infinity(), DType::Double);
        } else {
            bad(p, "a value was expected");
        }

        --depth;
    }

    void emit_object(std::size_t& p, Builder& b) {
        p = skip(p + 1);
        b.begin_object(0);

        if (p < n && s[p] == '}') {
            ++p;
            b.end_object();
            return;
        }

        for (;;) {
            p = skip(p);

            if (p >= n || s[p] != '"') {
                bad(p, "a member name was expected");
            }

            string_to(p, b, true);
            p = skip(p);

            if (p >= n || s[p] != ':') {
                bad(p, "':' was expected");
            }

            ++p;
            emit(p, b);
            p = skip(p);

            if (p < n && s[p] == ',') {
                ++p;
                continue;
            }

            if (p < n && s[p] == '}') {
                ++p;
                b.end_object();
                return;
            }

            bad(p, "',' or '}' was expected");
        }
    }

    void emit_array(std::size_t& p, Builder& b) {
        p = skip(p + 1);
        b.begin_array(0);

        if (p < n && s[p] == ']') {
            ++p;
            b.end_array();
            return;
        }

        for (;;) {
            emit(p, b);
            p = skip(p);

            if (p < n && s[p] == ',') {
                ++p;
                continue;
            }

            if (p < n && s[p] == ']') {
                ++p;
                b.end_array();
                return;
            }

            bad(p, "',' or ']' was expected");
        }
    }

    Value object(std::size_t& p) {
        Members m;
        p = skip(p + 1);

        if (p < n && s[p] == '}') {
            ++p;
            return Value::object(std::move(m));
        }

        for (;;) {
            p = skip(p);

            if (p >= n || s[p] != '"') {
                bad(p, "a member name was expected");
            }

            std::string key = text(p);
            p = skip(p);

            if (p >= n || s[p] != ':') {
                bad(p, "':' was expected");
            }

            ++p;

            if (o.mmap) {
                const std::size_t colon = p;
                p = skip(p);
                Value v = located(p, mmap_member(path, key), p - colon);
                m.push_back(std::make_pair(std::move(key), std::move(v)));
            } else {
                Value v = value(p);
                m.push_back(std::make_pair(std::move(key), std::move(v)));
            }

            p = skip(p);

            if (p < n && s[p] == ',') {
                ++p;
                continue;
            }

            if (p < n && s[p] == '}') {
                ++p;
                return Value::object(std::move(m));
            }

            bad(p, "',' or '}' was expected");
        }
    }

    /** @brief Whether a list of items is a rectangular nesting of numbers; its dims if so */
    static bool rectangular(const std::vector<Value>& items, std::vector<std::uint64_t>& dims) {
        dims.assign(1, items.size());

        if (items.empty()) {
            return false;
        }

        if (items[0].is_ndarray()) {
            // inner lists already collapsed: all the same shape, doubles
            const NDArray& a = items[0].nd();

            if (a.dtype != DType::Double || a.order != Order::RowMajor) {
                return false;
            }

            for (std::size_t k = 1; k < items.size(); ++k) {
                if (!items[k].is_ndarray() || items[k].nd().dims != a.dims || items[k].nd().dtype != DType::Double) {
                    return false;
                }
            }

            dims.insert(dims.end(), a.dims.begin(), a.dims.end());
            return true;
        }

        for (std::size_t k = 0; k < items.size(); ++k) {
            if (!items[k].is_number() || items[k].dtype() != DType::Double) {
                return false;
            }
        }

        return true;
    }

    Value array(std::size_t& p) {
        std::vector<Value> items;
        const std::size_t opened = p + 1;   // after '[' (the first item's white space starts here)
        p = skip(p + 1);

        if (p < n && s[p] == ']') {
            ++p;
            return Value::array();
        }

        for (;;) {
            if (o.mmap) {
                const std::size_t after = items.empty() ? opened : p;
                p = skip(p);
                items.push_back(located(p, mmap_item(path, items.size()), p - after));
            } else {
                items.push_back(value(p));
            }

            p = skip(p);

            if (p < n && s[p] == ',') {
                ++p;
                continue;
            }

            if (p < n && s[p] == ']') {
                ++p;
                break;
            }

            bad(p, "',' or ']' was expected");
        }

        std::vector<std::uint64_t> dims;

        if (o.numeric_arrays && rectangular(items, dims)) {
            NDArray a = NDArray::make(DType::Double, dims, Order::RowMajor, false, o.allocator);
            double* d = a.mutable_data<double>();

            if (items[0].is_ndarray()) {
                const std::size_t inner = static_cast<std::size_t>(items[0].nd().numel());

                for (std::size_t k = 0; k < items.size(); ++k) {
                    std::memcpy(d + k * inner, items[k].nd().bytes(), inner * sizeof(double));
                }
            } else {
                for (std::size_t k = 0; k < items.size(); ++k) {
                    d[k] = items[k].as_double();
                }
            }

            return Value(std::move(a));
        }

        return Value::array(std::move(items));
    }
};

// ----------------------------------------------------------------------
// Writing
// ----------------------------------------------------------------------

void append_uint(std::string& out, std::uint64_t u) {
    char buf[24];
    char* e = buf + sizeof(buf);
    char* b = e;

    do {
        *--b = static_cast<char>('0' + u % 10);
        u /= 10;
    } while (u);

    out.append(b, static_cast<std::size_t>(e - b));
}

void append_int(std::string& out, std::int64_t i) {
    if (i < 0) {
        out.push_back('-');
        append_uint(out, std::uint64_t(0) - static_cast<std::uint64_t>(i));
    } else {
        append_uint(out, static_cast<std::uint64_t>(i));
    }
}

/**
 * @brief Shortest round-trip digits (Ryu) laid out as printf's %.Pg would, P being the larger of
 * the digits needed and minprec: fixed notation for decimal exponents from -4 to P - 1, else
 * d.ddde+XX. Returns the text's length.
 */
int shortest(double d, bool single, int minprec, char* out) {
    char r[32];
    const int len = single ? f2s_buffered_n(static_cast<float>(d), r) : d2s_buffered_n(d, r);
    r[len] = '\0';
    // Ryu writes [-]D[.DDD]E[-]X
    const char* q = r;
    bool neg = false;

    if (*q == '-') {
        neg = true;
        ++q;
    }

    char digits[24];
    int nd = 0;

    for (; *q && *q != 'E'; ++q) {
        if (*q != '.') {
            digits[nd++] = *q;
        }
    }

    const int e = *q == 'E' ? std::atoi(q + 1) : 0;   // the exponent of digits[0]
    const int P = nd > minprec ? nd : minprec;
    char* o = out;

    if (neg) {
        *o++ = '-';
    }

    if (e < -4 || e >= P) {
        *o++ = digits[0];

        if (nd > 1) {
            *o++ = '.';

            for (int k = 1; k < nd; ++k) {
                *o++ = digits[k];
            }
        }

        o += std::sprintf(o, "e%c%02d", e < 0 ? '-' : '+', e < 0 ? -e : e);
    } else if (e < 0) {
        *o++ = '0';
        *o++ = '.';

        for (int k = 0; k < -e - 1; ++k) {
            *o++ = '0';
        }

        for (int k = 0; k < nd; ++k) {
            *o++ = digits[k];
        }
    } else {
        for (int k = 0; k <= e; ++k) {
            *o++ = k < nd ? digits[k] : '0';
        }

        if (nd > e + 1) {
            *o++ = '.';

            for (int k = e + 1; k < nd; ++k) {
                *o++ = digits[k];
            }
        }
    }

    *o = '\0';
    return static_cast<int>(o - out);
}

struct JsonWriter {
    const JsonWriteOptions& o;
    std::string& out;
    std::size_t origin = 0;                 ///< where the written value starts in out (o.locate)
    std::string member;                     ///< the path of the top-level member being written

    JsonWriter(const JsonWriteOptions& opt, std::string& s) : o(opt), out(s), origin(s.size()) {}

    /** @brief A locator from out[a] to out[b] (white space measured later) */
    void locate(const std::string& path, std::size_t a, std::size_t b) {
        MmapEntry e;
        e.path = path;
        e.start = a - origin + 1;
        e.length = b - a;
        e.fields = 4;
        o.locate->entries.push_back(e);
    }

    void newline(int level) {
        if (o.indent.empty()) {
            return;
        }

        out.push_back('\n');

        for (int k = 0; k < level; ++k) {
            out += o.indent;
        }
    }

    void nonfinite(double d) {
        switch (o.nonfinite) {
            case JsonWriteOptions::NonFiniteNull:
            case JsonWriteOptions::NonFiniteAuto:
                out += "null";
                return;

            case JsonWriteOptions::NonFiniteJData:
                out += d != d ? "\"_NaN_\"" : d > 0 ? "\"_Inf_\"" : "\"-_Inf_\"";
                return;

            case JsonWriteOptions::NonFiniteLiteral:
                out += d != d ? "NaN" : d > 0 ? "Infinity" : "-Infinity";
                return;
        }
    }

    /** @brief A double: an integer's digits when whole and exact, else the shortest round trip
     *  (or %.Ng when float_digits asks) */
    void real(double d, bool single) {
        if (!std::isfinite(d)) {
            nonfinite(d);
            return;
        }

        const std::size_t start = out.size();

        if (d == std::floor(d) && std::fabs(d) < 9007199254740992.0 && !(d == 0 && std::signbit(d))) {
            append_int(out, static_cast<std::int64_t>(d));
            point(start);
            return;
        }

        char buf[40];

        if (o.float_digits <= 0) {
            out.append(buf, static_cast<std::size_t>(shortest(d, single, single ? 6 : 15, buf)));
            point(start);
            return;
        }

        // a double has at most 17 significant digits: more would only print noise (and not fit)
        std::snprintf(buf, sizeof buf, "%.*g", std::min(o.float_digits, 17), d);

        // the locale may have written its own decimal separator
        for (char* c = buf; *c; ++c) {
            if (*c == ',') {
                *c = '.';
            }
        }

        out += buf;
        point(start);
    }

    /** @brief float_point: ".0" after a number written from start that reads as an integer */
    void point(std::size_t start) {
        if (o.float_point && out.find_first_of(".eE", start) == std::string::npos) {
            out += ".0";
        }
    }

    void number(const Value& v) {
        const DType t = v.dtype();

        if (dtype_is_signed(t)) {
            append_int(out, v.as_int64());
        } else if (dtype_is_integer(t) || t == DType::Byte) {
            append_uint(out, v.as_uint64());
        } else {
            real(v.as_double(), t != DType::Double);
        }
    }

    void string(const std::string& s) {
        out.push_back('"');
        std::size_t run = 0;

        for (std::size_t k = 0; k < s.size(); ++k) {
            const unsigned char c = static_cast<unsigned char>(s[k]);
            const char* esc = nullptr;

            switch (c) {
                case '"':
                    esc = "\\\"";
                    break;

                case '\\':
                    esc = "\\\\";
                    break;

                case '\b':
                    esc = "\\b";
                    break;

                case '\f':
                    esc = "\\f";
                    break;

                case '\n':
                    esc = "\\n";
                    break;

                case '\r':
                    esc = "\\r";
                    break;

                case '\t':
                    esc = "\\t";
                    break;

                case '/':
                    esc = o.escape_slash ? "\\/" : nullptr;
                    break;

                default:
                    break;
            }

            if (!esc && c >= 0x20) {
                continue;
            }

            out.append(s, run, k - run);
            run = k + 1;

            if (esc) {
                out += esc;
            } else {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            }
        }

        out.append(s, run, s.size() - run);
        out.push_back('"');
    }

    void element(const NDArray& a, std::uint64_t k) {
        const std::uint8_t* q = a.bytes() + static_cast<std::size_t>(k) * a.elem_size();

        switch (a.dtype) {
            case DType::Bool:
                out += *q ? "true" : "false";
                return;

            case DType::Int8:
            case DType::Int16:
            case DType::Int32:
            case DType::Int64: {
                std::uint64_t u = 0;
                const std::size_t es = dtype_size(a.dtype);
                std::memcpy(&u, q, es);

                if (es < 8 && ((u >> (8 * es - 1)) & 1)) {
                    u |= ~std::uint64_t(0) << (8 * es);
                }

                append_int(out, static_cast<std::int64_t>(u));
                return;
            }

            case DType::UInt8:
            case DType::UInt16:
            case DType::UInt32:
            case DType::UInt64:
            case DType::Byte: {
                std::uint64_t u = 0;
                std::memcpy(&u, q, dtype_size(a.dtype));
                append_uint(out, u);
                return;
            }

            case DType::Char:
                string(std::string(1, static_cast<char>(*q)));
                return;

            default:
                real(a.get(k), a.dtype != DType::Double);
        }
    }

    void nested(const NDArray& a, std::size_t level, std::uint64_t& k, int indent) {
        out.push_back('[');
        const std::uint64_t len = a.dims[level];
        const bool inner = level + 1 == a.dims.size();

        for (std::uint64_t i = 0; i < len; ++i) {
            if (i) {
                out.push_back(',');
            }

            if (inner) {
                element(a, k++);
            } else {
                newline(indent + 1);
                nested(a, level + 1, k, indent + 1);
            }
        }

        if (!inner && len) {
            newline(indent);
        }

        out.push_back(']');
    }

    void ndarray(const NDArray& a0, int level) {
        if (a0.complex) {
            throw Error("json: complex arrays have no JSON form; encode them as JData first");
        }

        const NDArray a = a0.order == Order::RowMajor || a0.order_free() ? a0 : a0.to_order(Order::RowMajor);

        // a 1-D char array is text
        if (a.dtype == DType::Char && a.dims.size() == 1) {
            string(std::string(reinterpret_cast<const char*>(a.bytes()), a.nbytes()));
            return;
        }

        if (bits::too_many_empty_rows(a.dims)) {
            throw Error("json: an array without elements has too many empty rows for lists");
        }

        std::uint64_t k = 0;
        nested(a, 0, k, level);
    }

    /** @brief An error when the tiles of a compressed array (_ArrayZipData_) hold NaN or an infinity as a
     *  tile's one value and these are written as null: null there is an empty tile, and reads as 0 */
    void check_tiles(const Value& tiles) const {
        if (o.nonfinite == JsonWriteOptions::NonFiniteJData || o.nonfinite == JsonWriteOptions::NonFiniteLiteral || !tiles.is_array()) {
            return;
        }

        for (const Value& x : tiles.array_items()) {
            if (x.is_number() && !std::isfinite(x.as_double())) {
                throw Error("json: a tile of one value is NaN or an infinity: written as null it would read back as an empty "
                            "tile (0); write NaN and infinities as JData strings (nonfinite 'jdata') or literals, or save "
                            "without constant tiles");
            }
        }
    }

    void any(const Value& v, int level) {
        stack_guard([&]() {
            any_here(v, level);
        });
    }

    void any_here(const Value& v, int level) {
        switch (v.kind()) {
            case Value::Null:
                out += "null";
                return;

            case Value::Bool:
                out += v.as_bool() ? "true" : "false";
                return;

            case Value::Number:
                number(v);
                return;

            case Value::String:
                string(v.str());
                return;

            case Value::BigNum:
                out += v.str();
                return;

            case Value::Array: {
                const std::vector<Value>& items = v.array_items();
                out.push_back('[');

                for (std::size_t k = 0; k < items.size(); ++k) {
                    if (k) {
                        out.push_back(',');
                    }

                    newline(level + 1);

                    if (o.locate && level == 0 && (items[k].is_array() || items[k].is_object() || items[k].is_ndarray())) {
                        // the containers in a root list: each one located (records, rows; not single numbers)
                        member = mmap_item("$", k);
                        const std::size_t a = out.size();
                        any(items[k], level + 1);
                        locate(member, a, out.size());
                    } else {
                        any(items[k], level + 1);
                    }
                }

                if (!items.empty()) {
                    newline(level);
                }

                out.push_back(']');
                return;
            }

            case Value::Object: {
                const Members& m = v.members();
                out.push_back('{');

                for (std::size_t k = 0; k < m.size(); ++k) {
                    if (k) {
                        out.push_back(',');
                    }

                    if (m[k].first == "_ArrayZipData_") {
                        check_tiles(m[k].second);
                    }

                    newline(level + 1);
                    string(m[k].first);
                    out.push_back(':');

                    if (!o.indent.empty()) {
                        out.push_back(' ');
                    }

                    if (o.locate && (level == 0 || (level == 1 && mmapi::payload_key(m[k].first)))) {
                        const std::string path = level == 0 ? mmap_member("$", m[k].first) : mmap_member(member, m[k].first);
                        const std::size_t a = out.size();

                        if (level == 0) {
                            member = path;
                        }

                        any(m[k].second, level + 1);

                        if (level == 0 || out.size() - a >= mmapi::kPayloadLocatorMin) {
                            locate(path, a, out.size());
                        }
                    } else {
                        any(m[k].second, level + 1);
                    }
                }

                if (!m.empty()) {
                    newline(level);
                }

                if (level == 0) {
                    out.append(o.member_room, ' ');
                }

                out.push_back('}');
                return;
            }

            case Value::ND:
                ndarray(v.nd(), level);
                return;

            case Value::Ext:
                throw Error("json: extension values have no JSON form; encode them as JData first");
        }
    }
};

} // namespace

Value parse_json(const char* p, std::size_t n, std::size_t& at, const JsonReadOptions& o) {
    JsonReader r(p, n, o);
    Value v = r.value(at);
    at = r.skip(at);
    return v;
}

Value parse_json(const char* p, std::size_t n, const JsonReadOptions& o) {
    JsonReader r(p, n, o);
    std::size_t at = 0;

    // a UTF-8 byte order mark is skipped
    if (n >= 3 && std::memcmp(p, "\xEF\xBB\xBF", 3) == 0) {
        at = 3;
    }

    std::vector<Value> docs;
    std::size_t docstart = at;
    at = r.skip(at);

    while (at < n) {
        if (o.mmap) {
            const std::string root = docs.empty() ? std::string("$") : "$" + std::to_string(docs.size());
            docs.push_back(r.located(at, root, at - docstart));
            docstart = at;
        } else {
            docs.push_back(r.value(at));
        }

        at = r.skip(at);
    }

    if (docs.empty()) {
        throw Error("json: no data");
    }

    return docs.size() == 1 ? docs[0] : Value::array(std::move(docs));
}

void parse_json(const char* p, std::size_t n, Builder& b, const JsonReadOptions& o) {
    JsonReader r(p, n, o);
    std::size_t at = n >= 3 && std::memcmp(p, "\xEF\xBB\xBF", 3) == 0 ? 3 : 0;
    std::size_t roots = 0;
    at = r.skip(at);

    while (at < n) {
        r.emit(at, b);
        ++roots;
        at = r.skip(at);
    }

    if (!roots) {
        throw Error("json: no data");
    }
}

Value parse_json(const std::string& text, const JsonReadOptions& o) {
    return parse_json(text.data(), text.size(), o);
}

Value load_json(const std::string& path, const JsonReadOptions& o) {
    const MappedFile m = map_file(path);
    return parse_json(reinterpret_cast<const char*>(m.data), m.size, o);
}

void dump_json(const Value& v, std::string& out, const JsonWriteOptions& o) {
    JsonWriter w(o, out);
    const std::size_t a = out.size();

    if (o.locate) {
        w.member = "$";
    }

    w.any(v, 0);

    if (o.locate) {
        w.locate("$", a, out.size());

        // the white space around each value: room an in-place update may use
        for (std::size_t k = 0; k < o.locate->entries.size(); ++k) {
            MmapEntry& e = o.locate->entries[k];
            std::size_t s = a + static_cast<std::size_t>(e.start) - 1, t = s + static_cast<std::size_t>(e.length);
            std::size_t b = 0, f = 0;

            while (s - b > a && is_ws(out[s - b - 1])) {
                ++b;
            }

            while (t + f < out.size() && is_ws(out[t + f])) {
                ++f;
            }

            e.before = b;
            e.after = f;
        }
    }

    if (o.final_newline) {
        out.push_back('\n');
    }
}

std::string dump_json(const Value& v, const JsonWriteOptions& o) {
    std::string out;
    dump_json(v, out, o);
    return out;
}

void save_json(const std::string& path, const Value& v, const JsonWriteOptions& o) {
    write_file(path, dump_json(v, o));
}

std::string json_quote(const std::string& s, bool escape_slash) {
    JsonWriteOptions o;
    o.escape_slash = escape_slash;
    std::string out;
    JsonWriter w(o, out);
    w.string(s);
    return out;
}

} // namespace jdai
