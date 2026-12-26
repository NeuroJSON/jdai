// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    yaml.cpp
 * @brief   YAML reading and writing (experimental; yaml.hpp lists what is read and written)
 *
 * The reader splits the text into lines (indentation, content, comment) and builds the values
 * with a recursive descent over them: a node is a block mapping, a block sequence or an inline
 * value (a scalar or a flow collection); an inline "- item" or "- key: value" is read as a node
 * starting at the item's column. Flow collections are parsed from their text (joined when they
 * span lines). The writer uses the JSON writer for numbers and numeric arrays (a JSON array is
 * a YAML flow sequence) and lays them out as jsonlab's saveyaml does.
 */

#include "jdai/yaml.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "jdai/bjdata.hpp"
#include "threads.hpp"

namespace jdai {

namespace {

// ----------------------------------------------------------------------
// Scalars
// ----------------------------------------------------------------------

std::string lower(const std::string& s) {
    std::string r(s);

    for (std::size_t k = 0; k < r.size(); ++k) {
        if (r[k] >= 'A' && r[k] <= 'Z') {
            r[k] = static_cast<char>(r[k] - 'A' + 'a');
        }
    }

    return r;
}

bool all_of(const std::string& s, std::size_t from, const char* set) {
    if (from >= s.size()) {
        return false;
    }

    for (std::size_t k = from; k < s.size(); ++k) {
        if (!std::strchr(set, s[k])) {
            return false;
        }
    }

    return true;
}

/** @brief A whole number in base 10 (sign allowed), 16 (0x) or 8 (0o) */
bool parse_int(const std::string& s, std::int64_t& i, std::uint64_t& u, bool& is_unsigned) {
    std::size_t k = 0;
    bool neg = false;

    if (k < s.size() && (s[k] == '+' || s[k] == '-')) {
        neg = s[k] == '-';
        ++k;
    }

    int base = 10;

    if (s.size() > k + 2 && s[k] == '0' && (s[k + 1] == 'x' || s[k + 1] == 'X')) {
        base = 16;
        k += 2;

        if (!all_of(s, k, "0123456789abcdefABCDEF")) {
            return false;
        }
    } else if (s.size() > k + 2 && s[k] == '0' && (s[k + 1] == 'o' || s[k + 1] == 'O')) {
        base = 8;
        k += 2;

        if (!all_of(s, k, "01234567")) {
            return false;
        }
    } else if (!all_of(s, k, "0123456789")) {
        return false;
    }

    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str() + k, &end, base);

    if (errno == ERANGE || *end) {
        return false;                       // too large: read as a double instead
    }

    is_unsigned = false;

    if (neg) {
        if (v > static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max()) + 1ULL) {
            return false;
        }

        i = v == static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max()) + 1ULL ? std::numeric_limits<std::int64_t>::min()
            : -static_cast<std::int64_t>(v);
    } else if (v > static_cast<unsigned long long>(std::numeric_limits<std::int64_t>::max())) {
        is_unsigned = true;
        u = v;
    } else {
        i = static_cast<std::int64_t>(v);
    }

    return true;
}

/** @brief A decimal number with a fraction or an exponent (or a whole one too large for int64) */
bool parse_float(const std::string& s, double& d) {
    if (s.empty() || !all_of(s, 0, "0123456789+-.eE")) {
        return false;
    }

    bool digit = false;

    for (std::size_t k = 0; k < s.size(); ++k) {
        digit = digit || (s[k] >= '0' && s[k] <= '9');
    }

    if (!digit) {
        return false;
    }

    char* end = nullptr;
    d = std::strtod(s.c_str(), &end);
    return *end == '\0';
}

/** @brief A number read from text: int64 (or uint64) when it is whole and integers asks or it is
 *  beyond 2^53, else a double */
Value number_value(std::int64_t i, std::uint64_t u, bool is_unsigned, const JsonReadOptions& o) {
    if (is_unsigned) {
        return o.big_integers || o.integers ? Value::uinteger(u) : Value(static_cast<double>(u));
    }

    if (o.integers || (o.big_integers && (i > 9007199254740992LL || i < -9007199254740992LL))) {
        return Value::integer(i);
    }

    return Value(static_cast<double>(i));
}

/** @brief The value of a plain (unquoted) scalar, with jsonlab's YAML 1.1 types */
Value resolve_plain(const std::string& s, const JsonReadOptions& o) {
    if (s.empty() || s == "~") {
        return Value();
    }

    const std::string l = lower(s);

    if (l == "null") {
        return Value();
    }

    if (l == "true" || l == "yes" || l == "on") {
        return Value(true);
    }

    if (l == "false" || l == "no" || l == "off") {
        return Value(false);
    }

    if (l == ".inf" || l == "+.inf") {
        return Value(std::numeric_limits<double>::infinity());
    }

    if (l == "-.inf") {
        return Value(-std::numeric_limits<double>::infinity());
    }

    if (l == ".nan") {
        return Value(std::numeric_limits<double>::quiet_NaN());
    }

    const char c = s[0];

    if (!((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.')) {
        return Value(s);
    }

    std::int64_t i = 0;
    std::uint64_t u = 0;
    bool uns = false;

    if (parse_int(s, i, u, uns)) {
        return number_value(i, u, uns, o);
    }

    double d = 0;

    // (a number too large for a double, as hex digits with an "E" in them can be, stays text)
    if (parse_float(s, d) && std::isfinite(d)) {
        return Value(d);
    }

    return Value(s);
}

/** @brief Whether a plain scalar s would read back as the string s */
bool reads_as_string(const std::string& s) {
    static const JsonReadOptions o;
    return resolve_plain(s, o).is_string();
}

void yaml_put_utf8(std::string& o, std::uint32_t cp) {
    if (cp < 0x80) {
        o.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        o.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        o.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        o.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        o.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// ----------------------------------------------------------------------
// Reading
// ----------------------------------------------------------------------

struct Line {
    std::size_t start;                      ///< the line's first byte
    std::size_t b;                          ///< its content's first byte (after the indentation)
    std::size_t e;                          ///< its end (before "\r\n" or "\n")
    std::size_t ce;                         ///< its content's end: before a comment and trailing blanks
    int indent;                             ///< the column of b
    bool blank;                             ///< nothing but blanks or a comment
};

/** @brief At most this many nodes (or 16 per byte of the text, if more) in a document whose
 *  aliases repeat nodes: see Parser::check_expansion */
const std::uint64_t kMaxExpansion = std::uint64_t(1) << 20;

/** @brief Node properties: an anchor and a tag before a node */
struct Props {
    std::string anchor, tag;
};

class Parser {
  public:
    Parser(const char* p, std::size_t n, const JsonReadOptions& o)
        : s_(p), n_(n), o_(o), key_room_(std::max<std::uint64_t>(kMaxExpansion, std::uint64_t(16) * n)) {}

    std::vector<Value> documents() {
        split();
        std::vector<Value> docs;
        std::size_t k = 0;

        // directives (%YAML, %TAG) before the first document
        while (k < lines_.size() && (lines_[k].blank || s_[lines_[k].b] == '%')) {
            ++k;
        }

        while (k < lines_.size()) {
            // a document: up to the next "---" or "..." at column 0
            std::size_t first = k, last = k;
            bool marker = false;

            if (is_marker(k, "---")) {
                marker = true;
                const std::size_t c = skip_blanks(lines_[k].b + 3, lines_[k].ce);

                if (c < lines_[k].ce) {
                    lines_[k].b = c;        // "--- value": the value starts there
                    lines_[k].indent = 0;   // (read as if at column 0)
                    first = k;
                } else {
                    first = k + 1;
                }

                last = k + 1;
            }

            while (last < lines_.size() && !is_marker(last, "---") && !is_marker(last, "...")) {
                ++last;
            }

            end_ = last;
            i_ = first;
            anchors_.clear();
            skip_blank_lines();

            if (i_ < end_) {
                const Value v = block(-1, 0);
                skip_blank_lines();

                if (i_ < end_) {
                    bad(i_, "unexpected content (indentation?)");
                }

                if (!anchors_.empty()) {
                    check_expansion(v);
                }

                docs.push_back(v);
            } else if (marker) {
                docs.push_back(Value());    // an empty document
            }

            k = last;

            if (k < lines_.size() && is_marker(k, "...")) {
                ++k;

                while (k < lines_.size() && (lines_[k].blank || s_[lines_[k].b] == '%')) {
                    ++k;
                }
            }
        }

        return docs;
    }

  private:
    const char* s_;
    std::size_t n_;
    const JsonReadOptions& o_;
    std::vector<Line> lines_;
    std::size_t i_ = 0, end_ = 0;          ///< the line being read; the document's end
    std::map<std::string, Value> anchors_;
    std::uint64_t key_room_;               ///< the text flow collections used as keys may still take

    [[noreturn]] void bad(std::size_t line, const std::string& what) const {
        const std::size_t at = line < lines_.size() ? lines_[line].b : n_;
        std::size_t no = 1;

        for (std::size_t k = 0; k < at && k < n_; ++k) {
            no += s_[k] == '\n';
        }

        throw Error("yaml: line " + std::to_string(no) + ": " + what, at);
    }

    std::size_t skip_blanks(std::size_t a, std::size_t e) const {
        while (a < e && (s_[a] == ' ' || s_[a] == '\t')) {
            ++a;
        }

        return a;
    }

    bool is_marker(std::size_t k, const char* m) const {
        const Line& L = lines_[k];
        return !L.blank && L.indent == 0 && L.e - L.b >= 3 && std::memcmp(s_ + L.b, m, 3) == 0 &&
               (L.e - L.b == 3 || s_[L.b + 3] == ' ' || s_[L.b + 3] == '\t');
    }

    /** @brief The lines: indentation, content and where a comment starts */
    void split() {
        std::size_t a = 0;

        if (n_ >= 3 && static_cast<unsigned char>(s_[0]) == 0xEF && static_cast<unsigned char>(s_[1]) == 0xBB &&
                static_cast<unsigned char>(s_[2]) == 0xBF) {
            a = 3;
        }

        // (no line after the last line break)
        while (a < n_) {
            const char* nl = static_cast<const char*>(std::memchr(s_ + a, '\n', n_ - a));
            const std::size_t end = nl ? static_cast<std::size_t>(nl - s_) : n_;
            Line L;
            L.start = a;
            L.e = end > a && s_[end - 1] == '\r' ? end - 1 : end;
            std::size_t b = a;

            while (b < L.e && s_[b] == ' ') {
                ++b;
            }

            // a tab in the indentation counts as one column (YAML forbids it; jsonlab tolerates it)
            while (b < L.e && (s_[b] == ' ' || s_[b] == '\t')) {
                ++b;
            }

            L.b = b;
            L.indent = static_cast<int>(b - a);
            L.ce = content_end(b, L.e);
            L.blank = L.ce <= b;
            lines_.push_back(L);

            if (!nl) {
                break;
            }

            a = end + 1;
        }
    }

    /** @brief Where a line's content ends: before a comment ('#' after a blank, outside quotes) and
     *  trailing blanks */
    std::size_t content_end(std::size_t b, std::size_t e) const {
        char q = 0;
        std::size_t k = b;

        for (; k < e; ++k) {
            const char c = s_[k];

            if (q) {
                if (q == '"' && c == '\\') {
                    ++k;
                } else if (c == q) {
                    if (q == '\'' && k + 1 < e && s_[k + 1] == '\'') {
                        ++k;
                    } else {
                        q = 0;
                    }
                }

                continue;
            }

            if (c == '#' && (k == b || s_[k - 1] == ' ' || s_[k - 1] == '\t')) {
                break;
            }

            // a quote opens a quoted scalar only where a scalar can start
            if ((c == '"' || c == '\'') && (k == b || std::strchr(" \t[{,:-", s_[k - 1]))) {
                q = c;
            }
        }

        // a '\' ending the line inside "..." steps k past e: the text after e is not this line's
        // (and, on the last line, not the input's)
        if (k > e) {
            k = e;
        }

        while (k > b && (s_[k - 1] == ' ' || s_[k - 1] == '\t')) {
            --k;
        }

        return k;
    }

    void skip_blank_lines() {
        while (i_ < end_ && lines_[i_].blank) {
            ++i_;
        }
    }

    /** @brief "-" alone or "- ..." at the content's start */
    bool seq_entry(const Line& L) const {
        return !L.blank && s_[L.b] == '-' && (L.b + 1 >= L.ce || s_[L.b + 1] == ' ' || s_[L.b + 1] == '\t');
    }

    /** @brief The ':' that ends a mapping key on line L (followed by a blank or the end, outside
     *  quotes and brackets), or npos */
    std::size_t key_colon(const Line& L) const {
        std::size_t k = L.b;
        const std::size_t e = L.ce;
        props(k, e);                        // (the key's properties first: "&a key:", "!!str key:")

        if (k < e && s_[k] == '*') {
            // an alias as the key: "*a : value" (an anchor name may hold ':', so "*a:" is an alias)
            while (k < e && s_[k] != ' ' && s_[k] != '\t') {
                ++k;
            }

            k = skip_blanks(k, e);
            return k < e && s_[k] == ':' && (k + 1 >= e || s_[k + 1] == ' ' || s_[k + 1] == '\t') ? k : std::string::npos;
        }

        if (k < e && (s_[k] == '"' || s_[k] == '\'')) {
            // a quoted key: its closing quote, then the colon
            const char q = s_[k++];

            while (k < e) {
                if (q == '"' && s_[k] == '\\') {
                    k += 2;
                    continue;
                }

                if (s_[k] == q) {
                    if (q == '\'' && k + 1 < e && s_[k + 1] == '\'') {
                        k += 2;
                        continue;
                    }

                    break;
                }

                ++k;
            }

            k = skip_blanks(k + 1, e);
            return k < e && s_[k] == ':' && (k + 1 >= e || s_[k + 1] == ' ' || s_[k + 1] == '\t') ? k : std::string::npos;
        }

        if (k < e && (s_[k] == '[' || s_[k] == '{' || s_[k] == '|' || s_[k] == '>')) {
            return std::string::npos;       // a flow collection or a block scalar
        }

        for (; k < e; ++k) {
            if (s_[k] == ':' && (k + 1 >= e || s_[k + 1] == ' ' || s_[k + 1] == '\t')) {
                return k;
            }
        }

        return std::string::npos;
    }

    /** @brief &anchor and !tag at a[...e), in either order; a moves past them */
    Props props(std::size_t& a, std::size_t e) const {
        Props p;

        for (int pass = 0; pass < 2 && a < e; ++pass) {
            if (s_[a] != '&' && s_[a] != '!') {
                break;
            }

            const char c = s_[a];
            const std::size_t k = prop_end(s_, a, e);
            (c == '&' ? p.anchor : p.tag) = std::string(s_ + a + 1, k - a - 1);

            if (c == '!' && p.tag.empty()) {
                p.tag = "!";                // the non-specific tag "!": a plain scalar is a string
            }

            a = skip_blanks(k, e);
        }

        return p;
    }

    /** @brief The end of the property (&anchor, !tag) at p[a], before e; a verbatim tag !<...>
     *  may hold any character but '>' */
    static std::size_t prop_end(const char* p, std::size_t a, std::size_t e) {
        std::size_t k = a + 1;

        if (p[a] == '!' && k < e && p[k] == '<') {
            for (std::size_t g = k; g < e; ++g) {
                if (p[g] == '>') {
                    return g + 1;
                }
            }
        }

        while (k < e && !std::strchr(" \t\n,]}", p[k])) {
            ++k;
        }

        return k;
    }

    /** @brief A tag that makes the node a string: !!str (its verbatim form), or the non-specific "!" */
    static bool strtag(const std::string& t) {
        return t == "!str" || t == "!" || t == "<tag:yaml.org,2002:str>";
    }

    /** @brief "?" alone or "? ..." at b on line L: an explicit mapping key */
    bool qkey(const Line& L, std::size_t b) const {
        return !L.blank && b < L.ce && s_[b] == '?' && (b + 1 >= L.ce || s_[b + 1] == ' ' || s_[b + 1] == '\t');
    }

    /** @brief A node (an explicit "? " key, an alias) as a key's text: a string or a number */
    std::string scalar_key(const Value& v, std::size_t line) const {
        if (v.is_string()) {
            return v.str();
        }

        if (v.is_object() || v.is_array() || v.is_ndarray()) {
            bad(line, "complex keys (a mapping or a list as a key) are not read");
        }

        return scalar_text(v);
    }

    Value tagged(const Props& p, const Value& v, bool plain, const std::string& text) const {
        if (p.tag.empty() || !plain) {
            return v;
        }

        if (strtag(p.tag)) {
            return Value(text);             // !!str (or the non-specific "!"): the text as it is
        }

        if (p.tag == "!float" && v.is_number()) {
            return Value(v.as_double());
        }

        return v;                           // !!int, !!bool, !!null: as resolved; other tags ignored
    }

    /**
     * @brief An error when the document's aliases make it more than kMaxExpansion nodes (or 16
     *  per byte of the text, if more), counting each alias as the whole node it repeats: an alias
     *  shares its anchor's value, so reading is cheap, but decoding and writing walk every
     *  repetition, and nine lines of nested aliases ("billion laughs") stand for 10^9 nodes. A
     *  shared node is counted once, so the check itself stays linear.
     */
    void check_expansion(const Value& v) const {
        // the whole tree is alive while it is counted, so no payload address is reused
        std::unordered_map<const void*, std::uint64_t> seen;
        const std::uint64_t limit = std::max<std::uint64_t>(kMaxExpansion, std::uint64_t(16) * n_);
        const std::uint64_t n = expansion(v, seen);

        if (n > limit) {
            throw Error("yaml: the aliases expand the document to " + std::to_string(n) +
                        " nodes, more than the " + std::to_string(limit) + " allowed");
        }
    }

    static std::uint64_t expansion(const Value& v, std::unordered_map<const void*, std::uint64_t>& seen) {
        return stack_guard([&]() {
            return expansion_here(v, seen);
        });
    }

    static std::uint64_t expansion_here(const Value& v, std::unordered_map<const void*, std::uint64_t>& seen) {
        const void* key = v.is_array() ? static_cast<const void*>(&v.array_items())
                          : v.is_object() ? static_cast<const void*>(&v.members())
                          : nullptr;

        if (!key) {
            return 1;
        }

        const std::unordered_map<const void*, std::uint64_t>::const_iterator it = seen.find(key);

        if (it != seen.end()) {
            return it->second;
        }

        std::uint64_t n = 1;

        if (v.is_array()) {
            for (const Value& x : v.array_items()) {
                n = sat_add(n, expansion(x, seen));
            }
        } else {
            for (const std::pair<std::string, Value>& m : v.members()) {
                n = sat_add(n, expansion(m.second, seen));
            }
        }

        seen[key] = n;
        return n;
    }

    static std::uint64_t sat_add(std::uint64_t a, std::uint64_t b) {
        return a > UINT64_MAX - b ? UINT64_MAX : a + b;
    }

    void remember(const Props& p, const Value& v) {
        if (!p.anchor.empty()) {
            anchors_[p.anchor] = v;
        }
    }

    Value alias(std::size_t line, const std::string& name) const {
        const std::map<std::string, Value>::const_iterator it = anchors_.find(name);

        if (it == anchors_.end()) {
            bad(line, "an alias to an unknown anchor: *" + name);
        }

        return it->second;
    }

    /** @brief A rectangular list of numbers as one NDArray (numeric_arrays) */
    Value pack(std::vector<Value>&& items) const {
        if (!o_.numeric_arrays || items.empty()) {
            return Value::array(std::move(items));
        }

        std::vector<std::uint64_t> inner;

        for (std::size_t k = 0; k < items.size(); ++k) {
            const Value& x = items[k];
            std::vector<std::uint64_t> d;

            if (x.kind() == Value::Number) {
                d.clear();
            } else if (x.is_ndarray() && x.nd().dtype == DType::Double && !x.nd().complex) {
                d = x.nd().dims;
            } else {
                return Value::array(std::move(items));
            }

            if (k == 0) {
                inner = d;
            } else if (d != inner) {
                return Value::array(std::move(items));
            }
        }

        std::vector<std::uint64_t> dims(1, items.size());
        dims.insert(dims.end(), inner.begin(), inner.end());
        NDArray a = NDArray::make(DType::Double, dims, Order::RowMajor, false, o_.allocator);
        double* d = a.mutable_data<double>();

        if (inner.empty()) {
            for (std::size_t k = 0; k < items.size(); ++k) {
                d[k] = items[k].as_double();
            }
        } else {
            const std::size_t step = static_cast<std::size_t>(items[0].nd().numel());

            for (std::size_t k = 0; k < items.size(); ++k) {
                const NDArray b = items[k].nd().to_order(Order::RowMajor);
                std::memcpy(d + k * step, b.bytes(), step * sizeof(double));
            }
        }

        return Value(std::move(a));
    }

    /**
     * @brief The node at the current line, nested deeper than parent (a block mapping, a block
     * sequence or an inline value); a missing node (the next line not deeper) is null
     */
    Value block(int parent, int depth) {
        return stack_guard([&]() {
            return block_here(parent, depth);
        });
    }

    Value block_here(int parent, int depth) {
        if (depth > o_.max_depth) {
            bad(i_, "nested too deeply");
        }

        skip_blank_lines();

        if (i_ >= end_ || lines_[i_].indent <= parent) {
            return Value();
        }

        Line& L = lines_[i_];
        const int ind = L.indent;

        if (seq_entry(L)) {
            return sequence(ind, depth);
        }

        // node properties alone on their line: the node follows on the next lines
        std::size_t a = L.b;
        const Props p = props(a, L.ce);

        if (a != L.b) {
            if (a >= L.ce) {
                ++i_;
                Value v = block(parent, depth + 1);

                if (v.is_null() && strtag(p.tag)) {
                    v = Value(std::string());   // "!!str" with no node: an empty string
                }

                remember(p, v);
                return v;
            }

            if (key_colon(L) == std::string::npos && !qkey(L, a)) {
                L.b = a;                    // "&a value" / "!!str value": the inline value after them
                Value v = inline_value(parent, p);
                return v;
            }
        }

        if (key_colon(L) != std::string::npos || qkey(L, L.b)) {
            return mapping(ind, depth);
        }

        return inline_value(parent, Props());
    }

    /** @brief A block sequence at indentation ind */
    Value sequence(int ind, int depth) {
        std::vector<Value> items;

        while (true) {
            skip_blank_lines();

            if (i_ >= end_ || lines_[i_].indent != ind || !seq_entry(lines_[i_])) {
                if (i_ < end_ && lines_[i_].indent > ind) {
                    bad(i_, "unexpected indentation in a list");
                }

                break;
            }

            Line& L = lines_[i_];
            const std::size_t rest = skip_blanks(L.b + 1, L.ce);

            if (rest >= L.ce) {
                ++i_;                       // "-" alone: the item on the next lines (or null)
                items.push_back(block(ind, depth + 1));
                continue;
            }

            // "- item": read the item as a node starting at its column
            L.b = rest;
            L.indent = static_cast<int>(rest - L.start);
            items.push_back(block(ind, depth + 1));
        }

        return pack(std::move(items));
    }

    std::string key_text(std::size_t line, std::size_t a, std::size_t e) {
        while (e > a && (s_[e - 1] == ' ' || s_[e - 1] == '\t')) {
            --e;
        }

        if (a < e && (s_[a] == '"' || s_[a] == '\'')) {
            const std::string t(s_ + a, e - a);
            std::size_t at = 0;
            return quoted(t, at, line);
        }

        if (a < e && s_[a] == '*') {
            return scalar_key(alias(line, std::string(s_ + a + 1, e - a - 1)), line);   // an alias as the key
        }

        if (a < e && (s_[a] == '&' || s_[a] == '!')) {
            // "!!str key:", "&a key:": the key after its properties
            std::size_t b = a;
            const Props p = props(b, e);

            if (b < e && b > a) {
                const std::string k = key_text(line, b, e);
                remember(p, Value(k));
                return k;
            }
        }

        return std::string(s_ + a, e - a);
    }

    /** @brief Where the keys of a growing member list are; a long list is indexed by hash, so
     *  that a new key is not compared with every earlier one */
    class Places {
      public:
        explicit Places(const Members& members) : m_(members), known_(0) {}

        /** @brief The first member with this key, or the list's size when it has none */
        std::size_t find(const std::string& key) {
            if (m_.size() <= 32) {
                for (std::size_t k = 0; k < m_.size(); ++k) {
                    if (m_[k].first == key) {
                        return k;
                    }
                }

                return m_.size();
            }

            for (; known_ < m_.size(); ++known_) {
                at_.insert(std::make_pair(m_[known_].first, known_));
            }

            const std::unordered_map<std::string, std::size_t>::const_iterator it = at_.find(key);
            return it == at_.end() ? m_.size() : it->second;
        }

      private:
        const Members& m_;
        std::size_t known_;                 // the members before this one are in at_
        std::unordered_map<std::string, std::size_t> at_;
    };

    /** @brief A block mapping at indentation ind */
    Value mapping(int ind, int depth) {
        Members m;
        Places places(m);
        std::vector<Value> merges;

        while (true) {
            skip_blank_lines();

            if (i_ >= end_ || lines_[i_].indent != ind) {
                if (i_ < end_ && lines_[i_].indent > ind) {
                    bad(i_, "unexpected indentation in a mapping");
                }

                break;
            }

            Line& L = lines_[i_];

            if (seq_entry(L)) {
                break;                      // a list after "key:" at the same indentation ends here
            }

            std::string key;
            Value v;

            if (qkey(L, L.b)) {
                // "? key" (a node, on this line and deeper ones), then an optional ": value" line
                const std::size_t rest = skip_blanks(L.b + 1, L.ce);
                Value kv;

                if (rest >= L.ce) {
                    ++i_;
                    kv = block(ind, depth + 1);
                } else {
                    L.b = rest;
                    L.indent = static_cast<int>(rest - L.start);
                    kv = block(ind, depth + 1);
                }

                key = scalar_key(kv, i_ > 0 ? i_ - 1 : 0);
                skip_blank_lines();

                if (i_ < end_) {
                    Line& C = lines_[i_];

                    if (C.indent == ind && !C.blank && s_[C.b] == ':' && (C.b + 1 >= C.ce || s_[C.b + 1] == ' ' || s_[C.b + 1] == '\t')) {
                        const std::size_t a = skip_blanks(C.b + 1, C.ce);

                        if (a >= C.ce) {
                            v = value_below(ind, depth);
                        } else {
                            C.b = a;
                            C.indent = static_cast<int>(a - C.start);
                            v = block(ind, depth + 1);
                        }
                    }
                }
            } else {
                const std::size_t colon = key_colon(L);

                if (colon == std::string::npos) {
                    bad(i_, "a mapping entry without \"key: \"");
                }

                key = key_text(i_, L.b, colon);
                std::size_t a = skip_blanks(colon + 1, L.ce);
                const Props p = props(a, L.ce);

                if (a >= L.ce) {
                    v = value_below(ind, depth);
                    remember(p, v);
                } else {
                    L.b = a;
                    v = inline_value(ind, p);
                }
            }

            if (key == "<<") {
                merges.push_back(v);        // merged after the explicit keys (they win)
                continue;
            }

            const std::size_t k = places.find(key);

            if (k < m.size()) {
                m[k].second = v;            // a repeated key: the last one wins
            } else {
                m.push_back(std::make_pair(key, v));
            }
        }

        Members merged;
        Places at(merged);

        for (std::size_t k = 0; k < merges.size(); ++k) {
            const std::vector<Value> src = merges[k].is_array() ? merges[k].array_items() : std::vector<Value>(1, merges[k]);

            for (std::size_t j = 0; j < src.size(); ++j) {
                if (!src[j].is_object()) {
                    bad(i_ > 0 ? i_ - 1 : 0, "\"<<\" merges a mapping (or a list of them)");
                }

                const Members& sm = src[j].members();

                for (std::size_t q = 0; q < sm.size(); ++q) {
                    if (at.find(sm[q].first) == merged.size()) {   // (an earlier merge wins)
                        merged.push_back(sm[q]);
                    }
                }
            }
        }

        // the merged keys first, then the mapping's own (as PyYAML orders them); an own key that
        // was merged keeps the merged key's place
        if (merged.empty()) {
            return Value::object(std::move(m));
        }

        for (std::size_t k = 0; k < m.size(); ++k) {
            const std::size_t r = at.find(m[k].first);

            if (r < merged.size()) {
                merged[r].second = m[k].second;
            } else {
                merged.push_back(m[k]);
            }
        }

        return Value::object(std::move(merged));
    }

    /**
     * @brief A mapping value on the lines after the current one ("key:" or ":" ends it): deeper,
     * or a list at the key's indentation, which may follow a line of the value's properties alone
     */
    Value value_below(int ind, int depth) {
        ++i_;
        skip_blank_lines();

        if (i_ < end_ && lines_[i_].indent > ind) {
            const Line& N = lines_[i_];
            std::size_t a = N.b;
            const Props p = props(a, N.ce);

            if (a >= N.ce && a != N.b) {
                std::size_t j = i_ + 1;

                while (j < end_ && lines_[j].blank) {
                    ++j;
                }

                if (j < end_ && lines_[j].indent == ind && seq_entry(lines_[j])) {
                    i_ = j;
                    Value v = sequence(ind, depth + 1);
                    remember(p, v);
                    return v;
                }
            }
        }

        if (i_ < end_ && lines_[i_].indent == ind && seq_entry(lines_[i_])) {
            return sequence(ind, depth + 1);
        }

        return block(ind, depth + 1);
    }

    /**
     * @brief The value at the current line's content (after "key:" or "- "): an alias, a block
     * scalar, a flow collection (joined with the next lines until its brackets close), a quoted
     * string, or a plain scalar (continued on deeper lines); the current line moves past it
     */
    Value inline_value(int parent, const Props& p0) {
        Line& L = lines_[i_];
        std::size_t a = L.b;
        Props p = p0;

        if (p.anchor.empty() && p.tag.empty()) {
            p = props(a, L.ce);
        }

        if (a >= L.ce) {
            ++i_;
            Value v = block(parent, 1);
            remember(p, v);
            return v;
        }

        const char c = s_[a];

        if (c == '*') {
            const std::string name(s_ + a + 1, L.ce - a - 1);
            ++i_;
            return alias(i_ - 1, name);
        }

        if (c == '|' || c == '>') {
            Value v(block_scalar(parent, a));
            remember(p, v);
            return v;
        }

        if (c == '[' || c == '{') {
            const std::size_t line = i_;
            std::string t(s_ + a, L.ce - a);
            ++i_;

            // the brackets may close on a later line
            Scan scan;

            while (!balanced(t, scan) && i_ < end_) {
                if (!lines_[i_].blank) {
                    t += '\n';
                    t.append(s_ + lines_[i_].b, lines_[i_].ce - lines_[i_].b);
                }

                ++i_;
            }

            std::size_t at = 0;
            Value v = flow(t, at, line, 0);
            at = skip_ws(t, at);

            if (at < t.size()) {
                bad(line, "unexpected text after a flow collection");
            }

            remember(p, v);
            return v;
        }

        if (c == '"' || c == '\'') {
            const std::size_t line = i_;
            std::string t(s_ + a, L.e - a);
            ++i_;

            // a quoted string may continue on the next lines (quoted() folds the line breaks)
            Scan scan;

            while (!closed_quote(t, scan) && i_ < end_) {
                const Line& N = lines_[i_];
                t += '\n';
                t.append(s_ + N.b, N.e - N.b);
                ++i_;
            }

            std::size_t at = 0;
            const std::string str = quoted(t, at, line);
            at = skip_ws(t, at);

            if (at < t.size() && t[at] != '#') {
                bad(line, "unexpected text after a quoted string");
            }

            Value v(str);
            remember(p, v);
            return v;
        }

        // a plain scalar, continued on deeper lines (a line break folds to a space, empty lines to
        // newlines)
        std::string t(s_ + a, L.ce - a);
        ++i_;

        while (i_ < end_) {
            const Line& N = lines_[i_];

            if (N.blank) {
                std::size_t k = i_;

                while (k < end_ && lines_[k].blank) {
                    ++k;
                }

                if (k < end_ && lines_[k].indent > parent && key_colon(lines_[k]) == std::string::npos) {
                    t += std::string(k - i_, '\n');
                    i_ = k;
                    continue;
                }

                break;
            }

            // (a deeper "- x" continues the text: it is no list there)
            if (N.indent <= parent || key_colon(N) != std::string::npos) {
                break;
            }

            t += '\n';
            t.append(s_ + N.b, N.ce - N.b);
            ++i_;
        }

        t = fold_plain(t);

        Value v = tagged(p, strtag(p.tag) ? Value(t) : resolve_plain(t, o_), true, t);
        remember(p, v);
        return v;
    }

    /** @brief A literal (|) or folded (>) block scalar: its header at a on the current line, its
     *  lines deeper than parent */
    std::string block_scalar(int parent, std::size_t a) {
        const std::size_t line = i_;
        const Line& H = lines_[i_];
        const bool folded = s_[a] == '>';
        char chomp = 0;
        int explicit_indent = 0;

        for (std::size_t k = a + 1; k < H.ce; ++k) {
            const char c = s_[k];

            if (c == '+' || c == '-') {
                chomp = c;
            } else if (c >= '1' && c <= '9') {
                explicit_indent = c - '0';
            } else if (c != ' ' && c != '\t') {
                bad(line, "unexpected text after a block scalar's indicator");
            }
        }

        ++i_;
        // its indentation: given, or that of its first non-blank line
        int ind = explicit_indent ? std::max(parent, 0) + explicit_indent : -1;
        std::vector<std::string> rows;

        bool tabind = false;                // (content indented by tabs, which YAML does not allow: read leniently)

        while (i_ < end_) {
            const Line& N = lines_[i_];
            // the indentation is spaces only: a tab after it is content (" \tx" is "\tx" at indentation 1)
            const std::size_t w = N.e - N.start;
            std::size_t sp = 0;

            while (sp < w && s_[N.start + sp] == ' ') {
                ++sp;
            }

            int lind = static_cast<int>(sp);
            bool empty = sp == w;           // nothing but spaces (a comment here is content)

            if (tabind) {
                lind = N.indent;
                empty = N.b >= N.e;
            }

            if (empty) {
                // (spaces beyond the indentation are content)
                rows.push_back(ind >= 0 && w > static_cast<std::size_t>(ind) ? std::string(s_ + N.start + ind, w - ind) : std::string());
                ++i_;
                continue;
            }

            if (ind < 0) {
                if (lind <= parent && N.indent > parent && N.b < N.e) {
                    tabind = true;
                    lind = N.indent;
                }

                if (lind <= parent) {
                    break;
                }

                ind = lind;
            }

            if (lind < ind) {
                break;
            }

            rows.push_back(std::string(s_ + N.start + ind, N.e - N.start - ind));
            ++i_;
        }

        // trailing empty lines belong to the scalar only for keep (+)
        std::size_t used = rows.size();

        while (used > 0 && rows[used - 1].empty()) {
            --used;
        }

        // lines after the scalar that were blank: give them back to the document
        std::string r;

        if (folded) {
            // a line break between two text lines folds to a space, or goes when empty lines
            // follow it (each a newline); it stays around more-indented lines
            std::size_t empties = 0;
            int prev = -1;                  // the last text line: -1 none, 0 normal, 1 more-indented

            for (std::size_t k = 0; k < used; ++k) {
                if (rows[k].empty()) {
                    ++empties;
                    continue;
                }

                const int more = rows[k][0] == ' ' || rows[k][0] == '\t';

                if (prev < 0) {
                    r += std::string(empties, '\n');
                } else if (prev == 0 && more == 0) {
                    r += empties ? std::string(empties, '\n') : std::string(" ");
                } else {
                    r += std::string(empties + 1, '\n');
                }

                r += rows[k];
                empties = 0;
                prev = more;
            }
        } else {
            for (std::size_t k = 0; k < used; ++k) {
                if (k > 0) {
                    r += '\n';
                }

                r += rows[k];
            }
        }

        if (chomp != '-' && used > 0) {
            r += '\n';
        }

        if (chomp == '+') {
            r += std::string(rows.size() - used, '\n');
        }

        return r;
    }

    /** @brief How far a text that grows line by line has been read for its end, so that each
     *  line is read once (at may be one past the text: a backslash skips the next character) */
    struct Scan {
        std::size_t at = 0;
        int depth = 0;                      // open brackets
        char q = 0;                         // the open quote, or 0
    };

    /** @brief Whether the quoted string that t starts with is closed */
    static bool closed_quote(const std::string& t, Scan& s) {
        const char q = t[0];

        for (s.at = std::max<std::size_t>(s.at, 1); s.at < t.size(); ++s.at) {
            if (q == '"' && t[s.at] == '\\') {
                ++s.at;
            } else if (t[s.at] == q) {
                if (q == '\'' && s.at + 1 < t.size() && t[s.at + 1] == '\'') {
                    ++s.at;
                } else {
                    return true;
                }
            }
        }

        return false;
    }

    /** @brief Whether every bracket in a flow collection's text is closed (quotes skipped) */
    static bool balanced(const std::string& t, Scan& s) {
        for (; s.at < t.size(); ++s.at) {
            const char c = t[s.at];

            if (s.q) {
                if (s.q == '"' && c == '\\') {
                    ++s.at;
                } else if (c == s.q) {
                    s.q = 0;
                }

                continue;
            }

            if ((c == '"' || c == '\'') && (s.at == 0 || std::strchr(" \t\n[{,:", t[s.at - 1]))) {
                s.q = c;            // (an apostrophe inside a plain scalar opens nothing)
            } else if (c == '[' || c == '{') {
                ++s.depth;
            } else if (c == ']' || c == '}') {
                --s.depth;
            }
        }

        return s.depth <= 0;
    }

    static std::size_t skip_ws(const std::string& t, std::size_t k) {
        while (k < t.size() && (t[k] == ' ' || t[k] == '\t' || t[k] == '\n' || t[k] == '\r')) {
            ++k;
        }

        return k;
    }

    /** @brief A single- or double-quoted string at t[at] (at moves past it) */
    std::string quoted(const std::string& t, std::size_t& at, std::size_t line) const {
        const char q = t[at++];
        std::string r;
        std::size_t hard = 0;               // r up to here may not lose trailing blanks (escapes)

        while (true) {
            if (at >= t.size()) {
                bad(line, "an unterminated quoted string");
            }

            const char c = t[at++];

            if (c == '\n') {
                // a line break in a multi-line string: the blanks around it go; one break folds
                // to a space, n breaks (n - 1 empty lines) to n - 1 newlines
                while (r.size() > hard && (r[r.size() - 1] == ' ' || r[r.size() - 1] == '\t')) {
                    r.erase(r.size() - 1);
                }

                r += fold_breaks(t, at);
                continue;
            }

            if (q == '\'') {
                if (c == '\'') {
                    if (at < t.size() && t[at] == '\'') {
                        r += '\'';
                        ++at;
                        continue;
                    }

                    return r;
                }

                r += c;
                continue;
            }

            if (c == '"') {
                return r;
            }

            if (c != '\\') {
                r += c;
                continue;
            }

            if (at >= t.size()) {
                bad(line, "an unterminated escape");
            }

            const char e = t[at++];
            int hex = 0;

            if (e == '\n') {
                const std::string f = fold_breaks(t, at);   // an escaped line break: joined
                r.append(f == " " ? std::string() : f);
                hard = r.size();
                continue;
            }

            switch (e) {
                case '0':
                    r += '\0';
                    break;

                case 'a':
                    r += '\a';
                    break;

                case 'b':
                    r += '\b';
                    break;

                case 't':
                case '\t':
                    r += '\t';
                    break;

                case 'n':
                    r += '\n';
                    break;

                case 'v':
                    r += '\v';
                    break;

                case 'f':
                    r += '\f';
                    break;

                case 'r':
                    r += '\r';
                    break;

                case 'e':
                    r += '\x1b';
                    break;

                case ' ':
                    r += ' ';
                    break;

                case '"':
                    r += '"';
                    break;

                case '/':
                    r += '/';
                    break;

                case '\\':
                    r += '\\';
                    break;

                case 'N':
                    yaml_put_utf8(r, 0x85);
                    break;

                case '_':
                    yaml_put_utf8(r, 0xA0);
                    break;

                case 'L':
                    yaml_put_utf8(r, 0x2028);
                    break;

                case 'P':
                    yaml_put_utf8(r, 0x2029);
                    break;

                case 'x':
                    hex = 2;
                    break;

                case 'u':
                    hex = 4;
                    break;

                case 'U':
                    hex = 8;
                    break;

                default:
                    bad(line, std::string("an unknown escape: \\") + e);
            }

            if (hex) {
                if (at + hex > t.size()) {
                    bad(line, "a truncated escape");
                }

                std::uint32_t cp = 0;

                for (int k = 0; k < hex; ++k) {
                    const char h = t[at++];
                    cp = cp * 16 + static_cast<std::uint32_t>(h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10
                            : h >= 'A' && h <= 'F' ? h - 'A' + 10 : (bad(line, "a bad hex digit in an escape"), 0));
                }

                // a UTF-16 surrogate pair (😀)
                if (hex == 4 && cp >= 0xD800 && cp <= 0xDBFF && at + 6 <= t.size() && t[at] == '\\' && t[at + 1] == 'u') {
                    const std::uint32_t lo = static_cast<std::uint32_t>(std::strtoul(t.substr(at + 2, 4).c_str(), nullptr, 16));

                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        at += 6;
                    }
                }

                if (hex > 2 && ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF)) {
                    cp = 0xFFFD;                    // an unpaired surrogate (or no code point) has no UTF-8 form
                }

                if (hex == 2) {
                    r += static_cast<char>(cp);   // \xHH: the byte (jsonlab's reading)
                } else {
                    yaml_put_utf8(r, cp);
                }
            }

            hard = r.size();
        }
    }

    /** @brief A plain scalar's lines (joined by '\n') folded: the blanks around each break go */
    static std::string fold_plain(const std::string& t) {
        if (t.find('\n') == std::string::npos) {
            return t;
        }

        std::string r;
        r.reserve(t.size());

        for (std::size_t at = 0; at < t.size();) {
            const char c = t[at++];

            if (c != '\n') {
                r += c;
                continue;
            }

            while (!r.empty() && (r[r.size() - 1] == ' ' || r[r.size() - 1] == '\t')) {
                r.erase(r.size() - 1);
            }

            r += fold_breaks(t, at);
        }

        return r;
    }

    /** @brief The folding of a line break just before t[at], with the blanks and further breaks
     *  after it (at moves past them): one break is a space, n breaks are n - 1 newlines */
    static std::string fold_breaks(const std::string& t, std::size_t& at) {
        std::size_t n = 1;

        while (at < t.size() && (t[at] == '\n' || t[at] == ' ' || t[at] == '\t' || t[at] == '\r')) {
            n += t[at] == '\n';
            ++at;
        }

        return n == 1 ? std::string(" ") : std::string(n - 1, '\n');
    }

    /** @brief A flow node at t[at]: [..], {..}, a quoted or plain scalar, an alias */
    Value flow(const std::string& t, std::size_t& at, std::size_t line, int depth) {
        return stack_guard([&]() {
            return flow_here(t, at, line, depth);
        });
    }

    Value flow_here(const std::string& t, std::size_t& at, std::size_t line, int depth) {
        if (depth > o_.max_depth) {
            bad(line, "nested too deeply");
        }

        at = skip_ws(t, at);

        if (at + 1 < t.size() && t[at] == '?' && std::strchr(" \t\n", t[at + 1])) {
            at = skip_ws(t, at + 1);        // "? key" in a flow collection: an explicit key
        }

        if (at >= t.size()) {
            bad(line, "a flow collection ends early");
        }

        // properties
        Props p;

        while (at < t.size() && (t[at] == '&' || t[at] == '!')) {
            const std::size_t k = prop_end(t.c_str(), at, t.size());
            (t[at] == '&' ? p.anchor : p.tag) = t.substr(at + 1, k - at - 1);

            if (t[at] == '!' && p.tag.empty()) {
                p.tag = "!";
            }

            at = skip_ws(t, k);
        }

        const char c = at < t.size() ? t[at] : ',';
        Value v;

        if (c == '[') {
            ++at;
            std::vector<Value> items;

            while (true) {
                at = skip_ws(t, at);

                if (at < t.size() && t[at] == ']') {
                    ++at;
                    break;
                }

                Value x = flow(t, at, line, depth + 1);
                at = skip_ws(t, at);

                // "[a: 1]": a one-pair mapping inside a flow sequence
                if (at < t.size() && t[at] == ':') {
                    ++at;
                    Value y = flow_value_after_colon(t, at, line, depth + 1);
                    Members m;
                    m.push_back(std::make_pair(flow_key(x, line), y));
                    x = Value::object(std::move(m));
                    at = skip_ws(t, at);
                }

                items.push_back(x);

                if (at < t.size() && t[at] == ',') {
                    ++at;
                    continue;
                }

                if (at < t.size() && t[at] == ']') {
                    ++at;
                    break;
                }

                bad(line, "',' or ']' was expected in a flow sequence");
            }

            v = pack(std::move(items));
        } else if (c == '{') {
            ++at;
            Members m;

            while (true) {
                at = skip_ws(t, at);

                if (at < t.size() && t[at] == '}') {
                    ++at;
                    break;
                }

                Value k = flow(t, at, line, depth + 1);
                const std::string key = flow_key(k, line);
                at = skip_ws(t, at);
                Value val;

                if (at < t.size() && t[at] == ':') {
                    ++at;
                    val = flow_value_after_colon(t, at, line, depth + 1);
                    at = skip_ws(t, at);
                }

                m.push_back(std::make_pair(key, val));

                if (at < t.size() && t[at] == ',') {
                    ++at;
                    continue;
                }

                if (at < t.size() && t[at] == '}') {
                    ++at;
                    break;
                }

                bad(line, "',' or '}' was expected in a flow mapping");
            }

            v = Value::object(std::move(m));
        } else if (c == '"' || c == '\'') {
            v = Value(quoted(t, at, line));
        } else if (c == '*') {
            std::size_t k = at + 1;

            while (k < t.size() && !std::strchr(" \t,]}", t[k])) {
                ++k;
            }

            v = alias(line, t.substr(at + 1, k - at - 1));
            at = k;
        } else {
            // a plain scalar: up to ',', ']', '}' or ": " (or ':' before an indicator or the end)
            std::size_t k = at;

            while (k < t.size()) {
                const char d = t[k];

                if (d == ',' || d == ']' || d == '}') {
                    break;
                }

                if (d == ':' && (k + 1 >= t.size() || std::strchr(" \t,]}", t[k + 1]))) {
                    break;
                }

                if (d == '#' && k > at && (t[k - 1] == ' ' || t[k - 1] == '\t' || t[k - 1] == '\n')) {
                    break;
                }

                ++k;
            }

            std::size_t e = k;

            while (e > at && (t[e - 1] == ' ' || t[e - 1] == '\t' || t[e - 1] == '\n')) {
                --e;
            }

            const std::string s = fold_plain(t.substr(at, e - at));
            at = k;
            v = tagged(p, strtag(p.tag) ? Value(s) : resolve_plain(s, o_), true, s);
        }

        remember(p, v);
        return v;
    }

    Value flow_value_after_colon(const std::string& t, std::size_t& at, std::size_t line, int depth) {
        at = skip_ws(t, at);

        if (at >= t.size() || t[at] == ',' || t[at] == '}' || t[at] == ']') {
            return Value();                 // "{a: }": null
        }

        return flow(t, at, line, depth);
    }

    /**
     * @brief A key in a flow collection as text. A list or a mapping is its JSON text, which doubles
     *  its quoting with every such key inside a key, and repeats whatever its aliases stand for: a
     *  few hundred bytes could ask for gigabytes. So the text of all such keys is limited, as the
     *  aliases' nodes are (see check_expansion), and a key past it is refused before it is written.
     */
    std::string flow_key(const Value& v, std::size_t line) {
        if (v.is_string()) {
            return v.str();
        }

        if (!v.is_array() && !v.is_object() && !v.is_ndarray()) {
            return scalar_text(v);
        }

        std::uint64_t left = key_room_;

        if (!text_fits(v, left)) {
            bad(line, "the lists and mappings used as keys take too much text");
        }

        const std::string r = scalar_text(v);
        key_room_ -= std::min<std::uint64_t>(key_room_, r.size());
        return r;
    }

    /** @brief Whether v's text may fit in what is left: a byte per node and the strings, unquoted */
    static bool text_fits(const Value& v, std::uint64_t& left) {
        const std::uint64_t n = v.is_string() ? v.str().size() + 1 : v.is_ndarray() ? v.nd().numel() + 1 : 1;

        if (n > left) {
            return false;
        }

        left -= n;

        if (!v.is_array() && !v.is_object()) {
            return true;
        }

        return stack_guard([&]() {
            if (v.is_array()) {
                for (const Value& x : v.array_items()) {
                    if (!text_fits(x, left)) {
                        return false;
                    }
                }

                return true;
            }

            for (const std::pair<std::string, Value>& m : v.members()) {
                if (m.first.size() > left) {
                    return false;
                }

                left -= m.first.size();

                if (!text_fits(m.second, left)) {
                    return false;
                }
            }

            return true;
        });
    }

    static std::string scalar_text(const Value& v) {
        if (v.is_null()) {
            return "null";
        }

        if (v.is_bool()) {
            return v.as_bool() ? "true" : "false";
        }

        if (v.is_number()) {
            JsonWriteOptions j;
            return dump_json(v, j);
        }

        return dump_json(v);
    }
};

// ----------------------------------------------------------------------
// Writing
// ----------------------------------------------------------------------

namespace {

/** @brief The yaml11_typed matcher's cursor over one string (no std::regex: GCC 4.8's throws) */
struct Scan11 {
    const std::string& s;
    std::size_t k;

    bool end() const {
        return k == s.size();
    }

    bool is(char c) const {
        return k < s.size() && s[k] == c;
    }

    bool digit() const {
        return k < s.size() && s[k] >= '0' && s[k] <= '9';
    }

    bool eat(char c) {
        if (is(c)) {
            ++k;
            return true;
        }

        return false;
    }

    void sign() {
        if (is('+') || is('-')) {
            ++k;
        }
    }

    /** @brief [0-9_]* */
    void digits_() {
        while (digit() || is('_')) {
            ++k;
        }
    }

    /** @brief A run of digits: its length */
    std::size_t run() {
        const std::size_t k0 = k;

        while (digit()) {
            ++k;
        }

        return k - k0;
    }

    /** @brief (:[0-5]?[0-9])+ */
    bool base60() {
        bool any = false;

        while (eat(':')) {
            const std::size_t k0 = k;
            const std::size_t n = run();

            if (!(n == 1 || (n == 2 && s[k0] <= '5'))) {
                return false;
            }

            any = true;
        }

        return any;
    }

    /** @brief ([eE][-+][0-9]+)? then the end */
    bool exponent_end() {
        if (is('e') || is('E')) {
            ++k;

            if (!(eat('+') || eat('-')) || run() == 0) {
                return false;
            }
        }

        return end();
    }
};

/** @brief Whether s is all of [-+]?0b[0-1_]+, [-+]?0[0-7_]+, [-+]?(?:0|[1-9][0-9_]*), [-+]?0x[0-9a-fA-F_]+ */
bool yaml11_int(const std::string& s) {
    Scan11 c = {s, 0};
    c.sign();

    if (c.eat('0')) {
        if (c.end()) {
            return true;
        }

        const char p = s[c.k];
        const char* ok = p == 'b' ? "01_" : p == 'x' ? "0123456789abcdefABCDEF_" : nullptr;

        if (ok) {
            ++c.k;
        } else {
            ok = "01234567_";
        }

        if (c.end()) {
            return false;
        }

        for (; !c.end(); ++c.k) {
            if (!std::strchr(ok, s[c.k])) {
                return false;
            }
        }

        return true;
    }

    if (!c.digit()) {
        return false;
    }

    c.digits_();
    return c.end();
}

/** @brief Whether s is all of [-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+ (a base-60 integer), or the base-60
 *  float [-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]* */
bool yaml11_base60(const std::string& s) {
    Scan11 c = {s, 0};
    c.sign();

    if (!c.digit()) {
        return false;
    }

    const bool lead0 = s[c.k] == '0';
    c.digits_();

    if (!c.base60()) {
        return false;
    }

    if (c.end()) {
        return !lead0;
    }

    if (!c.eat('.')) {
        return false;
    }

    c.digits_();
    return c.end();
}

/** @brief Whether s is all of [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?,
 *  \.[0-9][0-9_]*(?:[eE][-+][0-9]+)?, [-+]?\.(?:inf|Inf|INF) or \.(?:nan|NaN|NAN) */
bool yaml11_float(const std::string& s) {
    Scan11 c = {s, 0};
    const bool signed_ = c.is('+') || c.is('-');
    c.sign();

    if (c.eat('.')) {
        const std::string rest = s.substr(c.k);

        if (rest == "inf" || rest == "Inf" || rest == "INF") {
            return true;
        }

        if (rest == "nan" || rest == "NaN" || rest == "NAN") {
            return !signed_;
        }

        if (signed_ || !c.digit()) {
            return false;
        }

        c.digits_();
        return c.exponent_end();
    }

    if (!c.digit()) {
        return false;
    }

    c.digits_();

    if (!c.eat('.')) {
        return false;
    }

    c.digits_();
    return c.exponent_end();
}

/** @brief Whether s is all of [0-9]{4}-[0-9][0-9]?-[0-9][0-9]? with an optional time:
 *  (?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))? */
bool yaml11_timestamp(const std::string& s) {
    Scan11 c = {s, 0};
    std::size_t n;

    if (c.run() != 4 || !c.eat('-') || (n = c.run()) < 1 || n > 2 || !c.eat('-') || (n = c.run()) < 1 || n > 2) {
        return false;
    }

    if (c.end()) {
        return true;
    }

    if (!c.eat('T') && !c.eat('t')) {
        if (!c.is(' ') && !c.is('\t')) {
            return false;
        }

        while (c.is(' ') || c.is('\t')) {
            ++c.k;
        }
    }

    if ((n = c.run()) < 1 || n > 2 || !c.eat(':') || c.run() != 2 || !c.eat(':') || c.run() != 2) {
        return false;
    }

    if (c.eat('.')) {
        c.run();
    }

    if (c.end()) {
        return true;
    }

    // (spaces only before a zone)
    while (c.is(' ') || c.is('\t')) {
        ++c.k;
    }

    if (c.eat('Z')) {
        return c.end();
    }

    if (!c.eat('+') && !c.eat('-')) {
        return false;
    }

    if ((n = c.run()) < 1 || n > 2) {
        return false;
    }

    if (c.eat(':') && c.run() != 2) {
        return false;
    }

    return c.end();
}

} // namespace

/** @brief Whether YAML 1.1 readers (PyYAML, libyaml's resolvers) take plain s as something other
 *  than a string: booleans, nulls, ints (0b, 0o, 017, 1_000, base 60), floats, timestamps, << and =
 *  (the regular expression of the resolvers, matched by hand: GCC 4.8's std::regex throws) */
bool yaml11_typed(const std::string& s) {
    const char c = s[0];

    if (!((c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == '<' || c == '=')) {
        return false;
    }

    return s == "<<" || s == "=" || yaml11_int(s) || yaml11_base60(s) || yaml11_float(s) || yaml11_timestamp(s);
}

/** @brief Whether s can be written as a plain scalar: it reads back as the same string (to this
 *  reader, jsonlab's and YAML 1.1 readers), and no character in it is taken as YAML syntax */
bool plain_ok(const std::string& s) {
    if (s.empty() || s[0] == ' ' || s[s.size() - 1] == ' ' || s[s.size() - 1] == ':') {
        return false;
    }

    if (std::strchr("-?:,[]{}#&*!|>'\"%@`", s[0])) {
        return false;
    }

    for (std::size_t k = 0; k < s.size(); ++k) {
        const unsigned char c = static_cast<unsigned char>(s[k]);

        if (c < 0x20 || c == 0x7F) {
            return false;
        }

        if (c == ':' && k + 1 < s.size() && (s[k + 1] == ' ' || s[k + 1] == '\t')) {
            return false;
        }

        if (c == '#' && k > 0 && (s[k - 1] == ' ' || s[k - 1] == '\t')) {
            return false;
        }
    }

    return reads_as_string(s) && !yaml11_typed(s);
}

void quote(std::string& out, const std::string& s) {
    out += '"';

    for (std::size_t k = 0; k < s.size(); ++k) {
        const unsigned char c = static_cast<unsigned char>(s[k]);

        switch (c) {
            case '"':
                out += "\\\"";
                break;

            case '\\':
                out += "\\\\";
                break;

            case '\n':
                out += "\\n";
                break;

            case '\t':
                out += "\\t";
                break;

            case '\r':
                out += "\\r";
                break;

            case '\b':
                out += "\\b";
                break;

            case '\f':
                out += "\\f";
                break;

            case '\0':
                out += "\\0";
                break;

            default:
                if (c < 0x20 || c == 0x7F) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\x%02x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }

    out += '"';
}

/** @brief NaN, Infinity and -Infinity (the JSON writer's literals) as .nan, .inf and -.inf */
std::string yaml_numbers(const std::string& json) {
    if (json.find_first_of("NI") == std::string::npos) {
        return json;
    }

    std::string r;
    r.reserve(json.size());

    for (std::size_t k = 0; k < json.size();) {
        if (json.compare(k, 3, "NaN") == 0) {
            r += ".nan";
            k += 3;
        } else if (json.compare(k, 8, "Infinity") == 0) {
            r += ".inf";
            k += 8;
        } else {
            r += json[k++];
        }
    }

    return r;
}

class YamlWriter {
  public:
    YamlWriter(const YamlWriteOptions& o, std::string& out) : out_(out) {
        j_.nonfinite = JsonWriteOptions::NonFiniteLiteral;
        j_.float_digits = o.float_digits;
        j_.float_point = o.float_point;
        step_ = std::max(1, o.indent);
    }

    void root(const Value& v) {
        if (block_kind(v) == kMap) {
            members(v, 0);
        } else if (block_kind(v) == kSeq) {
            items(v, 0);
        } else {
            out_ += inline_text(v);
            out_ += '\n';
        }
    }

  private:
    enum Kind { kInline, kMap, kSeq };

    std::string& out_;
    JsonWriteOptions j_;
    int step_ = 2;

    void pad(int n) {
        out_.append(static_cast<std::size_t>(n), ' ');
    }

    /** @brief How v is written: inline (scalars, empty containers, 1-D arrays), or as a block */
    Kind block_kind(const Value& v) const {
        if (v.is_object()) {
            return v.members().empty() ? kInline : kMap;
        }

        if (v.is_array()) {
            // a list of scalars (numbers, booleans, nulls) on one line, as a numeric array is
            return v.array_items().empty() || scalar_row(v) ? kInline : kSeq;
        }

        if (v.is_ndarray()) {
            const NDArray& a = v.nd();
            return a.dims.size() >= 2 && a.numel() > 0 && !(a.dtype == DType::Char && a.dims.size() == 1) ? kSeq : kInline;
        }

        return kInline;
    }

    /** @brief A list of numbers, booleans and nulls only */
    static bool scalar_row(const Value& v) {
        const std::vector<Value>& it = v.array_items();

        for (std::size_t k = 0; k < it.size(); ++k) {
            const Value::Kind t = it[k].kind();

            if (t != Value::Number && t != Value::Bool && t != Value::Null && t != Value::BigNum) {
                return false;
            }
        }

        return true;
    }

    std::string key_text(const std::string& k) const {
        if (plain_ok(k)) {
            return k;
        }

        std::string r;
        quote(r, k);
        return r;
    }

    /** @brief A scalar, an empty container or a 1-D array on one line */
    std::string inline_text(const Value& v) const {
        return stack_guard([&]() {
            return inline_text_here(v);
        });
    }

    std::string inline_text_here(const Value& v) const {
        switch (v.kind()) {
            case Value::Null:
                return "null";

            case Value::Bool:
                return v.as_bool() ? "true" : "false";

            case Value::Number:
            case Value::BigNum:
                return yaml_numbers(dump_json(v, j_));

            case Value::String: {
                if (plain_ok(v.str())) {
                    return v.str();
                }

                std::string r;
                quote(r, v.str());
                return r;
            }

            case Value::Array: {
                if (v.array_items().empty()) {
                    return "[]";
                }

                std::string r("[");
                const std::vector<Value>& it = v.array_items();

                for (std::size_t k = 0; k < it.size(); ++k) {
                    r += k ? ", " : "";
                    r += inline_text(it[k]);
                }

                return r + "]";
            }

            case Value::Object:
                return "{}";

            case Value::ND: {
                const NDArray& a = v.nd();

                if (a.dtype == DType::Char && a.dims.size() == 1) {
                    return inline_text(Value(std::string(reinterpret_cast<const char*>(a.bytes()), a.nbytes())));
                }

                if (a.numel() == 0) {
                    return "[]";
                }

                return flow_row(dump_json(v, j_));
            }

            default:
                return yaml_numbers(dump_json(v, j_));
        }
    }

    /** @brief A JSON array of numbers as a YAML flow row: ", " between the items */
    static std::string flow_row(const std::string& json) {
        std::string r;
        r.reserve(json.size() + json.size() / 4);

        for (std::size_t k = 0; k < json.size(); ++k) {
            r += json[k];

            if (json[k] == ',') {
                r += ' ';
            }
        }

        return yaml_numbers(r);
    }

    /** @brief After "key:" or "- " at column col: the value, inline or as a block below */
    void value_after(const Value& v, int col, bool in_seq) {
        stack_guard([&]() {
            value_after_here(v, col, in_seq);
        });
    }

    void value_after_here(const Value& v, int col, bool in_seq) {
        const Kind k = block_kind(v);

        if (k == kInline) {
            out_ += ' ';
            out_ += inline_text(v);
            out_ += '\n';
            return;
        }

        if (in_seq) {
            // "- key: v" and "- - item": the first entry on the dash's line, the others under it
            out_ += ' ';

            if (k == kMap) {
                members(v, col + 2, true);
            } else {
                items(v, col + 2, true);
            }

            return;
        }

        out_ += '\n';

        if (k == kMap) {
            members(v, col + step_);
        } else {
            items(v, col + step_);
        }
    }

    void members(const Value& v, int col, bool first_inline = false) {
        const Members& m = v.members();

        for (std::size_t k = 0; k < m.size(); ++k) {
            if (k > 0 || !first_inline) {
                pad(col);
            }

            out_ += key_text(m[k].first);
            out_ += ':';
            value_after(m[k].second, col, false);
        }
    }

    void items(const Value& v, int col, bool first_inline = false) {
        if (v.is_ndarray()) {
            rows(v.nd(), col, first_inline);
            return;
        }

        const std::vector<Value>& it = v.array_items();

        for (std::size_t k = 0; k < it.size(); ++k) {
            if (k > 0 || !first_inline) {
                pad(col);
            }

            out_ += '-';
            value_after(it[k], col, true);
        }
    }

    /** @brief An N-D array as a block of its rows ("- [1, 2, 3]"), nested for N > 2 */
    void rows(const NDArray& a0, int col, bool first_inline) {
        const NDArray a = a0.order == Order::RowMajor || a0.order_free() ? a0 : a0.to_order(Order::RowMajor);
        const std::string json = dump_json(Value(a), j_);
        // the top-level items of the JSON text "[[...],[...]]"
        std::vector<std::string> parts;
        int depth = 0;
        std::size_t from = 1;

        for (std::size_t k = 0; k < json.size(); ++k) {
            const char c = json[k];

            if (c == '[') {
                ++depth;
            } else if (c == ']') {
                --depth;

                if (depth == 0) {
                    parts.push_back(json.substr(from, k - from));
                }
            } else if (c == ',' && depth == 1) {
                parts.push_back(json.substr(from, k - from));
                from = k + 1;
            }
        }

        const bool deeper = a.dims.size() > 2;

        for (std::size_t k = 0; k < parts.size(); ++k) {
            if (k > 0 || !first_inline) {
                pad(col);
            }

            out_ += '-';

            if (!deeper) {
                out_ += ' ';
                out_ += flow_row(parts[k]);
                out_ += '\n';
                continue;
            }

            // a sub-array: written as a nested block
            std::vector<std::uint64_t> d(a.dims.begin() + 1, a.dims.end());
            NDArray sub = NDArray::make(a.dtype, d, Order::RowMajor, a.complex);
            const std::size_t bytes = sub.nbytes();
            std::memcpy(sub.mutable_bytes(), a.bytes() + k * bytes, bytes);
            out_ += ' ';
            rows(sub, col + 2, true);
        }
    }
};

} // namespace

std::vector<Value> parse_yaml_documents(const char* p, std::size_t n, const JsonReadOptions& o) {
    Parser x(p, n, o);
    return x.documents();
}

Value parse_yaml(const char* p, std::size_t n, const JsonReadOptions& o) {
    std::vector<Value> docs = parse_yaml_documents(p, n, o);

    if (docs.empty()) {
        return Value();
    }

    if (docs.size() == 1) {
        return docs[0];
    }

    return Value::array(std::move(docs));
}

Value parse_yaml(const std::string& text, const JsonReadOptions& o) {
    return parse_yaml(text.data(), text.size(), o);
}

Value load_yaml(const std::string& path, const JsonReadOptions& o) {
    const std::string text = read_file(path);
    return parse_yaml(text, o);
}

std::string dump_yaml(const Value& v, const YamlWriteOptions& o) {
    std::string out;
    YamlWriter w(o, out);
    w.root(v);
    return out;
}

void save_yaml(const std::string& path, const Value& v, const YamlWriteOptions& o) {
    write_file(path, dump_yaml(v, o));
}

} // namespace jdai
