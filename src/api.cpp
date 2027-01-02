// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file api.cpp  @brief load/save over all formats, with format detection */

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <functional>
#include <initializer_list>

#include "bits.hpp"
#include "fileio.hpp"
#include "chunks.hpp"
#include "ndops.hpp"
#include "threads.hpp"
#include "jdai/jdai.hpp"
#include "mmap_internal.hpp"

namespace jdai {

const char* version() {
    return JDAI_VERSION_STRING;
}

namespace {

std::string lower_ext(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    const std::size_t dot = path.find_last_of('.');

    if (dot == std::string::npos || (slash != std::string::npos && dot < slash)) {
        return std::string();
    }

    std::string e = path.substr(dot + 1);
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return e;
}

} // namespace

Format format_of_path(const std::string& path) {
    const std::string e = lower_ext(path);
    static const char* const json[] = {"json", "jdt", "jnii", "jmsh", "jbids", "jdat", "jsn", "jmat", "jsnirf", "jdb_json", "jmmap"};
    static const char* const bjd[] = {"bjd", "jdb", "bnii", "bmsh", "pmat", "jbat", "bjdata", "bsnirf", "jamm", "bmmap"};

    for (const char* x : json) {
        if (e == x) {
            return Format::JSON;
        }
    }

    for (const char* x : bjd) {
        if (e == x) {
            return Format::BJData;
        }
    }

    if (e == "ubj" || e == "ubjson") {
        return Format::UBJSON;
    }

    if (e == "msgpack" || e == "mpk" || e == "mp") {
        return Format::MessagePack;
    }

    if (e == "yaml" || e == "yml") {
        return Format::YAML;
    }

    return Format::Auto;
}

namespace {

inline bool ws(std::uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/** @brief Whether a byte starts the length of a BJData object key (an integer marker) */
inline bool bjdata_int_marker(std::uint8_t c) {
    return c == 'i' || c == 'U' || c == 'I' || c == 'u' || c == 'l' || c == 'm' || c == 'L' || c == 'M';
}

/** @brief Whether the text at p[k] (not a bracket) reads as YAML: a directive, a document marker, a
 *  comment, a block list item ("- "), or a first line of text with a "key: " in it */
bool yaml_text(const std::uint8_t* p, std::size_t n, std::size_t k) {
    const auto starts = [&](const char* w) {
        const std::size_t len = std::strlen(w);
        return n - k >= len && std::memcmp(p + k, w, len) == 0;
    };

    if (starts("---") || starts("%YAML") || starts("%TAG") || p[k] == '#' || (p[k] == '-' && (k + 1 == n || ws(p[k + 1])))) {
        return true;
    }

    if (p[k] == '"') {
        // a quoted scalar: a key only when ": " follows its closing quote (else a JSON string)
        std::size_t q = k + 1;

        while (q < n && p[q] != '"' && p[q] != '\n') {
            q += p[q] == '\\' ? 2 : 1;
        }

        if (q >= n || p[q] != '"') {
            return false;
        }

        for (++q; q < n && (p[q] == ' ' || p[q] == '\t'); ++q) {
        }

        return q + 1 < n && p[q] == ':' && ws(p[q + 1]);
    }

    for (std::size_t q = k; q < n && q < k + 4096 && p[q] != '\n'; ++q) {
        if (p[q] < 0x20 && p[q] != '\t' && p[q] != '\r') {
            return false;                   // binary, not text
        }

        if (p[q] == ':' && q + 1 < n && ws(p[q + 1])) {
            return true;
        }
    }

    return false;
}

/** @brief JSON, BJData or (a flow collection of plain scalars) YAML for the value starting at
 *  p[k] (a bracket, or a scalar's first byte) */
Format sniff(const std::uint8_t* p, std::size_t n, std::size_t k, int depth) {
    const std::uint8_t c = p[k];

    // NaN and Infinity, which JSON writers emit: the BJData markers N (no-op) and I (int16) could
    // start them, but no BJData value goes on with those letters
    for (const char* w : {
                "NaN", "Infinity"
            }) {
        const std::size_t e = k + std::strlen(w);

        if (e <= n && std::memcmp(p + k, w, e - k) == 0 && (e == n || ws(p[e]) || p[e] == ',' || p[e] == ']' || p[e] == '}')) {
            return Format::JSON;
        }
    }

    if (c == '"' || c == '-' || (c >= '0' && c <= '9') || c == 't' || c == 'f' || c == 'n') {
        return Format::JSON;
    }

    if (depth > 0 && std::isalpha(c) && !std::strchr("ZNTFiUIulmLMhdDCSHB", c)) {
        return Format::YAML;                // [a, b]: a plain scalar, not a BJData marker
    }

    if ((c != '{' && c != '[') || depth > 64) {
        return Format::BJData;
    }

    // after the bracket: JSON allows white space, BJData a marker never does
    std::size_t q = k + 1;

    if (q < n && ws(p[q])) {
        return Format::JSON;
    }

    if (q >= n) {
        return Format::JSON;
    }

    const std::uint8_t d = p[q];

    if (c == '{') {
        // BJData: a key's length marker, the $ and # of an optimized object, or no-op padding; {a: 1}: YAML
        return d == '"' || d == '}' ? Format::JSON : bjdata_int_marker(d) || d == '$' || d == '#' || d == 'N' ? Format::BJData : Format::YAML;
    }

    if (d == ']') {
        return Format::JSON;                // [] reads the same in both
    }

    if (d == '[' || d == '{') {
        return sniff(p, n, q, depth + 1);   // decided by the inner value
    }

    return sniff(p, n, q, depth + 1);
}

} // namespace

Format format_of_bytes(const std::uint8_t* p, std::size_t n) {
    // a UTF-8 byte-order mark: text, JSON or YAML
    const bool bom = n >= 3 && p[0] == 0xEF && p[1] == 0xBB && p[2] == 0xBF;
    std::size_t k = bom ? 3 : 0;

    while (k < n && ws(p[k])) {
        ++k;
    }

    if (k == n) {
        return Format::JSON;
    }

    const std::uint8_t c = p[k];

    // MessagePack maps, arrays and strings have type bytes no JSON or BJData document starts with
    if (!bom && ((c >= 0x80 && c <= 0xBF) || (c >= 0xDC && c <= 0xDF))) {
        return Format::MessagePack;
    }

    if (c != '{' && c != '[') {
        if (yaml_text(p, n, k)) {
            return Format::YAML;
        }

        if (bom) {
            return Format::JSON;
        }
    }

    const Format f = sniff(p, n, k, 0);
    return bom && f == Format::BJData ? Format::JSON : f;
}

const char* format_name(Format f) {
    switch (f) {
        case Format::JSON:
            return "json";

        case Format::BJData:
            return "bjdata";

        case Format::UBJSON:
            return "ubjson";

        case Format::MessagePack:
            return "msgpack";

        case Format::YAML:
            return "yaml";

        default:
            return "auto";
    }
}

bool format_from_name(const std::string& name, Format& f) {
    std::string n(name);
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });

    if (n == "json" || n == "jdata" || n == "jdt") {
        f = Format::JSON;
    } else if (n == "bjdata" || n == "bjd" || n == "binary" || n == "jdb") {
        f = Format::BJData;
    } else if (n == "ubjson" || n == "ubj") {
        f = Format::UBJSON;
    } else if (n == "msgpack" || n == "messagepack" || n == "mpk") {
        f = Format::MessagePack;
    } else if (n == "yaml" || n == "yml") {
        f = Format::YAML;
    } else if (n == "auto") {
        f = Format::Auto;
    } else {
        return false;
    }

    return true;
}

namespace {

Value parse_as(Format f, const std::uint8_t* p, std::size_t n, const LoadOptions& o) {
    switch (f) {
        case Format::JSON:
            return parse_json(reinterpret_cast<const char*>(p), n, o.json);

        case Format::UBJSON: {
            ReadOptions r(o.binary);
            r.ubjson = true;
            return parse_bjdata(p, n, r);
        }

        case Format::MessagePack:
            return parse_msgpack(p, n, o.binary);

        case Format::YAML:
            return parse_yaml(reinterpret_cast<const char*>(p), n, o.json);   // read as JSON text is

        default:
            return parse_bjdata(p, n, o.binary);
    }
}

} // namespace

namespace {

/** @brief One value at p[at], ending by `end` (the bytes are not read past it); at: past it */
Value parse_one(Format f, const std::uint8_t* p, std::size_t end, std::size_t& at, const LoadOptions& o) {
    if (f == Format::JSON) {
        return parse_json(reinterpret_cast<const char*>(p), end, at, o.json);
    }

    return parse_bjdata(p, end, at, o.binary);
}

/** @brief The path of a key: itself when it is a path ("$..."), else the top-level member */
std::string key_path(const std::string& key) {
    return !key.empty() && key[0] == '$' ? key : mmap_member("$", key);
}

/** @brief The members keys (or paths) of a document, in the order asked (absent ones left out) */
Value select_keys(const Value& v, const std::vector<std::string>& keys) {
    Members m;

    for (std::size_t k = 0; k < keys.size(); ++k) {
        if (const Value* x = mmap_lookup(v, key_path(keys[k]))) {
            m.push_back(std::make_pair(keys[k], *x));
        }
    }

    return Value::object(std::move(m));
}

/** @brief The value a locator points at, checked: it parses and ends where the locator says */
// ---- replacement records (JData _DataReplace_) ----
// A value moved out of its place by an update is appended after the document as a new root,
//     {"_DataInfo_": {"_DataReplaces_": "<the path of its place>"}, "_DataRecord_": <the value>}
// and its place holds a stub, {"_DataReplace_": "$k"}: k counts the roots after the document from 1.
// A stub is not data: it is the value of the record it names, which must name the stub's path back.

/** @brief The bytes of a replacement record up to its value */
std::string record_prefix(const std::string& path, bool json) {
    if (json) {
        std::string q;

        for (char c : path) {
            if (c == '"' || c == '\\') {
                q.push_back('\\');
            }

            q.push_back(c);
        }

        return "{\"_DataInfo_\":{\"_DataReplaces_\":\"" + q + "\"},\"_DataRecord_\":";
    }

    const auto key = [](std::string & b, const std::string & k) {
        b.push_back('U');
        b.push_back(static_cast<char>(k.size()));
        b += k;
    };
    std::string b("{");
    key(b, "_DataInfo_");
    b.push_back('{');
    key(b, "_DataReplaces_");
    b.push_back('S');
    b.push_back('L');

    for (int k = 0; k < 8; ++k) {
        b.push_back(static_cast<char>((static_cast<std::uint64_t>(path.size()) >> (8 * k)) & 0xFF));
    }

    b += path;
    b.push_back('}');
    key(b, "_DataRecord_");
    return b;
}

/** @brief The stub of a value moved to root k after the document */
std::string stub_bytes(std::uint64_t k, bool json) {
    const std::string ref = "$" + std::to_string(static_cast<unsigned long long>(k));

    if (json) {
        return "{\"_DataReplace_\":\"" + ref + "\"}";
    }

    const std::string key = "_DataReplace_";
    std::string b("{U");
    b.push_back(static_cast<char>(key.size()));
    b += key;
    b.push_back('S');
    b.push_back('U');
    b.push_back(static_cast<char>(ref.size()));
    b += ref;
    b.push_back('}');
    return b;
}

/** @brief Whether v is a stub; k: the root it names */
bool stub_ref(const Value& v, std::uint64_t& k) {
    if (!v.is_object() || v.size() != 1 || v.members()[0].first != "_DataReplace_") {
        return false;
    }

    const Value& r = v.members()[0].second;

    if (!r.is_string() || r.str().size() < 2 || r.str()[0] != '$' || r.str().find_first_not_of("0123456789", 1) != std::string::npos) {
        throw Error("jdata: _DataReplace_ must hold \"$k\" (the k-th root after the document)");
    }

    k = std::strtoull(r.str().c_str() + 1, nullptr, 10);
    return true;
}

} // namespace

namespace {

/** @brief Bytes of a BJData integer of marker m (0: not an integer marker) */
std::size_t int_bytes(std::uint8_t m) {
    switch (m) {
        case 'i':
        case 'U':
        case 'C':
            return 1;

        case 'I':
        case 'u':
        case 'h':
            return 2;

        case 'l':
        case 'm':
        case 'd':
            return 4;

        case 'L':
        case 'M':
        case 'D':
            return 8;

        default:
            return 0;
    }
}

std::uint64_t le_uint(const std::uint8_t* p, std::size_t n) {
    std::uint64_t v = 0;

    for (std::size_t k = n; k-- > 0;) {
        v = (v << 8) | p[k];
    }

    return v;
}

/** @brief Past the no-op bytes at p[at..end) (the slack left in tile slots by updates): eight at a
 *  time, as a slot may hold thousands of them */
inline std::size_t skip_noops(const std::uint8_t* p, std::size_t at, std::size_t end) {
    static const std::uint64_t kNs = 0x4E4E4E4E4E4E4E4EULL;

    while (at + 8 <= end) {
        std::uint64_t w;
        std::memcpy(&w, p + at, 8);

        if (w != kNs) {
            break;
        }

        at += 8;
    }

    while (at < end && p[at] == 'N') {
        ++at;
    }

    return at;
}

/** @brief Whether m is the marker of an integer that may be a count */
inline bool count_marker(std::uint8_t m) {
    return int_bytes(m) && m != 'C' && m != 'h' && m != 'd' && m != 'D';
}

/** @brief Past the BJData value at p[at], by its markers alone: false (at as it was, or inside the
 *  value) for what it does not know, such as records, and for damaged data: the parser decides then */
bool skip_fast(const std::uint8_t* p, std::size_t end, std::size_t& at, int depth = 0) {
    const auto count = [&](std::uint64_t& k) {
        if (at >= end || !count_marker(p[at]) || int_bytes(p[at]) >= end - at) {
            return false;
        }

        const std::size_t w = int_bytes(p[at]);
        k = le_uint(p + at + 1, w);
        at += 1 + w;
        return k <= end - at;
    };
    std::uint64_t k = 0;

    if (at >= end || depth > 64) {
        return false;
    }

    const std::uint8_t m = p[at++];

    if (m == 'Z' || m == 'T' || m == 'F') {
        return true;
    }

    if (m == 'B' || int_bytes(m)) {
        at += m == 'B' ? 1 : int_bytes(m);
        return at <= end;
    }

    if (m == 'S' || m == 'H') {
        if (!count(k)) {
            return false;
        }

        at += static_cast<std::size_t>(k);
        return true;
    }

    if (m != '[' && m != '{') {
        return false;
    }

    if (at < end && p[at] == '$') {
        // a typed array of numbers with a count or dimensions
        const std::uint8_t t = at + 2 < end ? p[at + 1] : 0;
        const std::size_t w = t == 'B' ? 1 : int_bytes(t);

        if (m != '[' || !w || p[at + 2] != '#') {
            return false;
        }

        at += 3;

        if (at < end && p[at] == '[') {
            k = 1;
            ++at;

            for (std::uint64_t d; at < end && p[at] != ']'; k *= d) {
                if (!count(d) || (d && k > (end - at) / d)) {
                    return false;           // (nested or typed dimensions too: the parser)
                }
            }

            ++at;
        } else if (!count(k)) {
            return false;
        }

        if (at > end || k > (end - at) / w) {
            return false;
        }

        at += static_cast<std::size_t>(k) * w;
        return true;
    }

    if (at < end && p[at] == '#') {
        return false;
    }

    for (;;) {
        at = skip_noops(p, at, end);

        if (at >= end) {
            return false;
        }

        if (p[at] == (m == '[' ? ']' : '}')) {
            ++at;
            return true;
        }

        if (m == '{') {
            if (!count(k)) {
                return false;
            }

            at = skip_noops(p, at + static_cast<std::size_t>(k), end);
        }

        if (!skip_fast(p, end, at, depth + 1)) {
            return false;
        }
    }
}

} // namespace

namespace internal {

/** @brief The roots after the document: [start, end) of root k at span[k - 1] (outside the unnamed
 *         namespace, as ChunkedArray::Impl holds them) */
struct Roots {
    std::vector<std::pair<std::size_t, std::size_t>> span;
    bool scanned = false;

    void scan(Format f, const std::uint8_t* p, std::size_t n, std::size_t docend, const LoadOptions& o) {
        if (scanned) {
            return;
        }

        scanned = true;
        const bool json = f == Format::JSON;
        std::size_t at = docend;

        for (;;) {
            while (at < n && (json ? (p[at] == ' ' || p[at] == '\n' || p[at] == '\r' || p[at] == '\t') : p[at] == 'N')) {
                ++at;
            }

            if (at >= n) {
                return;
            }

            const std::size_t a = at;

            if (json || !skip_fast(p, n, at)) {
                at = a;
                parse_one(f, p, n, at, o);
            }

            span.push_back(std::make_pair(a, at));
        }
    }
};

} // namespace internal

namespace {

using internal::Roots;

/** @brief The value of record k when it replaces path; false when there is none */
bool replacement(Format f, const std::uint8_t* p, std::size_t n, const Roots& r, std::uint64_t k, const std::string& path,
                 const LoadOptions& o, Value& out) {
    if (k == 0 || k > r.span.size()) {
        return false;
    }

    std::size_t at = r.span[static_cast<std::size_t>(k - 1)].first;
    const Value rec = parse_one(f, p, n, at, o);
    const Value* info = rec.is_object() ? rec.find("_DataInfo_") : nullptr;
    const Value* of = info && info->is_object() ? info->find("_DataReplaces_") : nullptr;
    const Value* val = rec.is_object() ? rec.find("_DataRecord_") : nullptr;
    std::uint64_t again;

    if (!of || !of->is_string() || of->str() != path || !val || stub_ref(*val, again)) {
        return false;                       // not this place's record (or a chain)
    }

    out = *val;
    return true;
}

/** @brief Calls lookup(k, path, out) for each stub inside v (whose path is base) and puts out in its
 *  place; lookup returns false when root k is no record replacing path (an error) */
template <class F>
void walk_stubs(Value& v0, const std::string& base, F lookup) {
    struct Walk {
        F& lookup;
        std::vector<std::pair<const std::string*, std::uint64_t>> steps;   // (name or null, index)
        std::string base;

        std::string here() const {
            std::string s = base;

            for (const auto& st : steps) {
                s = st.first ? mmap_member(s, *st.first) : mmap_item(s, st.second);
            }

            return s;
        }

        void go(Value& v) {
            stack_guard([&]() {
                go_here(v);
            });
        }

        void go_here(Value& v) {
            std::uint64_t k;

            if (v.is_object() && v.size() == 1 && stub_ref(v, k)) {
                const std::string at = here();
                Value r;

                if (!lookup(k, at, r)) {
                    throw Error("jdata: the _DataReplace_ at " + at + " names no record replacing it");
                }

                v = r;

                if (v.is_object() || v.is_array()) {
                    go(v);                  // a value moved as a whole may hold stubs of its own
                }

                return;
            }

            if (v.is_object()) {
                Members& m = v.members_mut();

                for (std::size_t j = 0; j < m.size(); ++j) {
                    if (m[j].second.is_object() || m[j].second.is_array()) {
                        steps.push_back(std::make_pair(&m[j].first, 0));
                        go(m[j].second);
                        steps.pop_back();
                    }
                }
            } else if (v.is_array()) {
                std::vector<Value>& it = v.array_items_mut();

                for (std::size_t j = 0; j < it.size(); ++j) {
                    if (it[j].is_object() || it[j].is_array()) {
                        steps.push_back(std::make_pair(static_cast<const std::string*>(nullptr), j));
                        go(it[j]);
                        steps.pop_back();
                    }
                }
            }
        }
    };
    Walk w{lookup, {}, base};
    w.go(v0);
}

/** @brief The stubs inside v (whose path is path) replaced by their records' values (read from the file) */
void resolve_stubs(Format f, const std::uint8_t* p, std::size_t n, std::size_t docend, Roots& roots, const LoadOptions& o, Value& v,
                   const std::string& path) {
    walk_stubs(v, path, [&](std::uint64_t k, const std::string & at, Value & out) {
        roots.scan(f, p, n, docend, o);
        return replacement(f, p, n, roots, k, at, o, out);
    });
}

/** @brief Whether v is a replacement record; of: the path it replaces */
bool replacement_record(const Value& v, std::string* of = nullptr) {
    const Value* info = v.is_object() && v.size() == 2 ? v.find("_DataInfo_") : nullptr;
    const Value* r = info && info->is_object() ? info->find("_DataReplaces_") : nullptr;

    if (!r || !r->is_string() || !v.find("_DataRecord_")) {
        return false;
    }

    if (of) {
        *of = r->str();
    }

    return true;
}

/** @brief Whether v is a JSON-Mmap table (a list of records, the first ["MmapVersion", ...]) */
bool mmap_table_value(const Value& v) {
    if (!v.is_array() || v.size() == 0 || !v.array_items()[0].is_array() || v.array_items()[0].size() != 2) {
        return false;
    }

    const Value& k = v.array_items()[0].array_items()[0];
    return k.is_string() && k.str() == "MmapVersion";
}

} // namespace

bool jdata_replace(Value& roots) {
    if (!roots.is_array() || roots.size() < 3 || !mmap_table_value(roots.array_items()[0])) {
        return false;
    }

    std::vector<Value>& r = roots.array_items_mut();
    bool any = false;

    for (std::size_t k = 2; k < r.size() && !any; ++k) {
        any = replacement_record(r[k]);
    }

    if (!any) {
        return false;
    }

    // the document is the root after the table; "$k" is root 1 + k
    walk_stubs(r[1], "$", [&](std::uint64_t k, const std::string & at, Value & out) {
        std::string of;

        if (k == 0 || 1 + k >= r.size() || !replacement_record(r[static_cast<std::size_t>(1 + k)], &of) || of != at) {
            return false;
        }

        const Value& val = *r[static_cast<std::size_t>(1 + k)].find("_DataRecord_");
        std::uint64_t again;

        if (val.is_object() && val.size() == 1 && stub_ref(val, again)) {
            return false;                   // a chain
        }

        out = val;
        return true;
    });

    // the records are not documents
    std::vector<Value> kept;

    for (std::size_t k = 0; k < r.size(); ++k) {
        if (k < 2 || !replacement_record(r[k])) {
            kept.push_back(std::move(r[k]));
        }
    }

    r.swap(kept);
    return true;
}

namespace {

/** @brief Where the document ends, and whether anything (moved values, records) follows it */
bool data_after(Format f, const std::uint8_t* p, std::size_t n, std::size_t docbase, const MmapTable& t, std::size_t& docend) {
    const MmapEntry* doc = t.find("$");

    if (!doc || doc->start == 0) {
        docend = n;
        return false;
    }

    docend = docbase + static_cast<std::size_t>(doc->start - 1 + doc->length);
    std::size_t at = docend;
    const bool json = f == Format::JSON;

    while (at < n && (json ? (p[at] == ' ' || p[at] == '\n' || p[at] == '\r' || p[at] == '\t') : p[at] == 'N')) {
        ++at;
    }

    return at < n;
}

bool located_value(Format f, const std::uint8_t* p, std::size_t n, std::size_t docbase, const MmapEntry& e,
                   const LoadOptions& o, Value& out) {
    if (e.start == 0 || e.fields < 2) {
        return false;
    }

    const std::size_t at0 = docbase + static_cast<std::size_t>(e.start) - 1, end = at0 + static_cast<std::size_t>(e.length);

    if (end > n || at0 >= end) {
        return false;
    }

    try {
        std::size_t at = at0;
        out = parse_one(f, p, end, at, o);
        return at == end;
    } catch (const Error&) {
        return false;
    }
}

/** @brief Members read one by one through the table; false when the table does not check out */
bool keys_by_table(Format f, const std::uint8_t* p, std::size_t n, std::size_t docbase, const MmapTable& t,
                   const LoadOptions& o, Value& out) {
    const Value* bytes = t.meta_value("ReferenceFileBytes");

    if (bytes && bytes->is_number() && bytes->as_double() != static_cast<double>(n)) {
        return false;                       // the file changed since the table was written
    }

    const MmapEntry* doc = t.find("$");
    const std::uint64_t docend = doc ? doc->start - 1 + doc->length : 0;
    Members m;

    for (std::size_t k = 0; k < o.keys.size(); ++k) {
        const std::string path = key_path(o.keys[k]);
        const MmapEntry* e = t.find(path);

        if (!e) {                           // not listed: the longest listed path holding it
            for (std::size_t j = 0; j < t.entries.size(); ++j) {
                const std::string& q = t.entries[j].path;

                if (q.size() < path.size() && (path[q.size()] == '.' || path[q.size()] == '[') &&
                        path.compare(0, q.size(), q) == 0 && (!e || q.size() > e->path.size())) {
                    e = &t.entries[j];
                }
            }
        }

        std::vector<MmapStep> steps;

        if (!e || !mmap_steps(e->path, steps) || steps.empty()) {
            return false;                   // not listed: the full parse tells whether it exists
        }

        // a member's value follows its name (a value moved by an update stands after the document)
        if (!steps.back().index && (!doc || e->start - 1 < docend)) {
            const std::string& key = steps.back().name;
            const std::size_t at = docbase + static_cast<std::size_t>(e->start - 1 - std::min(e->before, e->start - 1));

            if (f == Format::JSON) {
                if (at == 0 || p[at - 1] != ':') {
                    return false;
                }
            } else if (at < key.size() || std::memcmp(p + at - key.size(), key.data(), key.size()) != 0) {
                return false;
            }
        }

        Value v;

        if (!located_value(f, p, n, docbase, *e, o, v)) {
            return false;
        }

        if (e->path.size() < path.size()) { // the rest of the path, inside the located value
            const Value* x = mmap_lookup(v, "$" + path.substr(e->path.size()));

            if (!x) {
                return false;
            }

            const Value inner = *x;
            v = inner;
        }

        std::size_t docend;

        if (data_after(f, p, n, docbase, t, docend)) {
            Roots roots;
            resolve_stubs(f, p, n, docend, roots, o, v, path);
        }

        m.push_back(std::make_pair(o.keys[k], std::move(v)));
    }

    out = Value::object(std::move(m));
    return true;
}

/** @brief Members moved by in-place updates put back: stubs ({"_DataReplace_": "$k"}) by the record
 *  the table locates (its prefix checked) or else the k-th root after the document; the bare "$k"
 *  strings of older files by the value the table locates. Then the stubs deeper in the document
 *  (chunks moved by updates) */
void resolve_moved(Format f, const std::uint8_t* p, std::size_t n, std::size_t docbase, const MmapTable& t,
                   const LoadOptions& o, Value& doc) {
    std::size_t docend;
    const bool tail = data_after(f, p, n, docbase, t, docend);
    Roots roots;

    if (!doc.is_object()) {
        if (tail) {
            resolve_stubs(f, p, n, docend, roots, o, doc, "$");
        }

        return;
    }

    Members& m = doc.members_mut();

    for (std::size_t k = 0; k < m.size(); ++k) {
        const Value& v = m[k].second;
        const std::string path = mmap_member("$", m[k].first);
        std::uint64_t ref;

        if (stub_ref(v, ref)) {
            const MmapEntry* e = t.find(path);
            const std::string pre = record_prefix(path, f == Format::JSON);
            Value moved;

            if (e && e->start > 0) {
                const std::size_t at = docbase + static_cast<std::size_t>(e->start - 1);

                if (at >= pre.size() && std::memcmp(p + at - pre.size(), pre.data(), pre.size()) == 0 &&
                        located_value(f, p, n, docbase, *e, o, moved)) {
                    m[k].second = moved;
                    continue;
                }
            }

            roots.scan(f, p, n, docend, o);

            if (!replacement(f, p, n, roots, ref, path, o, moved)) {
                throw Error("jdata: the _DataReplace_ at " + path + " names no record replacing it");
            }

            m[k].second = moved;
            continue;
        }

        if (!v.is_string() || v.str().size() < 2 || v.str()[0] != '$' ||
                v.str().find_first_not_of("0123456789", 1) != std::string::npos) {
            continue;
        }

        const MmapEntry* e = t.find(path);
        Value moved;

        if (e && located_value(f, p, n, docbase, *e, o, moved)) {
            m[k].second = moved;
        }
    }

    if (tail) {
        resolve_stubs(f, p, n, docend, roots, o, doc, "$");
    }
}

Value finish(const Value& v, const LoadOptions& o) {
    return o.decode ? jdata_decode(v, o.jdata) : v;
}

} // namespace

Value load_bytes(const std::uint8_t* p, std::size_t n, const LoadOptions& o) {
    const Format f = o.format != Format::Auto ? o.format : format_of_bytes(p, n);

    if (o.decode && (f == Format::BJData || f == Format::UBJSON) && !o.binary.zero_copy && !o.binary.payloads) {
        // compressed payloads are decoded where they are in the input, not copied from it first
        const std::shared_ptr<void> here(static_cast<void*>(nullptr), [](void*) {});
        LoadOptions z(o);
        z.format = f;
        z.binary.payloads = &here;
        const Value v = load_bytes(p, n, z);
        return here.use_count() > 1 ? owned(v, here, o.binary.allocator) : v;
    }

    if (!o.mmap || (f != Format::JSON && f != Format::BJData)) {
        Value v = parse_as(f, p, n, o);
        return finish(o.keys.empty() ? v : select_keys(v, o.keys), o);
    }

    // the roots one by one, each parsed once: the first may be, or hold, a JSON-Mmap table
    const bool json = f == Format::JSON;
    const auto insignificant = [&](std::uint8_t c) {
        return json ? (c == ' ' || c == '\n' || c == '\r' || c == '\t') : c == 'N';
    };
    std::size_t at = json && n >= 3 && std::memcmp(p, "\xEF\xBB\xBF", 3) == 0 ? 3 : 0;

    while (at < n && insignificant(p[at])) {
        ++at;
    }

    if (at >= n) {
        return finish(parse_as(f, p, n, o), o);   // nothing there: the parser says so
    }

    const std::uint8_t c0 = p[at];
    const std::size_t at0 = at;
    MmapTable t;
    std::size_t fat = at;
    // a table read straight into t (no Value), else the first root parsed as a value
    std::vector<std::string> want;          // a keyed read: only the locators it needs

    for (std::size_t k = 0; k < o.keys.size(); ++k) {
        want.push_back(key_path(o.keys[k]));
    }

    const bool fast = c0 == '[' && mmapi::fast_table(p, n, json, fat, t, want.empty() ? nullptr : &want);
    Value first;

    if (fast) {
        at = fat;
    } else {
        first = parse_one(f, p, n, at, o);
    }

    std::size_t docbase = at;               // the byte after the first root

    while (docbase > 0 && json && insignificant(p[docbase - 1])) {
        --docbase;
    }

    std::size_t rest = at;

    while (rest < n && insignificant(p[rest])) {
        ++rest;
    }

    if (fast && rest >= n) {                // a lone list of records: the document itself
        at = at0;
        first = parse_one(f, p, n, at, o);
    }

    const bool table = rest < n && (fast || (c0 == '[' && MmapTable::from_value(first, t)) || (c0 == '{' && mmapi::embedded_table(first, 2, t)));
    const bool embedded = table && c0 == '{';

    if (table) {
        Value r;

        if (!o.keys.empty() && keys_by_table(f, p, n, docbase, t, o, r)) {
            return finish(r, o);
        }

        if (fast && !want.empty()) {        // the full parse needs every locator (moved values)
            std::size_t again = at0;
            mmapi::fast_table(p, n, json, again, t);
        }

        if (!embedded) {
            // the document after the table (and the values moved by updates, put back)
            Value doc = parse_one(f, p, n, rest, o);
            resolve_moved(f, p, n, docbase, t, o, doc);
            return finish(o.keys.empty() ? doc : select_keys(doc, o.keys), o);
        }
    }

    if (rest >= n) {
        return finish(o.keys.empty() ? first : select_keys(first, o.keys), o);
    }

    // several roots (as the parsers return them: a list); a table embedded in a header (jsave)
    // describes the document after it
    std::vector<Value> roots(1, first);

    while (rest < n) {
        roots.push_back(parse_one(f, p, n, rest, o));

        while (rest < n && insignificant(p[rest])) {
            ++rest;
        }
    }

    const Value doc = roots[1];
    const Value v = Value::array(std::move(roots));
    return finish(o.keys.empty() ? v : select_keys(embedded ? doc : v, o.keys), o);
}

void load_bytes(const std::uint8_t* p, std::size_t n, Builder& b, const LoadOptions& o) {
    const Format f = o.format != Format::Auto ? o.format : format_of_bytes(p, n);
    const bool json = f == Format::JSON;
    bool direct = o.keys.empty() && (json || f == Format::BJData || f == Format::UBJSON || f == Format::MessagePack);
    std::size_t from = 0;                   // where the builder starts: after a leading JSON-Mmap table

    if (direct && o.mmap && (json || f == Format::BJData)) {
        // a first root that is a list starting with a list may be a JSON-Mmap table
        std::size_t at = json && n >= 3 && std::memcmp(p, "\xEF\xBB\xBF", 3) == 0 ? 3 : 0;
        const auto skip = [&]() {
            while (at < n && (json ? (p[at] == ' ' || p[at] == '\n' || p[at] == '\r' || p[at] == '\t') : p[at] == 'N')) {
                ++at;
            }
        };
        skip();
        const std::size_t first = at;

        if (at < n && p[at] == '[') {
            ++at;
            skip();

            if (at < n && p[at] == '[') {
                // the table read as a value, the document after it by the builder; not when the
                // document has values moved by updates ("$k" members, put back on the Value path)
                at = first;
                MmapTable t;
                direct = false;

                try {
                    std::size_t fat = at;
                    bool got = mmapi::fast_table(p, n, json, fat, t);

                    if (got) {
                        at = fat;
                    } else {
                        const Value tv = parse_one(f, p, n, at, o);
                        got = MmapTable::from_value(tv, t);
                    }

                    if (got) {
                        std::size_t docbase = at;

                        while (docbase > 0 && json && (p[docbase - 1] == ' ' || p[docbase - 1] == '\n' ||
                                                       p[docbase - 1] == '\r' || p[docbase - 1] == '\t')) {
                            --docbase;
                        }

                        const MmapEntry* doc = t.find("$");
                        const std::size_t docend = doc ? docbase + static_cast<std::size_t>(doc->start - 1 + doc->length) : 0;
                        skip();
                        direct = doc && docend <= n;

                        for (std::size_t k = 0; direct && k < t.entries.size(); ++k) {
                            direct = docbase + t.entries[k].start - 1 < docend;
                        }

                        std::size_t de;

                        if (direct && data_after(f, p, n, docbase, t, de)) {
                            direct = false; // records after the document (moved chunks): the Value path
                        }

                        if (direct) {
                            from = at;
                            n = docend;     // the document alone (nothing moved after it)
                        }
                    }
                } catch (const Error&) {
                    direct = false;         // the Value path says what is wrong
                }
            }
        }
    }

    if (!direct) {
        emit(load_bytes(p, n, o), b);
        return;
    }

    p += from;
    n -= from;

    DecodingBuilder dec(b, o.jdata);
    Builder& out = o.decode ? static_cast<Builder&>(dec) : b;

    if (json) {
        parse_json(reinterpret_cast<const char*>(p), n, out, o.json);
    } else if (f == Format::MessagePack) {
        parse_msgpack(p, n, out, o.binary);
    } else {
        ReadOptions r(o.binary);
        r.ubjson = r.ubjson || f == Format::UBJSON;
        // compressed payloads are decoded where they are in the input, not copied from it first
        const std::shared_ptr<void> here(static_cast<void*>(nullptr), [](void*) {});

        if (o.decode && !r.zero_copy) {
            r.payloads = &here;
            dec.payloads(&here);
        }

        parse_bjdata(p, n, out, r);
    }
}

void load(const std::string& path, Builder& b, const LoadOptions& o) {
    const MappedFile m = map_file(path);
    Format f = o.format != Format::Auto ? o.format : format_of_path(path);

    if (f == Format::Auto) {
        f = format_of_bytes(m.data, m.size);
    }

    LoadOptions lo(o);
    lo.format = f;

    if (lo.binary.zero_copy) {
        lo.binary.input_owner = m.owner;
    }

    load_bytes(m.data, m.size, b, lo);
}

// ----------------------------------------------------------------------
// ChunkedArray
// ----------------------------------------------------------------------

namespace {
const std::size_t kSlot = 64;               ///< bytes of a chunk's slot in the list of an array that grows
}

struct ChunkedArray::Impl {
    MappedFile m;
    LoadOptions lo;                         ///< chunk elements: views of the mapped file
    Value annot;                            ///< the annotation, _ArrayZipData_ null
    std::vector<std::uint64_t> size;
    std::size_t z0 = 0, z1 = 0;             ///< _ArrayZipData_'s bytes
    std::vector<std::uint64_t> off;         ///< chunk c starts at z0 + off[c]
    std::uint64_t end = 0;                  ///< z0 + end: the list's closing ']' (the last slot's end)
    bool indexed = false;
    // the stored layout
    DType dt = DType::Double;
    bool cpx = false, colmajor = false, big = false;
    std::string method;
    int level = 0;
    std::size_t shuffle = 0;
    std::vector<std::uint64_t> cs;          ///< tile shape, in _ArraySize_ coordinates (all dimensions)
    std::vector<std::uint64_t> cs0;         ///< as stored: it may be larger than the array
    std::size_t a0 = 0, a1 = 0;             ///< the annotation's bytes
    std::string path;
    std::string zpath;                      ///< the path of _ArrayZipData_ (for its items' records)
    // the table and the roots after the document (records of chunks moved by updates)
    MmapTable table;
    std::size_t tstart = 0, tsize = 0, docend = 0;
    Roots roots;
};

namespace {

std::string text_of_value(const Value* v) {
    return v && v->is_string() ? v->str() : std::string();
}

/** @brief Past one BJData value at p[at] (no-ops before it skipped): typed 1-D arrays and scalars
 *  by their headers, anything else parsed; false at the list's end */
bool skip_element(const std::uint8_t* p, std::size_t end, std::size_t& at, std::size_t& start, const LoadOptions& o) {
    at = skip_noops(p, at, end);

    if (at >= end || p[at] == ']') {
        return false;
    }

    start = at;
    const std::uint8_t c = p[at];

    if (c == 'Z' || c == 'T' || c == 'F') {
        ++at;
        return true;
    }

    if (int_bytes(c) && c != 'C') {
        at += 1 + int_bytes(c);
        return true;
    }

    if (c == '[' && at + 5 < end && p[at + 1] == '$' && p[at + 3] == '#' && int_bytes(p[at + 2]) && int_bytes(p[at + 4]) &&
            p[at + 4] != 'd' && p[at + 4] != 'D' && p[at + 4] != 'h') {
        const std::size_t cb = int_bytes(p[at + 4]);
        const std::uint64_t n = le_uint(p + at + 5, cb);
        at += 5 + cb + static_cast<std::size_t>(n) * int_bytes(p[at + 2]);
        return at <= end;
    }

    if (!skip_fast(p, end, at)) {
        at = start;
        parse_one(Format::BJData, p, end, at, o);
    }

    return true;
}

} // namespace

namespace {

/** @brief The bytes [a, b) of the value at a path (below); false when it is not there */
bool value_bytes(Format f, const MappedFile& m, std::size_t docbase, const MmapTable& t, const std::string& path, std::size_t& a, std::size_t& b,
                 Roots& roots);

} // namespace

bool ChunkedArray::open(const std::string& path, const std::string& key, const LoadOptions& o) {
    std::shared_ptr<Impl> d(new Impl);
    d->m = map_file(path);
    const std::uint8_t* p = d->m.data;
    const std::size_t n = d->m.size;
    Format f = o.format != Format::Auto ? o.format : format_of_path(path);

    if (f == Format::Auto) {
        f = format_of_bytes(p, n);
    }

    if (f != Format::BJData) {
        return false;
    }

    std::size_t at = 0;

    while (at < n && p[at] == 'N') {
        ++at;
    }

    MmapTable& t = d->table;
    d->tstart = at;

    if (at >= n || p[at] != '[' || !mmapi::fast_table(p, n, false, at, t)) {
        return false;
    }

    d->tsize = at - d->tstart;
    return attach(d, path, key, o, at);
}

bool ChunkedArray::attach(const std::shared_ptr<Impl>& d, const std::string& path, const std::string& key, const LoadOptions& o,
                          std::size_t at) {
    // d: the file mapped and its table read (tstart, tsize set); at: where the document starts
    const std::uint8_t* p = d->m.data;
    const std::size_t n = d->m.size;
    const std::string mpath = key_path(key), zpath = mpath + "._ArrayZipData_";
    MmapTable& t = d->table;
    d->zpath = zpath;

    const Value* bytes = t.meta_value("ReferenceFileBytes");

    if (bytes && bytes->is_number() && bytes->as_double() != static_cast<double>(n)) {
        return false;
    }

    const std::size_t docbase = at;
    const MmapEntry* ez = t.find(zpath);
    std::size_t a0 = 0, a1 = 0;

    if (!value_bytes(Format::BJData, d->m, docbase, t, mpath, a0, a1, d->roots) || a1 > n || a0 >= a1 || p[a0] != '{') {
        return false;
    }

    d->lo = o;
    d->lo.binary.zero_copy = true;
    d->lo.binary.input_owner = d->m.owner;

    if (data_after(Format::BJData, p, n, docbase, t, d->docend)) {
        d->roots.scan(Format::BJData, p, n, d->docend, d->lo);
    }

    if (ez && ez->start != 0) {
        d->z0 = docbase + static_cast<std::size_t>(ez->start) - 1;
        d->z1 = d->z0 + static_cast<std::size_t>(ez->length);
    } else {
        // not located (a member moved by an update): found by walking the member's keys
        std::size_t q = a0 + 1;
        d->z0 = d->z1 = 0;

        try {
            while (q < a1) {
                while (q < a1 && p[q] == 'N') {
                    ++q;
                }

                if (q >= a1 || p[q] == '}' || !int_bytes(p[q]) || p[q] == 'C' || p[q] == 'd' || p[q] == 'D' || p[q] == 'h') {
                    break;
                }

                const std::size_t kb = int_bytes(p[q]);
                const std::uint64_t kn = le_uint(p + q + 1, kb);
                const std::size_t ks = q + 1 + kb;
                q = ks + static_cast<std::size_t>(kn);

                while (q < a1 && p[q] == 'N') {
                    ++q;
                }

                if (kn == 14 && q < a1 && std::memcmp(p + ks, "_ArrayZipData_", 14) == 0 && p[q] == '[') {
                    d->z0 = q;
                    std::size_t r = q + 1, st = 0;

                    while (skip_element(p, a1, r, st, d->lo)) {
                    }

                    if (r < a1 && p[r] == ']') {
                        d->z1 = r + 1;
                    }

                    break;
                }

                parse_one(Format::BJData, p, a1, q, d->lo);
            }
        } catch (const Error&) {
            return false;
        }
    }

    if (d->z0 < a0 || d->z1 > a1 || d->z0 >= d->z1 || p[d->z0] != '[') {
        return false;
    }

    // the annotation without its chunks
    std::string s(reinterpret_cast<const char*>(p + a0), d->z0 - a0);
    s.push_back('Z');
    s.append(reinterpret_cast<const char*>(p + d->z1), a1 - d->z1);
    LoadOptions plain(o);
    plain.binary.zero_copy = false;
    plain.binary.input_owner.reset();

    try {
        std::size_t k = 0;
        d->annot = parse_one(Format::BJData, reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), k, plain);
    } catch (const Error&) {
        return false;
    }

    const Value* ch = jdata_field(d->annot, "_ArrayChunks_");
    const Value* sz = jdata_field(d->annot, "_ArraySize_");

    if (!d->annot.is_object() || !ch || !sz || jdata_field(d->annot, "_ArrayIsSparse_") || jdata_field(d->annot, "_ArrayShape_")) {
        return false;
    }

    const auto uints = [](const Value & w, std::vector<std::uint64_t>& out) {
        const Value dv = jdata_decode(w);

        if (dv.is_ndarray()) {
            const NDArray& a = dv.nd();
            std::vector<double> v(static_cast<std::size_t>(a.numel()));
            nd::convert(a.bytes(), a.dtype, reinterpret_cast<std::uint8_t*>(v.data()), DType::Double, v.size());

            for (double x : v) {
                out.push_back(bits::to_u64(x));
            }
        } else if (dv.is_array()) {
            for (const Value& x : dv.array_items()) {
                out.push_back(bits::to_u64(x.as_double()));
            }
        } else if (dv.is_number()) {
            out.push_back(bits::to_u64(dv.as_double()));
        }
    };
    std::vector<std::uint64_t> cs;
    uints(*sz, d->size);
    uints(*ch, cs);

    if (d->size.empty() || cs.size() < 2) {
        return false;                       // flat chunks: no tiles to pick
    }

    // the chunks' places: the index when it checks out, else their headers
    const Value* ix = jdata_field(d->annot, "_ArrayChunkIndex_");

    if (ix && ix->is_ndarray() && (ix->nd().dtype == DType::UInt32 || ix->nd().dtype == DType::UInt64) && ix->nd().numel() >= 2) {
        const std::size_t k = static_cast<std::size_t>(ix->nd().numel());
        std::vector<std::uint64_t> q(k);
        nd::convert(ix->nd().bytes(), ix->nd().dtype, reinterpret_cast<std::uint8_t*>(q.data()), DType::UInt64, k);
        // (the last one is the list's end: not so in a file rewritten by a program that kept an old index)
        bool ok = q[k - 1] == d->z1 - d->z0 - 1 && p[d->z1 - 1] == ']';

        for (std::size_t j = 0; ok && j + 1 < k; ++j) {
            ok = q[j] < q[j + 1];
        }

        if (ok) {
            d->end = q[k - 1];
            q.pop_back();
            d->off.swap(q);
            d->indexed = true;
        }
    }

    if (!d->indexed) {
        std::size_t q = d->z0 + 1, st = 0;

        try {
            while (skip_element(p, d->z1, q, st, d->lo)) {
                d->off.push_back(st - d->z0);
            }
        } catch (const Error&) {
            return false;
        }

        q = skip_noops(p, q, d->z1);

        if (q >= d->z1 || p[q] != ']') {
            return false;
        }

        d->end = q - d->z0;

        if (!d->off.empty()) {              // (what follows the last chunk is room for more of them)
            std::size_t e = d->z0 + static_cast<std::size_t>(d->off.back());
            skip_element(p, d->z1, e, st, d->lo);
            d->end = std::min<std::uint64_t>(d->end, std::max<std::uint64_t>(e - d->z0, d->off.back() + kSlot));
        }
    }

    if (!dtype_from_name(text_of_value(jdata_field(d->annot, "_ArrayType_")), d->dt)) {
        return false;
    }

    const auto truthy_of = [](const Value * x) {
        return x && ((x->is_bool() && x->as_bool()) || (x->is_number() && x->as_double() != 0));
    };
    d->cpx = truthy_of(jdata_field(d->annot, "_ArrayIsComplex_"));
    const std::string ord = text_of_value(jdata_field(d->annot, "_ArrayOrder_"));
    d->colmajor = !ord.empty() && (ord[0] == 'c' || ord[0] == 'C' || ord[0] == 'f' || ord[0] == 'F');
    d->big = text_of_value(jdata_field(d->annot, "_ArrayZipEndian_")) == "big";
    // (several codecs, a list: not updated in place; the array is rewritten)
    const Value* zt = jdata_field(d->annot, "_ArrayZipType_");
    d->method = zt && zt->is_array() ? std::string(",") : text_of_value(zt);
    const Value* lv = jdata_field(d->annot, "_ArrayZipLevel_");
    d->level = lv && lv->is_number() ? static_cast<int>(std::max<std::int64_t>(-100, std::min<std::int64_t>(100, bits::to_i64(lv->as_double())))) : 0;
    const Value* sv = jdata_field(d->annot, "_ArrayShuffle_");
    d->shuffle = sv && sv->is_number() && sv->as_double() > 0 ? static_cast<std::size_t>(bits::to_u64(sv->as_double())) : 0;
    d->cs = cs;

    for (std::size_t k = d->cs.size(); k < d->size.size(); ++k) {
        d->cs.push_back(d->size[k]);
    }

    d->cs0 = d->cs;
    d->a0 = a0;
    d->a1 = a1;

    for (std::size_t k = 0; k < d->cs.size() && k < d->size.size(); ++k) {
        d->cs[k] = std::max<std::uint64_t>(1, std::min(d->cs[k], d->size[k]));
    }

    if (d->cs.size() != d->size.size()) {
        return false;
    }

    d->path = path;
    d_ = d;
    return true;
}

void ChunkedArray::tile_box(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi, std::vector<std::uint64_t>& blo,
                            std::vector<std::uint64_t>& bhi) const {
    const Impl& d = *d_;
    blo.resize(d.size.size());
    bhi.resize(d.size.size());

    for (std::size_t k = 0; k < d.size.size(); ++k) {
        blo[k] = lo[k] / d.cs[k] * d.cs[k];
        bhi[k] = std::min(d.size[k], (std::max(hi[k], lo[k] + 1) + d.cs[k] - 1) / d.cs[k] * d.cs[k]);
    }
}

void ChunkedArray::layout(EncodeOptions& o) const {
    const Impl& d = *d_;
    o.compression = d.method;
    o.level = d.level;
    o.shuffle = d.shuffle > 1 && d.shuffle == dtype_size(d.dt) ? -1 : static_cast<int>(d.shuffle);
    o.chunks = d.cs;
    o.chunk_index = d.indexed;
}

namespace {

/** @brief The BJData chunk element of one tile's bytes (planes after one another) */
std::string chunk_element(const ChunkedArray::Impl& d, const std::uint8_t* p, std::size_t n, std::size_t es, std::size_t planes,
                          const EncodeOptions& o) {
    std::string e;

    if (o.chunk_constants && n >= es) {
        const std::size_t pb = n / planes;
        bool same = true;

        for (std::size_t k = es; same && k < pb; k += es) {
            same = std::memcmp(p + k, p, es) == 0;
        }

        for (std::size_t k = pb; same && k < n; ++k) {
            same = p[k] == 0;
        }

        double v = 0;

        if (same) {
            nd::convert(p, d.dt, reinterpret_cast<std::uint8_t*>(&v), DType::Double, 1);
            std::uint8_t back[16] = {0};
            nd::convert(reinterpret_cast<const std::uint8_t*>(&v), DType::Double, back, d.dt, 1);
            same = std::memcmp(back, p, es) == 0 || v != v;
        }

        if (same) {
            e.push_back('D');
            e.append(reinterpret_cast<const char*>(&v), 8);
            return e;
        }
    }

    codec::Bytes sh;
    codec::CodecOptions co;

    if (d.shuffle > 1 && n % d.shuffle == 0) {
        co.plane = n / d.shuffle;
        sh.resize(n);
        codec::shuffle_bytes(p, sh.data(), n / d.shuffle, d.shuffle);
        p = sh.data();
    }

    const codec::Bytes z = codec::compress(d.method.c_str(), p, n, o.level > 0 ? o.level : d.level, co);
    const std::uint64_t len = z.size();
    e.append("[$U#L", 5);

    for (int b = 0; b < 8; ++b) {
        e.push_back(static_cast<char>((len >> (8 * b)) & 0xFF));
    }

    e.append(reinterpret_cast<const char*>(z.data()), z.size());
    return e;
}

/** @brief The same element with the smallest count it can have (for a slot too small for #L) */
std::string compact_element(const std::string& e) {
    if (e.size() < 13 || e.compare(0, 5, "[$U#L") != 0) {
        return e;
    }

    const std::uint64_t len = e.size() - 13;
    std::string h("[$U#", 4);

    if (len <= 255) {
        h.push_back('U');
        h.push_back(static_cast<char>(len));
    } else if (len <= 65535) {
        h.push_back('u');
        h.push_back(static_cast<char>(len & 0xFF));
        h.push_back(static_cast<char>(len >> 8));
    } else if (len <= 4294967295ULL) {
        h.push_back('m');

        for (int b = 0; b < 4; ++b) {
            h.push_back(static_cast<char>((len >> (8 * b)) & 0xFF));
        }
    } else {
        return e;
    }

    return h + e.substr(13);
}

} // namespace

bool ChunkedArray::write_tiles(const std::vector<std::uint64_t>& blo, const NDArray& box0, const EncodeOptions& o, std::size_t* written) {
    if (!d_) {
        throw Error("jdai: the chunked array is not open");
    }

    const Impl& d = *d_;

    if (written) {
        *written = 0;
    }

    if (d.big || d.method.empty() || d.method.find(',') != std::string::npos || box0.complex != d.cpx || box0.dtype != d.dt || blo.size() != d.size.size() ||
            box0.dims.size() != d.size.size()) {
        return false;
    }

    const std::size_t nd = d.size.size();

    for (std::size_t k = 0; k < nd; ++k) {
        const std::uint64_t e = std::min(d.size[k], blo[k] + box0.dims[k]);

        if (blo[k] % d.cs[k] != 0 || (blo[k] + box0.dims[k] != e) || (e != d.size[k] && box0.dims[k] % d.cs[k] != 0)) {
            throw Error("jdai: write_tiles needs a box of whole tiles");
        }
    }

    // the box in the stored element type and order
    NDArray box = box0;
    const Order want = d.colmajor ? Order::ColMajor : Order::RowMajor;

    if (!box.order_free() && box.order != want) {
        box = box.to_order(want);
    }

    const std::size_t es = dtype_size(d.dt), planes = d.cpx ? 2 : 1;
    const std::uint8_t* const src = box.bytes();

    std::vector<std::uint64_t> full = d.size, cs = d.cs, bdims = box.dims, b0 = blo;

    if (d.colmajor) {
        std::reverse(full.begin(), full.end());
        std::reverse(cs.begin(), cs.end());
        std::reverse(bdims.begin(), bdims.end());
        std::reverse(b0.begin(), b0.end());
    }

    const chunks::Grid g(full, cs, es, planes);
    chunks::Grid gb(bdims, cs, es, planes);
    gb.pairs = d.cpx;

    if (d.off.size() != g.ntiles) {
        return false;
    }

    // each tile of the box: its new chunk element, and where it goes: its slot; or, for a chunk moved
    // by an earlier update, its record; or a new record after the document, with a stub in the slot
    enum Where { Slot, Record, NewRecord };
    struct Job {
        std::uint64_t c;
        std::string e;
        std::size_t slot_at, slot;          ///< the slot
        std::size_t at, room;               ///< where e is written, and the bytes there
        Where where;
        bool same;
    };
    const std::uint8_t* p = d.m.data;
    std::vector<Job> jobs(static_cast<std::size_t>(gb.ntiles));
    parallel_jobs(jobs.size(), [&](std::size_t t) {
        std::vector<std::uint64_t> o0, ext;
        gb.tile(t, o0, ext);
        std::uint64_t c = 0;

        for (std::size_t k = 0; k < nd; ++k) {
            c = c * g.count[k] + (o0[k] + b0[k]) / cs[k];
        }

        codec::Bytes tile(static_cast<std::size_t>(gb.tile_numel(t)) * es * planes);
        gb.gather(t, src, tile.data());
        Job& j = jobs[t];
        j.c = c;
        j.e = chunk_element(d, tile.data(), tile.size(), es, planes, o);
        j.slot_at = d.z0 + static_cast<std::size_t>(d.off[static_cast<std::size_t>(c)]);
        j.slot = static_cast<std::size_t>((c + 1 < d.off.size() ? d.off[static_cast<std::size_t>(c + 1)] : d.end) - d.off[static_cast<std::size_t>(c)]);
        j.at = j.slot_at;
        j.room = j.slot;
        j.where = Slot;
        // the chunk there now: a stub names the record holding it
        const std::size_t q = skip_noops(p, j.slot_at, j.slot_at + j.slot);

        std::uint64_t k = 0;
        bool stub = false;

        if (q < j.slot_at + j.slot && p[q] == '{') {
            std::size_t r = q;
            stub = stub_ref(parse_one(Format::BJData, p, j.slot_at + j.slot, r, d.lo), k);
        }

        if (stub) {
            const std::string pre = record_prefix(mmap_item(d.zpath, c), false);

            if (k == 0 || k > d.roots.span.size()) {
                throw Error("jdata: a _DataReplace_ in " + d.zpath + " names no record");
            }

            const std::size_t rs = d.roots.span[static_cast<std::size_t>(k - 1)].first, re = d.roots.span[static_cast<std::size_t>(k - 1)].second;

            if (re - rs < pre.size() + 1 || std::memcmp(p + rs, pre.data(), pre.size()) != 0 || p[re - 1] != '}') {
                throw Error("jdata: the record a _DataReplace_ in " + d.zpath + " names does not replace it");
            }

            j.at = rs + pre.size();
            j.room = re - 1 - j.at;
            j.where = Record;
        }

        if (j.e.size() > j.room) {
            j.e = compact_element(j.e);
        }

        if (j.e.size() > j.room) {
            j.where = NewRecord;            // moved out: a new record, a stub in the slot
        }

        j.same = j.where != NewRecord && std::memcmp(p + j.at, j.e.data(), j.e.size()) == 0 &&
                 (j.e.size() == j.room || p[j.at + j.e.size()] == 'N');
    });

    // the new records, numbered after the roots there are; their stubs must fit the slots
    std::uint64_t next = d.roots.span.size();
    std::string tail;
    std::vector<std::pair<std::size_t, std::string>> stubs;    // (slot index in jobs, bytes)

    for (std::size_t t = 0; t < jobs.size(); ++t) {
        Job& j = jobs[t];

        if (j.where != NewRecord) {
            continue;
        }

        const std::string stub = stub_bytes(++next, false);

        if (stub.size() > j.slot) {
            return false;                   // no room even for a stub: nothing written
        }

        tail += record_prefix(mmap_item(d.zpath, j.c), false);
        tail += j.e;
        // room to grow in its record (not much: whoever opens the file goes over it)
        tail.append(std::max<std::size_t>(64, std::min<std::size_t>(4096, j.e.size() / 16)), 'N');
        tail.push_back('}');
        stubs.push_back(std::make_pair(t, stub));
    }

    // the table: the file's new size (its numbers are of fixed width, so it keeps its size)
    std::string tb;

    if (!tail.empty()) {
        MmapTable nt = d.table;

        for (std::size_t k = 0; k < nt.meta.size(); ++k) {
            if (nt.meta[k].first == "ReferenceFileBytes") {
                nt.meta[k].second = Value::uinteger(d.m.size + tail.size());
            }
        }

        tb = mmapi::table_bytes(nt, false);

        if (!mmapi::fit_table(tb, d.tsize, false)) {
            return false;
        }
    }

    std::FILE* f = std::fopen(d.path.c_str(), "r+b");

    if (!f) {
        throw Error("cannot open " + d.path + " for update");
    }

    const auto put = [&](std::size_t at, const std::string & b) {
        if (std::fseek(f, static_cast<long>(at), SEEK_SET) != 0 || std::fwrite(b.data(), 1, b.size(), f) != b.size()) {
            std::fclose(f);
            throw Error("cannot write the update");
        }
    };
    std::size_t w = 0;

    // the records first, then the chunks and stubs in their places, then the table
    if (!tail.empty()) {
        put(d.m.size, tail);
        std::fflush(f);
    }

    for (const Job& j : jobs) {
        if (j.where == NewRecord || j.same) {
            continue;
        }

        std::string b = j.e;
        b.append(j.room - j.e.size(), 'N');
        put(j.at, b);
        ++w;
    }

    for (const auto& st : stubs) {
        const Job& j = jobs[st.first];
        std::string b = st.second;
        b.append(j.slot - b.size(), 'N');
        put(j.slot_at, b);
        ++w;
    }

    if (!tb.empty()) {
        std::fflush(f);
        put(d.tstart, tb);
    }

    if (std::fclose(f) != 0) {
        throw Error("cannot write the update");
    }

    if (written) {
        *written = w;
    }

    d_.reset();                             // the mapping no longer matches the file
    return true;
}

const std::vector<std::uint64_t>& ChunkedArray::size() const {
    static const std::vector<std::uint64_t> none;
    return d_ ? d_->size : none;
}

bool ChunkedArray::indexed() const {
    return d_ && d_->indexed;
}

Value ChunkedArray::read(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi) const {
    if (!d_) {
        throw Error("jdai: the chunked array is not open");
    }

    const Impl& d = *d_;
    const std::function<Value(std::uint64_t)> fetch = [&d](std::uint64_t c) {
        if (c >= d.off.size()) {
            throw Error("jdata: the number of chunks does not match _ArrayChunks_");
        }

        std::size_t at = d.z0 + static_cast<std::size_t>(d.off[static_cast<std::size_t>(c)]);

        while (at < d.z1 && d.m.data[at] == 'N') {
            ++at;
        }

        Value el = parse_one(Format::BJData, d.m.data, d.z1, at, d.lo);
        std::uint64_t k;

        if (stub_ref(el, k)) {
            const std::string here = mmap_item(d.zpath, c);
            Value r;

            if (!replacement(Format::BJData, d.m.data, d.m.size, d.roots, k, here, d.lo, r)) {
                throw Error("jdata: the _DataReplace_ at " + here + " names no record replacing it");
            }

            return r;
        }

        return el;
    };
    Value out;

    if (!jdata_decode_region(d.annot, lo, hi, out, d.lo.jdata, fetch)) {
        throw Error("jdai: not an array stored in N-D tiles");
    }

    return out;
}

Value load(const std::string& path, const LoadOptions& o) {
    const MappedFile m = map_file(path);
    Format f = o.format != Format::Auto ? o.format : format_of_path(path);

    if (f == Format::Auto) {
        f = format_of_bytes(m.data, m.size);
    }

    LoadOptions lo(o);
    lo.format = f;

    if (lo.binary.zero_copy) {
        lo.binary.input_owner = m.owner;
    }

    return load_bytes(m.data, m.size, lo);
}

namespace {

Value encoded(const Value& v, const SaveOptions& o, Format f) {
    if (!o.encode) {
        return v;
    }

    EncodeOptions e(o.jdata);

    if (f == Format::JSON || f == Format::YAML) {
        e.base64 = true;                    // JSON and YAML hold no bytes
    }

    // JSON, UBJSON and MessagePack have no typed N-D arrays: every array is annotated, so its
    // type and shape come back (encode = false writes plain nested lists instead)
    if (f != Format::BJData) {
        e.annotate = true;
    }

    return jdata_encode(v, e);
}

} // namespace

namespace {

JsonWriteOptions json_options(const SaveOptions& o) {
    JsonWriteOptions j(o.json);

    if (j.nonfinite == JsonWriteOptions::NonFiniteAuto) {
        // NaN and Inf survive as JData strings in encoded documents; an explicit Null is kept
        j.nonfinite = o.encode ? JsonWriteOptions::NonFiniteJData : JsonWriteOptions::NonFiniteNull;
    }

    return j;
}

bool mmap_extension(const std::string& path) {
    const std::string e = lower_ext(path);
    return e == "pmat" || e == "jmat" || e == "bmmap" || e == "jmmap";
}

/** @brief The table of a document of docsize bytes laid out with locators loc; the whole file's
 *  size (table, separators extra, document) in ReferenceFileBytes; room: blanks before its end */
std::string table_for(const MmapTable& loc, std::uint64_t docsize, bool json, std::uint64_t extra, std::uint64_t shift, std::size_t room) {
    MmapTable t;
    t.meta.push_back(std::make_pair(std::string("MmapVersion"), Value("0.5")));
    t.meta.push_back(std::make_pair(std::string("ReferenceFileBytes"), Value::uinteger(0)));
    t.entries = loc.entries;

    // the document's own locator first (the writers record it last)
    for (std::size_t k = 1; k < t.entries.size(); ++k) {
        if (t.entries[k].path == "$") {
            std::rotate(t.entries.begin(), t.entries.begin() + static_cast<std::ptrdiff_t>(k), t.entries.begin() + static_cast<std::ptrdiff_t>(k) + 1);
            break;
        }
    }

    for (std::size_t k = 0; k < t.entries.size(); ++k) {
        t.entries[k].start += shift;
        t.entries[k].fields = 4;
    }

    // fixed-width numbers: the size does not depend on the value
    const std::size_t size = mmapi::table_bytes(t, json).size() + room;
    t.meta[1].second = Value::uinteger(size + extra + docsize);
    std::string b = mmapi::table_bytes(t, json);
    mmapi::fit_table(b, size, json);
    return b;
}

} // namespace

std::string mmapi::table_for_document(const MmapTable& loc, std::uint64_t docsize, std::size_t align, std::size_t room) {
    if (align < 2) {
        return table_for(loc, docsize, false, 0, 0, room);
    }

    // the table, then no-op bytes up to a multiple of align, so that the document's aligned
    // payloads stay aligned in the file; the locators count from the end of the table, so they
    // move by the padding (the table's numbers have fixed widths: its size stays the same)
    const std::size_t n = table_for(loc, docsize, false, 0, 0, room).size();
    const std::size_t pad = (align - n % align) % align;
    std::string t = table_for(loc, docsize, false, pad, pad, room);

    if (t.size() != n) {
        throw Error("bjdata: the JSON-Mmap table changed size when padded");
    }

    t.append(pad, 'N');
    return t;
}

namespace {

/** @brief JSON text with its table: [table]\n{document}\n */
std::string json_with_table(const Value& e, const SaveOptions& o) {
    JsonWriteOptions j = json_options(o);
    MmapTable loc;
    j.locate = &loc;
    j.member_room = o.member_room;
    const std::string doc = dump_json(e, j);
    return table_for(loc, doc.size(), true, 2, 1, o.member_room) + "\n" + doc + "\n";
}

} // namespace

std::string save_bytes(const Value& v, const SaveOptions& o) {
    const Format f = o.format == Format::Auto ? Format::BJData : o.format;
    const Value e = encoded(v, o, f);

    if (o.mmap == SaveOptions::MmapOn) {
        if (f == Format::JSON) {
            return json_with_table(e, o);
        }

        if (f == Format::BJData) {
            WriteOptions w(o.binary);
            MmapTable loc;
            w.locate = &loc;
            w.member_room = o.member_room;
            const std::string doc = dump_bjdata(e, w);
            return mmapi::table_for_document(loc, doc.size(), w.align, o.member_room) + doc;
        }

        throw Error("JSON-Mmap tables are written for JSON and BJData");
    }

    switch (f) {
        case Format::JSON:
            return dump_json(e, json_options(o));

        case Format::UBJSON: {
            WriteOptions w(o.binary);
            w.ubjson = true;
            return dump_bjdata(e, w);
        }

        case Format::MessagePack:
            return dump_msgpack(e, o.binary.compact);

        case Format::YAML: {
            // as JSON: digits and float points from SaveOptions::json; NaN and Inf are YAML's own
            YamlWriteOptions y;
            y.float_digits = o.json.float_digits;
            y.float_point = o.json.float_point;
            return dump_yaml(e, y);
        }

        default:
            return dump_bjdata(e, o.binary);
    }
}

void save(const std::string& path, const Value& v, const SaveOptions& o) {
    Format f = o.format != Format::Auto ? o.format : format_of_path(path);

    if (f == Format::Auto) {
        f = Format::BJData;
    }

    const bool table = o.mmap == SaveOptions::MmapOn || (o.mmap == SaveOptions::MmapAuto && mmap_extension(path) &&
                       (f == Format::JSON || f == Format::BJData));

    if (f == Format::BJData) {
        // large payloads written from the arrays' memory; the table, if any, first
        WriteOptions w(o.binary);
        MmapTable loc;

        if (table) {
            w.locate = &loc;
            w.member_room = o.member_room;
        }

        save_bjdata_prefixed(path, encoded(v, o, f), w, [&](std::uint64_t docsize) {
            return table ? mmapi::table_for_document(loc, docsize, w.align, o.member_room) : std::string();
        });
        return;
    }

    SaveOptions so(o);
    so.format = f;
    so.mmap = table ? SaveOptions::MmapOn : SaveOptions::MmapOff;
    write_file(path, save_bytes(v, so));
}

// ----------------------------------------------------------------------
// where a value is in the file
// ----------------------------------------------------------------------

namespace {

/** @brief A value's bytes in the file, and the bytes around them that an update may write */
struct Place {
    std::size_t at = 0, end = 0;            ///< the value
    std::size_t lo = 0, hi = 0;             ///< with the white space or no-op bytes around it
    std::size_t slot = 0, slot_hi = 0;      ///< where the document has it: [lo, hi), or for a moved value its stub's
    bool moved = false;                     ///< the value of a replacement record
    std::size_t depth = 0;                  ///< steps of the path to it
};

/** @brief What a walk over a container's children tells besides the child */
struct Shape {
    std::size_t last = 0;                   ///< the end of the last child (or past the opening bracket)
    std::size_t last_at = 0;                ///< the start of the last child (0: none)
    std::size_t close = 0;                  ///< the closing bracket (0: none, a counted container)
    std::size_t count = 0;
};

inline bool blank(std::uint8_t c, bool json) {
    return json ? (c == ' ' || c == '\n' || c == '\r' || c == '\t') : c == 'N';
}

inline std::size_t skip_blank(const std::uint8_t* p, std::size_t at, std::size_t end, bool json) {
    if (!json) {
        return skip_noops(p, at, end);
    }

    while (at < end && blank(p[at], true)) {
        ++at;
    }

    return at;
}

/** @brief The documents and records of a file with a table, and the places of values in them by their
 *  paths. A value is looked for from the closest one the table lists, over the children of the
 *  containers on the way; stubs are followed, each to the record that names its path. No value is built
 *  but the small ones */
struct Finder {
    Format f;
    bool json;
    const std::uint8_t* p;
    std::size_t n, docbase, docend;
    const MmapTable& t;
    LoadOptions lo;
    Roots own;
    Roots& roots;                           ///< the records (one scan for all who look at the file)

    Finder(Format f_, const MappedFile& m, std::size_t docbase_, const MmapTable& t_, Roots* r = nullptr)
        : f(f_), json(f_ == Format::JSON), p(m.data), n(m.size), docbase(docbase_), docend(0), t(t_), roots(r ? * r : own) {
        data_after(f, p, n, docbase, t, docend);
        docend = std::min(docend, n);       // (a damaged table may say anything)
        lo.format = f;
        lo.decode = false;
        lo.json.integers = true;            // integers stay integers when written again
        lo.binary.zero_copy = !json;
        lo.binary.input_owner = m.owner;
    }

    std::uint64_t count_roots() {
        roots.scan(f, p, n, docend, lo);
        return roots.span.size();
    }

    std::size_t past(std::size_t at, std::size_t end) const {
        std::size_t start = at;

        if (!json) {
            if (!skip_element(p, end, at, start, lo)) {
                throw Error("bjdata: a value is missing");
            }

            return at;
        }

        parse_one(f, p, end, at, lo);

        while (at > start && blank(p[at - 1], true)) {      // (the parser goes on to the next token)
            --at;
        }

        return at;
    }

    /** @brief The child of the container at [at, end) that step names. False when there is none. An
     *  error for a container whose children have no bytes of their own (typed ones, records) */
    bool child(std::size_t at, std::size_t end, const MmapStep* step, Place& out, Shape& shape) const {
        const bool object = p[at] == '{';

        if (!object && p[at] != '[') {
            throw Error("jdata: not a container");
        }

        shape = Shape();
        std::size_t q = at + 1;
        bool counted = false;
        std::uint64_t left = 0;

        if (!json && q < end && p[q] == '$') {
            throw Error("bjdata: the values of a typed container have no place of their own");
        }

        if (!json && q + 1 < end && p[q] == '#') {
            const std::size_t w = int_bytes(p[q + 1]);

            if (p[q + 1] == '[' || !w || q + 2 + w > end) {
                throw Error("bjdata: a count that is no integer");
            }

            left = le_uint(p + q + 2, w);
            q += 2 + w;
            counted = true;
        }

        shape.last = q;
        bool found = false;

        for (;; ++shape.count) {
            if (counted && left-- == 0) {
                return found;
            }

            q = skip_blank(p, q, end, json);

            if (q >= end) {
                throw Error("jdata: a container without its end");
            }

            if (!counted && p[q] == (object ? '}' : ']')) {
                shape.close = q;
                return found;
            }

            if (json && shape.count) {
                if (p[q] != ',') {
                    throw Error("json: expected a comma");
                }

                q = skip_blank(p, q + 1, end, json);
            }

            std::string name;

            if (object && json) {
                name = parse_one(f, p, end, q, lo).str();
                q = skip_blank(p, q, end, json);

                if (q >= end || p[q] != ':') {
                    throw Error("json: expected a colon");
                }

                ++q;
            } else if (object) {
                const std::uint8_t m = p[q];
                const std::size_t w = int_bytes(m);

                if (!w || m == 'C' || m == 'h' || m == 'd' || m == 'D' || q + 1 + w > end || le_uint(p + q + 1, w) > end - q - 1 - w) {
                    throw Error("bjdata: expected a name");
                }

                const std::size_t k = static_cast<std::size_t>(le_uint(p + q + 1, w));
                name.assign(reinterpret_cast<const char*>(p + q + 1 + w), k);
                q += 1 + w + k;
            }

            const std::size_t before = q;
            q = skip_blank(p, q, end, json);
            const std::size_t a = q;
            q = past(a, end);
            shape.last = q;
            shape.last_at = a;

            // (the last of two members of one name is the one that counts)
            if (step && (object ? !step->index && step->name == name : step->index && step->i == shape.count)) {
                found = true;
                out.at = a;
                out.end = q;
                out.lo = out.slot = before;
                out.hi = out.slot_hi = skip_blank(p, q, end, json);
                out.moved = false;
            }
        }
    }

    /** @brief A stub's place turned into that of the value it stands for; path: the stub's */
    void follow(Place& w, const std::string& path) {
        if (p[w.at] != '{' || w.end - w.at > 128) {
            return;
        }

        std::size_t at = w.at;
        std::uint64_t k;

        if (!stub_ref(parse_one(f, p, w.end, at, lo), k)) {
            return;
        }

        count_roots();
        const std::string pre = record_prefix(path, json);

        if (k == 0 || k > roots.span.size()) {
            throw Error("jdata: the _DataReplace_ at " + path + " names no record");
        }

        const std::size_t a = roots.span[static_cast<std::size_t>(k - 1)].first, b = roots.span[static_cast<std::size_t>(k - 1)].second;

        if (b - a < pre.size() + 2 || std::memcmp(p + a, pre.data(), pre.size()) != 0) {
            throw Error("jdata: the _DataReplace_ at " + path + " names no record replacing it");
        }

        w.lo = a + pre.size();
        w.at = skip_blank(p, w.lo, b, json);
        w.end = past(w.at, b);
        w.hi = b - 1;
        w.moved = true;

        if (skip_blank(p, w.end, b, json) != w.hi) {
            throw Error("jdata: the record replacing " + path + " holds more than a value");
        }
    }

    /** @brief The places from the closest value the table lists down to the one at the path of steps.
     *  False when the path ends before: trail then holds what there is of it */
    bool find(const std::vector<MmapStep>& steps, std::vector<Place>& trail) {
        std::vector<std::string> paths(1, "$");

        for (std::size_t k = 0; k < steps.size(); ++k) {
            paths.push_back(steps[k].index ? mmap_item(paths.back(), steps[k].i) : mmap_member(paths.back(), steps[k].name));
        }

        trail.clear();

        for (std::size_t k = paths.size(); k-- > 0 && trail.empty();) {
            const MmapEntry* e = t.find(paths[k]);

            // (what the table has of a moved value is its record: the stub tells more)
            if (!e || e->start == 0 || e->fields < 2 || e->length == 0 || e->start > n || e->length > n || docbase + e->start - 1 + e->length > docend) {
                continue;
            }

            Place w;
            w.at = docbase + static_cast<std::size_t>(e->start) - 1;
            w.end = w.at + static_cast<std::size_t>(e->length);
            w.lo = w.slot = w.at - static_cast<std::size_t>(std::min<std::uint64_t>(e->before, e->start - 1));
            w.hi = w.slot_hi = std::min(docend, skip_blank(p, w.end, docend, json));
            w.depth = k;
            trail.push_back(w);
        }

        if (trail.empty()) {
            throw Error("jdata: the table does not locate the document");
        }

        follow(trail.back(), paths[trail.back().depth]);

        for (std::size_t k = trail.back().depth; k < steps.size(); ++k) {
            Place w;
            Shape shape;
            const Place& up = trail.back();

            if ((p[up.at] != '{' && p[up.at] != '[') || !child(up.at, up.end, &steps[k], w, shape)) {
                return false;
            }

            w.depth = k + 1;
            follow(w, paths[k + 1]);
            trail.push_back(w);
        }

        return true;
    }
};

bool value_bytes(Format f, const MappedFile& m, std::size_t docbase, const MmapTable& t, const std::string& path, std::size_t& a, std::size_t& b,
                 Roots& roots) {
    std::vector<MmapStep> steps;
    std::vector<Place> trail;

    try {
        Finder in(f, m, docbase, t, &roots);

        if (!mmap_steps(path, steps) || steps.empty() || !in.find(steps, trail)) {
            return false;
        }
    } catch (const Error&) {
        return false;
    }

    a = trail.back().at;
    b = trail.back().end;
    return true;
}

} // namespace

// ----------------------------------------------------------------------
// in-place update through the table
// ----------------------------------------------------------------------

namespace {

struct File {
    std::FILE* f;
    explicit File(const std::string& path) : f(std::fopen(path.c_str(), "r+b")) {
        if (!f) {
            throw Error("cannot open " + path + " for update");
        }
    }
    ~File() {
        if (f) {
            std::fclose(f);
        }
    }
    void write_at(std::uint64_t at, const std::string& b) {
        if (std::fseek(f, static_cast<long>(at), SEEK_SET) != 0 || std::fwrite(b.data(), 1, b.size(), f) != b.size()) {
            throw Error("cannot write the update");
        }
    }

    /** @brief The pieces one after another from at, then fill bytes of c */
    void write_at(std::uint64_t at, const std::vector<Piece>& ps, std::size_t fill = 0, char c = ' ') {
        if (std::fseek(f, static_cast<long>(at), SEEK_SET) != 0) {
            throw Error("cannot write the update");
        }

        for (std::size_t k = 0; k < ps.size(); ++k) {
            if (ps[k].size && std::fwrite(ps[k].data, 1, ps[k].size, f) != ps[k].size) {
                throw Error("cannot write the update");
            }
        }

        const std::string pad(std::min<std::size_t>(fill, 1 << 16), c);

        for (std::size_t left = fill; left > 0;) {
            const std::size_t k = std::min(left, pad.size());

            if (std::fwrite(pad.data(), 1, k, f) != k) {
                throw Error("cannot write the update");
            }

            left -= k;
        }
    }
};

} // namespace

/** @brief ChunkedArray from a file already mapped and its table already read (update) */
struct ChunkedArrayAccess {
    static bool attach(ChunkedArray& ca, const MappedFile& m, const MmapTable& t, std::size_t tstart, std::size_t docbase,
                       const std::string& path, const std::string& key) {
        std::shared_ptr<ChunkedArray::Impl> d(new ChunkedArray::Impl);
        d->m = m;
        d->table = t;
        d->tstart = tstart;
        d->tsize = docbase - tstart;
        return ca.attach(d, path, key, LoadOptions(), docbase);
    }
};

namespace {

/** @brief An array stored in N-D tiles, given whole with its shape and layout unchanged: only the
 *  tiles whose chunks changed are rewritten, each in its slot; false when it is not such an array */
bool update_tiles(const MappedFile& m, const MmapTable& t, std::size_t tstart, std::size_t docbase, const std::string& path,
                  const std::string& key, const Value& v, const SaveOptions& o) {
    if (v.is_ndarray()) {
        ChunkedArray ca;

        if (ChunkedArrayAccess::attach(ca, m, t, tstart, docbase, path, key)) {
            EncodeOptions st;
            ca.layout(st);
            const NDArray& a = v.nd();
            bool same = a.dims == ca.size() && (o.jdata.compression.empty() || o.jdata.compression == st.compression);

            if (same && o.jdata.chunk_auto) {
                // the stored tiles must be the ones auto_chunks would choose now
                same = auto_chunks(a.dims, dtype_size(a.dtype) * (a.complex ? 2 : 1)) == st.chunks;
            } else if (same && !o.jdata.chunks.empty()) {
                std::vector<std::uint64_t> c = o.jdata.chunks;

                for (std::size_t k = c.size(); k < a.dims.size(); ++k) {
                    c.push_back(a.dims[k]);
                }

                for (std::size_t k = 0; k < c.size() && k < a.dims.size(); ++k) {
                    c[k] = std::max<std::uint64_t>(1, std::min(c[k], a.dims[k]));
                }

                same = c == st.chunks;
            }

            if (same && ca.write_tiles(std::vector<std::uint64_t>(a.dims.size(), 0), a, o.jdata)) {
                return true;
            }
        }
    }

    return false;
}

} // namespace

namespace {

/** @brief The numbers of a one-dimensional array as a list */
Value number_list(const NDArray& a) {
    const std::size_t n = static_cast<std::size_t>(a.numel());
    Value v = Value::array();

    if (dtype_is_integer(a.dtype)) {
        const bool u = a.dtype == DType::UInt64;
        std::vector<std::int64_t> w(n);
        nd::convert(a.bytes(), a.dtype, reinterpret_cast<std::uint8_t*>(w.data()), u ? DType::UInt64 : DType::Int64, n);

        for (std::int64_t x : w) {
            v.push_back(u ? Value::uinteger(static_cast<std::uint64_t>(x)) : Value::integer(x));
        }
    } else {
        for (std::size_t k = 0; k < n; ++k) {
            v.push_back(Value(a.get(k)));
        }
    }

    return v;
}

/** @brief update(): the value v, or (BJData) a value's bytes raw, written as they are */
void update_with(const std::string& path, const std::string& key, const Value& v, const std::string* raw, const SaveOptions& o) {
    // the file mapped, not read: only the table and the places written are touched (all reading is
    // done before the first write)
    MappedFile m = map_file(path);
    const std::uint8_t* p = m.data;
    const std::size_t n = m.size;
    Format f = o.format != Format::Auto ? o.format : format_of_path(path);

    if (f == Format::Auto) {
        f = format_of_bytes(p, n);
    }

    if (f != Format::JSON && f != Format::BJData) {
        throw Error("update: only JSON and BJData files have JSON-Mmap tables");
    }

    const bool json = f == Format::JSON;
    MmapTable t;
    std::size_t docbase = 0;

    if (!mmapi::inline_table(p, n, json, t, docbase)) {
        throw Error("update: " + path + " has no JSON-Mmap table");
    }

    // the table's own bytes: it must come out the same size (fixed-width numbers)
    std::size_t tstart = json && n >= 3 && std::memcmp(p, "\xEF\xBB\xBF", 3) == 0 ? 3 : 0;

    while (tstart < docbase && p[tstart] != '[') {
        ++tstart;
    }

    const std::size_t tsize = docbase - tstart;
    const Value* fb = t.meta_value("ReferenceFileBytes");
    // key: a top-level member's name, or a path ("$.a.b[2]")
    std::string kp = !key.empty() && key[0] == '$' ? key : mmap_member("$", key);
    std::vector<MmapStep> steps;
    std::uint64_t root = 0;

    if (!mmap_steps(kp, steps, &root) || root != 0 || steps.empty()) {
        throw Error("update: " + key + " is not a member or a path in the document");
    }

    kp = "$";

    for (std::size_t k = 0; k < steps.size(); ++k) {    // (as the table and the records write it)
        kp = steps[k].index ? mmap_item(kp, steps[k].i) : mmap_member(kp, steps[k].name);
    }

    const std::string root_path = "$";
    const bool stale = fb && fb->is_number() && fb->as_double() != static_cast<double>(n);

    // the whole file again, the value replaced or added, with its table
    const auto again = [&](std::size_t room) {
        LoadOptions lo;
        lo.format = f;
        lo.decode = false;
        lo.json.integers = true;            // integers stay integers when written again
        m = MappedFile();
        p = nullptr;
        Value doc = load(path, lo);

        // the rest as it is stored (encode off); the new value encoded as save() would
        Value* x = &doc;

        for (std::size_t k = 0; k < steps.size(); ++k) {
            const bool last = k + 1 == steps.size();

            if (steps[k].index) {
                if (x->is_ndarray() && x->nd().dims.size() == 1 && !x->nd().complex) {
                    *x = number_list(x->nd());      // (a list of numbers, stored as a typed array)
                }

                if (!x->is_array() || steps[k].i >= x->size()) {
                    throw Error("update: " + key + " is not in the document of " + path);
                }

                x = &x->array_items_mut()[static_cast<std::size_t>(steps[k].i)];
            } else {
                if (!x->is_object() || (!last && !x->find(steps[k].name))) {
                    throw Error("update: " + key + " is not in the document of " + path);
                }

                x = &(*x)[steps[k].name];   // the last one added when absent
            }
        }

        if (raw) {
            std::size_t at = 0;
            *x = parse_one(f, reinterpret_cast<const std::uint8_t*>(raw->data()), raw->size(), at, lo);
        } else {
            *x = encoded(v, o, f);
        }

        SaveOptions sw(o);
        sw.format = f;
        sw.mmap = SaveOptions::MmapOn;
        sw.encode = false;
        sw.json = json_options(o);
        sw.member_room = std::max(o.member_room, room);
        save(path, doc, sw);
    };

    Finder in(f, m, docbase, t);
    std::vector<Place> trail;
    bool found = false;

    if (!stale) {
        try {
            found = in.find(steps, trail);
        } catch (const Error&) {
            trail.clear();                  // not to be reached byte by byte
        }
    }

    if (trail.empty()) {
        again(0);
        return;
    }

    // an array given for an object (the form an array stored in tiles takes): only its tiles whose
    // chunks changed are rewritten when it is one (the mapping and table read above shared, not read
    // again); otherwise, or when a chunk does not fit, updated below
    if (!json && !raw && found && v.is_ndarray() && p[trail.back().at] == '{' && update_tiles(m, t, tstart, docbase, path, kp, v, o)) {
        return;
    }

    // the new value, encoded as save() would: BJData as pieces (an array's memory written from where it
    // is, not copied)
    SaveOptions so(o);
    so.format = f;
    so.mmap = SaveOptions::MmapOff;
    std::string nv;
    std::vector<Piece> pieces;
    std::shared_ptr<void> hold;
    std::size_t nvsize;

    if (raw) {
        nvsize = raw->size();
        pieces.push_back(Piece(reinterpret_cast<const std::uint8_t*>(raw->data()), nvsize));
    } else if (json) {
        nv = save_bytes(v, so);
        nvsize = nv.size();
        pieces.push_back(Piece(reinterpret_cast<const std::uint8_t*>(nv.data()), nv.size()));
    } else {
        nvsize = bjdata_pieces(encoded(v, so, f), so.binary, pieces, hold);
    }

    const char pad = json ? ' ' : 'N';
    const std::size_t refsize = stub_bytes(999999, json).size();   // room a stub may need
    std::vector<std::string> paths(1, root_path);

    for (std::size_t k = 0; k < steps.size(); ++k) {
        paths.push_back(steps[k].index ? mmap_item(paths.back(), steps[k].i) : mmap_member(paths.back(), steps[k].name));
    }

    const std::string sep = json ? "\n" : "";
    std::uint64_t filesize = n;

    // the table's entries after the value of a path went to at (0: a value it does not list yet, added)
    const auto relocate = [&](const std::string & q, std::size_t at, std::size_t length, std::size_t after) {
        for (std::size_t k = 0; k < t.entries.size(); ++k) {
            MmapEntry& x = t.entries[k];

            if (x.path == q) {
                x.start = at - docbase + 1;
                x.length = length;
                x.before = 0;
                x.after = after;
                x.fields = 4;
            } else if (x.path.size() > q.size() && (x.path[q.size()] == '.' || x.path[q.size()] == '[') && x.path.compare(0, q.size(), q) == 0) {
                x.start = x.length = x.before = x.after = 0;    // inside the old value: nothing now
            }
        }
    };
    const auto table = [&](File & out) {
        for (std::size_t k = 0; k < t.meta.size(); ++k) {
            if (t.meta[k].first == "ReferenceFileBytes") {
                t.meta[k].second = Value::uinteger(filesize);
            }
        }

        std::string tb = mmapi::table_bytes(t, json);

        if (!mmapi::fit_table(tb, tsize, json)) {
            throw Error("update: the table cannot be rewritten in place (its numbers are not of fixed width)");
        }

        std::fflush(out.f);
        out.write_at(tstart, tb);
    };
    {
        // (known before anything is written: the table fits)
        std::string tb = mmapi::table_bytes(t, json);

        if (!mmapi::fit_table(tb, tsize, json)) {
            again(0);
            return;
        }
    }
    // a value to where it stood when it fits, else to a record after the document, with a stub in its
    // place: the record first, then the stub, then the table. False when not even the stub fits
    const auto place = [&](const Place & w, const std::vector<Piece>& ps, std::size_t size) {
        const std::string& q = paths[w.depth];

        if (size <= w.hi - w.lo) {
            File out(path);
            out.write_at(w.lo, ps, w.hi - w.lo - size, pad);
            relocate(q, w.lo, size, w.hi - w.lo - size);
            table(out);
            return true;
        }

        if (w.depth == 0 || refsize > w.slot_hi - w.slot) {
            return false;
        }

        const std::string ref = stub_bytes(in.count_roots() + 1, json), pre = record_prefix(q, json);

        if (ref.size() > w.slot_hi - w.slot) {
            return false;
        }

        File out(path);
        const std::size_t at = n + sep.size() + pre.size();
        out.write_at(n, sep + pre);
        out.write_at(at, ps);
        out.write_at(at + size, std::string("}"));
        std::fflush(out.f);
        out.write_at(w.slot, ref + std::string(w.slot_hi - w.slot - ref.size(), pad));
        relocate(q, at, size, 0);
        filesize = at + size + 1;
        table(out);
        return true;
    };
    // the closest object or list around [a, b) that can move, with these bytes changed to s
    const auto lift = [&](std::size_t from, std::size_t a, std::size_t b, std::string s, bool costly) {
        for (std::size_t k = 0; k < steps.size(); ++k) {
            if (steps[k].name.compare(0, 6, "_Array") == 0) {
                return false;               // (an annotation has offsets and sizes of its parts)
            }
        }

        for (std::size_t k = from + 1; k-- > 0 && trail[k].depth > 0;) {
            const Place& w = trail[k];

            if (a < w.at || b > w.end || (!costly && (w.end - w.at) > n / 2)) {
                return false;
            }

            s = std::string(reinterpret_cast<const char*>(p + w.at), a - w.at) + s + std::string(reinterpret_cast<const char*>(p + b), w.end - b);
            a = w.slot;
            b = w.slot_hi;

            if (place(w, std::vector<Piece>(1, Piece(reinterpret_cast<const std::uint8_t*>(s.data()), s.size())), s.size())) {
                return true;
            }
        }

        return false;
    };
    const auto text = [&]() {
        std::string s;

        for (std::size_t k = 0; k < pieces.size(); ++k) {
            s.append(reinterpret_cast<const char*>(pieces[k].data), pieces[k].size);
        }

        return s;
    };

    if (found) {
        const Place w = trail.back();

        if (!place(w, pieces, nvsize) && !(trail.size() > 1 && lift(trail.size() - 2, w.slot, w.slot_hi, text(), false))) {
            again(0);
        }

        return;
    }

    // not there: a new member of an object, in the room before its closing bracket
    const Place up = trail.back();
    Shape shape;

    if (up.depth + 1 != steps.size() || steps.back().index || p[up.at] != '{') {
        throw Error("update: " + key + " is not in the document of " + path);
    }

    Place none;
    in.child(up.at, up.end, nullptr, none, shape);

    if (!shape.close) {
        again(0);                           // a counted object
        return;
    }

    std::string name;

    if (json) {
        name = (shape.count ? "," : "") + dump_json(Value(steps.back().name)) + ":";
    } else {
        // (the name as the writer has it: a count and the bytes)
        const std::uint64_t k = steps.back().name.size();
        name.push_back(k < 256 ? 'U' : 'l');

        for (int b = 0; b < (k < 256 ? 1 : 4); ++b) {
            name.push_back(static_cast<char>((k >> (8 * b)) & 0xFF));
        }

        name += steps.back().name;
    }

    // the member before keeps bytes enough for a stub, so that it can move later
    std::size_t at = shape.last;

    if (shape.last_at && at < shape.last_at + refsize && shape.last_at + refsize + name.size() + refsize <= shape.close) {
        at = shape.last_at + refsize;
    }

    const std::size_t room = shape.close - at, whole = name.size() + nvsize;
    const bool inside = whole <= room && nvsize <= std::max<std::size_t>(256, room / 8);

    if (inside || name.size() + refsize <= room) {
        // the room is no longer the padding of the values before it
        for (std::size_t k = 0; k < t.entries.size(); ++k) {
            MmapEntry& x = t.entries[k];
            const std::size_t e = docbase + static_cast<std::size_t>(x.start - 1 + x.length);

            if (x.start && e <= at && e + x.after > at) {
                x.after = at - e;
            }
        }

        const std::string ref = inside ? std::string() : stub_bytes(in.count_roots() + 1, json), pre = record_prefix(kp, json);
        MmapEntry x;
        x.path = kp;
        x.fields = 4;
        x.length = nvsize;
        File out(path);

        if (inside) {
            x.start = at + name.size() - docbase + 1;
            out.write_at(at, name);
            out.write_at(at + name.size(), pieces);
        } else {
            const std::size_t to = n + sep.size() + pre.size();
            x.start = to - docbase + 1;
            out.write_at(n, sep + pre);
            out.write_at(to, pieces);
            out.write_at(to + nvsize, std::string("}"));
            std::fflush(out.f);
            out.write_at(at, name + ref);
            filesize = to + nvsize + 1;
        }

        if (steps.size() == 1) {            // (listed as save() does, where the table has room)
            t.entries.push_back(x);
            std::string tb = mmapi::table_bytes(t, json);

            if (!mmapi::fit_table(tb, tsize, json)) {
                t.entries.pop_back();
            }
        }

        table(out);
        return;
    }

    // no room: an object below the root moves, with room for as many members again; the root's comes
    // with the whole file written again
    const std::size_t more = std::max<std::size_t>(std::max<std::size_t>(o.member_room, 1024), 64 * shape.count);

    if (up.depth == 0 || !lift(trail.size() - 1, shape.last, shape.close, name + text() + std::string(more, pad), true)) {
        again(std::max<std::size_t>(more, 4096));
    }
}

} // namespace

void update(const std::string& path, const std::string& key, const Value& v, const SaveOptions& o) {
    update_with(path, key, v, nullptr, o);
}

// ----------------------------------------------------------------------
// parts of arrays, and arrays that grow
// ----------------------------------------------------------------------

namespace {

/** @brief An array in memory and a box of it, as rows of contiguous bytes: row(offset in the array,
 *  offset in the box, bytes), in the array's memory order; the box is in the same order */
template <class F>
void box_rows(const NDArray& a, std::vector<std::uint64_t> lo, std::vector<std::uint64_t> ext, F row) {
    std::vector<std::uint64_t> dims = a.dims;

    if (a.order == Order::ColMajor) {
        std::reverse(dims.begin(), dims.end());
        std::reverse(lo.begin(), lo.end());
        std::reverse(ext.begin(), ext.end());
    }

    const std::size_t nd = dims.size();
    std::size_t run = a.elem_size(), k0 = nd;       // dimensions k0.. are one run of memory

    while (k0 > 0) {
        --k0;
        run *= static_cast<std::size_t>(ext[k0]);

        if (ext[k0] != dims[k0]) {
            break;
        }
    }

    if (run == 0 || std::find(ext.begin(), ext.end(), std::uint64_t(0)) != ext.end()) {
        return;
    }

    std::vector<std::uint64_t> at(nd, 0);
    std::uint64_t in = 0;

    for (;;) {
        std::uint64_t off = 0;

        for (std::size_t k = 0; k < nd; ++k) {
            off = off * dims[k] + lo[k] + at[k];
        }

        row(static_cast<std::size_t>(off) * a.elem_size(), static_cast<std::size_t>(in), run);
        in += run;
        std::size_t k = k0;

        while (k > 0 && ++at[k - 1] == ext[k - 1]) {
            at[--k] = 0;
        }

        if (k == 0) {
            return;
        }
    }
}

void check_box(const std::vector<std::uint64_t>& size, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& ext) {
    bool ok = lo.size() == size.size() && ext.size() == size.size();

    for (std::size_t k = 0; ok && k < size.size(); ++k) {
        ok = lo[k] <= size[k] && ext[k] <= size[k] - lo[k];
    }

    if (!ok) {
        throw Error("jdai: the region is outside the array");
    }
}

/** @brief The box of a from lo, as an array of its own in the same order */
NDArray take_box(const NDArray& a, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& ext) {
    NDArray b = NDArray::make(a.dtype, ext, a.order, a.complex);
    box_rows(a, lo, ext, [&](std::size_t from, std::size_t to, std::size_t k) {
        std::memcpy(b.mutable_bytes() + to, a.bytes() + from, k);
    });
    return b;
}

/** @brief b in the element type and order of a, for its memory to be copied into a's */
NDArray fitted(const NDArray& b, const NDArray& a) {
    if (b.complex != a.complex) {
        throw Error("jdai: real and complex values do not mix in one array");
    }

    NDArray r = nd::cast(b, a.dtype);
    const Order want = a.order;

    if (r.order != want && !r.order_free()) {
        r = r.to_order(want);
    }

    r.order = want;
    return r;
}

/** @brief An array of a file whose elements lie in it as they are: a view of them. False for any
 *  other value (compressed, in text, complex in planes) */
struct PlainArray {
    MappedFile m;
    NDArray a;
    std::size_t at = 0;                     ///< the elements' place in the file

    bool open(const std::string& path, const std::string& key) {
        m = map_file(path);
        Format f = format_of_path(path);

        if (f == Format::Auto) {
            f = format_of_bytes(m.data, m.size);
        }

        MmapTable t;
        std::size_t docbase = 0, x = 0, y = 0;
        Roots roots;

        if (f != Format::BJData || !mmapi::inline_table(m.data, m.size, false, t, docbase)) {
            return false;
        }

        const Value* fb = t.meta_value("ReferenceFileBytes");

        if ((fb && fb->is_number() && fb->as_double() != static_cast<double>(m.size)) || !value_bytes(f, m, docbase, t, key_path(key), x, y, roots)) {
            return false;
        }

        LoadOptions lo;
        lo.binary.zero_copy = true;
        lo.binary.input_owner = m.owner;
        std::size_t q = x;
        const Value v = parse_one(f, m.data, y, q, lo);

        if (v.is_object() && (!jdata_field(v, "_ArrayData_") || !jdata_field(v, "_ArrayData_")->is_ndarray())) {
            return false;
        }

        const Value d = jdata_decode(v, lo.jdata);

        if (!d.is_ndarray()) {
            return false;
        }

        a = d.nd();
        const std::uintptr_t b = reinterpret_cast<std::uintptr_t>(a.bytes()), from = reinterpret_cast<std::uintptr_t>(m.data + x);

        if (a.numel() == 0 || b < from || b - from > y - x || a.nbytes() > y - x - (b - from)) {
            return false;                   // decoded into memory of its own
        }

        at = x + static_cast<std::size_t>(b - from);
        return true;
    }

    void write(const std::string& path, const std::vector<std::uint64_t>& lo, const NDArray& values) {
        const NDArray b = fitted(values, a);
        File out(path);
        std::string span;                   // rows close to each other are written at once, with what is between
        std::size_t start = 0;
        box_rows(a, lo, b.dims, [&](std::size_t to, std::size_t from, std::size_t k) {
            const char* const old = reinterpret_cast<const char*>(a.bytes());

            if (!span.empty() && (to - start - span.size() > 4096 || span.size() > (std::size_t(1) << 20))) {
                out.write_at(at + start, span);
                span.clear();
            }

            if (span.empty()) {
                start = to;
            }

            span.append(old + start + span.size(), to - start - span.size());
            span.append(reinterpret_cast<const char*>(b.bytes()) + from, k);
        });

        if (!span.empty()) {
            out.write_at(at + start, span);
        }

        if (std::fflush(out.f) != 0) {
            throw Error("cannot write the update");
        }
    }
};

/** @brief The whole array at key; false when it is no array. lay: its layout when it has one */
bool whole_array(const std::string& path, const std::string& key, NDArray& a) {
    LoadOptions lo;
    lo.keys.assign(1, key);
    const Value v = load(path, lo);
    const Value* x = v.find(key);

    if (!x) {
        throw Error("jdai: " + key + " is not in the document of " + path);
    }

    if (!x->is_ndarray()) {
        return false;
    }

    a = x->nd();
    return true;
}

/** @brief The options that store an array again as it is stored now */
SaveOptions same_layout(const ChunkedArray* ca, const SaveOptions& o) {
    SaveOptions so(o);

    if (ca) {
        ca->layout(so.jdata);
        so.jdata.compress_min = 0;
        so.binary.chunk_slack = so.jdata.chunk_index ? 16 : 0;
    }

    so.jdata.keep_order = true;
    return so;
}

} // namespace

Value load_region(const std::string& path, const std::string& key, const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& hi,
                  const LoadOptions& o) {
    std::vector<std::uint64_t> ext(hi.size());

    for (std::size_t k = 0; k < hi.size() && k < lo.size(); ++k) {
        if (hi[k] < lo[k]) {
            throw Error("jdai: the region is outside the array");
        }

        ext[k] = hi[k] - lo[k];
    }

    ChunkedArray ca;

    if (ca.open(path, key, o)) {
        check_box(ca.size(), lo, ext);
        return ca.read(lo, hi);
    }

    PlainArray pa;

    if (!pa.open(path, key) && !whole_array(path, key, pa.a)) {
        throw Error("jdai: " + key + " is not an array");
    }

    check_box(pa.a.dims, lo, ext);
    return Value(take_box(pa.a, lo, ext));
}

bool update_region(const std::string& path, const std::string& key, const std::vector<std::uint64_t>& lo, const NDArray& values, const SaveOptions& o) {
    ChunkedArray ca;
    NDArray a;

    if (ca.open(path, key)) {
        check_box(ca.size(), lo, values.dims);

        if (values.numel() == 0) {
            return true;
        }

        std::vector<std::uint64_t> hi(lo), blo, bhi;

        for (std::size_t k = 0; k < lo.size(); ++k) {
            hi[k] += values.dims[k];
        }

        ca.tile_box(lo, hi, blo, bhi);
        NDArray box;

        if (blo == lo && bhi == hi) {
            box = values;                   // whole tiles: nothing to read
            NDArray like;
            like.dtype = ca.dtype();
            like.complex = values.complex;
            like.order = values.order;
            box = fitted(box, like);
        } else {
            const Value old = ca.read(blo, bhi);
            box = take_box(old.nd(), std::vector<std::uint64_t>(lo.size(), 0), old.nd().dims);
            std::vector<std::uint64_t> in(lo);

            for (std::size_t k = 0; k < lo.size(); ++k) {
                in[k] -= blo[k];
            }

            const NDArray b = fitted(values, box);
            box_rows(box, in, b.dims, [&](std::size_t to, std::size_t from, std::size_t k) {
                std::memcpy(box.mutable_bytes() + to, b.bytes() + from, k);
            });
        }

        if (ca.write_tiles(blo, box, o.jdata)) {
            return true;
        }
    } else {
        PlainArray pa;

        if (pa.open(path, key)) {
            check_box(pa.a.dims, lo, values.dims);
            pa.write(path, lo, values);
            return true;
        }
    }

    // the whole array, stored again as it was
    if (!whole_array(path, key, a)) {
        throw Error("jdai: " + key + " is not an array");
    }

    check_box(a.dims, lo, values.dims);
    NDArray n = take_box(a, std::vector<std::uint64_t>(a.dims.size(), 0), a.dims);
    const NDArray b = fitted(values, n);
    box_rows(n, lo, b.dims, [&](std::size_t to, std::size_t from, std::size_t k) {
        std::memcpy(n.mutable_bytes() + to, b.bytes() + from, k);
    });
    ChunkedArray again;
    update(path, key, Value(n), same_layout(again.open(path, key) ? &again : nullptr, o));
    return false;
}

DType ChunkedArray::dtype() const {
    return d_ ? d_->dt : DType::Double;
}

bool ChunkedArray::resize(const std::vector<std::uint64_t>& size, const SaveOptions& o) {
    if (!d_) {
        throw Error("jdai: the chunked array is not open");
    }

    const Impl& d = *d_;
    const std::size_t nd = d.size.size();

    if (size.size() != nd) {
        throw Error("jdai: an array keeps its number of dimensions");
    }

    // only along the slowest dimension of the memory: the other tiles keep their numbers
    const std::size_t s = d.colmajor ? nd - 1 : 0;
    bool same = true;

    for (std::size_t k = 0; k < nd; ++k) {
        if (size[k] == 0 || d.size[k] == 0 || (k != s && size[k] != d.size[k])) {
            return false;
        }

        same = same && size[k] == d.size[k];
    }

    if (same) {
        return true;
    }

    if (d.big || d.method.empty() || d.method.find(',') != std::string::npos) {
        return false;
    }

    // (one layer of tiles: their shape may be larger than the array, and the chunks are the same)
    std::uint64_t edge = d.cs0[s];

    if (d.size[s] <= edge && o.jdata.chunks.size() > s && o.jdata.chunks[s] >= d.size[s]) {
        edge = o.jdata.chunks[s];
    }

    const std::uint64_t n0 = (d.size[s] + edge - 1) / edge, n1 = (size[s] + edge - 1) / edge, layer = d.off.size() / n0;

    if (layer * n0 != d.off.size()) {
        return false;
    }

    // the layer of tiles that was or becomes the shorter last one: its elements, for its new extent
    const std::uint64_t cut = std::min(d.size[s], size[s]) / edge * edge, end0 = std::min(d.size[s], cut + edge), end1 = std::min(size[s], cut + edge);
    NDArray part;
    std::vector<std::uint64_t> lo(nd, 0);
    lo[s] = cut;

    if (cut < std::min(d.size[s], size[s]) && end0 != end1) {
        std::vector<std::uint64_t> hi(d.size), ext(size);
        hi[s] = std::min(end0, end1);
        ext[s] = end1 - cut;
        const Value old = read(lo, hi);
        part = NDArray::make(d.dt, ext, d.colmajor ? Order::ColMajor : Order::RowMajor, d.cpx);
        std::memset(part.mutable_bytes(), 0, part.nbytes());
        const NDArray b = fitted(old.nd(), part);
        box_rows(part, std::vector<std::uint64_t>(nd, 0), b.dims, [&](std::size_t to, std::size_t from, std::size_t k) {
            std::memcpy(part.mutable_bytes() + to, b.bytes() + from, k);
        });
    }

    // the annotation's numbers, in a fixed width
    const auto row = [](const std::vector<std::uint64_t>& v) {
        NDArray a = NDArray::make(DType::Int64, std::vector<std::uint64_t>(1, v.size()));

        for (std::size_t k = 0; k < v.size(); ++k) {
            a.mutable_data<std::int64_t>()[k] = static_cast<std::int64_t>(v[k]);
        }

        return Value(a);
    };
    std::vector<std::uint64_t> shape = d.cs0, zip(2, d.cpx ? 2 : 1);
    shape[s] = edge;
    zip[1] = 1;

    for (std::size_t k = 0; k < nd; ++k) {
        if (zip[1] > (std::uint64_t(1) << 60) / size[k]) {
            throw Error("jdai: the array is too large");
        }

        zip[1] *= size[k];
    }

    const std::string bsize = dump_bjdata(row(size)), bzip = dump_bjdata(row(zip));
    const std::uint64_t t0 = d.off.size(), t1 = layer * n1;
    const std::uint8_t* const p = d.m.data;
    const std::string path = d.path, key = d.zpath.substr(0, d.zpath.size() - std::strlen("._ArrayZipData_"));
    bool done = false;

    // where the list ends: past the last chunk that stays, its slot at least kSlot bytes
    const auto slot_end = [&](std::uint64_t c) {
        std::size_t e = d.z0 + static_cast<std::size_t>(d.off[static_cast<std::size_t>(c)]), st = e;
        skip_element(p, d.z1, e, st, d.lo);
        return e;
    };

    if (!d.indexed && !jdata_field(d.annot, "_ArrayChunkIndex_") && shape == d.cs0) {
        Finder in(Format::BJData, d.m, d.tstart + d.tsize, d.table, &d_->roots);
        std::vector<MmapStep> steps;
        std::vector<Place> at1, at2;
        mmap_steps(key + "._ArraySize_", steps);
        const bool f1 = in.find(steps, at1);
        mmap_steps(key + "._ArrayZipSize_", steps);
        const bool f2 = in.find(steps, at2);
        const std::size_t close = d.z1 - 1;
        const std::uint64_t keep = std::min(t0, t1);
        const std::size_t last = d.z0 + static_cast<std::size_t>(d.off[static_cast<std::size_t>(keep - 1)]);
        const std::size_t from = t1 > t0 ? std::max(slot_end(keep - 1), std::min(close, last + kSlot)) : slot_end(keep - 1);
        bool roomy = part.dims.empty() || close - last >= kSlot;    // the slots to be written again hold a stub

        for (std::uint64_t c = part.dims.empty() ? keep : keep - layer; roomy && c + 1 < keep; ++c) {
            roomy = d.off[static_cast<std::size_t>(c + 1)] - d.off[static_cast<std::size_t>(c)] >= kSlot;
        }

        if (roomy && f1 && f2 && at1.back().end - at1.back().at == bsize.size() && at2.back().end - at2.back().at == bzip.size() &&
                (t1 <= t0 || (close >= from && (close - from) / kSlot >= t1 - t0))) {
            // in place: the new chunks, null until they are written, in the room of the list
            std::string b;

            if (t1 > t0) {
                b.assign(static_cast<std::size_t>(t1 - t0) * kSlot, 'N');

                for (std::size_t k = 0; k < b.size(); k += kSlot) {
                    b[k] = 'Z';
                }
            } else {
                b.assign(close - from, 'N');
            }

            File out(path);
            out.write_at(from, b);
            out.write_at(at1.back().at, bsize);
            out.write_at(at2.back().at, bzip);
            done = std::fflush(out.f) == 0;

            if (!done) {
                throw Error("cannot write the update");
            }
        }
    }

    if (!done) {
        // the annotation again, without an index, its chunks as they are, and room for as many more
        Members m;

        for (const auto& x : d.annot.members()) {
            if (x.first == "_ArraySize_") {
                m.push_back(std::make_pair(x.first, row(size)));
            } else if (x.first == "_ArrayZipSize_") {
                m.push_back(std::make_pair(x.first, row(zip)));
            } else if (x.first == "_ArrayChunks_") {
                m.push_back(std::make_pair(x.first, row(shape)));
            } else if (x.first != "_ArrayChunkIndex_" && x.first != "_ArrayZipData_") {
                m.push_back(x);
            }
        }

        WriteOptions w;
        w.typed_objects = false;
        std::string b = dump_bjdata(Value::object(std::move(m)), w);
        b.pop_back();
        b += std::string("U\x0e") + "_ArrayZipData_[";

        for (std::uint64_t c = 0; c < t1; ++c) {
            const std::size_t at = b.size();

            if (c < t0) {
                const std::size_t a = skip_noops(p, d.z0 + static_cast<std::size_t>(d.off[static_cast<std::size_t>(c)]), d.z1);
                b.append(reinterpret_cast<const char*>(p + a), slot_end(c) - a);
            } else {
                b.push_back('Z');
            }

            if (b.size() - at < kSlot) {
                b.append(kSlot - (b.size() - at), 'N');
            }
        }

        b.append(static_cast<std::size_t>(std::max<std::uint64_t>(64, t1)) * kSlot, 'N');
        b += "]}";
        d_.reset();
        update_with(path, key, Value(), &b, o);
    }

    d_.reset();

    if (part.numel() && !part.dims.empty() && part.buf.data) {
        if (!open(path, key) || !write_tiles(lo, part, o.jdata)) {
            throw Error("jdai: the last chunks of the resized array cannot be written");
        }
    }

    return true;
}

bool resize(const std::string& path, const std::string& key, const std::vector<std::uint64_t>& size, const SaveOptions& o) {
    ChunkedArray ca;
    const bool tiled = ca.open(path, key);

    if (tiled && ca.resize(size, o)) {
        return true;
    }

    NDArray a;

    if (!whole_array(path, key, a)) {
        throw Error("jdai: " + key + " is not an array");
    }

    if (a.dims.size() != size.size()) {
        throw Error("jdai: an array keeps its number of dimensions");
    }

    if (a.dims == size) {
        return true;
    }

    NDArray n = NDArray::make(a.dtype, size, a.order, a.complex);
    std::memset(n.mutable_bytes(), 0, n.nbytes());
    std::vector<std::uint64_t> ext(size);

    for (std::size_t k = 0; k < ext.size(); ++k) {
        ext[k] = std::min(ext[k], a.dims[k]);
    }

    const std::vector<std::uint64_t> zero(size.size(), 0);
    const NDArray b = take_box(a, zero, ext);
    box_rows(n, zero, ext, [&](std::size_t to, std::size_t from, std::size_t k) {
        std::memcpy(n.mutable_bytes() + to, b.bytes() + from, k);
    });
    SaveOptions so = same_layout(tiled ? &ca : nullptr, o);

    if (!tiled && !so.jdata.chunks.empty()) {
        so.jdata.compress_min = 0;          // (an array that is to grow in tiles starts with them)
    } else if (tiled) {
        so.jdata.chunks = ca.tile_shape();
    }

    update(path, key, Value(n), so);
    return false;
}

const std::vector<std::uint64_t>& ChunkedArray::tile_shape() const {
    static const std::vector<std::uint64_t> none;
    return d_ ? d_->cs0 : none;
}

// ----------------------------------------------------------------------
// repack
// ----------------------------------------------------------------------

double moved_fraction(const std::string& path) {
    const MappedFile m = map_file(path);
    Format f = format_of_path(path);

    if (f == Format::Auto) {
        f = format_of_bytes(m.data, m.size);
    }

    if ((f != Format::JSON && f != Format::BJData) || m.size == 0) {
        return 0;
    }

    MmapTable t;
    std::size_t docbase = 0, docend = 0;

    if (!mmapi::inline_table(m.data, m.size, f == Format::JSON, t, docbase) || !data_after(f, m.data, m.size, docbase, t, docend)) {
        return 0;
    }

    return static_cast<double>(m.size - docend) / static_cast<double>(m.size);
}

std::pair<std::uint64_t, std::uint64_t> repack(const std::string& path, const std::string& out, std::size_t slack) {
    std::uint64_t before, after;
    const std::string target = out.empty() ? path : out;
    const std::string tmp = target + ".repack-tmp";
    {
        MappedFile m = map_file(path);
        before = m.size;
        Format f = format_of_path(path);

        if (f == Format::Auto) {
            f = format_of_bytes(m.data, m.size);
        }

        if (f != Format::JSON && f != Format::BJData) {
            throw Error("repack: only JSON and BJData files have JSON-Mmap tables");
        }

        MmapTable t;
        std::size_t docbase = 0;

        if (!mmapi::inline_table(m.data, m.size, f == Format::JSON, t, docbase)) {
            return std::make_pair(before, before);  // no table: nothing was moved
        }

        // the document as stored (annotations and compressed chunks kept), moved values put back
        LoadOptions lo;
        lo.format = f;
        lo.decode = false;
        lo.json.integers = true;

        if (f == Format::BJData) {
            lo.binary.zero_copy = true;     // the chunks written from the old file's mapping
            lo.binary.input_owner = m.owner;
        }

        Value doc = load_bytes(m.data, m.size, lo);
        SaveOptions so;
        so.format = f;
        so.encode = false;
        so.mmap = SaveOptions::MmapOn;
        so.binary.chunk_slack = slack;
        so.binary.typed_list_min = 0;       // lists stay lists (typed arrays are NDArrays already)
        save(tmp, doc, so);
    }

    if (!replace_file(tmp, target)) {
        std::remove(tmp.c_str());
        throw Error("repack: cannot replace " + target);
    }

    after = map_file(target).size;
    return std::make_pair(before, after);
}

} // namespace jdai

