// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/**
 * \file    mmap.cpp
 * @brief   JSON-Mmap tables: paths, the table as a value, reading inline and standalone tables,
 *          writing tables with fixed-width numbers (mmap_internal.hpp)
 */

#include <cstdio>
#include <cstring>

#include "bits.hpp"
#include "fileio.hpp"
#include "jdai/jdai.hpp"
#include "jdai/mmap.hpp"
#include "mmap_internal.hpp"
#include "threads.hpp"

namespace jdai {

const MmapEntry* MmapTable::find(const std::string& path) const {
    for (std::size_t k = 0; k < entries.size(); ++k) {
        if (entries[k].path == path) {
            return &entries[k];
        }
    }

    return nullptr;
}

MmapEntry* MmapTable::find_mut(const std::string& path) {
    for (std::size_t k = 0; k < entries.size(); ++k) {
        if (entries[k].path == path) {
            return &entries[k];
        }
    }

    return nullptr;
}

const Value* MmapTable::meta_value(const std::string& name) const {
    for (std::size_t k = 0; k < meta.size(); ++k) {
        if (meta[k].first == name) {
            return &meta[k].second;
        }
    }

    return nullptr;
}

Value MmapTable::to_value() const {
    Value t = Value::array();

    for (std::size_t k = 0; k < meta.size(); ++k) {
        std::vector<Value> rec;
        rec.push_back(Value(meta[k].first));
        rec.push_back(meta[k].second);
        t.push_back(Value::array(std::move(rec)));
    }

    for (std::size_t k = 0; k < entries.size(); ++k) {
        const MmapEntry& e = entries[k];
        const std::uint64_t f[4] = {e.start, e.length, e.before, e.after};
        std::vector<Value> loc;

        for (int i = 0; i < e.fields && i < 4; ++i) {
            loc.push_back(Value::uinteger(f[i]));
        }

        std::vector<Value> rec;
        rec.push_back(Value(e.path));
        rec.push_back(Value::array(std::move(loc)));
        t.push_back(Value::array(std::move(rec)));
    }

    return t;
}

namespace {

/** @brief The numbers of a locator: a list of numbers, or a numeric N-D array */
bool locator_numbers(const Value& v, std::vector<std::uint64_t>& out) {
    out.clear();

    if (v.is_ndarray()) {
        const NDArray& a = v.nd();

        if (a.complex || !(dtype_is_integer(a.dtype) || dtype_is_float(a.dtype))) {
            return false;
        }

        for (std::uint64_t k = 0; k < a.numel(); ++k) {
            const double d = a.get(k);

            if (!(d >= 0)) {
                return false;
            }

            out.push_back(bits::to_u64(d));
        }

        return true;
    }

    if (!v.is_array()) {
        return false;
    }

    for (std::size_t k = 0; k < v.size(); ++k) {
        const Value& x = v.array_items()[k];

        if (!x.is_number() || !(x.as_double() >= 0)) {
            return false;
        }

        out.push_back(dtype_is_integer(x.dtype()) ? x.as_uint64() : bits::to_u64(x.as_double()));
    }

    return true;
}

} // namespace

bool MmapTable::from_value(const Value& v, MmapTable& t) {
    t = MmapTable();

    if (!v.is_array() || v.size() == 0) {
        return false;
    }

    bool table = false;

    for (std::size_t k = 0; k < v.size(); ++k) {
        const Value& rec = v.array_items()[k];

        if (!rec.is_array() || rec.size() < 2 || !rec.array_items()[0].is_string()) {
            return false;
        }

        const std::string& name = rec.array_items()[0].str();

        if (!name.empty() && name[0] == '$') {
            std::vector<std::uint64_t> f;

            if (!locator_numbers(rec.array_items()[1], f)) {
                return false;
            }

            MmapEntry e;
            e.path = name;
            e.fields = static_cast<int>(std::min<std::size_t>(f.size(), 4));
            e.start = f.size() > 0 ? f[0] : 0;
            e.length = f.size() > 1 ? f[1] : 0;
            e.before = f.size() > 2 ? f[2] : 0;
            e.after = f.size() > 3 ? f[3] : 0;
            t.entries.push_back(e);
            table = true;
        } else {
            t.meta.push_back(std::make_pair(name, rec.array_items()[1]));
            table = table || name == "MmapVersion";
        }
    }

    return table;
}

std::string mmap_member(const std::string& base, const std::string& key) {
    if (!key.empty() && key.find_first_of(".[]'\\") == std::string::npos) {
        return base + "." + key;
    }

    std::string s = base + "['";

    for (std::size_t k = 0; k < key.size(); ++k) {
        if (key[k] == '\'' || key[k] == '\\') {
            s.push_back('\\');
        }

        s.push_back(key[k]);
    }

    return s + "']";
}

std::string mmap_item(const std::string& base, std::uint64_t i) {
    return base + "[" + std::to_string(static_cast<unsigned long long>(i)) + "]";
}

bool mmap_steps(const std::string& path, std::vector<MmapStep>& steps, std::uint64_t* root) {
    steps.clear();

    if (path.empty() || path[0] != '$') {
        return false;
    }

    std::size_t k = 1;
    std::uint64_t r = 0;

    while (k < path.size() && path[k] >= '0' && path[k] <= '9') {
        r = r * 10 + static_cast<std::uint64_t>(path[k++] - '0');
    }

    if (root) {
        *root = r;
    }

    while (k < path.size()) {
        MmapStep s;

        if (path[k] == '.') {
            const std::size_t e = path.find_first_of(".[", k + 1);
            s.name = path.substr(k + 1, e == std::string::npos ? std::string::npos : e - k - 1);
            k = e == std::string::npos ? path.size() : e;
        } else if (path[k] == '[' && k + 1 < path.size() && path[k + 1] == '\'') {
            k += 2;

            while (k < path.size() && path[k] != '\'') {
                if (path[k] == '\\' && k + 1 < path.size()) {
                    ++k;
                }

                s.name.push_back(path[k++]);
            }

            if (k + 1 >= path.size() || path[k + 1] != ']') {
                return false;
            }

            k += 2;
        } else if (path[k] == '[') {
            const std::size_t e = path.find(']', k);

            if (e == std::string::npos || e == k + 1) {
                return false;
            }

            s.index = true;

            for (std::size_t j = k + 1; j < e; ++j) {
                if (path[j] < '0' || path[j] > '9') {
                    return false;
                }

                s.i = s.i * 10 + static_cast<std::uint64_t>(path[j] - '0');
            }

            k = e + 1;
        } else {
            return false;
        }

        steps.push_back(s);
    }

    return true;
}

const Value* mmap_lookup(const Value& doc, const std::string& path) {
    std::vector<MmapStep> steps;
    std::uint64_t root = 0;

    if (!mmap_steps(path, steps, &root) || root != 0) {
        return nullptr;
    }

    const Value* v = &doc;

    for (std::size_t k = 0; k < steps.size() && v; ++k) {
        if (steps[k].index) {
            v = v->is_array() && steps[k].i < v->size() ? &v->array_items()[static_cast<std::size_t>(steps[k].i)] : nullptr;
        } else {
            v = v->find(steps[k].name);
        }
    }

    return v;
}

MmapTable scan_mmap(const std::uint8_t* p, std::size_t n, bool json, bool ubjson) {
    MmapTable t;

    if (json) {
        JsonReadOptions o;
        o.mmap = &t;
        parse_json(reinterpret_cast<const char*>(p), n, o);
    } else {
        ReadOptions o;
        o.ubjson = ubjson;
        o.zero_copy = true;                 // the values are dropped: no payload is copied
        o.input_owner = std::shared_ptr<void>(static_cast<void*>(nullptr), [](void*) {});
        o.mmap = &t;
        parse_bjdata(p, n, o);
    }

    return t;
}

namespace mmapi {

// ----------------------------------------------------------------------
// writing tables: every locator number (and ReferenceFileBytes) of fixed width
// ----------------------------------------------------------------------

namespace {

void bj_int64(std::string& out, std::uint64_t v) {
    out.push_back('L');

    for (int k = 0; k < 8; ++k) {
        out.push_back(static_cast<char>((v >> (8 * k)) & 0xFF));
    }
}

void bj_string(std::string& out, const std::string& s) {
    WriteOptions o;
    dump_bjdata(Value(s), out, o);
}

const int kJsonWidth = 20;                  // digits of the largest uint64

void js_number(std::string& out, std::uint64_t v) {
    std::string d = std::to_string(static_cast<unsigned long long>(v));
    out += d;
    out.append(static_cast<std::size_t>(kJsonWidth) - std::min<std::size_t>(d.size(), kJsonWidth), ' ');
}

} // namespace

std::string table_bytes(const MmapTable& t, bool json) {
    std::string out;
    out.push_back('[');

    if (json) {
        out.push_back('\n');
    }

    bool first = true;
    const auto sep = [&]() {
        if (json && !first) {
            out += ",\n";
        }

        first = false;
    };

    for (std::size_t k = 0; k < t.meta.size(); ++k) {
        sep();
        const Value& v = t.meta[k].second;
        const bool fixed = v.is_number() && dtype_is_integer(v.dtype());

        if (json) {
            out += "[" + json_quote(t.meta[k].first) + ",";

            if (fixed) {
                js_number(out, v.as_uint64());
            } else {
                out += dump_json(v);
            }

            out += "]";
        } else {
            out.push_back('[');
            bj_string(out, t.meta[k].first);

            if (fixed) {
                bj_int64(out, v.as_uint64());
            } else {
                WriteOptions o;
                dump_bjdata(v, out, o);
            }

            out.push_back(']');
        }
    }

    for (std::size_t k = 0; k < t.entries.size(); ++k) {
        sep();
        const MmapEntry& e = t.entries[k];
        const std::uint64_t f[4] = {e.start, e.length, e.before, e.after};

        if (json) {
            out += "[" + json_quote(e.path) + ",[";

            for (int i = 0; i < 4; ++i) {
                if (i) {
                    out.push_back(',');
                }

                js_number(out, f[i]);
            }

            out += "]]";
        } else {
            out.push_back('[');
            bj_string(out, e.path);
            out.push_back('[');

            for (int i = 0; i < 4; ++i) {
                bj_int64(out, f[i]);
            }

            out += "]]";
        }
    }

    if (json) {
        out.push_back('\n');
    }

    out.push_back(']');
    return out;
}

bool fit_table(std::string& b, std::size_t size, bool json) {
    if (b.size() > size) {
        return false;
    }

    b.insert(b.size() - 1, size - b.size(), json ? ' ' : 'N');
    return true;
}

namespace {

/** @brief The reader of fast_table: every step false on anything unexpected */
struct TableScan {
    const std::uint8_t* p;
    std::size_t n, at;
    bool json;

    void skip() {
        if (json) {
            while (at < n && (p[at] == ' ' || p[at] == '\n' || p[at] == '\r' || p[at] == '\t')) {
                ++at;
            }
        } else {
            while (at < n && p[at] == 'N') {
                ++at;
            }
        }
    }

    bool lit(char c) {
        skip();

        if (at < n && p[at] == static_cast<std::uint8_t>(c)) {
            ++at;
            return true;
        }

        return false;
    }

    bool peek(char c) {
        skip();
        return at < n && p[at] == static_cast<std::uint8_t>(c);
    }

    /** @brief A BJData integer of marker m (little-endian) */
    bool bj_int(std::uint8_t m, std::int64_t& v, bool& neg) {
        const int sizes[] = {1, 1, 2, 2, 4, 4, 8, 8};
        const char marks[] = {'i', 'U', 'I', 'u', 'l', 'm', 'L', 'M'};
        int k = 0;

        while (k < 8 && marks[k] != static_cast<char>(m)) {
            ++k;
        }

        if (k == 8 || at + sizes[k] > n) {
            return false;
        }

        std::uint64_t u = 0;

        for (int b = 0; b < sizes[k]; ++b) {
            u |= static_cast<std::uint64_t>(p[at + b]) << (8 * b);
        }

        at += sizes[k];
        const bool is_signed = (k % 2) == 0;
        const int bits = 8 * sizes[k];

        if (is_signed && bits < 64 && (u >> (bits - 1)) & 1) {
            v = static_cast<std::int64_t>(u | (~std::uint64_t(0) << bits));
        } else {
            v = static_cast<std::int64_t>(u);
        }

        neg = is_signed && v < 0;
        return true;
    }

    bool uint(std::uint64_t& out) {
        skip();

        if (at >= n) {
            return false;
        }

        if (json) {
            const std::size_t a = at;
            std::uint64_t v = 0;

            while (at < n && p[at] >= '0' && p[at] <= '9' && at - a < 20) {
                v = v * 10 + (p[at] - '0');
                ++at;
            }

            if (at == a || (at < n && (p[at] == '.' || p[at] == 'e' || p[at] == 'E' || (p[at] >= '0' && p[at] <= '9')))) {
                return false;
            }

            out = v;
            return true;
        }

        std::int64_t v;
        bool neg;
        const std::uint8_t m = p[at++];

        if (!bj_int(m, v, neg) || neg) {
            return false;
        }

        out = static_cast<std::uint64_t>(v);
        return true;
    }

    bool str(std::string& s) {
        const char* q;
        std::size_t len;

        if (!view(q, len)) {
            return false;
        }

        s.assign(q, len);
        return true;
    }

    /** @brief A string where it lies in the input (no copy) */
    bool view(const char*& q, std::size_t& len) {
        skip();

        if (at >= n) {
            return false;
        }

        if (json) {
            if (p[at] != '"') {
                return false;
            }

            const std::size_t a = ++at;

            while (at < n && p[at] != '"') {
                if (p[at] == '\\' || p[at] < 0x20) {
                    return false;           // escapes: the general parser
                }

                ++at;
            }

            if (at >= n) {
                return false;
            }

            q = reinterpret_cast<const char*>(p + a);
            len = at - a;
            ++at;
            return true;
        }

        if (p[at] == 'C' && at + 1 < n) {    // a one-character string ("$")
            q = reinterpret_cast<const char*>(p + at + 1);
            len = 1;
            at += 2;
            return true;
        }

        if (p[at] != 'S') {
            return false;
        }

        ++at;
        bool neg;

        if (at >= n) {
            return false;
        }

        const std::uint8_t m = p[at++];

        std::int64_t l64;

        if (!bj_int(m, l64, neg) || neg || static_cast<std::uint64_t>(l64) > n - at) {
            return false;
        }

        q = reinterpret_cast<const char*>(p + at);
        len = static_cast<std::size_t>(l64);
        at += len;
        return true;
    }
};

} // namespace

namespace {

/** @brief Whether a locator path is wanted: "$", one of want, or a path holding one */
bool wanted(const char* q, std::size_t len, const std::vector<std::string>& want) {
    if (len == 1 && q[0] == '$') {
        return true;
    }

    for (std::size_t k = 0; k < want.size(); ++k) {
        const std::string& w = want[k];

        if (w.size() >= len && std::memcmp(w.data(), q, len) == 0 && (w.size() == len || w[len] == '.' || w[len] == '[')) {
            return true;
        }
    }

    return false;
}

} // namespace

bool fast_table(const std::uint8_t* p, std::size_t n, bool json, std::size_t& at, MmapTable& t, const std::vector<std::string>* want) {
    TableScan s{p, n, at, json};
    MmapTable out;
    bool versioned = false;

    if (!s.lit('[')) {
        return false;
    }

    for (bool first = true;; first = false) {
        if (s.lit(']')) {
            break;
        }

        if (!first && json && !s.lit(',')) {
            return false;
        }

        const char* nq;
        std::size_t nl;

        if (!s.lit('[') || !s.view(nq, nl) || (json && !s.lit(','))) {
            return false;
        }

        if (nl && nq[0] == '$') {
            std::uint64_t f[4] = {0, 0, 0, 0};
            int k = 0;

            if (!s.lit('[')) {
                return false;
            }

            while (!s.lit(']')) {
                if (k == 4 || (k && json && !s.lit(',')) || !s.uint(f[k])) {
                    return false;
                }

                ++k;
            }

            if (want && !wanted(nq, nl, *want)) {
                if (!s.lit(']')) {
                    return false;
                }

                continue;                   // not asked for
            }

            MmapEntry e;
            e.path.assign(nq, nl);
            e.fields = k;
            e.start = f[0];
            e.length = f[1];
            e.before = f[2];
            e.after = f[3];
            out.entries.push_back(e);
        } else {
            const std::string name(nq, nl);
            std::string sv;
            std::uint64_t iv;

            if (s.peek('"') || (!json && (s.peek('S') || s.peek('C')))) {
                if (!s.str(sv)) {
                    return false;
                }

                out.meta.push_back(std::make_pair(name, Value(sv)));
            } else if (s.uint(iv)) {
                out.meta.push_back(std::make_pair(name, Value::uinteger(iv)));
            } else {
                return false;               // other metadata: the general parser
            }

            versioned = versioned || name == "MmapVersion";
        }

        if (!s.lit(']')) {
            return false;
        }
    }

    if (out.entries.empty() && !versioned) {
        return false;
    }

    t = out;
    at = s.at;
    return true;
}

/** @brief A table among the members of an object, up to depth levels down */
bool embedded_table_here(const Value& v, int depth, MmapTable& t);

bool embedded_table(const Value& v, int depth, MmapTable& t) {
    return stack_guard([&]() {
        return embedded_table_here(v, depth, t);
    });
}

bool embedded_table_here(const Value& v, int depth, MmapTable& t) {
    if (!v.is_object()) {
        return false;
    }

    const Members& m = v.members();

    for (std::size_t k = 0; k < m.size(); ++k) {
        if (m[k].second.is_array() && MmapTable::from_value(m[k].second, t) && !t.entries.empty()) {
            return true;
        }
    }

    for (std::size_t k = 0; depth > 1 && k < m.size(); ++k) {
        if (embedded_table(m[k].second, depth - 1, t)) {
            return true;
        }
    }

    return false;
}

bool inline_table(const std::uint8_t* p, std::size_t n, bool json, MmapTable& t, std::size_t& docbase, bool* embedded) {
    std::size_t at = 0;

    if (json && n >= 3 && std::memcmp(p, "\xEF\xBB\xBF", 3) == 0) {
        at = 3;
    }

    // a table starts with "[[" (white space or no-op bytes aside) and a string
    std::size_t q = at;

    while (q < n && (json ? (p[q] == ' ' || p[q] == '\t' || p[q] == '\n' || p[q] == '\r') : p[q] == 'N')) {
        ++q;
    }

    if (q + 2 >= n || (p[q] != '[' && p[q] != '{')) {
        return false;
    }

    bool inside = false;

    try {
        Value first;
        std::size_t fat = q;
        const bool fast = p[q] == '[' && fast_table(p, n, json, fat, t);

        if (fast) {
            at = fat;                       // the common case: read without building a Value
        } else if (json) {
            first = parse_json(reinterpret_cast<const char*>(p), n, at);
        } else {
            ReadOptions o;
            o.zero_copy = true;             // only the table is kept: no payload copied
            o.input_owner = std::shared_ptr<void>(static_cast<void*>(nullptr), [](void*) {});
            first = parse_bjdata(p, n, at, o);
        }

        if (fast) {
        } else if (p[q] == '[') {
            if (!MmapTable::from_value(first, t)) {
                return false;
            }
        } else if (!embedded_table(first, 2, t)) {
            return false;
        } else {
            inside = true;
        }
    } catch (const Error&) {
        return false;
    }

    // a table describes the document after it: nothing follows, nothing to describe
    std::size_t rest = at;

    while (rest < n && (json ? (p[rest] == ' ' || p[rest] == '\t' || p[rest] == '\n' || p[rest] == '\r') : p[rest] == 'N')) {
        ++rest;
    }

    if (rest >= n) {
        return false;
    }

    if (embedded) {
        *embedded = inside;
    }

    // positions count from the byte after the table's last significant byte
    std::size_t end = at;

    if (json) {
        while (end > 0 && (p[end - 1] == ' ' || p[end - 1] == '\t' || p[end - 1] == '\n' || p[end - 1] == '\r')) {
            --end;
        }
    }

    docbase = end;
    return true;
}

} // namespace mmapi

bool read_mmap(const std::string& path, MmapTable& t, std::size_t* docbase) {
    const MappedFile m = map_file(path);
    const Format f = format_of_path(path) != Format::Auto ? format_of_path(path) : format_of_bytes(m.data, m.size);
    std::size_t base = 0;
    const bool json = f == Format::JSON;

    if (mmapi::inline_table(m.data, m.size, json, t, base)) {
        if (docbase) {
            *docbase = base;
        }

        return true;
    }

    // a standalone table next to the data: data.json.jmmap, data.bjd.bmmap
    static const char* const ext[] = {".jmmap", ".bmmap"};

    for (int k = 0; k < 2; ++k) {
        const std::string side = path + ext[k];
        std::FILE* fp = std::fopen(side.c_str(), "rb");

        if (!fp) {
            continue;
        }

        std::fclose(fp);
        const std::string bytes = read_file(side);
        const bool sjson = !bytes.empty() && bytes[0] == '[' && bytes.size() > 1 && bytes[1] != '[' ? true : k == 0;

        try {
            Value v;

            if (sjson) {
                v = parse_json(bytes);
            } else {
                ReadOptions o;
                v = parse_bjdata(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size(), o);
            }

            if (MmapTable::from_value(v, t)) {
                if (docbase) {
                    *docbase = 0;
                }

                return true;
            }
        } catch (const Error&) {
        }
    }

    return false;
}

} // namespace jdai
