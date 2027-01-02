// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.
//
// Changing files in place: values at any depth, members added, random changes checked against a model.

#include "check.hpp"
#include "jdai/jdai.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace jdai;

#ifndef JDAI_SEEDS
    #define JDAI_SEEDS 1, 24                    // more of them: -DJDAI_SEEDS=25,5000
#endif

namespace {

std::string out(const std::string& name) {
    return std::string(JDAI_TEST_OUT) + "/" + name;
}

std::string bytes_of(const std::string& path) {
    std::ifstream f(path.c_str(), std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

struct Random {
    unsigned x;
    explicit Random(unsigned seed) : x(seed * 2654435761u + 1) {}
    unsigned operator()(unsigned n) {
        x = x * 1664525u + 1013904223u;
        return (x >> 8) % n;
    }
};

bool is_json(const std::string& path) {
    return path.size() > 5 && path.compare(path.size() - 5, 5, ".jmat") == 0;
}

/** The same values: JSON has no integer types, and a list that came to hold only numbers may be a typed array */
bool same(const Value& a, const Value& b) {
    return a == b || dump_json(a) == dump_json(b);
}

/** The file holds want: through its table, through its replacement records alone, and by every locator */
bool holds(const std::string& path, const Value& want) {
    const bool json = is_json(path);

    if (!same(load(path), want)) {
        printf("the document differs\n");
        return false;
    }

    const std::string b = bytes_of(path);
    LoadOptions lo;
    lo.format = json ? Format::JSON : Format::BJData;
    lo.mmap = false;
    lo.decode = false;
    Value roots = load(path, lo);
    jdata_replace(roots);

    if (roots.size() != 2 || !same(jdata_decode(roots.array_items()[1]), want)) {
        printf("the document by its records differs\n");
        return false;
    }

    MmapTable t;
    std::size_t base = 0;

    if (!read_mmap(path, t, &base) || t.meta_value("ReferenceFileBytes")->as_uint64() != b.size()) {
        printf("the table is stale\n");
        return false;
    }

    for (const MmapEntry& e : t.entries) {
        LoadOptions ko;

        if (e.path == "$" || e.start == 0 || e.path.find("_Array") != std::string::npos) {
            continue;
        }

        const Value* x = mmap_lookup(want, e.path);
        const Value v = jdata_decode(load_bytes(reinterpret_cast<const std::uint8_t*>(b.data()) + base + e.start - 1, static_cast<std::size_t>(e.length), lo));
        ko.keys.push_back(e.path);

        // (the value where the table says, unless it holds stubs)
        if (!x || (!same(v, *x) && dump_json(v).find("_DataReplace_") == std::string::npos) || !same(*load(path, ko).find(e.path), *x)) {
            printf("the locator of %s is wrong\n", e.path.c_str());
            return false;
        }

        for (std::uint64_t k = 0; k < e.after; ++k) {
            const char c = b[base + static_cast<std::size_t>(e.start - 1 + e.length + k)];

            if (json ? c != ' ' && c != '\n' : c != 'N') {
                printf("the padding of %s holds data\n", e.path.c_str());
                return false;
            }
        }
    }

    return true;
}

Value some_value(Random& r, int depth) {
    switch (r(depth < 3 ? 8 : 6)) {
        case 0:
            return Value::integer(r(1000));

        case 1:
            return Value(std::string(r(5), 'a'));

        case 2:
            return Value(std::string(r(200), 'b'));

        case 3:
            return Value(r(2) == 1);

        case 4:
        case 5: {
            NDArray a = NDArray::make(DType::Double, {r(4) + 1, r(30) + 2});

            for (std::size_t k = 0; k < a.numel(); ++k) {
                reinterpret_cast<double*>(a.mutable_bytes())[k] = r(100) / 4.0;
            }

            return Value(a);
        }

        case 6: {
            Value v = Value::array();

            for (unsigned k = r(4) + 1; k-- > 0;) {
                v.push_back(Value(std::string(r(40), 'c')));
            }

            return v;
        }

        default: {
            Value v = Value::object();

            for (unsigned k = r(5); k-- > 0;) {
                v["m" + std::to_string(r(20))] = some_value(r, depth + 1);
            }

            return v;
        }
    }
}

/** A random place in v: one that is there, or a new member of an object */
std::string some_path(Random& r, Value& v, Value*& at) {
    std::string path = "$";
    at = &v;

    for (;;) {
        if (at->is_object() && (at->size() == 0 || r(4) == 0)) {
            const std::string name = r(8) == 0 ? "a.b'[" + std::to_string(r(9)) : "n" + std::to_string(r(60));
            at = &(*at)[name];
            return mmap_member(path, name);
        }

        if (at->is_object()) {
            const std::size_t k = r(static_cast<unsigned>(at->size()));
            path = mmap_member(path, at->members()[k].first);
            at = &at->members_mut()[k].second;
        } else if (at->is_array() && at->size()) {
            const std::size_t k = r(static_cast<unsigned>(at->size()));
            path = mmap_item(path, k);
            at = &at->array_items_mut()[k];
        } else {
            return path;
        }

        if (!(at->is_object() || at->is_array()) || r(5) == 0) {
            return path;
        }
    }
}

} // namespace

TEST(moved_twice) {
    // the stub stays in the value's own place: its record's value is never a stub
    const std::string path = out("twice.pmat");
    Value v = Value::object();
    v["s"] = std::string(60, 'a');
    v["g"] = Value::object();
    v["g"]["t"] = std::string(60, 'a');
    save(path, v);

    for (const char* key : {
                "$.s", "$.g.t"
            }) {
        for (std::size_t n : {
                    100, 200, 300, 250
                }) {
            (key[2] == 's' ? v["s"] : v["g"]["t"]) = std::string(n, 'b');
            update(path, key, Value(std::string(n, 'b')));
            CHECK(holds(path, v));
        }
    }

    // and a group moved with a moved value in it
    v["g"]["n"] = 1;
    update(path, "$.g.n", Value(1));
    CHECK(holds(path, v));
    v["g"]["t"] = std::string(900, 'c');
    update(path, "$.g.t", v["g"]["t"]);
    CHECK(holds(path, v));
    std::remove(path.c_str());
}

TEST(room_for_members) {
    for (const char* name : {
                "room.pmat", "room.jmat"
            }) {
        const std::string path = out(name);
        Value v = Value::object();
        SaveOptions o;
        o.member_room = 6000;
        save(path, v, o);
        const std::size_t size = bytes_of(path).size();

        for (int k = 0; k < 30; ++k) {
            const std::string key = "k" + std::to_string(k);
            v[key] = k;
            update(path, key, Value(k), o);
        }

        CHECK(holds(path, v) && bytes_of(path).size() == size);     // nothing but the room was used
        MmapTable t;
        CHECK(read_mmap(path, t) && t.find("$.k0") && t.find("$.k29"));
        v["k3"] = std::string(500, 'x');                            // room for a stub was left
        update(path, "k3", v["k3"]);
        CHECK(holds(path, v) && moved_fraction(path) > 0);
        v["sub"] = Value::object();
        update(path, "sub", v["sub"]);

        for (int k = 0; k < 100; ++k) {
            v["sub"]["m" + std::to_string(k)] = k;
            update(path, "$.sub.m" + std::to_string(k), Value(k));
        }

        CHECK(holds(path, v));
        CHECK_THROWS(update(path, "$.none.x", Value(1)));
        CHECK_THROWS(update(path, "$.k1.x", Value(1)));
        CHECK_THROWS(update(path, "$.sub[3]", Value(1)));
        std::remove(path.c_str());
    }
}

TEST(odd_containers) {
    // counted and typed containers, and a list of numbers stored as a typed array
    const std::string path = out("odd.pmat");
    Value v = Value::object();
    v["list"] = Value::array({1, 2, 3});
    v["typed"] = Value::object({{"a", 1}, {"b", 2}});
    SaveOptions o;
    o.binary.typed_objects = true;
    save(path, v, o);
    v["list"] = Value::array({1, "two", 3});
    update(path, "$.list[1]", Value("two"), o);
    CHECK(holds(path, v));
    v["typed"]["a"] = "text";
    update(path, "$.typed.a", Value("text"), o);
    CHECK(holds(path, v));
    v["typed"]["c"] = 5;
    update(path, "$.typed.c", Value(5), o);
    CHECK(holds(path, v));
    std::remove(path.c_str());
}

TEST(constant_tiles) {
    // nothing but tiles of one value, without an index: a list of numbers, not a typed array
    for (int index = 0; index < 2; ++index) {
        NDArray a = NDArray::make(DType::Double, {10, 4});

        for (int k = 0; k < 40; ++k) {
            a.mutable_data<double>()[k] = 3;
        }

        Value v = Value::object();
        v["x"] = Value(a);
        SaveOptions o;
        o.jdata.compression = "zlib";
        o.jdata.compress_min = 0;
        o.jdata.chunks = {5, 2};
        o.jdata.chunk_constants = true;
        o.jdata.chunk_index = index == 1;
        const std::string path = out("constant.pmat");
        save(path, v, o);
        CHECK(load(path) == v && load_region(path, "x", {9, 0}, {10, 4}).nd().data<double>()[3] == 3);
        std::remove(path.c_str());
        // and as jdai up to 0.3.1 wrote it
        Value old = jdata_encode(v, o.jdata);
        Members& m = old["x"].members_mut();

        for (auto& x : m) {
            if (x.first == "_ArrayZipData_") {
                NDArray n = NDArray::make(DType::UInt8, {4});
                std::memset(n.mutable_bytes(), 3, 4);
                x.second = Value(n);
            }
        }

        CHECK(jdata_decode(old) == v);
    }
}

TEST(region_errors) {
    const std::string path = out("errors.pmat");
    Value v = Value::object();
    v["a"] = Value(NDArray::make(DType::Double, {4, 3}));
    v["s"] = "text";
    std::memset(const_cast<std::uint8_t*>(v["a"].nd().bytes()), 0, 96);
    save(path, v);
    const NDArray one = NDArray::make(DType::Double, {1, 1}), cpx = NDArray::make(DType::Double, {1, 1}, Order::RowMajor, true);
    std::memset(const_cast<std::uint8_t*>(one.bytes()), 0, 8);
    CHECK_THROWS(load_region(path, "a", {0, 0}, {5, 3}));
    CHECK_THROWS(load_region(path, "a", {2, 0}, {1, 3}));
    CHECK_THROWS(load_region(path, "a", {0}, {1}));
    CHECK_THROWS(load_region(path, "s", {0}, {1}));
    CHECK_THROWS(load_region(path, "none", {0}, {1}));
    CHECK_THROWS(update_region(path, "a", {4, 0}, one));
    CHECK_THROWS(update_region(path, "a", {0, 0}, cpx));
    CHECK_THROWS(update_region(path, "s", {0}, one));
    CHECK_THROWS(resize(path, "a", {4}));
    CHECK_THROWS(resize(path, "s", {4}));
    CHECK(resize(path, "a", {4, 3}) && load(path) == v);
    ChunkedArray closed;
    CHECK_THROWS(closed.resize({1, 1}));
    CHECK(closed.tile_shape().empty());
    std::remove(path.c_str());
}

TEST(random_changes) {
    const unsigned seeds[] = {JDAI_SEEDS};

    for (unsigned seed = seeds[0]; seed <= seeds[1]; ++seed) {
        Random r(seed);
        const std::string path = out("inplace" + std::to_string(seed) + (seed % 2 ? ".pmat" : ".jmat"));
        Value model = seed % 5 ? Value::object() : Value::array();

        for (unsigned k = 0; k < 6; ++k) {
            if (seed % 5) {
                model["n" + std::to_string(k)] = some_value(r, 0);
            } else {
                Value item = Value::object();
                item["v"] = some_value(r, 1);
                item[k % 2 ? "odd" : "even"] = some_value(r, 1);
                model.push_back(item);
            }
        }

        SaveOptions o;
        o.member_room = seed % 4 < 2 ? 0 : 2000;

        if (seed % 3 == 0) {
            o.json.indent = "  ";
        }

        save(path, model, o);
        CHECK(holds(path, model));

        for (int step = 0; step < 60; ++step) {
            Value* at;
            const std::string where = some_path(r, model, at);
            *at = some_value(r, 1);
            update(path, where, *at, o);

            if (!holds(path, model)) {
                printf("seed %u, step %d: %s\n", seed, step, where.c_str());
                CHECK(false);
                break;
            }
        }

        repack(path);
        CHECK(holds(path, model) && moved_fraction(path) == 0);
        std::remove(path.c_str());
    }
}

namespace {

/** Element k (row-major) of an array as two doubles */
std::vector<double> elements(const NDArray& a0) {
    NDArray a = a0.to_order(Order::RowMajor);
    const std::size_t n = static_cast<std::size_t>(a.numel()), w = a.complex ? 2 : 1;
    std::vector<double> v;

    for (std::size_t k = 0; k < n; ++k) {
        v.push_back(a.dtype == DType::Single ? a.data<float>()[w * k] : a.data<double>()[w * k]);
        v.push_back(w == 1 ? 0 : a.dtype == DType::Single ? a.data<float>()[2 * k + 1] : a.data<double>()[2 * k + 1]);
    }

    return v;
}

/** An array kept in memory as its elements, to compare with */
struct Model {
    std::vector<std::uint64_t> dims;
    std::vector<double> v;

    std::size_t at(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& ext, std::size_t k) const {
        std::size_t off = 0, step = 1;

        for (std::size_t j = dims.size(); j-- > 0;) {
            off += static_cast<std::size_t>(lo[j] + k % ext[j]) * step;
            k /= static_cast<std::size_t>(ext[j]);
            step *= static_cast<std::size_t>(dims[j]);
        }

        return 2 * off;
    }

    void put(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& ext, const std::vector<double>& x) {
        for (std::size_t k = 0; 2 * k < x.size(); ++k) {
            v[at(lo, ext, k)] = x[2 * k];
            v[at(lo, ext, k) + 1] = x[2 * k + 1];
        }
    }

    std::vector<double> get(const std::vector<std::uint64_t>& lo, const std::vector<std::uint64_t>& ext) const {
        std::size_t n = 1;

        for (std::uint64_t e : ext) {
            n *= static_cast<std::size_t>(e);
        }

        std::vector<double> x;

        for (std::size_t k = 0; k < n; ++k) {
            x.push_back(v[at(lo, ext, k)]);
            x.push_back(v[at(lo, ext, k) + 1]);
        }

        return x;
    }

    void resize(const std::vector<std::uint64_t>& to) {
        Model m;
        std::size_t n = 2;
        std::vector<std::uint64_t> ext(to);

        for (std::size_t k = 0; k < to.size(); ++k) {
            n *= static_cast<std::size_t>(to[k]);
            ext[k] = std::min(to[k], dims[k]);
        }

        m.dims = to;
        m.v.assign(n, 0);
        const std::vector<std::uint64_t> zero(to.size(), 0);
        m.put(zero, ext, get(zero, ext));
        *this = m;
    }
};

NDArray random_array(Random& r, const std::vector<std::uint64_t>& dims, DType t, Order o, bool cpx) {
    NDArray a = NDArray::make(t, dims, o, cpx);
    const unsigned kind = r(3);             // one value, a few, noise

    for (std::size_t k = 0; k < a.numel() * (cpx ? 2 : 1); ++k) {
        const double x = kind == 0 ? 3 : kind == 1 ? r(3) : r(1000000) / 64.0;
        t == DType::Single ? a.mutable_data<float>()[k] = static_cast<float>(x) : a.mutable_data<double>()[k] = x;
    }

    return a;
}

} // namespace

TEST(damaged_files) {
    // bytes changed at random: an error, or other values; never a crash (the sanitizer builds look)
    const unsigned seeds[] = {JDAI_SEEDS};
    const std::string path = out("damaged.pmat");
    int errors = 0, fine = 0;

    for (unsigned seed = seeds[0]; seed <= seeds[1]; ++seed) {
        Random r(seed + 90000);
        SaveOptions o;
        o.jdata.compression = r(2) ? "zlib" : "";
        o.jdata.compress_min = 0;
        o.jdata.chunks = {3, 4};
        o.jdata.chunk_index = r(2) == 0;
        o.member_room = r(2) * 300;
        Value v = Value::object();
        v["g"] = Value::object();
        v["g"]["x"] = Value(random_array(r, {9, 7}, DType::Double, Order::RowMajor, false));
        v["g"]["s"] = std::string(50, 's');
        v["l"] = Value::array({1, "two", Value::object({{"a", 1}})});
        save(path, v, o);

        for (int k = 0; k < 4; ++k) {       // records, stubs and slots to damage as well
            update(path, "$.g.s", Value(std::string(60 + 20 * k, 't')), o);
            resize(path, "$.g.x", {static_cast<std::uint64_t>(10 + 3 * k), 7}, o);
            update_region(path, "$.g.x", {static_cast<std::uint64_t>(8 + 3 * k), 1}, random_array(r, {2, 5}, DType::Double, Order::RowMajor, false), o);
        }

        const std::string good = bytes_of(path);
        const std::string marks = "[]{}$#UiuIlmLMhdDSHTFZNC\x01\x7f\xff";

        for (int k = 0; k < 60; ++k) {
            std::string b = good;

            for (unsigned j = r(3) + 1; j-- > 0;) {
                const std::size_t at = r(3) ? r(static_cast<unsigned>(b.size())) : b.size() - 1 - r(500);
                b[at] = r(4) ? marks[r(static_cast<unsigned>(marks.size()))] : static_cast<char>(r(256));
            }

            if (r(12) == 0) {
                b.resize(r(static_cast<unsigned>(b.size())));
            }

            for (int what = 0; what < 6; ++what) {
                {
                    std::ofstream f(path.c_str(), std::ios::binary);
                    f << b;
                }

                try {
                    const NDArray x = random_array(r, {2, 3}, DType::Double, Order::RowMajor, false);
                    LoadOptions lo;
                    lo.keys = {"$.g.s"};
                    what == 0 ? update(path, "$.g.s", Value(std::string(r(400), 'u')), o) :
                    what == 1 ? update(path, "$.g.new", Value(5), o) :
                    what == 2 ? static_cast<void>(load_region(path, "$.g.x", {1, 1}, {18, 6})) :
                    what == 3 ? static_cast<void>(update_region(path, "$.g.x", {4, 2}, x, o)) :
                    what == 4 ? static_cast<void>(resize(path, "$.g.x", {1 + r(40), 7}, o)) : static_cast<void>(load(path, lo));
                    ++fine;
                } catch (const std::exception&) {
                    ++errors;
                }
            }
        }
    }

    CHECK(errors > 0 && fine > 0);
    std::remove(path.c_str());
}

TEST(random_regions) {
    const unsigned seeds[] = {JDAI_SEEDS};
    int inplace = 0, grown = 0;

    for (unsigned seed = seeds[0]; seed <= seeds[1]; ++seed) {
        Random r(seed + 7000);
        const std::string path = out("regions" + std::to_string(seed) + ".pmat"), key = seed % 2 ? "$.g.data" : "data";
        const Order order = r(2) ? Order::ColMajor : Order::RowMajor;
        const DType t = r(2) ? DType::Single : DType::Double;
        const bool cpx = r(4) == 0, tiled = r(4) != 0;
        SaveOptions o;
        o.jdata.keep_order = true;
        o.jdata.compress_min = 0;
        o.binary.chunk_slack = r(2) ? 16 : 0;

        if (tiled || r(3) == 0) {
            o.jdata.compression = r(2) ? "zlib" : "zstd";
            o.jdata.shuffle = r(2) ? -1 : 0;
            o.jdata.chunk_index = r(2) == 0;
            o.jdata.chunk_constants = r(2) == 0;
        }

        Model m;
        m.dims = {r(12) + 1, r(9) + 1};

        if (r(2)) {
            m.dims.push_back(r(5) + 1);
        }

        if (tiled) {
            for (std::size_t k = 0; k < m.dims.size(); ++k) {
                o.jdata.chunks.push_back(r(5) + 1);
            }
        }

        NDArray a = random_array(r, m.dims, t, order, cpx);
        m.v = elements(a);
        Value doc = Value::object();
        doc["before"] = std::string(40, 'x');
        doc["g"] = Value::object();
        (seed % 2 ? doc["g"]["data"] : doc["data"]) = Value(a);
        doc["after"] = 1;
        save(path, doc, o);
        const std::size_t slow = order == Order::ColMajor ? m.dims.size() - 1 : 0;

        for (int step = 0; step < 40; ++step) {
            const unsigned what = r(8);
            std::vector<std::uint64_t> lo, ext, hi;

            for (std::uint64_t n : m.dims) {
                lo.push_back(r(static_cast<unsigned>(n)));
                ext.push_back(1 + r(static_cast<unsigned>(n - lo.back())));
                hi.push_back(lo.back() + ext.back());
            }

            if (what < 3) {
                const NDArray x = random_array(r, ext, r(4) ? t : DType::Single, r(2) ? order : Order::RowMajor, cpx);
                inplace += update_region(path, key, lo, x, o);
                m.put(lo, ext, elements(x));
            } else if (what < 6) {
                std::vector<std::uint64_t> to(m.dims);

                if (what == 5 && r(4) == 0) {
                    const std::size_t k = r(static_cast<unsigned>(to.size()));
                    to[k] = 1 + r(12);
                } else {
                    to[slow] = what == 5 ? 1 + r(static_cast<unsigned>(to[slow])) : to[slow] + r(20);
                }

                grown += resize(path, key, to, o);
                m.resize(to);
            } else if (what == 6) {
                update(path, "before", Value(std::string(r(300), 'y')));
            } else {
                update(path, "new" + std::to_string(r(30)), Value(std::string(r(60), 'z')));
            }

            LoadOptions ko;
            ko.keys = {key};
            const Value whole = load(path, ko), part = what < 3 ? load_region(path, key, lo, hi) : Value();
            bool ok = whole.size() == 1 && whole.find(key)->is_ndarray() && whole.find(key)->nd().dims == m.dims && elements(whole.find(key)->nd()) == m.v;
            ok = ok && (what >= 3 || elements(part.nd()) == m.get(lo, ext));

            if (ok && step % 8 == 7) {
                LoadOptions lo2;
                lo2.mmap = false;
                lo2.decode = false;
                Value roots = load(path, lo2);
                jdata_replace(roots);
                const Value d = jdata_decode(roots.array_items()[1]);
                ok = elements(mmap_lookup(d, seed % 2 ? key : "$." + key)->nd()) == m.v;
            }

            if (!ok) {
                printf("seed %u, step %d, kind %u\n", seed, step, what);
                CHECK(false);
                break;
            }
        }

        repack(path);
        CHECK(elements(load_region(path, key, std::vector<std::uint64_t>(m.dims.size(), 0), m.dims).nd()) == m.v);
        std::remove(path.c_str());
    }

    CHECK((inplace > 0 && grown > 0) || seeds[1] - seeds[0] < 20);
}

JDAI_TEST_MAIN
