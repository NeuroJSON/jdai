// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// JSON-Mmap: the specification's examples, tables written with documents (.pmat, .jmat), reading
// members through them, stale tables, and in-place updates (fitting and moved).

#include <cstdio>
#include <cstring>
#include <string>

#include "check.hpp"
#include "jdai/jdai.hpp"
#include "../src/mmap_internal.hpp"

using namespace jdai;

namespace {

bool loc(const MmapTable& t, const std::string& path, std::uint64_t start, std::uint64_t len, std::int64_t before = -1) {
    const MmapEntry* e = t.find(path);

    if (!e) {
        std::fprintf(stderr, "  no locator for %s\n", path.c_str());
        return false;
    }

    const bool ok = e->start == start && e->length == len && (before < 0 || e->before == static_cast<std::uint64_t>(before));

    if (!ok) {
        std::fprintf(stderr, "  %s: [%llu, %llu, %llu], expected [%llu, %llu]\n", path.c_str(), static_cast<unsigned long long>(e->start),
                     static_cast<unsigned long long>(e->length), static_cast<unsigned long long>(e->before),
                     static_cast<unsigned long long>(start), static_cast<unsigned long long>(len));
    }

    return ok;
}

std::string out(const char* name) {
    return std::string(JDAI_TEST_OUT) + "/" + name;
}

Value sample() {
    Value v = Value::object();
    v["name"] = Value("scan");
    NDArray a = NDArray::make(DType::Double, {64, 64});

    for (std::uint64_t k = 0; k < a.numel(); ++k) {
        a.mutable_data<double>()[k] = static_cast<double>(k % 17) * 0.5;
    }

    v["image"] = Value(a);
    v["count"] = Value::integer(7);
    v["a.b"] = Value("dotted");
    return v;
}

} // namespace

TEST(spec_json_example) {
    // JSON-Mmap Draft 1, "Locator vector": the JSON example and its table
    const std::string s = "{\"name\" :  \"Andy\" , \"schedule\": { \"Mon\": [ 10 , 14], \"Tue\": null, \"Wed\":10.5 } }";
    const MmapTable t = scan_mmap(reinterpret_cast<const std::uint8_t*>(s.data()), s.size(), true);
    CHECK(loc(t, "$", 1, 80));
    CHECK(loc(t, "$.name", 12, 6, 2));
    CHECK(loc(t, "$.schedule", 33, 46, 1));       // the specification's table says 47: '{' at 33, '}' at 78
    CHECK(loc(t, "$.schedule.Mon", 42, 10, 1));
    CHECK(loc(t, "$.schedule.Mon[1]", 49, 2, 1));
    CHECK(loc(t, "$.schedule.Tue", 61, 4, 1));    // the table says 64; its own ruler marks 61
    CHECK(loc(t, "$.schedule.Wed", 73, 4, 0));
}

TEST(spec_bjdata_example) {
    // the same document as BJData: {U4nameSU4AndyU8schedule{U3Mon[i10i14]U3TueZU3Wedd10.5}}
    std::string b = "{U\x04nameSU\x04" "AndyU\x08schedule{U\x03Mon[i\x0ai\x0e]U\x03TueZU\x03Wedd";
    const float w = 10.5f;
    b.append(reinterpret_cast<const char*>(&w), 4);
    b += "}}";
    const MmapTable t = scan_mmap(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), false);
    CHECK(loc(t, "$", 1, 54));
    CHECK(loc(t, "$.name", 8, 7));
    CHECK(loc(t, "$.schedule", 25, 29));          // the specification's table says 19: its bytes add up to 29
    CHECK(loc(t, "$.schedule.Mon", 31, 6));
    CHECK(loc(t, "$.schedule.Mon[1]", 34, 2));
    CHECK(loc(t, "$.schedule.Tue", 42, 1));
    CHECK(loc(t, "$.schedule.Wed", 48, 5));

    // no-op bytes before a value are its 'before', not part of it (a no-op may precede an array
    // element, not the value after a key)
    const std::string pad = "{U\x01" "a[NNNU\x05]}";
    const MmapTable tp = scan_mmap(reinterpret_cast<const std::uint8_t*>(pad.data()), pad.size(), false);
    CHECK(loc(tp, "$.a[0]", 9, 2, 3));

    // several roots: $, $1, ...
    const std::string roots = "[U\x01]{U\x01xZ}";
    const MmapTable tr = scan_mmap(reinterpret_cast<const std::uint8_t*>(roots.data()), roots.size(), false);
    CHECK(loc(tr, "$", 1, 4) && loc(tr, "$1", 5, 6) && loc(tr, "$1.x", 9, 1));
}

TEST(paths) {
    CHECK(mmap_member("$", "a") == "$.a");
    CHECK(mmap_member("$", "a.b") == "$['a.b']");
    CHECK(mmap_member("$", "") == "$['']");
    CHECK(mmap_member("$", "it's") == "$['it\\'s']");
    CHECK(mmap_item("$.a", 3) == "$.a[3]");
}

TEST(save_with_table) {
    const Value v = sample();

    for (const char* name : {
                "mmap_test.pmat", "mmap_test.jmat"
            }) {
        const std::string path = out(name);
        save(path, v);                      // .pmat and .jmat: a table by default
        MmapTable t;
        std::size_t base = 0;
        CHECK(read_mmap(path, t, &base));
        CHECK(t.meta_value("MmapVersion") && t.meta_value("MmapVersion")->str() == "0.5");
        const std::string bytes = read_file(path);
        CHECK(t.meta_value("ReferenceFileBytes") && t.meta_value("ReferenceFileBytes")->as_uint64() == bytes.size());
        CHECK(t.find("$") && t.find("$.name") && t.find("$.image") && t.find("$.count") && t.find("$['a.b']"));
        // the payload of a big annotated array (JSON); in BJData a 2-D array is a typed array, no annotation
        CHECK((t.find("$.image._ArrayData_") != nullptr) == (std::strstr(name, "jmat") != nullptr));

        // a locator points at the value's bytes
        const MmapEntry* e = t.find("$.count");
        LoadOptions lo;
        lo.decode = false;
        lo.format = std::strstr(name, "jmat") ? Format::JSON : Format::BJData;
        const Value c = load_bytes(reinterpret_cast<const std::uint8_t*>(bytes.data()) + base + e->start - 1,
                                   static_cast<std::size_t>(e->length), lo);
        CHECK(c.as_int64() == 7);

        // the whole file loads as the document, not [table, document]
        const Value back = load(path);
        CHECK(back.is_object() && back.find("name")->str() == "scan" && back.find("image")->is_ndarray());
        CHECK(back == load(path));

        // members through the table
        LoadOptions ko;
        ko.keys = {"count", "a.b", "missing"};
        const Value some = load(path, ko);
        CHECK(some.size() == 2 && some.find("count")->as_int64() == 7 && some.find("a.b")->str() == "dotted");
        ko.keys = {"image"};
        CHECK(*load(path, ko).find("image") == *back.find("image"));

        // no table unless asked for other names
        const std::string plain = out(std::strstr(name, "jmat") ? "mmap_plain.json" : "mmap_plain.bjd");
        save(plain, v);
        CHECK(!read_mmap(plain, t));
        SaveOptions on;
        on.mmap = SaveOptions::MmapOn;
        save(plain, v, on);
        CHECK(read_mmap(plain, t));
        SaveOptions off;
        off.mmap = SaveOptions::MmapOff;
        save(path, v, off);
        CHECK(!read_mmap(path, t));
        std::remove(path.c_str());
        std::remove(plain.c_str());
    }
}

TEST(stale_table) {
    // a table that no longer matches the file is not trusted: members come from a full parse
    const std::string path = out("mmap_stale.pmat");
    save(path, sample());
    std::string bytes = read_file(path);
    bytes += "N";                           // a no-op byte more: the size no longer matches
    write_file(path, bytes);
    LoadOptions ko;
    ko.keys = {"count"};
    CHECK(load(path, ko).find("count")->as_int64() == 7);
    std::remove(path.c_str());
}

TEST(update_in_place) {
    for (const char* name : {
                "mmap_update.pmat", "mmap_update.jmat"
            }) {
        const std::string path = out(name);
        save(path, sample());
        const std::size_t size0 = read_file(path).size();

        // fits: written where the old value was
        update(path, "name", Value("ok"));
        CHECK(read_file(path).size() == size0);
        CHECK(load(path).find("name")->str() == "ok");
        LoadOptions ko;
        ko.keys = {"name"};
        CHECK(load(path, ko).find("name")->str() == "ok");

        // too long: appended, the old place refers to it
        const std::string longer(300, 'x');
        update(path, "name", Value(longer));
        CHECK(read_file(path).size() > size0);
        Value back = load(path);
        CHECK(back.find("name")->str() == longer);
        CHECK(back.find("count")->as_int64() == 7 && back.find("image")->is_ndarray());
        CHECK(load(path, ko).find("name")->str() == longer);

        // moved again (it fits where it went)
        update(path, "name", Value("short"));
        CHECK(load(path).find("name")->str() == "short");
        update(path, "count", Value::integer(8));
        CHECK(load(path, ko).find("name")->str() == "short");
        ko.keys = {"count"};
        CHECK(load(path, ko).find("count")->as_int64() == 8);

        MmapTable t;
        CHECK(read_mmap(path, t) && t.meta_value("ReferenceFileBytes")->as_uint64() == read_file(path).size());

        // a member the table does not list: the file is written again, with it
        update(path, "added", Value::integer(5));
        back = load(path);
        CHECK(back.find("added")->as_int64() == 5 && back.find("name")->str() == "short" && back.find("count")->as_int64() == 8);
        ko.keys = {"added"};
        CHECK(load(path, ko).find("added")->as_int64() == 5);

        // too small for a reference ("$k" does not fit in a 1-byte value): written again too
        update(path, "count", Value(std::string(100, 'y')));
        CHECK(load(path).find("count")->str() == std::string(100, 'y'));
        std::remove(path.c_str());
    }

    const std::string plain = out("mmap_notable.bjd");
    save(plain, sample());
    bool threw = false;

    try {
        update(plain, "name", Value("x"));
    } catch (const Error&) {
        threw = true;
    }

    CHECK(threw);
    std::remove(plain.c_str());
}

// the direct table reader reads what the general parser reads, BJData and JSON, filtered or not
TEST(fast_table_same_as_parser) {
    Value doc = Value::array();

    for (int k = 0; k < 40; ++k) {
        Value item = Value::object();
        item.append("id", Value(k));
        item.append("na.me", Value("x"));       // a name that needs ['..'] in its path

        if (k % 2) {
            item.append("odd", Value(true));    // records of two shapes: a list, not a structure of arrays
        }

        doc.push_back(Value(item));
    }

    Value obj = Value::object();
    obj.append("list", Value(doc));
    obj.append("we'ird\\key", Value(1.5));   // quotes and backslashes in a path
    obj.append("s", Value("text"));

    for (int j = 0; j < 2; ++j) {
        for (int r = 0; r < 2; ++r) {
            const bool json = j == 1;
            SaveOptions so;
            so.format = json ? Format::JSON : Format::BJData;
            so.mmap = SaveOptions::MmapOn;
            const std::string b = save_bytes(r ? obj : doc, so);
            const std::uint8_t* p = reinterpret_cast<const std::uint8_t*>(b.data());
            std::size_t at = 0, at2 = 0;
            MmapTable fast, slow;
            const bool got = mmapi::fast_table(p, b.size(), json, at, fast);
            const Value v = json ? parse_json(b.data(), b.size(), at2) : parse_bjdata(p, b.size(), at2);
            CHECK(MmapTable::from_value(v, slow));

            if (json && r) {
                CHECK(!got);                // escaped paths: left to the general parser
                continue;
            }

            while (json && at < at2 && (b[at] == '\n' || b[at] == ' ')) {
                ++at;                       // the parser also takes the white space after it
            }

            CHECK(got && at == at2);
            CHECK(fast.entries.size() == slow.entries.size() && fast.meta.size() == slow.meta.size());

            for (std::size_t k = 0; k < slow.entries.size() && k < fast.entries.size(); ++k) {
                const MmapEntry& a = fast.entries[k], &e = slow.entries[k];
                CHECK(a.path == e.path && a.start == e.start && a.length == e.length && a.before == e.before && a.after == e.after);
            }

            // filtered: "$", the path and what holds it
            std::vector<std::string> want(1, r ? "$.list[3].id" : "$[7].id");
            std::size_t at3 = 0;
            MmapTable some;
            CHECK(mmapi::fast_table(p, b.size(), json, at3, some, &want) && at3 <= at && at3 + 2 > at);
            CHECK(some.find("$") && (r ? some.find("$.list") != nullptr : some.find("$[7]") != nullptr));
            CHECK(some.entries.size() == 2);
        }
    }
}

JDAI_TEST_MAIN
