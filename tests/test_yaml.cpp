// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// YAML (experimental): the reader's syntax and scalar types, the writer's layout and quoting,
// round trips, errors, and JData through jdai::save/jdai::load (.yaml).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "jdai/jdai.hpp"

using namespace jdai;

namespace {

Value y(const std::string& text, bool numeric = false) {
    JsonReadOptions o;
    o.numeric_arrays = numeric;
    o.integers = true;
    return parse_yaml(text, o);
}

bool throws(const std::string& text) {
    try {
        parse_yaml(text);
    } catch (const Error&) {
        return true;
    }

    return false;
}

} // namespace

TEST(scalars) {
    const Value v = y("a: 1\nb: -2.5\nc: true\nd: no\ne: ~\nf: null\ng: .inf\nh: -.inf\ni: .nan\nj: 0x1F\nk: 0o17\n"
                      "l: hello world\nm: 'it''s'\nn: \"t\\tn\\nu\\u00e9\"\no: 12:30\np: 1e3\n");
    CHECK(v["a"].as_int64() == 1);
    CHECK(v["b"].as_double() == -2.5);
    CHECK(v["c"].is_bool() && v["c"].as_bool());
    CHECK(v["d"].is_bool() && !v["d"].as_bool());
    CHECK(v["e"].is_null() && v["f"].is_null());
    CHECK(std::isinf(v["g"].as_double()) && v["g"].as_double() > 0);
    CHECK(std::isinf(v["h"].as_double()) && v["h"].as_double() < 0);
    CHECK(std::isnan(v["i"].as_double()));
    CHECK(v["j"].as_int64() == 31 && v["k"].as_int64() == 15);
    CHECK(v["l"].str() == "hello world");
    CHECK(v["m"].str() == "it's");
    CHECK(v["n"].str() == "t\tn\nu\xc3\xa9");
    CHECK(v["o"].is_string() && v["o"].str() == "12:30");
    CHECK(v["p"].as_double() == 1000);
    // unpaired surrogates (and \U beyond U+10FFFF) have no UTF-8 form: U+FFFD; a pair is joined
    const Value u = y("a: \"\\ud800\"\nb: \"\\udc00x\"\nc: \"\\ud83d\\ude00\"\nd: \"\\U0000D800\"\ne: \"\\U00110000\"\n");
    CHECK(u["a"].str() == "\xef\xbf\xbd" && u["b"].str() == "\xef\xbf\xbdx");
    CHECK(u["c"].str() == "\xf0\x9f\x98\x80");
    CHECK(u["d"].str() == "\xef\xbf\xbd" && u["e"].str() == "\xef\xbf\xbd");
    // a number too large for a double stays text (hex digits with an E in them)
    CHECK(y("q: 040000001400000003000000474E5500\n")["q"].str() == "040000001400000003000000474E5500");
}

TEST(comments_and_quotes) {
    const Value v = y("# top\na: 1 # one\nb: \"x # y\"  # after\nc: 'p#q'\nd: a#b\nurl: http://h:80/x\n");
    CHECK(v["a"].as_int64() == 1);
    CHECK(v["b"].str() == "x # y");
    CHECK(v["c"].str() == "p#q");
    CHECK(v["d"].str() == "a#b");
    CHECK(v["url"].str() == "http://h:80/x");
}

TEST(blocks) {
    const Value v = y("a:\n  b:\n    c: 1\n  d: [1, 2]\nlist:\n- x\n- y\nrecs:\n  - id: 1\n    v: a\n  - id: 2\n    v:\n      - 3\n"
                      "grid:\n  - - 1\n    - 2\n  - - 3\n    - 4\nempty:\nlast: 0\n");
    CHECK(v["a"]["b"]["c"].as_int64() == 1);
    CHECK(v["a"]["d"].size() == 2);
    CHECK(v["list"].size() == 2 && v["list"][1].str() == "y");
    CHECK(v["recs"].size() == 2 && v["recs"][1]["v"][0].as_int64() == 3);
    CHECK(v["grid"][1][0].as_int64() == 3);
    CHECK(v["empty"].is_null());
    CHECK(v["last"].as_int64() == 0);
}

TEST(flow) {
    const Value v = y("a: {x: 1, y: [1, 2, {z: 3}], 'w': \"q\"}\nb: [a, 'c d', \"e, f\"]\nc: []\nd: {}\ne: [1, 2,\n    3]\n");
    CHECK(v["a"]["y"][2]["z"].as_int64() == 3);
    CHECK(v["a"]["w"].str() == "q");
    CHECK(v["b"][2].str() == "e, f");
    CHECK(v["c"].is_array() && v["c"].size() == 0);
    CHECK(v["d"].is_object() && v["d"].size() == 0);
    CHECK(v["e"].size() == 3);
}

TEST(block_scalars) {
    const Value v = y("a: |\n  line 1\n  line 2\n\n  line 4\nb: >\n  one\n  two\n\n  three\nc: |-\n  text\nd: |+\n  text\n\ne: 1\n");
    CHECK(v["a"].str() == "line 1\nline 2\n\nline 4\n");
    CHECK(v["b"].str() == "one two\nthree\n");
    CHECK(v["c"].str() == "text");
    CHECK(v["d"].str() == "text\n\n");
    CHECK(v["e"].as_int64() == 1);
}

TEST(folding) {
    // multi-line quoted and plain scalars: blanks around a break go, one break is a space, an
    // empty line a newline; an escaped break joins the lines
    const Value v = y("a: \"one  \n   two\n\n  three\"\nb: 'x\n\n\n  y'\nc: \"p\\\n    q\"\nd: plain\n  text\n\n  more\n"
                      "e: Changes\n  - not a list\nf: [O'Connell, b]\n");
    CHECK(v["a"].str() == "one two\nthree");
    CHECK(v["b"].str() == "x\n\ny");
    CHECK(v["c"].str() == "pq");
    CHECK(v["d"].str() == "plain text\nmore");
    CHECK(v["e"].str() == "Changes - not a list");
    CHECK(v["f"][0].str() == "O'Connell");
    // folded scalars keep the breaks around more-indented lines
    const Value w = y("a: >\n  text\n    more\n\n  next\nb: |\n  x\n    \n  y\nc: |+\n  k\n");
    CHECK(w["a"].str() == "text\n  more\n\nnext\n");
    CHECK(w["b"].str() == "x\n  \ny\n");
    CHECK(w["c"].str() == "k\n");
}

TEST(anchors_merges_tags) {
    const Value v = y("base: &b\n  x: 1\n  y: 2\nuse: *b\nmerged:\n  <<: *b\n  y: 3\ns: !!str 123\nf: !!float 1\n");
    CHECK(v["use"]["x"].as_int64() == 1);
    CHECK(v["merged"]["x"].as_int64() == 1 && v["merged"]["y"].as_int64() == 3);
    CHECK(v["merged"].members()[0].first == "x");   // merged keys first
    CHECK(v["s"].is_string() && v["s"].str() == "123");
    CHECK(v["f"].is_float() && v["f"].as_double() == 1);
    // an own key overriding a merged one keeps its place; properties on keys; an empty !!str
    const Value w = y("b: &b {x: 1, y: 2, z: 3}\nm:\n  <<: *b\n  y: 9\n  w: 0\n!!str k: 1\n&a j: 2\nl:\n- !!str\n");
    CHECK(w["m"].members()[1].first == "y" && w["m"]["y"].as_int64() == 9 && w["m"].members()[3].first == "w");
    CHECK(w["k"].as_int64() == 1 && w["j"].as_int64() == 2);
    CHECK(w["l"][0].is_string() && w["l"][0].str().empty());
}

TEST(alias_expansion_limit) {
    // nine levels of ten aliases each stand for 10^9 nodes: an error, not a long walk
    std::string t = "a: &a [x, x, x, x, x, x, x, x, x, x]\n";

    for (char c = 'b'; c <= 'i'; ++c) {
        const std::string p(1, char(c - 1));
        t += std::string(1, c) + ": &" + c + " [*" + p + ", *" + p + ", *" + p + ", *" + p + ", *" + p + ", *" + p +
             ", *" + p + ", *" + p + ", *" + p + ", *" + p + "]\n";
    }

    CHECK(throws(t));
    // aliases that stay within the limit read as before: 4^9 = 262144 leaves
    std::string u = "a: &a [x, x, x, x]\n";

    for (char c = 'b'; c <= 'i'; ++c) {
        const std::string p(1, char(c - 1));
        u += std::string(1, c) + ": &" + c + " [*" + p + ", *" + p + ", *" + p + ", *" + p + "]\n";
    }

    const Value v = y(u);
    CHECK(v["i"][3][3][3][3][3][3][3][3][3].str() == "x");
}

TEST(documents) {
    const Value one = y("---\na: 1\n");
    CHECK(one.is_object() && one["a"].as_int64() == 1);
    const Value two = y("%YAML 1.2\n---\na: 1\n---\nb: 2\n...\n");
    CHECK(two.is_array() && two.size() == 2 && two[1]["b"].as_int64() == 2);
    CHECK(y("just text\n").str() == "just text");
    CHECK(y("a: 1\r\nb:\r\n  - x\r\n").at("b")[0].str() == "x");
    CHECK(y("").is_null());
}

TEST(numeric_arrays) {
    const Value v = y("m:\n  - [1, 2, 3]\n  - [4, 5, 6]\nr: [1.5, 2]\nmixed: [1, a]\n", true);
    CHECK(v["m"].is_ndarray() && v["m"].nd().dims.size() == 2 && v["m"].nd().dims[0] == 2 && v["m"].nd().dims[1] == 3);
    CHECK(v["r"].is_ndarray() && v["r"].nd().dims[0] == 2);
    CHECK(v["mixed"].is_array());
}

TEST(explicit_keys_and_tabs) {
    // "? key" / ": value", aliases and properties on keys, tabs after a block scalar's indentation
    Value v = y("? a\n  b\n: 1\n? c\nd: [? e : f]\n");
    CHECK(v["a b"].as_int64() == 1 && v["c"].is_null() && v["d"].array_items()[0]["e"].str() == "f");
    v = y("&k a: &v b\n*v : *k\n!!str 12: ! 34\n");
    CHECK(v["a"].str() == "b" && v["b"].str() == "a" && v["12"].str() == "34");
    v = y("foo: |-\n \tbar\nx: !<tag:yaml.org,2002:str> 5\n");
    CHECK(v["foo"].str() == "\tbar" && v["x"].str() == "5");
    v = y("seq:\n &s\n- a\n- b\nre: *s\n");
    CHECK(v["seq"].array_items().size() == 2 && v["re"].array_items()[1].str() == "b");
}

TEST(errors) {
    CHECK(throws("a: [1, 2\n"));                  // an unclosed flow sequence
    CHECK(throws("a: \"open\n"));                 // an unterminated string
    CHECK(throws("a: 1\n   b: 2\n"));             // a deeper line that is no value
    CHECK(throws("a: *missing\n"));               // an unknown alias
    CHECK(throws("? a: 1\n: v\n"));               // a mapping as a key is not read
    CHECK(throws("a: \"\\q\"\n"));                // an unknown escape
}

TEST(backslash_at_the_end_of_the_input) {
    // a '\' ending the input inside "...": each text in a buffer of its exact size, so the
    // sanitizer build sees a read past the end
    const char* texts[] = {"{\"v\":\"h\\", "a: \"x\\", "\"\\", "a: \"x\\   "};

    for (const char* t : texts) {
        const std::vector<std::uint8_t> b(t, t + std::strlen(t));
        LoadOptions o;
        o.format = Format::YAML;
        bool threw = false;

        try {
            load_bytes(b.data(), b.size(), o);
        } catch (const Error&) {
            threw = true;
        }

        CHECK(threw);
    }
}

TEST(writer_layout) {
    Members m;
    m.push_back(std::make_pair(std::string("name"), Value("jdai test")));
    m.push_back(std::make_pair(std::string("n"), Value::integer(3)));
    m.push_back(std::make_pair(std::string("list"), Value::array({Value(1), Value(2), Value(3)})));
    m.push_back(std::make_pair(std::string("cell"), Value::array({Value("a"), Value(1), Value::array({Value(2), Value(3)})})));
    Members r1, r2;
    r1.push_back(std::make_pair(std::string("id"), Value(1)));
    r2.push_back(std::make_pair(std::string("id"), Value(2)));
    m.push_back(std::make_pair(std::string("recs"), Value::array({Value::object(std::move(r1)), Value::object(std::move(r2))})));
    m.push_back(std::make_pair(std::string("empty"), Value::array()));
    NDArray a = NDArray::make(DType::Int32, {2, 3});

    for (int k = 0; k < 6; ++k) {
        a.mutable_data<std::int32_t>()[k] = k + 1;
    }

    m.push_back(std::make_pair(std::string("mat"), Value(a)));
    const std::string text = dump_yaml(Value::object(std::move(m)));
    CHECK(text == "name: jdai test\nn: 3\nlist: [1, 2, 3]\ncell:\n  - a\n  - 1\n  - [2, 3]\nrecs:\n  - id: 1\n  - id: 2\n"
          "empty: []\nmat:\n  - [1, 2, 3]\n  - [4, 5, 6]\n");
}

TEST(writer_quoting) {
    const char* const s[] = {"yes", "123", "a: b", "x #y", "- dash", " lead", "", "multi\nline", "q\"s", "null", "1e5",
                             "colon:", "[x]", "~", ".inf", "0x10", "caf\xc3\xa9", "plain text", "#hash", "&anchor", "*star"
                            };
    Members m;

    for (std::size_t k = 0; k < sizeof(s) / sizeof(s[0]); ++k) {
        m.push_back(std::make_pair("k" + std::to_string(k), Value(s[k])));
    }

    m.push_back(std::make_pair(std::string("key: colon"), Value(1.0)));   // (numbers read back as doubles)
    const Value v = Value::object(std::move(m));
    const Value back = parse_yaml(dump_yaml(v));
    CHECK(back == v);
    CHECK(dump_yaml(Value("plain text")) == "plain text\n");
    CHECK(dump_yaml(Value("yes")) == "\"yes\"\n");
}

TEST(writer_numbers) {
    Members m;
    m.push_back(std::make_pair(std::string("nan"), Value(std::numeric_limits<double>::quiet_NaN())));
    m.push_back(std::make_pair(std::string("inf"), Value(std::numeric_limits<double>::infinity())));
    m.push_back(std::make_pair(std::string("ninf"), Value(-std::numeric_limits<double>::infinity())));
    m.push_back(std::make_pair(std::string("pi"), Value(3.141592653589793)));
    const std::string text = dump_yaml(Value::object(std::move(m)));
    CHECK(text == "nan: .nan\ninf: .inf\nninf: -.inf\npi: 3.141592653589793\n");
    const Value back = parse_yaml(text);
    CHECK(std::isnan(back["nan"].as_double()) && back["pi"].as_double() == 3.141592653589793);
}

TEST(save_load_jdata) {
    // N-D, complex and compressed arrays through the JData annotations, as for JSON
    NDArray a = NDArray::make(DType::Single, {2, 3, 4});

    for (int k = 0; k < 24; ++k) {
        a.mutable_data<float>()[k] = static_cast<float>(k) * 0.5f;
    }

    NDArray c = NDArray::make(DType::Double, {3}, Order::RowMajor, true);

    for (int k = 0; k < 6; ++k) {
        c.mutable_data<double>()[k] = k - 2.5;
    }

    Members m;
    m.push_back(std::make_pair(std::string("a"), Value(a)));
    m.push_back(std::make_pair(std::string("c"), Value(c)));
    m.push_back(std::make_pair(std::string("s"), Value("text")));
    const Value v = Value::object(std::move(m));
    const std::string path = std::string(JDAI_TEST_OUT) + "/test_yaml.yaml";

    for (int zip = 0; zip < 2; ++zip) {
        SaveOptions so;

        if (zip) {
            so.jdata.compression = "zlib";
            so.jdata.compress_min = 0;
        }

        save(path, v, so);
        CHECK(format_of_path(path) == Format::YAML);
        const Value back = load(path);
        CHECK(back["a"].is_ndarray() && back["a"].nd().dtype == DType::Single && back["a"].nd().dims.size() == 3);
        CHECK(back["a"] == v["a"]);
        CHECK(back["c"].is_ndarray() && back["c"].nd().complex && back["c"] == v["c"]);
        CHECK(back["s"].str() == "text");
    }
}

JDAI_TEST_MAIN
