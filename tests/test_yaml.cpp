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

TEST(collections_as_flow_keys_are_limited) {
    // such a key is its JSON text, as before
    CHECK(y("a: {[x, 1]: 2}\n")["a"].members()[0].first == "[\"x\",1]");
    CHECK(y("a: {{b: 1}: 2}\n")["a"].members()[0].first == "{\"b\":1}");
    CHECK(y("a: [[x]: 2]\n")["a"][0].members()[0].first == "[\"x\"]");
    CHECK(!throws("a: " + std::string(12, '{') + "b" + std::string(12, '}') + "\n"));

    // every key inside a key doubles the quoting: 40 levels would take 2^40 bytes
    CHECK(throws("a: " + std::string(40, '{') + "b" + std::string(40, '}') + "\n"));

    // and so do aliases, without any nesting: by keys inside keys, and by ten copies a line
    std::string t = "a0: &a0 {x: 1}\n", u = "a0: &a0 [x]\n";

    for (int k = 1; k < 40; ++k) {
        const std::string p = "*a" + std::to_string(k - 1), n = std::to_string(k);
        t += "a" + n + ": &a" + n + " {" + p + " : 1}\n";
        u += "a" + n + ": &a" + n + " [" + p + ", " + p + ", " + p + ", " + p + "]\n";
    }

    CHECK(throws(t));
    CHECK(throws(u + "k: {*a39 : 1}\n"));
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

TEST(reader_corners) {
    // every escape of a double-quoted scalar
    Value v = y("a: \"\\0\\a\\b\\t\\n\\v\\f\\r\\e\\ \\\"\\/\\\\\\N\\_\\L\\P\\x41\\u00e9\\U0001F600\"\n");
    const std::string e = v["a"].str();
    CHECK(e[0] == '\0' && e[1] == '\a' && e[2] == '\b' && e[3] == '\t' && e[4] == '\n' && e[5] == '\v' && e[6] == '\f' &&
          e[7] == '\r' && e[8] == '\x1b' && e[9] == ' ' && e[10] == '"' && e[11] == '/' && e[12] == '\\');
    CHECK(e.find("\xc2\x85") != std::string::npos && e.find("\xc2\xa0") != std::string::npos && e.find("\xe2\x80\xa8") != std::string::npos &&
          e.find("\xe2\x80\xa9") != std::string::npos && e.find("A\xc3\xa9\xf0\x9f\x98\x80") != std::string::npos);
    CHECK(throws("a: \"\\x4\"\n") && throws("a: \"\\u12\"\n") && throws("a: \"abc\\"));
    // a double-quoted scalar over lines: trailing blanks before a break are dropped
    CHECK(y("a: \"one   \n  two\"\n")["a"].str() == "one two");
    // document markers: "--- value", empty documents, "..." with directives after
    v = y("--- 5\n--- 6\n");
    CHECK(v.size() == 2 && v[0].as_int64() == 5 && v[1].as_int64() == 6);
    v = y("---\n---\na: 1\n");
    CHECK(v.size() == 2 && v[0].is_null() && v[1]["a"].as_int64() == 1);
    v = y("a: 1\n...\n\n%YAML 1.2\n---\nb: 2\n");
    CHECK(v.size() == 2 && v[1]["b"].as_int64() == 2);
    // tags on block nodes and scalars; unknown tags ignored; !!str of a number, a bool, null
    v = y("a: !!str 12\nb: !!str true\nc: !!str ~\nd: !custom 4\ne: !!int 7\nf: !!str 1.5\n");
    CHECK(v["a"].str() == "12" && v["b"].str() == "true" && v["c"].str() == "~" && v["d"].as_int64() == 4 && v["e"].as_int64() == 7);
    v = y("a: !!map\n  x: 1\nb: &q !!seq\n  - 1\nc: *q\n");
    CHECK(v["a"]["x"].as_int64() == 1 && v["c"][0].as_int64() == 1);
    v = y("- &an\n  k: 1\n- *an\n");
    CHECK(v[1]["k"].as_int64() == 1);
    // "-" alone and nested lists; a list ending a mapping at the key's indentation
    v = y("-\n  - 1\n  - 2\n-\n- 3\n");
    CHECK(v[0][1].as_int64() == 2 && v[1].is_null() && v[2].as_int64() == 3);
    v = y("a:\n- 1\n- 2\nb: 3\n");
    CHECK(v["a"].size() == 2 && v["b"].as_int64() == 3);
    v = y("k:\n  -\n    x: 1\n");
    CHECK(v["k"][0]["x"].as_int64() == 1);
    // repeated keys: the last one wins, in the first one's place
    v = y("a: 1\nb: 2\na: 3\n");
    CHECK(v.size() == 2 && v["a"].as_int64() == 3 && v.members()[0].first == "a");
    // merge keys: a list of mappings, and the error for a scalar
    v = y("x: &x {a: 1}\ny: &y {b: 2}\nz:\n  <<: [*x, *y]\n  c: 3\n");
    CHECK(v["z"]["a"].as_int64() == 1 && v["z"]["b"].as_int64() == 2 && v["z"]["c"].as_int64() == 3);
    CHECK(throws("x: &x 5\nz:\n  <<: *x\n"));
    // keys: an alias as a key, an explicit "? " key, a quoted key
    v = y("k: &k name\n*k : 1\n");
    CHECK(v["name"].as_int64() == 1);
    v = y("? a\n: 1\n\"q k\": 2\n'r k': 3\n");
    CHECK(v["a"].as_int64() == 1 && v["q k"].as_int64() == 2 && v["r k"].as_int64() == 3);
    // block scalars: explicit indentation, keep and strip, leading blank lines, tab-indented
    v = y("a: |2\n    two extra\n  base\nb: |+\n  keep\n\nc: >-\n  folded\n  text\n\n  para\nd: |\n\n  after blank\n");
    CHECK(v["a"].str() == "  two extra\nbase\n" && v["b"].str() == "keep\n\n" && v["c"].str() == "folded text\npara" &&
          v["d"].str() == "\nafter blank\n");
    CHECK(throws("a: |x\n  t\n"));
    v = y("a: |\n\tt1\n\tt2\nb: 1\n");
    CHECK(v["b"].as_int64() == 1);
    // flow collections: nested, multi-line, properties inside, empty values, errors
    v = y("a: [1, [2, 3], {k: v, e: }, &f 4, *f, !!str 5]\nb: {x: [1,\n  2], y: {}}\nc: []\n");
    CHECK(v["a"][1][1].as_int64() == 3 && v["a"][2]["e"].is_null() && v["a"][4].as_int64() == 4 && v["a"][5].str() == "5");
    CHECK(v["b"]["x"][1].as_int64() == 2 && v["b"]["y"].size() == 0 && v["c"].size() == 0);
    v = y("a: {! x: 1}\n");
    CHECK(v["a"]["x"].as_int64() == 1);
    CHECK(throws("a: [1, 2] x\n") && throws("a: \"s\" x\n") && throws("a: {k: 1 x: 2}\n") && throws("a: [1, {k: 2]\n"));
    CHECK(throws("a: {k: 1\n"));
    // errors in blocks
    CHECK(throws("a: 1\nplain text\n") && throws("a:\n  b: 1\n c: 2\n"));
    CHECK(y("- 1\n  - 2\n")[0].str() == "1 - 2");   // a plain scalar continued on the next line
    // too deep: nested blocks and flow collections past max_depth
    JsonReadOptions shallow;
    shallow.max_depth = 4;
    CHECK_THROWS(parse_yaml("a:\n b:\n  c:\n   d:\n    e:\n     f: 1\n", shallow));
    CHECK_THROWS(parse_yaml("a: [[[[[[1]]]]]]\n", shallow));
    // numbers that do not fit an int64 read as doubles; odd forms stay strings
    v = y("a: 99999999999999999999\nb: 0x\nc: 0o9\nd: +\ne: 1_000\nf: 0xFFFFFFFFFFFFFFFFFF\n");
    CHECK(v["a"].is_float() && v["b"].is_string() && v["c"].is_string() && v["d"].is_string());
}

TEST(writer_corners) {
    // control characters, quotes and backslashes are escaped; the text reads back
    Members m;
    m.push_back(std::make_pair(std::string("s"), Value(std::string("q\"b\\t\tr\rb\bf\fz\x01" "e", 14) + std::string(1, '\0'))));
    m.push_back(std::make_pair(std::string("e"), Value::object()));
    m.push_back(std::make_pair(std::string("l"), Value::array()));
    m.push_back(std::make_pair(std::string("n"), Value()));
    m.push_back(std::make_pair(std::string("b"), Value(false)));
    m.push_back(std::make_pair(std::string("typed"), Value(std::string("2001-12-14"))));
    m.push_back(std::make_pair(std::string("merge"), Value(std::string("<<"))));
    const Value v = Value::object(std::move(m));
    const std::string t = dump_yaml(v);
    const Value w = y(t);
    CHECK(w["s"].str() == v["s"].str() && w["e"].size() == 0 && w["l"].size() == 0 && w["n"].is_null() && w["b"].is_bool());
    CHECK(w["typed"].str() == "2001-12-14" && w["merge"].str() == "<<");
    // lists of empty containers and of byte arrays inline; a 3-D array as blocks of rows
    Value l = Value::array();
    l.push_back(Value::object());
    l.push_back(Value::array());
    NDArray b = NDArray::make(DType::UInt8, {3});
    b.mutable_data<std::uint8_t>()[0] = 'a';
    b.mutable_data<std::uint8_t>()[1] = 'b';
    b.mutable_data<std::uint8_t>()[2] = 'c';
    l.push_back(Value(b));
    NDArray c = NDArray::make(DType::Int32, {2, 2, 2});

    for (int k = 0; k < 8; ++k) {
        c.mutable_data<std::int32_t>()[k] = k;
    }

    l.push_back(Value(c));
    l.push_back(Value(std::int64_t(-3)));
    const std::string lt = dump_yaml(l);
    const Value lw = y(lt, true);
    CHECK(lw.size() == 5 && lw[0].size() == 0 && lw[4].as_int64() == -3);
    // files
    const std::string path = std::string(JDAI_TEST_OUT) + "/yaml_corners.yaml";
    save_yaml(path, v);
    CHECK(load_yaml(path)["n"].is_null());
    std::remove(path.c_str());
}

TEST(strings_that_look_typed_round_trip_as_strings) {
    // as jdai-rs's test of the same name: text YAML 1.1 would read as another type or as
    // syntax reads back as the same string, alone, as a mapping value and as a list item
    const char* texts[] = {"0b1010", "0b1_0", "0x1F", "0x_1F", "0o17", "017", "1_000", "+12", "-.5", ".5", "1.", "1e3", "1E+3", "-1e-3",
                           ".inf", "-.INF", ".NaN", "1:30", "1:30:00", "190:20:30.15", "-1:30", "2001-12-14", "2001-12-14t21:59:43.10-05:00",
                           "2001-12-14 21:59:43.10 +5", "~", "null", "Null", "Yes", "on", "OFF", "y", "<<", "=", "12e", "0x", "1:", ":1", "- a",
                           "a: b", "#c", "x #y", "'q'", "\"d\"", "[1]", "{a}", "&a", "*a", "!t", "|", ">", "%d", "@x", "`b", " lead", "trail ", "",
                           "multi\nline", "tab\there"
                          };

    for (const char* t : texts) {
        CHECK(parse_yaml(dump_yaml(Value(std::string(t)))).str() == t);
        Value o = Value::object();
        o["k"] = std::string(t);
        Value l = Value::array();
        l.push_back(Value(std::string(t)));
        o["l"] = l;
        const Value back = parse_yaml(dump_yaml(o));
        CHECK(back["k"].str() == t && back["l"][0].str() == t);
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

TEST(long_nodes) {
    // mappings long enough to be indexed: repeated keys and merges, as in short ones
    std::string base = "b: &b\n", own = "c:\n  <<: *b\n";
    const int n = 100000;

    for (int k = 0; k < n; ++k) {
        base += "  k" + std::to_string(k) + ": " + std::to_string(k) + "\n";
    }

    base += "  k7: seven\n  k" + std::to_string(n - 1) + ": last\n";
    own += "  k5: five\n  new: 1\n  k40: forty\n  new: 2\n";
    const Value v = parse_yaml(base + own);
    const Value& b = v["b"];
    const Value& c = v["c"];
    CHECK(b.size() == static_cast<std::size_t>(n) && c.size() == static_cast<std::size_t>(n) + 1);
    CHECK(b["k7"].str() == "seven" && b.members()[7].first == "k7" && b.members()[n - 1].second.str() == "last");
    CHECK(c["k5"].str() == "five" && c.members()[5].first == "k5" && c["k40"].str() == "forty");
    CHECK(c.members()[n].first == "new" && c["new"].as_int64() == 2 && b["k5"].as_int64() == 5);

    // a flow collection and quoted strings over many lines (quadratic reading would take minutes)
    std::string f = "[\n", d = "\"x\n", s = "'x\n";

    for (int k = 0; k < 2 * n; ++k) {
        f += k % 2 ? "'a ] b',\n" : "{\"q\": \"\\\" [\"},\n";
        d += "\\\"w\\\n";                 // \"w and an escaped line break
        s += "it''s\n";
    }

    const Value fv = parse_yaml(f + "0]\n");
    CHECK(fv.size() == static_cast<std::size_t>(2 * n) + 1 && fv[0]["q"].str() == "\" [" && fv[1].str() == "a ] b");
    CHECK(parse_yaml(d + "\"\n").str().size() == 2 + static_cast<std::size_t>(4 * n));
    CHECK(parse_yaml(s + "'\n").str().size() == 2 + static_cast<std::size_t>(5 * 2 * n));
}

JDAI_TEST_MAIN
