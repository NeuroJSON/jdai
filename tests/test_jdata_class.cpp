// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file test_jdata_class.cpp  @brief neurojson::jdata, the nlohmann/json-style interface (value.hpp, convert.hpp) */

#include <cmath>
#include <complex>
#include <cstdio>
#include <iomanip>
#include <sstream>

#include "check.hpp"
#include "jdai/jdai.hpp"

using neurojson::jdata;
using namespace neurojson::literals;

namespace geo {

struct Point {
    double x = 0, y = 0;
    std::string label;
};
JDAI_DEFINE_TYPE(Point, x, y, label)

class Box {
public:
    Box() {}
    Box(int w, int h) : w_(w), h_(h) {}
    int area() const {
        return w_ * h_;
    }
    JDAI_DEFINE_TYPE_INTRUSIVE(Box, w_, h_)

private:
    int w_ = 0, h_ = 0;
};

} // namespace geo

TEST(construct_like_nlohmann) {
    // the README example of nlohmann/json
    jdata j = {
        {"pi", 3.141},
        {"happy", true},
        {"name", "Niels"},
        {"nothing", nullptr},
        {"answer", {{"everything", 42}}},
        {"list", {1, 0, 2}},
        {"object", {{"currency", "USD"}, {"value", 42.99}}}};
    CHECK(j.is_object() && j.size() == 7);
    CHECK(j["pi"] == 3.141);
    CHECK(j["happy"] == true);
    CHECK(j["name"] == "Niels");
    CHECK(j["nothing"].is_null());
    CHECK(j["answer"]["everything"] == 42);
    CHECK(j["list"].is_array() && j["list"].size() == 3 && j["list"][2] == 2);
    CHECK(j["object"]["currency"] == "USD");
    CHECK(j.dump() == R"({"pi":3.141,"happy":true,"name":"Niels","nothing":null,"answer":{"everything":42},)"
                      R"("list":[1,0,2],"object":{"currency":"USD","value":42.99}})");

    // the same built member by member
    jdata k;
    k["pi"] = 3.141;
    k["happy"] = true;
    k["name"] = "Niels";
    k["nothing"] = nullptr;
    k["answer"]["everything"] = 42;
    k["list"] = {1, 0, 2};
    k["object"] = {{"currency", "USD"}, {"value", 42.99}};
    CHECK(k == j);

    jdata a;
    a.push_back(1);
    a.push_back("two");
    a[4] = 5;                               // grows with nulls
    CHECK(a.dump() == R"([1,"two",null,null,5])");

    CHECK(jdata::array({{"a", 1}}).is_array());   // a list, although it looks like an object
    CHECK(jdata::object({{"a", 1}, {"b", 2}}).size() == 2);
    CHECK_THROWS(jdata::object({1, 2}));
    CHECK(jdata({{"k", 1}, {"k", 2}})["k"] == 2);   // a repeated key: the last one
}

TEST(numbers_keep_their_types) {
    CHECK(jdata(std::int8_t(-3)).dtype() == neurojson::DType::Int8);
    CHECK(jdata(std::uint16_t(3)).dtype() == neurojson::DType::UInt16);
    CHECK(jdata(7).dtype() == neurojson::DType::Int32);
    CHECK(jdata(7u).dtype() == neurojson::DType::UInt32);
    CHECK(jdata(std::int64_t(1) << 40).dtype() == neurojson::DType::Int64);
    CHECK(jdata(1.5f).dtype() == neurojson::DType::Single);
    CHECK(jdata(1.5).dtype() == neurojson::DType::Double);
    CHECK(jdata(true).is_boolean());
    CHECK(jdata(7).is_integer() && !jdata(7).is_float() && jdata(7u).is_unsigned());

    jdata big = std::uint64_t(18446744073709551615ULL);
    CHECK(big.get<std::uint64_t>() == 18446744073709551615ULL);
    CHECK(big == 18446744073709551615ULL);
    CHECK_THROWS(big.get<std::int64_t>());
    CHECK_THROWS(jdata(300).get<std::uint8_t>());
    CHECK_THROWS(jdata(-1).get<unsigned>());
    CHECK(jdata(2.9).get<int>() == 2);      // truncated, as nlohmann/json
    CHECK_THROWS(jdata(1e300).get<int>());
    CHECK(jdata(true).get<int>() == 1);
    CHECK_THROWS(jdata(1).get<bool>());
    CHECK_THROWS(jdata("1").get<int>());

    // round trips keep the types (BJData), and JSON text reads back what it can say
    jdata t = {{"a", std::int16_t(-2)}, {"b", 1.25f}, {"c", std::uint64_t(1) << 63}};
    jdata back = jdata::from_bjdata(jdata::to_bjdata(t));
    CHECK(back["a"].dtype() == neurojson::DType::Int16 && back["b"].dtype() == neurojson::DType::Single && back["c"].is_unsigned());
    CHECK(back == t);
    CHECK(jdata::parse(t.dump())["c"] == (std::uint64_t(1) << 63));

    // lists of numbers stay lists through every format (typed arrays come from matrix(), vectors)
    jdata l = {{"v", {1.0, 1.0, 1.5}}, {"n", {1, 2, 3}}};
    CHECK(jdata::from_bjdata(jdata::to_bjdata(l)) == l);
    CHECK(jdata::from_bjdata(jdata::to_bjdata(l))["v"][2] == 1.5);
    CHECK(jdata::from_ubjson(jdata::to_ubjson(l)) == l);
    jdata mp = jdata::from_msgpack(jdata::to_msgpack(l));   // MessagePack keeps values, not integer types
    CHECK(mp["n"].is_array() && mp["n"][2] == 3 && mp["v"][2] == 1.5);
}

TEST(implicit_conversions) {
    jdata j = {{"n", 3}, {"x", 2.5}, {"s", "text"}, {"ok", true}, {"v", {1, 2, 3}}};
    int n = j["n"];
    double x = j["x"];
    std::string s = j["s"];
    bool ok = j["ok"];
    std::vector<int> v = j["v"];
    CHECK(n == 3 && x == 2.5 && s == "text" && ok && v.size() == 3 && v[2] == 3);
    CHECK(j.value("n", 0) == 3 && j.value("missing", 9) == 9);
    CHECK(j.value("s", "none") == "text" && j.value("missing", "none") == "none");
    std::string t;
    j["s"].get_to(t);
    CHECK(t == "text");
}

TEST(access_and_errors) {
    const jdata j = {{"a", {10, 20}}, {"b", {{"c", "d"}}}};
    CHECK(j["a"][1] == 20);
    CHECK(j.at("a").at(0) == 10);
    CHECK(j.contains("b") && !j.contains("z"));
    CHECK_THROWS(j.at("z"));
    CHECK_THROWS(j["z"]);                   // const access does not add a member
    CHECK_THROWS(j.at("a").at(5));
    CHECK_THROWS(j.at(0));                  // an object has no items
    bool typed = false;
    try {
        j.at("a").get<std::string>();
    } catch (const neurojson::type_error&) {
        typed = true;
    }
    CHECK(typed);
    bool ranged = false;
    try {
        j.at("missing");
    } catch (const neurojson::out_of_range&) {
        ranged = true;
    }
    CHECK(ranged);
    try {
        j.at("missing");
    } catch (const neurojson::Error&) {           // both are neurojson::Error
        ranged = false;
    }
    CHECK(!ranged);

    jdata m = j;
    CHECK(m.erase("a") == 1 && m.erase("a") == 0 && !m.contains("a"));
    CHECK(j.contains("a"));                 // copies are independent
    jdata l = {1, 2, 3};
    l.erase(1);
    CHECK(l.dump() == "[1,3]");
    CHECK(jdata().empty() && jdata::array().empty() && !jdata(0).empty());
    l.clear();
    CHECK(l.is_array() && l.empty());
    jdata num = 5;
    num.clear();
    CHECK(num == 0);
    CHECK(std::string(jdata(1).type_name()) == "number" && std::string(jdata().type_name()) == "null");
}

TEST(iteration) {
    jdata o = {{"a", 1}, {"b", 2}, {"c", 3}};
    int sum = 0;
    for (auto& v : o) {
        sum += v.get<int>();
    }
    CHECK(sum == 6);
    std::string keys;
    for (auto& el : o.items()) {
        keys += el.key();
        el.value() = el.value().get<int>() * 10;
    }
    CHECK(keys == "abc" && o["c"] == 30);
    std::string idx;
    const jdata l = {"x", "y"};
    for (auto& el : l.items()) {
        idx += el.key() + el.value().get<std::string>();
    }
    CHECK(idx == "0x1y");
    for (jdata::iterator it = o.begin(); it != o.end(); ++it) {
        if (it.key() == "a") {
            CHECK(*it == 10);
        }
    }
    jdata none;
    CHECK(none.begin() == none.end());
    CHECK_THROWS(jdata(1).begin());
}

TEST(containers) {
    // numbers: typed 1-D arrays (no node per element); other things: lists
    std::vector<double> sp(1000, 0.5);
    jdata j = sp;
    CHECK(j.is_ndarray() && j.nd().dtype == neurojson::DType::Double && j.size() == 1000);
    CHECK(j.get<std::vector<double> >() == sp);
    CHECK(j.get<std::vector<float> >()[999] == 0.5f);
    CHECK(jdata::list(std::vector<int>{1, 2}).is_array());

    std::array<int, 3> arr = {{4, 5, 6}};
    jdata ja = arr;
    CHECK((ja.get<std::array<int, 3> >() == arr));
    CHECK_THROWS((ja.get<std::array<int, 2> >()));
    CHECK((jdata({1, 2, 3}).get<std::array<int, 3> >()[1] == 2));   // from a list too

    std::vector<std::string> names = {"ann", "bob"};
    jdata jn = names;
    CHECK(jn.is_array() && jn[1] == "bob" && jn.get<std::vector<std::string> >() == names);

    std::map<std::string, int> m = {{"one", 1}, {"two", 2}};
    jdata jm = m;
    CHECK(jm.is_object() && jm["two"] == 2);
    CHECK((jm.get<std::map<std::string, int> >() == m));
    std::unordered_map<std::string, std::vector<int> > um = {{"v", {1, 2}}};
    CHECK((jdata(um).get<std::unordered_map<std::string, std::vector<int> > >() == um));
    std::map<int, std::string> im = {{1, "a"}, {2, "b"}};
    jdata ji = im;
    CHECK(ji.is_array() && ji[0][0] == 1);  // non-string keys: [key, value] pairs
    CHECK((ji.get<std::map<int, std::string> >() == im));

    std::set<int> st = {3, 1, 2};
    CHECK(jdata(st).get<std::set<int> >() == st);
    std::list<std::string> ls = {"p", "q"};
    CHECK(jdata(ls).get<std::list<std::string> >() == ls);
    std::deque<bool> dq = {true, false};
    jdata jd = dq;
    CHECK(jd.is_ndarray() && jd.nd().dtype == neurojson::DType::Bool && jd.get<std::deque<bool> >() == dq);

    std::pair<std::string, int> pr("x", 1);
    CHECK((jdata(pr).get<std::pair<std::string, int> >() == pr));
    std::tuple<int, std::string, double> tu(1, "a", 2.5);
    jdata jt = tu;
    CHECK(jt.dump() == R"([1,"a",2.5])");
    CHECK((jt.get<std::tuple<int, std::string, double> >() == tu));

    std::vector<std::complex<double> > cx = {{1, 2}, {3, -4}};
    jdata jc = cx;
    CHECK(jc.is_ndarray() && jc.nd().complex);
    CHECK(jc.get<std::vector<std::complex<double> > >() == cx);

    // nested vectors: a list of typed rows, and the rows of a matrix back
    std::vector<std::vector<int> > vv = {{1, 2}, {3, 4}};
    CHECK((jdata(vv).get<std::vector<std::vector<int> > >() == vv));
    jdata mat = neurojson::ndarray<int>({2, 3}, std::vector<int>{1, 2, 3, 4, 5, 6});
    std::vector<std::vector<int> > rows = mat.get<std::vector<std::vector<int> > >();
    CHECK(rows.size() == 2 && rows[1][2] == 6);
    CHECK_THROWS(mat.get<std::vector<int> >());   // a matrix is not a vector of numbers
}

TEST(user_types_and_records) {
    geo::Point p;
    p.x = 1;
    p.y = 2;
    p.label = "a";
    jdata j = p;
    CHECK(j.dump() == R"({"x":1.0,"y":2.0,"label":"a"})");   // doubles with a decimal point, as nlohmann/json
    geo::Point q = j.get<geo::Point>();
    CHECK(q.x == 1 && q.y == 2 && q.label == "a");
    geo::Point r = j;                       // implicit
    CHECK(r.label == "a");

    jdata jb = geo::Box(3, 4);
    CHECK(jb["w_"] == 3 && jb.get<geo::Box>().area() == 12);

    std::vector<geo::Point> pts(100, p);
    jdata jp = pts;
    CHECK(jp.is_array() && jp.records() && jp.size() == 100);
    CHECK(jp.get<std::vector<geo::Point> >()[99].label == "a");
    // records are written as a structure-of-arrays in BJData, and read back as the same list
    std::vector<std::uint8_t> b = jdata::to_bjdata(jp);
    CHECK(b.size() > 2 && b[0] == '{' && b[1] == '$');   // columnar, jdai's default
    CHECK(jdata::from_bjdata(b).get<std::vector<geo::Point> >()[50].y == 2);

    jdata bad = {{"x", 1}};
    CHECK_THROWS(bad.get<geo::Point>());    // a missing member
}

TEST(ndarrays) {
    jdata img = neurojson::zeros<float>({4, 5, 6});
    CHECK(img.is_ndarray() && img.size() == 120);
    auto v = img.nd<float>();
    CHECK(v.shape().size() == 3 && v.shape()[2] == 6 && v.order() == neurojson::Order::RowMajor);
    v(1, 2, 3) = 7.5f;
    CHECK(v.at(1, 2, 3) == 7.5f && img.nd().data<float>()[1 * 30 + 2 * 6 + 3] == 7.5f);
    CHECK_THROWS(v.at(4, 0, 0));
    CHECK_THROWS(v.at(1, 2));
    CHECK_THROWS(img.nd<double>());
    CHECK_THROWS(img[0]);                   // an N-D array has elements, not items

    // copy on write: a copy's view does not see the original change
    jdata copy = img;
    copy.nd<float>()(0, 0, 0) = 1;
    CHECK(img.nd<float>()(0, 0, 0) == 0 && copy.nd<float>()(0, 0, 0) == 1);

    // column-major arrays keep their layout; the view indexes logically
    jdata cm = neurojson::ndarray<int>({2, 3}, std::vector<int>{1, 4, 2, 5, 3, 6}, neurojson::Order::ColMajor);
    auto c = static_cast<const jdata&>(cm).nd<int>();
    CHECK(c(0, 1) == 2 && c(1, 2) == 6);
    double total = 0;
    for (int x : c) {
        total += x;
    }
    CHECK(total == 21);

    // memory the caller owns, not copied
    std::vector<double> buf(6, 1.0);
    jdata w = neurojson::wrap(buf.data(), {2, 3});
    buf[5] = 9;
    CHECK(w.nd<double>()(1, 2) == 9);

    // round trips: BJData keeps the array typed, dump() writes small arrays as plain lists
    jdata doc = {{"m", neurojson::ndarray<std::int16_t>({2, 2}, std::vector<std::int16_t>{1, 2, 3, 4})}, {"v", std::vector<int>{7, 8}}};
    jdata b = jdata::from_bjdata(jdata::to_bjdata(doc));
    CHECK(b == doc);
    CHECK(doc.dump() == R"({"m":[[1,2],[3,4]],"v":[7,8]})");
    CHECK(doc.dump(-1, true).find("_ArrayType_") != std::string::npos);
    CHECK(jdata::parse(doc.dump(-1, true)) == doc);   // annotated JSON keeps the types
    jdata cube = neurojson::zeros<double>({2, 2, 2});
    CHECK(cube.dump().find("_ArraySize_") != std::string::npos);   // 3-D: annotated
}

TEST(arrays_from_braces) {
    using neurojson::matrix;
    struct Case {
        jdata a;
        neurojson::DType t;
        std::vector<std::uint64_t> dims;
    };
    const unsigned char u8 = 7;
    const int i = 3;
    const double d = 0.5;
    std::vector<Case> cases = {
        {matrix({1, 2.5}), neurojson::DType::Double, {2}},
        {matrix({1.f, 2.5}), neurojson::DType::Double, {2}},
        {matrix({1.f, 2.f}), neurojson::DType::Single, {2}},
        {matrix({1, 2}), neurojson::DType::Int32, {2}},
        {matrix({1, 2LL}), neurojson::DType::Int64, {2}},
        {matrix({u8, u8}), neurojson::DType::UInt8, {2}},
        {matrix({std::int8_t(1), u8}), neurojson::DType::Int16, {2}},       // signed and unsigned: wide enough for both
        {matrix({1, 3000000000u}), neurojson::DType::Int64, {2}},
        {matrix({std::int64_t(1), std::uint64_t(2)}), neurojson::DType::Double, {2}},
        {matrix({true, false}), neurojson::DType::Bool, {2}},
        {matrix({i, d}), neurojson::DType::Double, {2}},                     // variables too
        {matrix({5}), neurojson::DType::Int32, {1}},
        {matrix({{1, 2}, {3.5, 4}}), neurojson::DType::Double, {2, 2}},
        {matrix({{1}, {2}}), neurojson::DType::Int32, {2, 1}},               // a column
        {matrix({{1, 2}}), neurojson::DType::Int32, {1, 2}},                 // a row
        {matrix({{{1, 2}, {3, 4}}, {{5, 6}, {7, 8.}}}), neurojson::DType::Double, {2, 2, 2}},
        {neurojson::ndarray({{1, 2, 3}, {4, 5, 6}}), neurojson::DType::Int32, {2, 3}},
        {matrix<std::uint8_t>({{1, 2}, {3, 4}}), neurojson::DType::UInt8, {2, 2}},
        {matrix<float>({1, 2.5}), neurojson::DType::Single, {2}},
        {matrix({{}, {}}), neurojson::DType::Double, {2, 0}},
    };
    for (std::size_t k = 0; k < cases.size(); ++k) {
        const jdata& a = cases[k].a;
        CHECK(a.is_ndarray() && a.nd().dtype == cases[k].t && a.nd().dims == cases[k].dims && !a.nd().complex);
        if (!(a.is_ndarray() && a.nd().dtype == cases[k].t && a.nd().dims == cases[k].dims)) {
            std::printf("  case %u: %s %u dims\n", static_cast<unsigned>(k), a.is_ndarray() ? jdai::dtype_name(a.nd().dtype) : a.type_name(),
                        static_cast<unsigned>(a.is_ndarray() ? a.nd().dims.size() : 0));
        }
    }

    // the values, in row-major order, and exact for 64-bit integers
    jdata m = matrix({{1, 2, 3}, {4, 5, 6.5}});
    auto v = static_cast<const jdata&>(m).nd<double>();
    CHECK(v(0, 2) == 3 && v(1, 0) == 4 && v(1, 2) == 6.5);
    CHECK(matrix({std::int64_t(9007199254740993LL), std::int64_t(1)}).nd<std::int64_t>()(0) == 9007199254740993LL);
    jdata c = matrix({{1, 2, 3}, {4, 5, 6}}, neurojson::Order::ColMajor);
    CHECK(c.nd().order == neurojson::Order::ColMajor && c.nd<int>()(1, 0) == 4 && c.nd<int>()[1] == 4);
    CHECK(matrix({{1, 2}, {3, 4}}) == neurojson::ndarray<int>({2, 2}, std::vector<int>{1, 2, 3, 4}));

    // errors: ragged braces, numbers that do not fit the asked type
    CHECK_THROWS(matrix({{1, 2}, {3}}));
    CHECK_THROWS(matrix({{1, 2}, 3}));
    CHECK_THROWS(matrix({1, {2, 3}}));
    CHECK_THROWS(matrix<std::uint8_t>({1, 300}));
    CHECK_THROWS(matrix<unsigned>({-1}));

    // in a document, and through the formats
    jdata doc = {{"affine", matrix({{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}})}, {"labels", matrix<std::uint8_t>({0, 1, 2})}};
    CHECK(doc.dump() == R"({"affine":[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]],"labels":[0,1,2]})");
    CHECK(jdata::parse(doc.dump())["affine"][0][0].is_float() && jdata::parse(doc.dump())["labels"][1].is_integer());
    CHECK(jdata::from_bjdata(jdata::to_bjdata(doc)) == doc);
}

TEST(paths) {
    jdata j = R"({"a": {"b": [10, {"c": "x"}], "d.e": 1, "": 2}})"_jdata;
    CHECK(j.at_path("$.a.b[0]") == 10);
    CHECK(j.at_path("$.a.b[1].c") == "x");
    CHECK(j.at_path("$.a['d.e']") == 1);
    CHECK(j.at_path("$.a['']") == 2);
    CHECK(j.at_pointer("/a/b/1/c") == "x");
    CHECK(j.at_pointer("") == j);
    CHECK(j.at_path("/a/b/0") == 10);       // a pointer given to at_path
    j.at_path("$.a.b[0]") = 11;
    CHECK(j["a"]["b"][0] == 11);
    CHECK_THROWS(j.at_path("$.a.z"));
    CHECK_THROWS(j.at_pointer("/a/b/9"));
    CHECK_THROWS(j.at_pointer("/a/b/01"));
    CHECK_THROWS(j.at_pointer("a"));
    jdata esc = {{"a/b", {{"~", 5}}}};
    CHECK(esc.at_pointer("/a~1b/~0") == 5);
}

TEST(text_and_streams) {
    jdata j = jdata::parse(R"({"list": [1, 2.5, "x", null, true], "o": {}})");
    CHECK(j["list"][1] == 2.5 && j["o"].is_object() && j["o"].empty());
    CHECK(j.dump(2) == "{\n  \"list\": [\n    1,\n    2.5,\n    \"x\",\n    null,\n    true\n  ],\n  \"o\": {}\n}");
    std::ostringstream os;
    os << j["list"];
    CHECK(os.str() == R"([1,2.5,"x",null,true])");
    std::ostringstream ind;
    ind << std::setw(1) << jdata({{"a", 1}});
    CHECK(ind.str() == "{\n \"a\": 1\n}");
    std::istringstream is(R"({"k": [1, 2]})");
    jdata r;
    is >> r;
    CHECK(r["k"][1] == 2);
    CHECK_THROWS(jdata::parse("{bad"));

    jdata m = jdata::from_msgpack(jdata::to_msgpack(j));
    CHECK(m["list"][2] == "x");
    jdata u = jdata::from_ubjson(jdata::to_ubjson(j));
    CHECK(u["list"][0] == 1);

    const std::string path = std::string(JDAI_TEST_OUT) + "/jdata_class.pmat";
    jdata f = {{"v", std::vector<float>(100, 2.0f)}, {"n", 3}};
    neurojson::SaveOptions so;
    so.jdata.compression = "zstd";
    f.save(path, so);
    CHECK(jdata::load(path) == f);
    neurojson::LoadOptions lo;
    lo.keys.push_back("n");
    CHECK(jdata::load(path, lo)["n"] == 3);
    jdata lists = {{"n", {1, 2, 3}}};
    lists.save(path, so);                   // with options too, lists stay lists
    CHECK(jdata::load(path)["n"].is_array() && jdata::load(path) == lists);
    std::remove(path.c_str());
}

TEST(neurojson_names) {
    jdata j = {{"name", "scan"}, {"img", neurojson::zeros<float>({2, 3})}};
    CHECK(j["img"].nd<float>().size() == 6);
    jdata k = R"({"a": [1, 2]})"_jdata;
    CHECK(k["a"][1] == 2);
    bool caught = false;
    try {
        k.at("z");
    } catch (const neurojson::out_of_range&) {
        caught = true;
    }
    CHECK(caught);
    neurojson::SaveOptions o;
    o.jdata.compression = "zlib";
    CHECK(jdata::from_bjdata(jdata::to_bjdata(j, o)) == j);
    geo::Point p;
    p.label = "n";
    jdata jp = p;                           // user types convert under either name
    CHECK(jp["label"] == "n");
}

JDAI_TEST_MAIN
