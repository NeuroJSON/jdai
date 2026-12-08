// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file hello_jdata.cpp  @brief neurojson::jdata in a few lines: build, read, write, parse */

#include <iostream>

#include "jdai/jdai.hpp"

using neurojson::jdata;
using namespace neurojson::literals;

int main() {
    // build a document as you would write it in JSON
    jdata j = {
        {"name", "scan"},
        {"subject", {{"id", "s01"}, {"age", 31}}},
        {"tags", {"T1", "MNI"}},
        {"voxel", {1.0, 1.0, 1.5}}
    };

    // read and change it
    j["subject"]["sex"] = "F";              // members are created on assignment
    j["tags"].push_back("brain");
    std::string id = j["subject"]["id"];     // implicit conversion, or .get<std::string>()
    int age = j["subject"]["age"];
    double dz = j["voxel"][2];
    std::cout << id << " is " << age << ", voxels are " << dz << " mm thick\n";

    for (auto& el : j["subject"].items()) {
        std::cout << "  " << el.key() << ": " << el.value() << "\n";
    }

    // JSON text, pretty-printed or compact
    std::cout << j.dump(2) << "\n";

    // the same document as BJData bytes, and back
    std::vector<std::uint8_t> bytes = jdata::to_bjdata(j);
    jdata back = jdata::from_bjdata(bytes);
    std::cout << "BJData: " << bytes.size() << " bytes, JSON: " << j.dump().size() << " bytes; same: " << (back == j) << "\n";

    // parse text, and find values by a JSON-Mmap path or a JSON Pointer
    jdata cfg = R"({"run": {"steps": [10, 20, 30], "label": "test"}})"_jdata;
    std::cout << cfg.at_path("$.run.steps[1]") << " " << cfg.at_pointer("/run/label") << "\n";

    // errors are exceptions: a missing member, or a value of another kind
    try {
        cfg.at("missing");
    } catch (const neurojson::out_of_range& e) {
        std::cout << "out_of_range: " << e.what() << "\n";
    }

    try {
        int n = cfg["run"]["label"];
        (void)n;
    } catch (const neurojson::type_error& e) {
        std::cout << "type_error: " << e.what() << "\n";
    }

    return back == j ? 0 : 1;
}
