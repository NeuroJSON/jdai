// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file user_types.cpp  @brief Your own types and standard containers with neurojson::jdata: a
 *  struct as an object, a list of them as a table (a structure-of-arrays in BJData) */

#include <iostream>
#include <map>

#include "jdai/jdai.hpp"

using neurojson::jdata;

namespace lab {

struct Electrode {
    std::string name;
    double x = 0, y = 0, z = 0;
    int channel = 0;
};
JDAI_DEFINE_TYPE(Electrode, name, x, y, z, channel)    // in the type's namespace

// the same by hand, for full control: to_jdata and from_jdata, found by argument-dependent lookup
struct Session {
    std::string date;
    std::vector<Electrode> electrodes;
};
inline void to_jdata(jdata& j, const Session& s) {
    j = {{"date", s.date}, {"electrodes", s.electrodes}};
}
inline void from_jdata(const jdata& j, Session& s) {
    s.date = j.at("date").get<std::string>();
    s.electrodes = j.at("electrodes").get<std::vector<Electrode> >();
}

} // namespace lab

int main() {
    lab::Session s;
    s.date = "2026-11-27";
    for (int k = 0; k < 64; ++k) {
        lab::Electrode e;
        e.name = "E" + std::to_string(k + 1);
        e.x = 0.1 * k;
        e.y = 0.2 * k;
        e.z = 0.3 * k;
        e.channel = k;
        s.electrodes.push_back(e);
    }

    jdata j = s;                                           // a Session to a value
    std::cout << j["electrodes"][0].dump() << "\n";
    std::cout << "a list of " << j["electrodes"].size() << " records: " << (j["electrodes"].records() ? "yes" : "no") << "\n";

    // a list of records is written as a structure-of-arrays in BJData: one column per member
    std::vector<std::uint8_t> bytes = jdata::to_bjdata(j);
    std::cout << "BJData: " << bytes.size() << " bytes (JSON: " << j.dump().size() << ")\n";

    lab::Session back = jdata::from_bjdata(bytes);        // and back to a Session
    std::cout << back.electrodes[63].name << " at (" << back.electrodes[63].x << ", " << back.electrodes[63].y << ", "
              << back.electrodes[63].z << ")\n";

    // standard containers convert both ways
    std::map<std::string, std::vector<int> > groups = {{"frontal", {1, 2, 3}}, {"occipital", {60, 61}}};
    jdata g = groups;
    std::map<std::string, std::vector<int> > again = g;
    std::cout << g.dump() << " -> " << again.size() << " groups\n";
    return back.electrodes.size() == 64 && again == groups ? 0 : 1;
}
