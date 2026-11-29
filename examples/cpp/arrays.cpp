// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

/** \file arrays.cpp  @brief Typed N-D arrays with neurojson::jdata: matrices from braces, volumes,
 *  views, compression and N-D tiles, and reading one member of a file back */

#include <cmath>
#include <iostream>

#include "jdai/jdai.hpp"

using neurojson::jdata;
using neurojson::matrix;

int main() {
    // matrices from nested braces: the shape from the nesting, the type from the numbers
    jdata affine = matrix({{1.0, 0.0, 0.0, -90.0},
                           {0.0, 1.0, 0.0, -126.0},
                           {0.0, 0.0, 1.0, -72.0},
                           {0.0, 0.0, 0.0, 1.0}});        // double, 4x4
    jdata labels = matrix<std::uint8_t>({0, 1, 2, 3});    // the type given
    jdata mixed = matrix({{1, 2}, {3.5, 4}});              // ints and a double: double, 2x2

    // a volume: zeros of a shape, filled through a typed view
    jdata vol = neurojson::zeros<float>({64, 64, 64});
    auto v = vol.nd<float>();                              // v(i, j, k), v.shape(), v.data()
    for (std::size_t i = 0; i < v.shape()[0]; ++i) {
        for (std::size_t j = 0; j < v.shape()[1]; ++j) {
            for (std::size_t k = 0; k < v.shape()[2]; ++k) {
                v(i, j, k) = static_cast<float>(std::sin(0.1 * i) * std::cos(0.1 * j) + 0.01 * k);
            }
        }
    }

    // a std::vector of numbers is a typed 1-D array, and converts back
    std::vector<double> spectrum(256, 0.5);
    jdata doc = {
        {"name", "phantom"},
        {"affine", affine},
        {"labels", labels},
        {"mixed", mixed},
        {"spectrum", spectrum},
        {"volume", vol}
    };
    std::vector<double> s = doc["spectrum"];
    std::cout << "spectrum: " << s.size() << " values; affine(0, 3) = " << doc["affine"].nd<double>()(0, 3) << "\n";

    // small arrays print as plain lists; larger or N-D ones as JData annotations
    std::cout << doc["affine"].dump() << "\n";

    // the recommended settings for a small file that is fast to read: zstd, byte shuffling, N-D tiles
    neurojson::SaveOptions o;
    o.jdata.compression = "zstd";
    o.jdata.shuffle = -1;                                  // shuffle by the element size
    o.jdata.chunk_auto = true;                             // tiles of 256 KiB to 1 MiB for arrays of 2 MiB or more
    doc.save("phantom.pmat", o);                           // .pmat: BJData with a JSON-Mmap table

    // read it back whole, or only the members asked for (through the file's table)
    jdata back = jdata::load("phantom.pmat");
    neurojson::LoadOptions lo;
    lo.keys = {"name", "affine"};
    jdata part = jdata::load("phantom.pmat", lo);
    std::cout << "read back the same: " << (back == doc) << "; members read alone: " << part.size() << " (" << part["name"] << ")\n";
    return back == doc ? 0 : 1;
}
