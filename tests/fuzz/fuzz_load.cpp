// Copyright (c) 2026 Qianqian Fang. All rights reserved.
// Dual-licensed under BSD-3-Clause or GPL-3.0-or-later; see LICENSE_BSD.txt and LICENSE_GPLv3.txt.

// libFuzzer target (make fuzz): any bytes through each reader and the JData decoder, and what was
// read written in another format and read back. The last byte picks the formats. Hostile input must
// end in jdai's own errors: a memory error, a hang, memory use without bound or any other exception
// (std::bad_alloc, std::out_of_range, ...) is a finding. tests/test_fuzz.cpp is the ctest version.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "jdai/codec.hpp"
#include "jdai/jdai.hpp"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
    jdai::set_threads(1);    // each fuzzing process on its own core
    return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    static const jdai::Format formats[] = {jdai::Format::Auto, jdai::Format::JSON, jdai::Format::BJData,
                                           jdai::Format::UBJSON, jdai::Format::MessagePack, jdai::Format::YAML
                                          };

    if (size == 0) {
        return 0;
    }

    const unsigned pick = data[--size];
    jdai::LoadOptions in;
    in.format = formats[pick % 6];
    in.decode = pick / 6 % 4 != 0;

    try {
        const jdai::Value v = jdai::load_bytes(data, size, in);
        jdai::SaveOptions out;
        out.format = formats[1 + pick / 24 % 5];
        const std::string b = jdai::save_bytes(v, out);
        jdai::LoadOptions back;
        back.format = out.format;
        jdai::load_bytes(reinterpret_cast<const std::uint8_t*>(b.data()), b.size(), back);
    } catch (const jdai::Error&) {
    } catch (const jdai::codec::BadData&) {
    } catch (const std::invalid_argument&) {
    }

    return 0;
}
